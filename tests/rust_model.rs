use std::{
    alloc::{GlobalAlloc, Layout, System},
    env,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use cpuinfer::{Isa, SessionOptions, greedy, open_model};
use serde_json::Value;

const PROMPT: &str = "The capital of France is";
const PIN: &str = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031";
const BINARY: &str = env!("CARGO_BIN_EXE_cpuinfer");

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct Tracked;

#[global_allocator]
static ALLOCATOR: Tracked = Tracked;

// SAFETY: Layout and pointer handling are delegated unchanged to System.
unsafe impl GlobalAlloc for Tracked {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: The caller provided a valid allocator layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller returns a pointer allocated with the same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = env::temp_dir().join(format!("cpuinfer-rust-test-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(bin: &Path) -> Command {
    let mut cmd = Command::new(bin);
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("CPUINFER_") {
            cmd.env_remove(key);
        }
    }
    cmd
}

fn with_model(bin: &Path, verb: &str, model: &Path) -> Command {
    let mut cmd = command(bin);
    cmd.arg(verb).arg("--model").arg(model);
    cmd
}

fn json_stdout(cmd: &mut Command) -> Value {
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn reject(cmd: &mut Command, error: &str) {
    let output = cmd.output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(&format!("[{error}]")),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn malformed(model: &Path, binary: &Path, scratch: &Scratch) {
    let mut header = vec![0; 6 * 1024 * 1024];
    File::open(model).unwrap().read_exact(&mut header).unwrap();
    let tensor = b"blk.0.attn_k.weight";
    let name = header
        .windows(tensor.len())
        .position(|s| s == tensor)
        .unwrap();
    let columns = name + tensor.len() + 4;
    for (label, offset, bytes, error) in [
        (
            "offset",
            columns + 20,
            (u64::MAX - 31).to_le_bytes().to_vec(),
            "invalid_gguf",
        ),
        (
            "dimension",
            columns,
            (u64::MAX - 31).to_le_bytes().to_vec(),
            "size_overflow",
        ),
        (
            "dtype",
            columns + 16,
            999u32.to_le_bytes().to_vec(),
            "unsupported_quantization",
        ),
        (
            "duplicate",
            name,
            b"blk.0.attn_q.weight".to_vec(),
            "invalid_gguf",
        ),
    ] {
        let path = scratch.file(label);
        let mut data = header.clone();
        data[offset..offset + bytes.len()].copy_from_slice(&bytes);
        let mut file = File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        file.set_len(model.metadata().unwrap().len()).unwrap();
        drop(file);
        reject(&mut with_model(binary, "inspect", &path), error);
    }
}

fn parity(binary: &Path, oracle: &Path, model: &Path, scratch: &Scratch) {
    let features = json_stdout(command(binary).arg("features"));
    for prompt in [
        PROMPT,
        "தமிழ் மற்றும் English 123",
        "Once upon a time",
        "it's\t  42\nதமிழ் 😊",
        "   \r\n",
    ] {
        let tokens =
            |bin| json_stdout(with_model(bin, "tokenize", model).args(["--prompt", prompt]));
        assert_eq!(tokens(binary), tokens(oracle), "{prompt:?}");
    }
    for (isa, threads) in [("scalar", "1"), ("avx2", "2"), ("avx512", "4")] {
        let caps = &features["isa"];
        let available = match isa {
            "avx2" => caps["avx2"] == true && caps["fma"] == true && caps["f16c"] == true,
            "avx512" => {
                caps["avx512f"] == true
                    && caps["avx512bw"] == true
                    && caps["fma"] == true
                    && caps["f16c"] == true
            }
            _ => true,
        };
        if !available {
            continue;
        }
        for prompt in [PROMPT, "தமிழ் மற்றும் English 123", "Once upon a time"]
        {
            let run = |bin, path: &Path| {
                let output = with_model(bin, "run", model)
                    .args([
                        "--prompt",
                        prompt,
                        "--context",
                        "64",
                        "--max-tokens",
                        "4",
                        "--threads",
                        threads,
                        "--isa",
                        isa,
                        "--logits",
                    ])
                    .arg(path)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{isa}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                output
            };
            let left_path = scratch.file("rust.f32le");
            let right_path = scratch.file("cpp.f32le");
            let left = run(binary, &left_path);
            let right = run(oracle, &right_path);
            assert_eq!(left.stdout, right.stdout, "{isa}, {prompt:?}");
            let manifest = |raw: &[u8]| serde_json::from_slice::<Value>(raw).unwrap();
            assert_eq!(
                manifest(&left.stderr)["token_checksum"],
                manifest(&right.stderr)["token_checksum"]
            );
            let left = fs::read(left_path).unwrap();
            let right = fs::read(right_path).unwrap();
            assert_eq!(left.len(), right.len());
            assert!(left.len() >= 151936 * 4 && left.len().is_multiple_of(151936 * 4));
            let mut max = 0.0_f64;
            let mut rms = 0.0_f64;
            let left = left.as_chunks::<4>().0;
            let right = right.as_chunks::<4>().0;
            for (left, right) in left
                .as_chunks::<151936>()
                .0
                .iter()
                .zip(right.as_chunks::<151936>().0)
            {
                let mut squared = 0.0;
                for (&left, &right) in left.iter().zip(right) {
                    let diff =
                        f64::from(f32::from_le_bytes(left)) - f64::from(f32::from_le_bytes(right));
                    assert!(diff.is_finite());
                    max = max.max(diff.abs());
                    squared += diff * diff;
                }
                rms = rms.max((squared / left.len() as f64).sqrt());
            }
            assert!(
                max <= 0.002 && rms <= 0.0002,
                "{isa}: {prompt:?}, max={max}, rms={rms}"
            );
            println!("{isa} {prompt:?} max={max:.8e} rms={rms:.8e}");
        }
    }
}

#[test]
fn cli_validates_without_model_weights() {
    let binary = Path::new(BINARY);
    let features = json_stdout(command(binary).arg("features"));
    assert_eq!(features["build"]["language"], "rust");
    assert!(features["isa"]["avx2"].is_boolean());
    reject(
        with_model(binary, "run", Path::new("/does-not-exist")).args([
            "--prompt",
            PROMPT,
            "--threads",
            "0",
        ]),
        "invalid_config",
    );
}

#[test]
#[ignore = "requires CPUINFER_TEST_MODEL pointing to the pinned GGUF"]
fn real_model_and_cli_parity() {
    use std::os::unix::io::AsRawFd;

    let path = PathBuf::from(env::var_os("CPUINFER_TEST_MODEL").expect("set CPUINFER_TEST_MODEL"));
    let binary = Path::new(BINARY);
    let scratch = Scratch::new();

    // SAFETY: This fixture is read-only for the duration of the test.
    let model = unsafe { open_model(&path) }.unwrap();
    assert_eq!(model.info.sha256, PIN);
    let tokenizer = model.adapter.tokenizer().unwrap();
    let prompt = tokenizer.encode(PROMPT, 6).unwrap();
    assert_eq!(prompt, [785, 6722, 315, 9625, 374]);
    assert_eq!(tokenizer.piece(12095), b" Paris");
    assert_eq!(
        tokenizer.encode(PROMPT, 4).unwrap_err().code,
        "context_exhausted"
    );
    let mut session = model
        .adapter
        .session(SessionOptions {
            context: 6,
            threads: 2,
            isa: Isa::Auto,
        })
        .unwrap();
    for (i, &id) in prompt.iter().enumerate() {
        session.forward(id, i + 1 == prompt.len()).unwrap();
    }
    assert_eq!(greedy(session.logits()).unwrap(), 12095);
    ALLOCATIONS.store(0, Ordering::Relaxed);
    TRACK.store(true, Ordering::Relaxed);
    let result = session.forward(12095, true);
    let token = greedy(session.logits());
    TRACK.store(false, Ordering::Relaxed);
    result.unwrap();
    assert_eq!(token.unwrap(), 13);
    assert_eq!(
        ALLOCATIONS.load(Ordering::Relaxed),
        0,
        "decode allocated memory"
    );
    assert_eq!(
        session.forward(13, false).unwrap_err().code,
        "context_exhausted"
    );
    drop(session);
    drop(tokenizer);
    drop(model);

    malformed(&path, binary, &scratch);
    let invalid = scratch.file("truncated");
    fs::write(&invalid, b"GGUF\x03").unwrap();
    reject(&mut with_model(binary, "inspect", &invalid), "invalid_gguf");
    reject(
        with_model(binary, "run", &path).args(["--prompt", PROMPT, "--memory-mib", "32"]),
        "memory_budget",
    );
    reject(
        with_model(binary, "run", &path).args([
            "--prompt",
            PROMPT,
            "--context",
            "5",
            "--max-tokens",
            "4",
        ]),
        "context_exhausted",
    );

    let config = scratch.file("cli.conf");
    let manifest = scratch.file("run.jsonl");
    fs::write(&config, "threads=3\nmax-tokens=4\ncontext=32\n").unwrap();
    let output = with_model(binary, "run", &path)
        .env("CPUINFER_THREADS", "1")
        .args(["--prompt", PROMPT, "--threads", "2", "--config"])
        .arg(config)
        .arg("--manifest")
        .arg(&manifest)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b" Paris. The capital");
    let record: Value = serde_json::from_slice(&fs::read(manifest).unwrap()).unwrap();
    assert_eq!(record["threads"], 2);
    assert_eq!(record["prompt_tokens"], 5);
    assert_eq!(record["generated_tokens"], 4);
    assert_eq!(record["decode_intervals"], 3);
    assert_eq!(record["kv_bytes"], 7340032);

    let mut child = with_model(binary, "run", &path)
        .args(["--prompt", PROMPT, "--threads", "2", "--max-tokens", "128"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut fd = libc::pollfd {
        fd: child.stdout.as_ref().unwrap().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: The descriptor is open and the pollfd lives until the call returns.
    let ready = unsafe { libc::poll(&mut fd, 1, 20_000) };
    let signal = if ready > 0 && fd.revents & libc::POLLIN != 0 {
        libc::SIGINT
    } else {
        libc::SIGKILL
    };
    // SAFETY: The owned child has not been reaped and its PID is still reserved.
    unsafe { libc::kill(child.id() as i32, signal) };
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if start.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let cancelled = child.wait_with_output().unwrap();
    assert_eq!(
        cancelled.status.code(),
        Some(130),
        "{}",
        String::from_utf8_lossy(&cancelled.stderr)
    );
    let row: Value = serde_json::from_slice(&cancelled.stderr).unwrap();
    assert_eq!(row["status"], "cancelled");

    if let Some(oracle) = env::var_os("CPUINFER_BASELINE_BIN") {
        parity(binary, Path::new(&oracle), &path, &scratch);
    }
}
