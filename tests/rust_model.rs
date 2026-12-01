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

use cpuinfer::{Isa, LoadedModel, SessionOptions, TextTokenizer, greedy, open_model};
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

fn verify_tokenization(tokenizer: &dyn TextTokenizer) {
    let fixtures: &[(&str, &[u32])] = &[
        (PROMPT, &[785, 6722, 315, 9625, 374]),
        (
            "தமிழ் மற்றும் English 123",
            &[
                146111, 146150, 99012, 112, 46354, 70597, 106, 147498, 63400, 109, 83198, 146150,
                46354, 6364, 220, 16, 17, 18,
            ],
        ),
        ("Once upon a time", &[12522, 5193, 264, 882]),
        (
            "it's\t  42\nதமிழ் 😊",
            &[
                275, 594, 3677, 220, 19, 17, 198, 146111, 146150, 99012, 112, 46354, 26525, 232,
            ],
        ),
        ("   \r\n", &[20338]),
    ];
    for (prompt, expected) in fixtures {
        assert_eq!(
            tokenizer.encode(prompt, 64).unwrap(),
            *expected,
            "{prompt:?}"
        );
    }
}

fn verify_real_model_kernels(model: &LoadedModel, tokenizer: &dyn TextTokenizer) {
    let mut available = Vec::new();
    for (isa, threads) in [(Isa::Avx2, 2), (Isa::Avx512, 4)] {
        match model.adapter.select_kernel(isa) {
            Ok(_) => available.push((isa, threads)),
            Err(error) if error.code == "unsupported_isa" => {}
            Err(error) => panic!("{isa:?}: {error}"),
        }
    }

    for (text, expected_tokens) in [
        (PROMPT, [12095, 13, 576, 6722]),
        ("தமிழ் மற்றும் English 123", [19, 20, 21, 22]),
        ("Once upon a time", [11, 1052, 1033, 220]),
    ] {
        let prompt = tokenizer.encode(text, 60).unwrap();
        let prepare = |isa, threads| {
            let mut session = model
                .adapter
                .session(SessionOptions {
                    context: 64,
                    threads,
                    isa,
                })
                .unwrap();
            for (i, &token) in prompt.iter().enumerate() {
                session.forward(token, i + 1 == prompt.len()).unwrap();
            }
            session
        };
        let mut scalar = prepare(Isa::Scalar, 1);
        let mut accelerated: Vec<_> = available
            .iter()
            .map(|&(isa, threads)| (isa, prepare(isa, threads)))
            .collect();
        for (step, expected) in expected_tokens.into_iter().enumerate() {
            let reference = scalar.logits();
            assert_eq!(reference.len(), model.info.vocabulary);
            assert_eq!(
                greedy(reference).unwrap(),
                expected,
                "scalar {text:?} step {step}"
            );
            for (isa, session) in &accelerated {
                let observed = session.logits();
                assert_eq!(observed.len(), reference.len());
                assert_eq!(
                    greedy(observed).unwrap(),
                    expected,
                    "{isa:?} {text:?} step {step}"
                );
                let mut max = 0.0_f64;
                let mut squared = 0.0_f64;
                for (&actual, &baseline) in observed.iter().zip(reference) {
                    let difference = f64::from(actual) - f64::from(baseline);
                    max = max.max(difference.abs());
                    squared += difference * difference;
                }
                let rms = (squared / reference.len() as f64).sqrt();
                assert!(
                    max <= 0.002 && rms <= 0.0002,
                    "{isa:?} {text:?} step {step}: max={max:.8e}, rms={rms:.8e}"
                );
            }
            if step + 1 < expected_tokens.len() {
                scalar.forward(expected, true).unwrap();
                for (_, session) in &mut accelerated {
                    session.forward(expected, true).unwrap();
                }
            }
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
fn real_model_and_cli() {
    use std::os::unix::io::AsRawFd;

    let path = PathBuf::from(env::var_os("CPUINFER_TEST_MODEL").expect("set CPUINFER_TEST_MODEL"));
    let binary = Path::new(BINARY);
    let scratch = Scratch::new();

    // SAFETY: This fixture is read-only for the duration of the test.
    let model = unsafe { open_model(&path) }.unwrap();
    assert_eq!(model.info.sha256, PIN);
    let tokenizer = model.adapter.tokenizer().unwrap();
    verify_tokenization(tokenizer.as_ref());
    verify_real_model_kernels(&model, tokenizer.as_ref());
    let prompt = tokenizer.encode(PROMPT, 6).unwrap();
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
    let logits = scratch.file("run.f32le");
    fs::write(&config, "threads=3\nmax-tokens=4\ncontext=32\n").unwrap();
    let output = with_model(binary, "run", &path)
        .env("CPUINFER_THREADS", "1")
        .args(["--prompt", PROMPT, "--threads", "2", "--config"])
        .arg(config)
        .arg("--manifest")
        .arg(&manifest)
        .arg("--logits")
        .arg(&logits)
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
    assert_eq!(record["logits_capture"], true);
    let logits = fs::read(logits).unwrap();
    assert_eq!(logits.len(), 4 * 151936 * size_of::<f32>());
    let first_step: Vec<_> = logits.as_chunks::<4>().0[..151936]
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    assert_eq!(greedy(&first_step).unwrap(), 12095);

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
}
