#![recursion_limit = "256"]

mod cli {
    pub mod config;
    pub mod generate;
    pub mod sweep;
}

use std::{
    env,
    fs::{File, OpenOptions},
    io::{self, BufWriter, Write},
    os::unix::fs::MetadataExt,
    path::Path,
    process::ExitCode,
    time::Instant,
};

use cpuinfer::{
    CpuFeatures, Error, LoadedModel, MIB, Result, SelectedKernel, SessionOptions, open_model,
    platform::{self, ms},
};
use serde_json::{Value, json};

use cli::{
    config::{Command, Config, USAGE},
    generate::{Request, Run, generate},
};

fn build() -> Value {
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "revision": env!("CPUINFER_BUILD_REVISION"),
        "profile": env!("CPUINFER_BUILD_PROFILE"),
        "compiler": env!("CPUINFER_BUILD_COMPILER"),
        "flags": env!("CPUINFER_BUILD_FLAGS"),
        "language": "rust",
    })
}

fn json_line(out: &mut dyn Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *out, value).map_err(|e| Error::new("output_io", e.to_string()))?;
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .map_err(|e| Error::io("output_io", "could not write JSON", e))
}

fn check_distinct(paths: &[&Path]) -> Result<()> {
    for (i, a) in paths
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.as_os_str().is_empty())
    {
        for b in paths[i + 1..].iter().filter(|p| !p.as_os_str().is_empty()) {
            let same_file = match (a.metadata(), b.metadata()) {
                (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
                _ => false,
            };
            if a == b || same_file {
                return Err(Error::new(
                    "invalid_config",
                    "model, logits and manifest paths must refer to different files",
                ));
            }
        }
    }
    Ok(())
}

fn load(path: &Path) -> Result<LoadedModel> {
    // SAFETY: The CLI requires the backing artifact to stay immutable during use.
    unsafe { open_model(path) }
}

fn check_memory(config: &Config, model: &LoadedModel) -> Result<()> {
    let state = model.adapter.state_bytes(config.context)?;
    let mutable = state.saturating_add(64 * MIB);
    if mutable.saturating_add(model.info.mapped_pageable_bytes) > config.memory {
        return Err(Error::new(
            "memory_budget",
            "model and request exceed memory-mib; reduce context or raise the budget",
        ));
    }
    if mutable as u64 > platform::available_memory() {
        return Err(Error::new(
            "memory_capacity",
            "insufficient available host/cgroup memory for the request; reduce context",
        ));
    }
    Ok(())
}

struct Manifest<'a> {
    config: &'a Config,
    model: &'a LoadedModel,
    kernel: SelectedKernel,
    features: CpuFeatures,
    hardware: Value,
    build: Value,
    prompt_tokens: usize,
    tokenizer_ms: f64,
    tokenization_ms: f64,
    kv_bytes: usize,
    state_bytes: usize,
}

impl Manifest<'_> {
    fn record(&self, iteration: usize, run: &Run) -> Value {
        let cfg = self.config;
        let rate = |count, ms| (count != 0 && ms > 0.0).then(|| 1000.0 * count as f64 / ms);
        json!({
            "schema": 1, "status": run.status, "termination": run.termination, "iteration": iteration,
            "model": self.model.info, "build": self.build, "hardware": self.hardware, "isa": self.features,
            "kernel": self.kernel.name, "kernel_reason": self.kernel.reason, "threads": cfg.threads,
            "wait_policy": "blocking", "thread_placement": "process-mask-inherited",
            "context": cfg.context, "prefill_batch": cfg.prefill_batch.min(self.model.adapter.max_prefill_batch()), "prompt_tokens": self.prompt_tokens, "prefill_tokens": run.prefill_tokens,
            "max_new_tokens": cfg.max_tokens, "generated_tokens": run.generated,
            "token_checksum": run.checksum.to_string(),
            "kv_bytes": self.kv_bytes, "kv_layout": self.model.adapter.kv_layout(),
            "request_state_bytes": self.state_bytes, "memory_budget_bytes": cfg.memory,
            "peak_rss_kib": run.after.peak_rss,
            "page_faults_minor": run.after.minor_faults - run.before.minor_faults,
            "page_faults_major": run.after.major_faults - run.before.major_faults,
            "voluntary_switches": run.after.voluntary_switches - run.before.voluntary_switches,
            "involuntary_switches": run.after.involuntary_switches - run.before.involuntary_switches,
            "tokenizer": self.model.adapter.tokenizer_name(), "template": "raw", "sampler": "greedy-first-max",
            "tokenizer_init_ms": self.tokenizer_ms, "tokenization_ms": self.tokenization_ms,
            "request_prepare_ms": run.prepare_ms, "request_ms": run.request_ms, "prefill_ms": run.prefill_ms,
            "prefill_tok_s": rate(run.prefill_tokens, run.prefill_ms),
            "decode_ms": run.decode_ms, "decode_intervals": run.intervals,
            "decode_tok_s": rate(run.intervals, run.decode_ms), "ttft_ms": run.ttft_ms,
            "itl_median_ms": run.median_ms, "itl_p95_ms": run.p95_ms,
            "warmup_requests": if cfg.command == Command::Benchmark { cfg.warmup } else { 0 },
            "logits_capture": !cfg.logits.as_os_str().is_empty(),
        })
    }
}

fn run(config: &Config, features: CpuFeatures, out: &mut dyn Write) -> Result<u8> {
    let model = load(&config.model)?;
    let kernel = model.adapter.select_kernel(config.isa)?;
    check_memory(config, &model)?;
    let started = Instant::now();
    let tokenizer = model.adapter.tokenizer()?;
    let tokenizer_ms = ms(started.elapsed());
    let started = Instant::now();
    let prompt = tokenizer.encode(&config.prompt, config.context - config.max_tokens)?;
    let tokenization_ms = ms(started.elapsed());
    let manifest = Manifest {
        config,
        model: &model,
        kernel,
        features,
        build: build(),
        hardware: platform::hardware(),
        prompt_tokens: prompt.len(),
        tokenizer_ms,
        tokenization_ms,
        state_bytes: model.adapter.state_bytes(config.context)?,
        kv_bytes: model.adapter.kv_bytes(config.context)?,
    };
    let options = SessionOptions {
        context: config.context,
        threads: config.threads,
        isa: config.isa,
    };
    let request = Request {
        adapter: model.adapter.as_ref(),
        tokenizer: tokenizer.as_ref(),
        options,
        prompt: &prompt,
        prefill_batch: config.prefill_batch.min(model.adapter.max_prefill_batch()),
        max_tokens: config.max_tokens,
    };
    let stream = config.command == Command::Run;
    let mut text = io::stdout();
    // The manifest may have created a new path that aliases the requested capture.
    check_distinct(&[&config.model, &config.manifest, &config.logits])?;
    let mut logits = if config.logits.as_os_str().is_empty() {
        None
    } else {
        Some(BufWriter::new(File::create(&config.logits).map_err(
            |e| Error::io("output_io", "cannot open logits output", e),
        )?))
    };
    if !stream {
        for _ in 0..config.warmup {
            if platform::stopping().is_some() {
                break;
            }
            generate(&request, None, None)?;
        }
    }
    for iteration in 1..=(if stream { 1 } else { config.repeats }) {
        let result = generate(
            &request,
            stream.then_some(&mut text as &mut dyn Write),
            logits.as_mut().map(|w| w as &mut dyn Write),
        )?;
        if let Some(w) = logits.as_mut() {
            w.flush()
                .map_err(|e| Error::io("output_io", "could not flush logits", e))?;
        }
        json_line(out, &manifest.record(iteration, &result))?;
        if let Some(signal) = platform::stopping() {
            return Ok((128 + signal) as u8);
        }
    }
    Ok(0)
}

fn dispatch(config: &Config) -> Result<u8> {
    let features = CpuFeatures::detect();
    match config.command {
        Command::Features => json_line(
            &mut io::stdout(),
            &json!({
                "hardware": platform::hardware(), "isa": features, "build": build(),
            }),
        )?,
        Command::Inspect => json_line(&mut io::stdout(), &json!(load(&config.model)?.info))?,
        Command::Tokenize => {
            let model = load(&config.model)?;
            let tokens = model
                .adapter
                .tokenizer()?
                .encode(&config.prompt, config.context)?;
            json_line(&mut io::stdout(), &json!(tokens))?;
        }
        Command::Sweep => return cli::sweep::run(config),
        Command::Run | Command::Benchmark => {
            check_distinct(&[&config.model, &config.manifest, &config.logits])?;
            let mut destination: Box<dyn Write> = if !config.manifest.as_os_str().is_empty() {
                Box::new(
                    OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&config.manifest)
                        .map_err(|e| {
                            Error::io("output_io", "cannot open the run manifest for append", e)
                        })?,
                )
            } else if config.command == Command::Run {
                Box::new(io::stderr())
            } else {
                Box::new(io::stdout())
            };
            let result = run(config, features, destination.as_mut());
            if let Err(error) = &result {
                let _ = json_line(
                    destination.as_mut(),
                    &json!({"schema": 1, "status": "failed", "error": error.code}),
                );
            }
            return result;
        }
    }
    Ok(0)
}

fn entry() -> Result<u8> {
    let args = env::args_os()
        .skip(1)
        .map(|s| {
            s.into_string()
                .map_err(|_| Error::new("invalid_prompt", "arguments must contain valid UTF-8"))
        })
        .collect::<Result<Vec<_>>>()?;
    if args
        .first()
        .is_none_or(|arg| arg == "-h" || arg == "--help")
    {
        print!("{USAGE}");
        return Ok(if args.is_empty() { 2 } else { 0 });
    }
    platform::install_signals()
        .map_err(|e| Error::io("runtime_error", "cannot install signal handlers", e))?;
    dispatch(&cli::config::parse(&args)?)
}

fn main() -> ExitCode {
    match entry() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("cpuinfer {error}");
            let code = if matches!(
                error.code,
                "out_of_memory" | "worker_start" | "runtime_error"
            ) {
                3
            } else {
                2
            };
            ExitCode::from(code)
        }
    }
}
