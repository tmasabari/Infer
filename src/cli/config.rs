use std::{collections::BTreeMap, env, fs, path::PathBuf};

use cpuinfer::{Error, Isa, MAX_CONTEXT, MIB, Result};

pub const USAGE: &str = "CPUInfer
  cpuinfer features
  cpuinfer inspect --model FILE
  cpuinfer tokenize --model FILE --prompt TEXT
  cpuinfer run --model FILE --prompt TEXT [options]
  cpuinfer benchmark --model FILE --prompt TEXT [options]
  cpuinfer sweep --model FILE --output NEW_JSONL [options] [--unbound]

Options
  --config FILE       Read key=value defaults (then CPUINFER_* env, then CLI)
  --context N         Context capacity in tokens (default 512)
  --max-tokens N      Maximum new tokens (default 32, sweep default 24)
  --threads N         Total CPU threads including caller (default 1, max 16)
  --prefill-batch N   Prompt chunk size (default 1, max 16; experimental)
  --isa MODE          auto, scalar, avx2 or avx512 (default auto)
  --memory-mib N      Working-set budget including the model (default 2048)
  --manifest FILE     Append JSONL records to FILE (run defaults to stderr)
  --logits FILE       Write F32LE logits per greedy step (run only)
  --warmup N          Untimed benchmark requests (default 1)
  --repeats N         Timed requests (default 3, sweep default 5)
  --output FILE       New JSONL evidence file for the sweep
  --unbound           Sweep without pinning cores (VMs and test hosts)
";

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum Command {
    Features,
    Inspect,
    Tokenize,
    Run,
    Benchmark,
    Sweep,
}

pub struct Config {
    pub command: Command,
    pub model: PathBuf,
    pub prompt: String,
    pub manifest: PathBuf,
    pub logits: PathBuf,
    pub output: PathBuf,
    pub unbound: bool,
    pub context: usize,
    pub max_tokens: usize,
    pub threads: usize,
    pub prefill_batch: usize,
    pub memory: usize,
    pub warmup: usize,
    pub repeats: usize,
    pub isa: Isa,
    pub isa_text: String,
}

const KEYS: &[&str] = &[
    "model",
    "prompt",
    "manifest",
    "logits",
    "context",
    "max-tokens",
    "threads",
    "prefill-batch",
    "memory-mib",
    "warmup",
    "repeats",
    "isa",
];

fn invalid(message: impl Into<String>) -> Error {
    Error::new("invalid_config", message)
}

type Settings = BTreeMap<String, String>;

fn read_config(path: &str) -> Result<Settings> {
    let data = fs::read_to_string(path)
        .map_err(|error| Error::io("invalid_config", "cannot read configuration file", error))?;
    let mut settings = Settings::new();
    for input in data
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        let (key, value) = input
            .split_once('=')
            .map(|(k, v)| (k.trim(), v.trim()))
            .filter(|(key, _)| KEYS.contains(key))
            .ok_or_else(|| invalid("expected a documented key=value in the configuration file"))?;
        if settings.insert(key.into(), value.into()).is_some() {
            return Err(invalid(format!("duplicate configuration key {key}")));
        }
    }
    Ok(settings)
}

fn number(settings: &Settings, key: &str, default: usize, min: usize, max: usize) -> Result<usize> {
    let Some(value) = settings.get(key) else {
        return Ok(default);
    };
    value
        .parse::<usize>()
        .ok()
        .filter(|n| !value.starts_with('+') && (min..=max).contains(n))
        .ok_or_else(|| invalid(format!("{key} must be between {min} and {max}")))
}

pub fn parse(args: &[String]) -> Result<Config> {
    let command = match args[0].as_str() {
        "features" => Command::Features,
        "inspect" => Command::Inspect,
        "tokenize" => Command::Tokenize,
        "run" => Command::Run,
        "benchmark" => Command::Benchmark,
        "sweep" => Command::Sweep,
        _ => return Err(invalid("unknown command; use cpuinfer --help")),
    };

    let mut cli = Settings::new();
    let mut unbound = false;
    let mut args = args[1..].iter();
    while let Some(flag) = args.next() {
        if flag == "--unbound" && command == Command::Sweep && !unbound {
            unbound = true;
            continue;
        }
        let name = flag
            .strip_prefix("--")
            .filter(|name| {
                KEYS.contains(name)
                    || *name == "config"
                    || (*name == "output" && command == Command::Sweep)
            })
            .ok_or_else(|| invalid("unknown command option; use cpuinfer --help"))?;
        let value = args
            .next()
            .ok_or_else(|| invalid("each option requires --name followed by a value"))?;
        if cli.insert(name.into(), value.clone()).is_some() {
            return Err(invalid(format!("duplicate option --{name}")));
        }
    }
    let mut settings = match cli.remove("config") {
        Some(path) => read_config(&path)?,
        None => Settings::new(),
    };
    for key in KEYS {
        if let Ok(value) = env::var(format!(
            "CPUINFER_{}",
            key.to_ascii_uppercase().replace('-', "_")
        )) {
            settings.insert((*key).into(), value);
        }
    }
    settings.extend(cli);
    let text = |key: &str| settings.get(key).cloned().unwrap_or_default();

    let sweep = command == Command::Sweep;
    let runs = matches!(command, Command::Run | Command::Benchmark | Command::Sweep);
    let isa_text = settings
        .get("isa")
        .cloned()
        .unwrap_or_else(|| "auto".into());
    let model = PathBuf::from(text("model"));
    let output = PathBuf::from(text("output"));
    let logits = PathBuf::from(text("logits"));
    let context = number(&settings, "context", 512, 2, MAX_CONTEXT)?;
    let max_tokens = number(
        &settings,
        "max-tokens",
        if sweep { 24 } else { 32 },
        1,
        MAX_CONTEXT - 1,
    )?;
    let mut prompt = text("prompt");
    if sweep && !settings.contains_key("prompt") {
        prompt = "The capital of France is".into();
    }

    if command != Command::Features && model.as_os_str().is_empty() {
        return Err(invalid("supply --model with a supported GGUF path"));
    }
    if (runs || command == Command::Tokenize) && (prompt.is_empty() || prompt.len() > 65536) {
        return Err(Error::new(
            "invalid_prompt",
            "supply a nonempty UTF-8 prompt of at most 64 KiB",
        ));
    }
    if runs && max_tokens >= context {
        return Err(invalid(
            "max-tokens must be smaller than context to leave room for the prompt",
        ));
    }
    if !logits.as_os_str().is_empty() && command != Command::Run {
        return Err(invalid("logits are available for run only"));
    }
    if sweep && output.as_os_str().is_empty() {
        return Err(invalid("sweep requires --output with a new JSONL path"));
    }

    Ok(Config {
        command,
        model,
        prompt,
        manifest: text("manifest").into(),
        logits,
        output,
        unbound,
        context,
        max_tokens,
        threads: number(&settings, "threads", 1, 1, 16)?,
        prefill_batch: number(&settings, "prefill-batch", 1, 1, 16)?,
        memory: number(&settings, "memory-mib", 2048, 1, 65536)? * MIB,
        warmup: number(&settings, "warmup", 1, 0, 20)?,
        repeats: number(&settings, "repeats", if sweep { 5 } else { 3 }, 1, 100)?,
        isa: isa_text.parse()?,
        isa_text,
    })
}
