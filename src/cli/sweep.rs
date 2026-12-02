use std::{
    collections::BTreeMap,
    env,
    fs::{self, OpenOptions},
    io,
    process::{Child, Command, Stdio},
    thread,
    time::Duration,
};

use cpuinfer::{Error, MIB, Result, platform};
use serde_json::{Value, json};

use super::config::Config;
use crate::json_line;

fn physical_cores(cpus: &[usize]) -> Result<Vec<Vec<usize>>> {
    let invalid = || {
        Error::new(
            "topology",
            "eight visible cores with SMT siblings are needed for a pinned sweep; use --unbound for a smoke run",
        )
    };
    let mut cores = BTreeMap::<(i64, i64), Vec<usize>>::new();
    for &cpu in cpus {
        let read = |key| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{key}"))
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .filter(|&n| n >= 0)
                .ok_or_else(invalid)
        };
        cores
            .entry((read("physical_package_id")?, read("core_id")?))
            .or_default()
            .push(cpu);
    }
    let mut cores: Vec<_> = cores
        .into_values()
        .filter(|siblings| siblings.len() >= 2)
        .collect();
    cores.sort_unstable_by_key(|core| core[0]);
    if cores.len() < 8 {
        return Err(invalid());
    }
    cores.truncate(8);
    Ok(cores)
}

fn spawn(config: &Config, threads: usize) -> Result<Child> {
    let exe = env::current_exe()
        .map_err(|e| Error::io("benchmark_child", "cannot locate cpuinfer", e))?;
    let mut child = Command::new(exe);
    child
        .env_clear()
        .envs(env::vars_os().filter(|(k, _)| !k.to_string_lossy().starts_with("CPUINFER_")));
    child
        .arg("benchmark")
        .arg("--model")
        .arg(&config.model)
        .arg("--prompt")
        .arg(&config.prompt)
        .arg("--context")
        .arg(config.context.to_string())
        .arg("--prefill-batch")
        .arg(config.prefill_batch.to_string())
        .arg("--max-tokens")
        .arg(config.max_tokens.to_string())
        .arg("--memory-mib")
        .arg((config.memory / MIB).to_string())
        .arg("--threads")
        .arg(threads.to_string())
        .arg("--warmup")
        .arg(config.warmup.to_string())
        .arg("--repeats")
        .arg(config.repeats.to_string())
        .arg("--isa")
        .arg(&config.isa_text)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| Error::io("benchmark_child", "could not start benchmark", e))
}

fn summary(samples: &mut [f64]) -> Value {
    if samples.is_empty() {
        return Value::Null;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let mid = samples.len() / 2;
    let middle = if samples.len().is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    };
    json!({"median": middle, "min": samples[0], "max": samples[samples.len() - 1]})
}

pub fn run(config: &Config) -> Result<u8> {
    let cpus = platform::affinity()
        .map_err(|e| Error::io("topology", "could not read CPU affinity", e))?;
    let cores = if config.unbound {
        Vec::new()
    } else {
        physical_cores(&cpus)?
    };
    let mut evidence = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&config.output)
        .map_err(|e| Error::io("output_io", "could not create a new sweep output file", e))?;
    let mut expected = None;
    for threads in [1, 2, 4, 8, 16] {
        if let Some(signal) = platform::stopping() {
            return Ok((128 + signal) as u8);
        }
        let (pinned, placement) = if config.unbound {
            (
                Vec::new(),
                if threads <= cpus.len() {
                    "unbound"
                } else {
                    "unbound_oversubscribed"
                },
            )
        } else if threads == 16 {
            (
                cores
                    .iter()
                    .flat_map(|core| core[..2].iter().copied())
                    .collect(),
                "8_cores_with_smt",
            )
        } else {
            (
                cores[..threads].iter().map(|core| core[0]).collect(),
                "physical_cores_only",
            )
        };
        let affinity = |ids| {
            platform::set_affinity(ids)
                .map_err(|e| Error::io("topology", "could not set CPU affinity", e))
        };
        if !pinned.is_empty() {
            affinity(&pinned)?;
        }
        let child = spawn(config, threads);
        if !pinned.is_empty() {
            // Only the benchmark child should retain the selected CPU mask.
            if let Err(e) = affinity(&cpus) {
                if let Ok(mut child) = child {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return Err(e);
            }
        }
        let mut child = child?;
        let stdout = child.stdout.take().expect("piped stdout");
        // Drain the pipe concurrently so many repetitions never block the child.
        let reader = thread::spawn(move || io::read_to_string(stdout));
        let status = loop {
            if let Some(signal) = platform::stopping() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Ok((128 + signal) as u8);
            }
            if let Some(status) = child
                .try_wait()
                .map_err(|e| Error::io("benchmark_child", "benchmark wait failed", e))?
            {
                break status;
            }
            thread::sleep(Duration::from_millis(20));
        };
        let output = reader
            .join()
            .map_err(|_| Error::new("benchmark_child", "benchmark reader failed"))?
            .map_err(|e| Error::io("benchmark_child", "could not read benchmark output", e))?;
        if !status.success() {
            return Err(Error::new(
                "benchmark_child",
                format!("benchmark failed at {threads} threads ({status})"),
            ));
        }
        let keys = ["prefill_tok_s", "decode_tok_s", "ttft_ms"];
        let mut samples: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
        let mut recorded = 0;
        for line in output.lines() {
            let mut row: Value = serde_json::from_str(line).map_err(|e| {
                Error::new("benchmark_result", format!("invalid benchmark JSON: {e}"))
            })?;
            if row["status"] != "completed" || row["threads"] != threads {
                return Err(Error::new(
                    "benchmark_result",
                    "benchmark did not complete the requested configuration",
                ));
            }
            let checksum = row["token_checksum"].as_str().ok_or_else(|| {
                Error::new("benchmark_result", "benchmark omitted its token checksum")
            })?;
            if expected.get_or_insert_with(|| checksum.to_owned()) != checksum {
                return Err(Error::new(
                    "benchmark_result",
                    "greedy token sequence changed across repetitions or thread counts",
                ));
            }
            row["sweep_placement"] = json!(placement);
            json_line(&mut evidence, &row)?;
            for (series, key) in samples.iter_mut().zip(keys) {
                if let Some(value) = row[key].as_f64() {
                    series.push(value);
                }
            }
            recorded += 1;
        }
        if recorded != config.repeats {
            return Err(Error::new(
                "benchmark_result",
                "benchmark did not emit the expected sample count",
            ));
        }
        let mut result = json!({"threads": threads, "placement": placement});
        for (series, key) in samples.iter_mut().zip(keys) {
            result[key] = summary(series);
        }
        json_line(&mut io::stdout(), &result)?;
    }
    Ok(0)
}
