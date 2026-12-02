use std::{io::Write, time::Instant};

use cpuinfer::{
    Error, ModelAdapter, Result, SessionOptions, TextTokenizer, greedy,
    platform::{self, Usage, ms, stopping},
};

pub struct Run {
    pub status: &'static str,
    pub termination: &'static str,
    pub prefill_tokens: usize,
    pub generated: usize,
    pub checksum: u64,
    pub prepare_ms: f64,
    pub prefill_ms: f64,
    pub request_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: Option<f64>,
    pub median_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub intervals: usize,
    pub before: Usage,
    pub after: Usage,
}

impl Run {
    fn new() -> Self {
        let before = platform::usage();
        Self {
            status: "completed",
            termination: "max_tokens",
            prefill_tokens: 0,
            generated: 0,
            checksum: 14695981039346656037,
            prepare_ms: 0.0,
            prefill_ms: 0.0,
            request_ms: 0.0,
            decode_ms: 0.0,
            ttft_ms: None,
            median_ms: None,
            p95_ms: None,
            intervals: 0,
            before,
            after: before,
        }
    }

    fn cancel(&mut self) {
        self.status = "cancelled";
        self.termination = "signal";
    }
}

pub struct Request<'a> {
    pub adapter: &'a dyn ModelAdapter,
    pub tokenizer: &'a dyn TextTokenizer,
    pub options: SessionOptions,
    pub prompt: &'a [u32],
    pub prefill_batch: usize,
    pub max_tokens: usize,
}

pub fn generate(
    request: &Request<'_>,
    mut text: Option<&mut dyn Write>,
    mut capture: Option<&mut dyn Write>,
) -> Result<Run> {
    let mut run = Run::new();
    if stopping().is_some() {
        run.cancel();
        return Ok(run);
    }
    let start = Instant::now();
    let mut session = request.adapter.session(request.options)?;
    let mut spans = Vec::with_capacity(request.max_tokens);
    let prefill = Instant::now();
    run.prepare_ms = ms(prefill - start);
    for chunk in request.prompt.chunks(request.prefill_batch) {
        if stopping().is_some() {
            break;
        }
        session.prefill(chunk, run.prefill_tokens + chunk.len() == request.prompt.len())?;
        run.prefill_tokens += chunk.len();
    }
    run.prefill_ms = ms(prefill.elapsed());

    let mut previous = Instant::now();
    while stopping().is_none() && run.generated < request.max_tokens {
        let logits = session.logits();
        let token = greedy(logits)?;
        if let Some(out) = capture.as_mut() {
            // SAFETY: Every f32 byte is initialized and read-only. The target is little-endian x86-64.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    logits.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(logits),
                )
            };
            out.write_all(bytes)
                .map_err(|e| Error::io("output_io", "could not write logits", e))?;
        }
        if request.adapter.is_stop(token) {
            run.termination = "eos";
            break;
        }
        let now = Instant::now();
        if run.generated == 0 {
            run.ttft_ms = Some(ms(now - start));
        } else {
            spans.push(ms(now - previous));
        }
        previous = now;
        run.checksum = (run.checksum ^ u64::from(token)).wrapping_mul(1099511628211);
        run.generated += 1;
        if let Some(out) = text.as_mut() {
            out.write_all(request.tokenizer.piece(token))
                .and_then(|()| out.flush())
                .map_err(|e| Error::io("output_io", "could not stream generated text", e))?;
        }
        if stopping().is_none() && run.generated < request.max_tokens {
            session.forward(token, true)?;
        }
    }
    run.request_ms = ms(start.elapsed());
    if stopping().is_some() {
        run.cancel();
    }
    if !spans.is_empty() {
        run.intervals = spans.len();
        run.decode_ms = spans.iter().sum();
        spans.sort_unstable_by(f64::total_cmp);
        let middle = spans.len() / 2;
        run.median_ms = Some(if spans.len().is_multiple_of(2) {
            (spans[middle - 1] + spans[middle]) / 2.0
        } else {
            spans[middle]
        });
        run.p95_ms = Some(spans[(spans.len() * 95).div_ceil(100) - 1]);
    }
    run.after = platform::usage();
    Ok(run)
}
