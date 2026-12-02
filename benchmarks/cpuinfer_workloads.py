#!/usr/bin/env python3
"""Run reproducible, raw-prompt CPUInfer workloads; no third-party modules needed."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

DOCUMENT_BYTES = 50 * 1024
MAX_PROMPT_BYTES = 65536

SVG = """Write only valid SVG markup for a 400 by 240 dashboard card. Include a dark background, a title 'CPU Load', and a green line chart with six points. Use accessible labels and no external resources.\n\nSVG:\n"""
CODE = """Write a Python function named merge_intervals that takes a list of integer [start, end] pairs and returns sorted, non-overlapping intervals, merging intervals that touch. Explain its time complexity briefly and provide one example.\n\nAnswer:\n"""
MATH = """Solve step by step: for real x > 0, find the minimum of f(x) = x^2 + 4/x. Prove that your answer is a global minimum and give the exact minimum value.\n\nSolution:\n"""
COMPLEX_MATH = """Evaluate the improper integral I = integral from 0 to infinity of x^2 exp(-2x) sin(3x) dx. Justify convergence and derive an exact rational result, showing the intermediate steps.\n\nSolution:\n"""
SUMMARY_PREFIX = """Summarize the following operations report in five concise bullet points. Identify the main outcome, dates, risks, and next actions. Do not invent facts.\n\nREPORT:\n"""
SUMMARY_SUFFIX = "\n\nEND OF REPORT\n\nSummary:\n"


def synthetic_document():
    """Make a deterministic 50 KiB ASCII report, without external data."""
    header = (
        "Operations report: Project Harbor. Period: April to June 2026. "
        "The service launched on June 20. The main remaining risk is delayed supplier delivery. "
        "Next actions are to confirm the supplier schedule and finish the recovery drill.\n\n"
    )
    subjects = ("storage", "network", "support", "security", "training", "monitoring")
    actions = (
        "reviewed the weekly checklist and recorded the owner and due date",
        "tested the fallback procedure and logged the result for the next review",
        "checked outstanding issues and requested an update from the assigned team",
        "updated the runbook and shared the revised instructions with operators",
    )
    parts = [header]
    length = len(header)
    index = 1
    while True:
        line = (f"Entry {index:04d}: The {subjects[(index - 1) % len(subjects)]} team "
                f"{actions[(index - 1) % len(actions)]}. "
                "No change to the launch date or the outstanding supplier risk was reported.\n")
        if length + len(line) > DOCUMENT_BYTES:
            break
        parts.append(line)
        length += len(line)
        index += 1
    parts.append(" " * (DOCUMENT_BYTES - length))
    return "".join(parts)


def workloads(document):
    return {
        "svg": (SVG, 2048),
        "code": (CODE, 2048),
        "math": (MATH, 2048),
        "complex_math": (COMPLEX_MATH, 2048),
        "summary_50k": (SUMMARY_PREFIX + document + SUMMARY_SUFFIX, 32768),
    }


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("target/release/cpuinfer"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--document", type=Path, help="UTF-8 text file; defaults to synthetic 50 KiB")
    parser.add_argument("--threads", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--prefill-batch", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--isa", choices=("auto", "scalar", "avx2", "avx512"), default="auto")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--summary-context", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--memory-mib", type=int, default=2048)
    parser.add_argument("--only", choices=("svg", "code", "math", "complex_math", "summary_50k"), action="append")
    args = parser.parse_args()
    if not 1 <= args.max_tokens < 2048 or not 1 <= args.repeats <= 100 or args.memory_mib < 1:
        parser.error("max-tokens must be 1..2047, repeats 1..100, and memory-mib positive")
    if not args.max_tokens < args.summary_context <= 40960:
        parser.error("summary-context must exceed max-tokens and be at most 40960")
    binary = args.bin.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if not binary.is_file() or not model.is_file():
        parser.error("binary and model must be regular files")
    names = ("svg", "code", "math", "complex_math", "summary_50k")
    chosen = args.only or list(names)
    document = (args.document.read_bytes().decode("utf-8") if args.document else synthetic_document()) if "summary_50k" in chosen else ""
    cases = workloads(document)
    cases["summary_50k"] = (cases["summary_50k"][0], args.summary_context)
    if len(set(chosen)) != len(chosen):
        parser.error("each --only workload may be specified once")
    for name in chosen:
        if len(cases[name][0].encode("utf-8")) > MAX_PROMPT_BYTES:
            parser.error(f"{name} prompt exceeds CPUInfer's 64 KiB limit")
        if "\0" in cases[name][0]:
            parser.error(f"{name} prompt contains a NUL byte")
    args.output.mkdir(parents=True, exist_ok=False)
    if "summary_50k" in chosen:
        (args.output / "document.txt").write_text(document, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CPUINFER_")}
    summary = {"schema": 1, "suite": "cpuinfer-workloads-v1",
               "document_bytes": len(document.encode("utf-8")) if "summary_50k" in chosen else None,
               "document_sha256": sha256(document.encode("utf-8")) if "summary_50k" in chosen else None, "results": []}
    for name in chosen:
        prompt, context = cases[name]
        case_dir = args.output / name
        case_dir.mkdir()
        (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        rows = []
        for iteration in range(1, args.repeats + 1):
            manifest = case_dir / f"run-{iteration}.jsonl"
            command = [str(binary), "run", "--model", str(model), "--prompt", prompt,
                       "--context", str(context), "--max-tokens", str(args.max_tokens),
                       "--threads", str(args.threads), "--isa", args.isa,
                       "--prefill-batch", str(args.prefill_batch),
                       "--memory-mib", str(args.memory_mib), "--manifest", str(manifest)]
            print(f"{name}: run {iteration}/{args.repeats}", flush=True)
            started = time.monotonic()
            with (case_dir / f"output-{iteration}.txt").open("wb") as out, \
                    (case_dir / f"stderr-{iteration}.txt").open("wb") as err:
                result = subprocess.run(command, stdout=out, stderr=err, env=env, check=False)
            elapsed = time.monotonic() - started
            if result.returncode != 0 or not manifest.is_file():
                raise RuntimeError(f"{name} run {iteration} failed (exit {result.returncode}); see {case_dir}")
            records = [json.loads(line) for line in manifest.read_text().splitlines()]
            if len(records) != 1 or records[0].get("status") != "completed":
                raise RuntimeError(f"{name} run {iteration} has an invalid or incomplete manifest")
            rows.append(records[0])
            rows[-1]["process_wall_seconds"] = elapsed
        checksums = sorted({row["token_checksum"] for row in rows})
        entry = {"workload": name, "prompt_bytes": len(prompt.encode("utf-8")),
                 "prompt_sha256": sha256(prompt.encode("utf-8")), "context": context,
                 "repeats": len(rows), "checksums": checksums,
                 "deterministic": len(checksums) == 1, "runs": rows}
        for key in ("prefill_tok_s", "decode_tok_s", "ttft_ms", "request_ms", "process_wall_seconds"):
            values = [row[key] for row in rows if row.get(key) is not None]
            entry[f"median_{key}"] = statistics.median(values) if values else None
        summary["results"].append(entry)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if len(checksums) != 1:
            raise RuntimeError(f"{name} generated different token checksums across repetitions")
    print(f"Results: {args.output / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"benchmark error: {error}", file=sys.stderr)
        sys.exit(1)
