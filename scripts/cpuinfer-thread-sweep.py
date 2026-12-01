"""Measure a warm CPUInfer workload on 1, 2, 4, 8 and 16 threads."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def topology():
    """Group available siblings by the kernel's topology, preserving CPU order."""
    cores = defaultdict(list)
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((path / name).read_text().strip() for name in ("physical_package_id", "core_id"))
        if "-1" in key:
            raise ValueError("CPU core topology is unavailable")
        cores[key].append(cpu)
    return list(cores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="new path for raw JSONL")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--isa", choices=("auto", "scalar", "avx2", "avx512"), default="auto")
    parser.add_argument("--unbound", action="store_true", help="test without topology or affinity labels")
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("CPUINFER_")}
    cpus = sorted(os.sched_getaffinity(0))
    if args.unbound:
        cores = []
    else:
        try:
            cores = [core for core in topology() if len(core) >= 2][:8]
            if len(cores) < 8:
                raise ValueError("eight visible cores with two siblings each are required for the Ryzen matrix")
        except (OSError, ValueError) as error:
            parser.error(f"{error}. Use --unbound for a smoke run.")

    checksum = None
    with args.output.open("x", encoding="utf-8", buffering=1) as evidence:
        for threads in (1, 2, 4, 8, 16):
            if args.unbound:
                selected = cpus
                placement = "unbound" if threads <= len(cpus) else "unbound_oversubscribed"
            elif threads == 16:
                selected = [cpu for core in cores for cpu in core[:2]]
                placement = "8_cores_with_smt"
            else:
                selected = [core[0] for core in cores[:threads]]
                placement = "physical_cores_only"
            command = [
                "taskset", "-c", ",".join(map(str, selected)), str(args.binary.resolve()), "benchmark",
                "--model", str(args.model.resolve()), "--prompt", args.prompt,
                "--context", str(args.context), "--max-tokens", str(args.max_tokens), "--warmup", "1",
                "--repeats", str(args.repeats), "--threads", str(threads), "--isa", args.isa,
            ]
            result = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            samples = defaultdict(list)
            for line in result.stdout.splitlines():
                record = json.loads(line)
                if record["status"] != "completed":
                    raise RuntimeError(f"benchmark failed at {threads} threads")
                if checksum is None:
                    checksum = record["token_checksum"]
                if record["token_checksum"] != checksum:
                    raise RuntimeError(f"greedy token sequence changed at {threads} threads")
                record["sweep_placement"] = placement
                evidence.write(json.dumps(record) + "\n")
                for key in ("prefill_tok_s", "decode_tok_s", "ttft_ms"):
                    if record[key] is not None:
                        samples[key].append(record[key])
            if not samples:
                raise RuntimeError(f"benchmark produced no samples at {threads} threads")
            print(json.dumps({"threads": threads, "placement": placement, **{
                key: {"median": statistics.median(series), "min": min(series), "max": max(series)}
                for key, series in samples.items()}}), file=sys.stdout)


if __name__ == "__main__":
    main()
