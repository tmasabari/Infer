"""Compare the CPUInfer CLI to exact dequantized weights in the pinned reference."""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


VOCABULARY = 151936
STOP_IDS = [128247, 151643, 151645, 151662, 151663, 151664]
FIXTURES = ["The capital of France is", "தமிழ் மற்றும் English 123", "Once upon a time"]


def read_logits(path):
    logits = array("f")
    logits.frombytes(path.read_bytes())
    if sys.byteorder == "big":
        logits.byteswap()
    assert len(logits) % VOCABULARY == 0, "incomplete logit row"
    return [logits[i:i + VOCABULARY] for i in range(0, len(logits), VOCABULARY)]


def compare(actual, expected, greedy, abs_limit=0.002, rmse_limit=0.0002):
    assert len(actual) == len(expected) == len(greedy)
    max_abs = max_rmse = 0.0
    for left, right, token in zip(actual, expected, greedy):
        assert max(range(VOCABULARY), key=left.__getitem__) == token, "greedy token mismatch"
        diffs = [abs(a - b) for a, b in zip(left, right)]
        assert all(math.isfinite(d) for d in diffs), "nonfinite logit or discrepancy"
        max_abs = max(max_abs, max(diffs))
        max_rmse = max(max_rmse, math.sqrt(math.fsum(d * d for d in diffs) / VOCABULARY))
    assert max_abs <= abs_limit and max_rmse <= rmse_limit, (max_abs, max_rmse)
    return max_abs, max_rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpuinfer", "model", "reference", "reference_f32"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("CPUINFER_")}

    def call(*command):
        args = [x.resolve() if isinstance(x, Path) else x for x in command]
        return subprocess.run(args, env=env, timeout=180, check=True, capture_output=True, text=True)

    features = json.loads(call(args.cpuinfer, "features").stdout)["isa"]
    modes = [("scalar", "1")]
    if features["avx2"] and features["fma"] and features["f16c"]:
        modes.append(("avx2", "2"))
    if features["avx512f"] and features["avx512bw"] and features["fma"] and features["f16c"]:
        modes.append(("avx512", "4"))
    with tempfile.TemporaryDirectory() as temp:
        baseline_path = Path(temp) / "reference.f32"
        actual_path = Path(temp) / "actual.f32"
        direct_path = Path(temp) / "direct_q8.f32"
        direct = json.loads(call(args.reference, args.model, FIXTURES[0], "4", direct_path, "4").stdout)
        direct_logits = read_logits(direct_path)
        for index, prompt in enumerate(FIXTURES, 1):
            output = call(args.reference, args.reference_f32, prompt, "4", baseline_path, "4")
            reference = json.loads(output.stdout)
            expected = read_logits(baseline_path)
            assert reference["eog_ids"] == STOP_IDS
            actual_tokens = json.loads(call(args.cpuinfer, "tokenize", "--model", args.model,
                                            "--prompt", prompt).stdout)
            assert actual_tokens == reference["prompt"], (actual_tokens, reference["prompt"])
            for mode, threads in modes:
                call(args.cpuinfer, "run", "--model", args.model, "--prompt", prompt,
                     "--context", "512", "--max-tokens", "4", "--threads", threads,
                     "--isa", mode, "--logits", actual_path)
                actual = read_logits(actual_path)
                maximum, rmse = compare(actual, expected, reference["greedy"])
                print(json.dumps({"fixture": index, "isa": mode, "threads": int(threads),
                                  "logit_rows": len(expected), "greedy": reference["greedy"],
                                  "max_abs": maximum, "max_rmse": rmse}))
                if index == 1:
                    assert direct["prompt"] == actual_tokens and direct["eog_ids"] == STOP_IDS
                    abs_q8, rmse_q8 = compare(actual, direct_logits, direct["greedy"], 0.5, 0.10)
                    print(json.dumps({"fixture": index, "isa": mode, "reference": "identical_q8_gguf",
                                      "max_abs": abs_q8, "max_rmse": rmse_q8}))


if __name__ == "__main__":
    main()
