"""Black-box contract tests using the pinned GGUF fixture."""

import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile


binary, model = map(Path, sys.argv[1:])
prompt = "The capital of France is"
environment = {key: value for key, value in os.environ.items()
               if not key.startswith("CPUINFER_")}


def invoke(*arguments, env=environment, success=True):
    result = subprocess.run([binary, *arguments], env=env, capture_output=True,
                            text=True, timeout=40)
    if (result.returncode == 0) != success:
        raise AssertionError(result.stderr)
    return result


def rejected(code, *arguments):
    result = invoke(*arguments, success=False)
    assert f"[{code}]" in result.stderr, result.stderr


def malformed(path, directory):
    # The pinned file has its complete metadata and tensor directory in the first 6 MiB.
    with model.open("rb") as source:
        header = source.read(6 * 1024 * 1024)
    for variant in ("offset", "dtype", "dimension", "duplicate"):
        data = bytearray(header)
        name = data.index(b"blk.0.attn_k.weight")
        columns = name + len(b"blk.0.attn_k.weight") + 4
        if variant == "offset":
            struct.pack_into("<Q", data, columns + 20, (1 << 64) - 32)
        elif variant == "dtype":
            struct.pack_into("<I", data, columns + 16, 999)
        elif variant == "dimension":
            struct.pack_into("<Q", data, columns, (1 << 64) - 32)
        else:
            data[name:name + len(b"blk.0.attn_q.weight")] = b"blk.0.attn_q.weight"
        damaged = directory / f"{variant}.gguf"
        with damaged.open("wb") as output:
            output.write(data)
            output.truncate(path.stat().st_size)
        yield variant, damaged


def main():
    details = json.loads(invoke("inspect", "--model", model).stdout)
    assert details["sha256"] == "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
    assert json.loads(invoke("tokenize", "--model", model, "--prompt", prompt).stdout) == [785, 6722, 315, 9625, 374]
    rejected("invalid_config", "run", "--model", "/does-not-exist", "--prompt", prompt, "--threads", "0")
    rejected("context_exhausted", "run", "--model", model, "--prompt", prompt, "--context", "5", "--max-tokens", "4")
    rejected("memory_budget", "run", "--model", model, "--prompt", prompt, "--memory-mib", "32")

    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        invalid = directory / "truncated.gguf"
        invalid.write_bytes(b"GGUF\x03")
        rejected("invalid_gguf", "inspect", "--model", invalid)
        diagnostics = {"offset": "invalid_gguf", "dtype": "unsupported_quantization",
                       "dimension": "size_overflow", "duplicate": "invalid_gguf"}
        for variant, damaged in malformed(model, directory):
            rejected(diagnostics[variant], "inspect", "--model", damaged)

        config = directory / "run.conf"
        config.write_text("threads=3\nmax-tokens=4\ncontext=32\n", encoding="utf-8")
        manifest = directory / "runs.jsonl"
        command = ["run", "--model", model, "--prompt", prompt, "--config", config,
                   "--threads", "2", "--manifest", manifest]
        run = invoke(*command, env=dict(environment, CPUINFER_THREADS="1"))
        assert run.stdout == " Paris. The capital", repr(run.stdout)
        record, = map(json.loads, manifest.read_text().splitlines())
        assert record["threads"] == 2 and record["prefill_tokens"] == 5
        assert record["generated_tokens"] == 4 and record["decode_intervals"] == 3
        assert record["status"] == "completed" and record["termination"] == "max_tokens"
        assert prompt not in manifest.read_text()
        assert record["kv_bytes"] == 7340032 and record["peak_rss_kib"] > 0

        observed = subprocess.Popen([binary, "run", "--model", model, "--prompt", prompt,
                                     "--max-tokens", "128", "--threads", "2"],
                                    env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert observed.stdout.read(1)
            observed.send_signal(signal.SIGINT)
            _, error = observed.communicate(timeout=20)
        finally:
            if observed.poll() is None:
                observed.kill()
                observed.communicate(timeout=5)
        cancelled, = map(json.loads, error.splitlines())
        assert observed.returncode == 130 and cancelled["status"] == "cancelled"
        assert cancelled["generated_tokens"] < 128


if __name__ == "__main__":
    main()
