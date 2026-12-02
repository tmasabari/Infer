import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("cpuinfer_workloads", Path(__file__).with_name("cpuinfer_workloads.py"))
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class WorkloadTests(unittest.TestCase):
    def test_generated_report_is_stable_and_exact_size(self):
        document = suite.synthetic_document()
        self.assertEqual(len(document.encode("utf-8")), 50 * 1024)
        self.assertEqual(document, suite.synthetic_document())
        self.assertIn("June 20", document)
        self.assertIn("supplier", document)

    def test_workloads_preserve_document_and_fit_prompt_limit(self):
        document = suite.synthetic_document()
        cases = suite.workloads(document)
        self.assertEqual(set(cases), {"svg", "code", "math", "complex_math", "summary_50k"})
        self.assertIn(document, cases["summary_50k"][0])
        self.assertTrue(all(len(prompt.encode("utf-8")) <= suite.MAX_PROMPT_BYTES for prompt, _ in cases.values()))
        self.assertGreater(cases["summary_50k"][1], cases["svg"][1])

    def test_runner_records_outputs_and_repetitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "engine"
            model = root / "model"
            binary.touch()
            model.touch()
            output = root / "results"

            def run(command, *, stdout, stderr, env, check):
                self.assertNotIn("CPUINFER_PROMPT", env)
                self.assertEqual(command[command.index("--prefill-batch") + 1], "16")
                stdout.write(b"generated")
                manifest = Path(command[command.index("--manifest") + 1])
                manifest.write_text(json.dumps({"status": "completed", "token_checksum": "42",
                                                "prefill_tok_s": 10, "decode_tok_s": 20,
                                                "ttft_ms": 1, "request_ms": 2}) + "\n")
                return SimpleNamespace(returncode=0)

            argv = ["suite", "--bin", str(binary), "--model", str(model), "--output", str(output),
                    "--only", "svg", "--repeats", "2", "--prefill-batch", "16"]
            with patch.object(sys, "argv", argv), patch.dict("os.environ", {"CPUINFER_PROMPT": "override"}), \
                    patch.object(suite.subprocess, "run", side_effect=run):
                suite.main()
            result = json.loads((output / "summary.json").read_text())["results"][0]
            self.assertEqual(result["repeats"], 2)
            self.assertEqual(result["median_decode_tok_s"], 20)
            self.assertTrue(result["deterministic"])
            self.assertEqual((output / "svg" / "output-2.txt").read_bytes(), b"generated")


if __name__ == "__main__":
    unittest.main()
