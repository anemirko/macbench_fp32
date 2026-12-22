"""Run against a local macbench_fp32 build on Apple Silicon."""

import re
import subprocess
import unittest
from pathlib import Path


BINARY = Path(__file__).resolve().with_name("macbench_fp32")


class BenchmarkTests(unittest.TestCase):
    def benchmark(self, size, iterations, *options):
        process = subprocess.run(
            [BINARY, str(size), str(iterations), *options],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        output = process.stdout
        self.assertIn("Verification: PASS", output)
        self.assertNotRegex(output, r"(?i)\b(?:nan|inf)\b")
        modes = 3 if "all" in options else 1
        self.assertEqual(output.count("  Iteration "), iterations * modes)
        self.assertEqual(output.count("Loop GFLOPS:"), modes)
        return output

    def test_timer_resolution(self):
        output = self.benchmark(1, 10000, "--backend", "accelerate")
        self.assertNotIn("Metal device:", output)
        self.assertIn("Products per sample:", output)

    def test_default(self):
        self.assertIn("=== METAL ===", self.benchmark(17, 2))

    def test_fixed_splits(self):
        for size in (2, 17, 33, 513):
            for share in ("0.0001", "0.25", "0.9999"):
                with self.subTest(size=size, share=share):
                    output = self.benchmark(size, 2, "--backend", "hybrid", "--cpu-share", share)
                    self.assertNotIn("AUTO-TUNING", output)
                    self.assertNotIn("=== METAL ===", output)
                    cpu, gpu = map(int, re.search(r"CPU/GPU rows: (\d+)/(\d+)", output).groups())
                    self.assertEqual(cpu + gpu, size)
                    self.assertGreater(min(cpu, gpu), 0)

    def test_diagnostics(self):
        output = self.benchmark(513, 4, "--backend", "all", "--diagnose")
        splits, products = map(int, re.search(r"Tuning: (\d+) splits, (\d+) products", output).groups())
        self.assertLessEqual(splits, 12)
        self.assertLessEqual(products, 60)
        self.assertIn("MATCHED SLICE DIAGNOSTICS", output)
        self.assertIn("Hybrid efficiency:", output)

    def test_conflicting_options(self):
        result = subprocess.run(
            [BINARY, "--backend", "hybrid", "--sweep", "--cpu-share", "0.25"],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
