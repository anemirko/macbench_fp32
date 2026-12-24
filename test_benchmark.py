"""Run against a local macbench_fp32 build on Apple Silicon."""

import re
import subprocess
import unittest
from pathlib import Path


BINARY = Path(__file__).resolve().with_name("macbench_fp32")


class BenchmarkTests(unittest.TestCase):
    def benchmark(self, size, iterations, *options):
        process = subprocess.run(
            [BINARY, str(size), str(iterations), "--verbose", *options],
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

    def test_compact_summary(self):
        output = subprocess.check_output(
            [BINARY, "33", "4", "--backend", "all", "--partition", "auto"], text=True
        )
        self.assertEqual(output.count("Verification: PASS"), 1)
        self.assertNotIn("Iteration ", output)
        self.assertNotIn("Round ", output)
        self.assertIn("Hybrid efficiency:", output)
        self.assertIn("Sustained GFLOPS", output)
        for backend in ("METAL", "ACCELERATE", "HYBRID"):
            self.assertRegex(output, rf"(?m)^{backend}\s+\d")

    def test_version(self):
        self.assertEqual(subprocess.check_output([BINARY, "--version"], text=True).strip(),
                         "macbench_fp32 v1.0")

    def test_sweep(self):
        output = self.benchmark(33, 2, "--backend", "hybrid", "--sweep")
        self.assertIn("Retesting fastest splits (5 iterations each)", output)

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

    def test_partition_boundaries(self):
        for axis in ("rows", "columns", "k"):
            for size in (2, 17, 32, 33, 513):
                for share in ("0.0001", "0.25", "0.9999"):
                    with self.subTest(axis=axis, size=size, share=share):
                        output = self.benchmark(size, 2, "--backend", "hybrid",
                                                "--partition", axis, "--cpu-share", share)
                        self.assertIn("Selected partition: " + axis, output)
                        self.assertEqual("Median K reduction:" in output, axis == "k")
                        self.assertNotIn("AUTO-TUNING", output)

    def test_auto_partition(self):
        for mode in (("--cpu-share", "0.25"), ("--auto-tune",)):
            output = self.benchmark(33, 2, "--backend", "all", "--partition", "auto",
                                    "--diagnose", *mode)
            self.assertEqual(output.count("=== HYBRID AUTO-TUNING ==="), 3 if len(mode) == 1 else 0)
            candidates = re.findall(r"Partition (\w+), CPU/GPU (\d+)/(\d+):", output)
            self.assertIn("Median K reduction:", output)
            self.assertEqual([a for a, _, _ in candidates], ["rows", "columns", "k"])
            if len(mode) == 2:
                self.assertTrue(all((c, g) == ("8", "25") for _, c, g in candidates))
            self.assertIn("MATCHED SLICE DIAGNOSTICS", output)

    def test_partition_diagnostics(self):
        for axis in ("columns", "k"):
            output = self.benchmark(65, 3, "--backend", "hybrid", "--partition", axis,
                                    "--cpu-share", "0.25", "--diagnose")
            self.assertIn(f"CPU (16 {axis})", output)
            self.assertIn(f"GPU (49 {axis})", output)

    def test_invalid_partition(self):
        for args in (["--backend", "metal", "--partition", "rows"],
                     ["--backend", "hybrid", "--partition", "unknown"]):
            self.assertNotEqual(subprocess.run([BINARY, *args], capture_output=True).returncode, 0)

    def test_diagnostics(self):
        output = self.benchmark(513, 4, "--backend", "all", "--diagnose")
        splits, products = map(int, re.search(r"Tuning: (\d+) splits, (\d+) products", output).groups())
        self.assertLessEqual(splits, 8)
        self.assertLessEqual(products, 24)
        self.assertIn("MATCHED SLICE DIAGNOSTICS", output)
        self.assertIn("Hybrid efficiency:", output)

    def test_adaptive_axes(self):
        for axis in ("rows", "columns", "k"):
            with self.subTest(axis=axis):
                output = self.benchmark(257, 9, "--backend", "hybrid", "--partition", axis,
                                        "--cpu-share", "0.05", "--adaptive",
                                        "--adaptive-threshold", "0", "--adaptive-window", "3",
                                        "--adaptive-max-interval", "4", "--adaptive-max-step", "0.15",
                                        "--adaptive-smoothing", "0.75", "--diagnose")
                self.assertIn("Checks: 3", output)
                self.assertIn("P95 latency:", output)
                self.assertIn("Adaptation overhead:", output)
                self.assertIn("Adaptive CPU/GPU " + axis + ": initial 13/244", output)
                self.assertEqual("Median K reduction:" in output, axis == "k")
                splits = re.findall(r"Iteration \d+: .*? CPU/GPU (\d+)/(\d+)", output)
                self.assertEqual(len(splits), 9)
                for index, (cpu, gpu) in enumerate(splits):
                    self.assertEqual(int(cpu) + int(gpu), 257)
                    if index and splits[index] != splits[index - 1]:
                        self.assertIn(index, (2, 4, 8))
                        self.assertLessEqual(abs(int(cpu) - int(splits[index - 1][0])), 38)
                        self.assertIn(f"Rebalance after {index}:", output)
                self.assertIn(f"CPU ({splits[-1][0]} {axis})", output)

    def test_adaptive_all(self):
        output = self.benchmark(33, 8, "--backend", "all", "--adaptive",
                                "--adaptive-threshold", "1")
        self.assertEqual(output.count("=== HYBRID AUTO-TUNING ==="), 3)
        self.assertEqual(output.count("Checks: 3   Adjustments: 0"), 1)
        self.assertEqual(output.count("Selected partition:"), 1)
        self.assertNotIn("Rebalance after", output)

    def test_invalid_adaptive_options(self):
        for flags in (["--adaptive-window", "1"], ["--adaptive-window", "51"],
                      ["--adaptive-threshold", "nan"], ["--adaptive-threshold", "-1"],
                      ["--adaptive-max-interval", "0"], ["--adaptive-max-step", "1.1"],
                      ["--adaptive-smoothing", "0"]):
            result = subprocess.run([BINARY, "2", "1", "--backend", "hybrid", "--adaptive",
                                     *flags], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        for flags in (["--adaptive"], ["--backend", "hybrid", "--adaptive-window", "5"]):
            self.assertNotEqual(subprocess.run([BINARY, "2", "1", *flags],
                                               capture_output=True).returncode, 0)

    def test_conflicting_options(self):
        result = subprocess.run(
            [BINARY, "--backend", "hybrid", "--sweep", "--cpu-share", "0.25"],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
