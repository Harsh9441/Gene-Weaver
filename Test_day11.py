import contextlib
import io
import json
import os
import tempfile
import unittest

import fasta as f


class BenchmarkOptions(unittest.TestCase):
    def test_defaults_and_overrides(self):
        opts = f.benchmark_options()
        self.assertEqual(opts.config, "C2")
        self.assertEqual(opts.backend, "auto")
        self.assertEqual(opts.target_speedup, 100.0)

    def test_unknown_options_are_refused(self):
        with self.assertRaises(ValueError) as cm:
            f.benchmark_options(unrealistic=True)
        self.assertIn("unrealistic", str(cm.exception))

    def test_invalid_timing_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            f.benchmark_options(runs=0)
        with self.assertRaises(ValueError):
            f.benchmark_options(warmup=-1)
        with self.assertRaises(ValueError):
            f.benchmark_options(target_speedup=0)


class BenchmarkRun(unittest.TestCase):
    def setUp(self):
        genome = {
            "chr1": ("A" * 100 + "ACGTACGTACGTACGTACGTGG" + "C" * 100),
        }
        self.genome = genome
        self.guides = [("g1", "ACGTACGTACGTACGTACGT")]

    def test_benchmark_matches_cpu_and_reports_target(self):
        result = f.benchmark_gpu_cpu(
            self.genome, self.guides, "C2", "emulated",
            runs=1, warmup=0, threads=32, scheme="multi",
            genome_id="test", guide_set="test",
        )
        self.assertEqual(result["cpu"]["total_hits"], result["gpu"]["total_hits"])
        self.assertTrue(result["verification"]["matches_cpu_baseline"])
        self.assertTrue(result["verification"]["matches_cpu_oracle"])
        self.assertTrue(result["correct"])
        self.assertGreaterEqual(result["cpu_median_s"], 0)
        self.assertGreaterEqual(result["gpu_median_s"], 0)
        self.assertEqual(result["target_speedup"], 100.0)
        self.assertIn("CPU emulator", result["claim"])
        self.assertFalse(result["target_met"])

    def test_benchmark_aliases_and_format(self):
        result = f.benchmark_gpu_cpu(
            self.genome, self.guides, "C2", "emulated",
            runs=1, warmup=0, threads=32, target_speedup=0.000001,
        )
        self.assertTrue(f.compare_gpu_cpu is f.benchmark_gpu_cpu)
        self.assertTrue(result["target_met"])
        text = f.format_benchmark(result)
        self.assertIn("speedup", text)
        self.assertIn("target", text)

    def test_save_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            result = f.benchmark_gpu_cpu(
                self.genome, self.guides, "C2", "emulated",
                runs=1, warmup=0, threads=32, out_dir=td,
            )
            saved = f.save_benchmark(result, td)
            self.assertTrue(os.path.exists(saved["json"]))
            self.assertTrue(os.path.exists(saved["markdown"]))
            with open(saved["json"]) as fh:
                report = json.load(fh)
            self.assertEqual(report["config"], "C2")
            with open(saved["markdown"]) as fh:
                md = fh.read()
            self.assertIn("NOT ACHIEVED", md)
            self.assertIn("NOT a GPU speed measurement", md)

    def test_benchmark_refuses_bulge_config(self):
        with self.assertRaises(ValueError):
            f.benchmark_gpu_cpu(
                self.genome, self.guides, "C4", "emulated",
                runs=1, warmup=0,
            )


class BenchmarkCommand(unittest.TestCase):
    def test_command_runs_plain_benchmark(self):
        with tempfile.TemporaryDirectory() as td:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = f.main([
                    "benchmark", "--backend", "emulated",
                    "--runs", "1", "--warmup", "0",
                    "--n-guides", "2", "--out-dir", td,
                ])
            text = out.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("GeneWeaver GPU vs CPU benchmark", text)
            self.assertIn("NOT a GPU speed measurement", text)
            self.assertIn("saved", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
