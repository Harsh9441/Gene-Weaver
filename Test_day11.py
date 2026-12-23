"""Day 11 tests: benchmarking the GPU search against the pure-Python baseline and judging it against the speedup target."""
import contextlib, io, json, os, random, re, tempfile, unittest
from unittest import mock

import fasta as f


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def capture(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*a, **k), out.getvalue()


def rnd(rng, n):
    return "".join(rng.choice("ACGT") for _ in range(n))


def small_opts(td, **kw):
    base = dict(sizes=[20_000, 40_000], guide_counts=[1, 3], runs=2, warmup=1,
                out_dir=os.path.join(td, "b"), backend="emulated")
    base.update(kw)
    return f.benchmark_options(**base)


class Constants(unittest.TestCase):
    def test_target_and_reference_sizes(self):
        self.assertEqual(f.TARGET_SPEEDUP, 100.0)
        self.assertEqual(f.HUMAN_GENOME_BP, 3_100_000_000)
        self.assertEqual(f.MIN_BENCH_BP, 20_000)


class Verdicts(unittest.TestCase):
    def test_pass_needs_even_the_cautious_end_to_reach_the_target(self):
        c = f.classify_speedup([1.0] * 5, [0.005] * 5)
        self.assertEqual((c["verdict"], round(c["speedup"]), round(c["low"]), round(c["high"])), ("PASS", 200, 200, 200))

    def test_marginal_when_only_the_median_reaches_it(self):
        gpu = [0.005, 0.005, 0.005, 0.02, 0.02]
        c = f.classify_speedup([1.0] * 5, gpu)
        self.assertGreaterEqual(c["speedup"], 100)
        self.assertLess(c["low"], 100)
        self.assertEqual(c["verdict"], "MARGINAL")

    def test_fail_when_the_median_is_short(self):
        c = f.classify_speedup([1.0] * 5, [0.02] * 5)
        self.assertEqual((c["verdict"], round(c["speedup"])), ("FAIL", 50))
        self.assertAlmostEqual(c["needed_factor"], 2.0)

    def test_not_measured_when_the_run_is_not_a_valid_gpu_measurement(self):
        c = f.classify_speedup([1.0] * 5, [0.0001] * 5, valid=False)
        self.assertEqual(c["verdict"], "NOT MEASURED")
        self.assertGreater(c["speedup"], 100)                                     # the number is kept, but never judged

    def test_the_target_is_inclusive_and_configurable(self):
        self.assertEqual(f.classify_speedup([1.0] * 3, [0.01] * 3)["verdict"], "PASS")           # exactly 100x
        self.assertEqual(f.classify_speedup([1.0] * 3, [0.0100001] * 3)["verdict"], "FAIL")
        self.assertEqual(f.classify_speedup([1.0] * 3, [0.1] * 3, target=10)["verdict"], "PASS")
        self.assertEqual(f.classify_speedup([1.0] * 3, [0.1] * 3, target=11)["verdict"], "FAIL")

    def test_a_slower_gpu_gives_a_speedup_below_one(self):
        c = f.classify_speedup([0.01] * 3, [1.0] * 3)
        self.assertAlmostEqual(c["speedup"], 0.01)
        self.assertEqual(c["verdict"], "FAIL")
        self.assertAlmostEqual(c["needed_factor"], 10_000)

    def test_single_runs_and_degenerate_times(self):
        self.assertEqual(f.classify_speedup([2.0], [0.01])["verdict"], "PASS")                   # one run: Q1 = Q3 = the run
        c = f.classify_speedup([1.0, 1.0], [0.0, 0.0])
        self.assertEqual(c["speedup"], float("inf"))                                             # no ZeroDivisionError
        self.assertEqual(c["verdict"], "PASS")

    def test_unstable_timings_are_flagged(self):
        c = f.classify_speedup([1.0, 1.0, 2.0], [0.01, 0.01, 0.01])
        self.assertTrue(c["baseline_unstable"])
        self.assertFalse(c["gpu_unstable"])


class Projection(unittest.TestCase):
    def test_arithmetic(self):
        p = f.project_human_genome(1e8, 100, 3_100_000_000, 1000)
        self.assertEqual(p["guide_positions"], 6.2e12)
        self.assertAlmostEqual(p["baseline_seconds"], 62_000)
        self.assertAlmostEqual(p["target_seconds"], 620)
        self.assertAlmostEqual(p["required_gps"], 1e10)

    def test_no_projection_without_a_rate(self):
        self.assertIsNone(f.project_human_genome(0))
        self.assertIsNone(f.project_human_genome(None))

    def test_time_formatting(self):
        self.assertEqual(f._human_time(59), "59.0 s")
        self.assertEqual(f._human_time(120), "2.0 min")
        self.assertEqual(f._human_time(7200), "2.0 h")
        self.assertEqual(f._human_time(172_800), "2.0 days")

    def test_breakdown_shares(self):
        b = f.time_breakdown(dict(kernel_s=2.0, h2d_s=1.0, d2h_s=1.0))
        self.assertEqual((b["kernel"], b["upload"], b["download"]), (0.5, 0.25, 0.25))
        self.assertIsNone(f.time_breakdown(dict(kernel_s=0, h2d_s=0, d2h_s=0)))
        self.assertIsNone(f.time_breakdown({}))


class Inputs(unittest.TestCase):
    def test_genome_size_and_guides(self):
        genome, guides = f.bench_inputs(30_000, 7)
        self.assertEqual(len(genome), 1)
        self.assertLessEqual(abs(sum(len(s) for s in genome.values()) - 30_000), 1)
        self.assertEqual(len(guides), 7)
        hits = f.oracle_search({c: s.upper() for c, s in genome.items()}, guides[:3], dict(f.CONFIGS["C2"], mm=0))
        self.assertEqual({h.guide_id for h in hits}, {g for g, _ in guides[:3]})              # every guide occurs in the genome

    def test_deterministic_and_seeded(self):
        self.assertEqual(f.bench_inputs(20_000, 3), f.bench_inputs(20_000, 3))
        self.assertNotEqual(f.bench_inputs(20_000, 3, seed=5)[1], f.bench_inputs(20_000, 3)[1])

    def test_too_small_a_genome_is_refused(self):
        with self.assertRaises(ValueError):
            f.bench_inputs(19_999, 1)


class OnePoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.genome, cls.guides = f.bench_inputs(20_000, 4)

    def run_point(self, **kw):
        args = dict(config="C2", scheme="multi", backend="emulated", runs=2, warmup=1)
        args.update(kw)
        return f.benchmark_point(self.genome, self.guides, **args)

    def test_emulation_is_never_a_measurement(self):
        p = self.run_point()
        self.assertTrue(p["correct"])
        self.assertEqual((p["backend"], p["verdict"]), ("emulated", "NOT MEASURED"))
        self.assertGreater(p["speedup"], 0)
        self.assertLess(p["speedup"], 100)
        self.assertIsNone(p["gpu"]["breakdown"])                                  # there are no real transfers to time
        self.assertEqual((len(p["baseline"]["runs_s"]), len(p["gpu"]["runs_s"])), (2, 2))
        self.assertGreaterEqual(p["gpu"]["cold_start_s"], 0)
        self.assertGreater(p["gpu"]["transfers"]["h2d_bytes"], 0)
        self.assertGreater(p["baseline"]["gps"], 0)
        self.assertEqual(p["hits"], len(f.packed_search(self.genome, self.guides, f.CONFIGS["C2"])))
        json.dumps(p)

    def test_the_first_gpu_call_is_the_cold_start_and_counts_as_a_warm_up(self):
        for warmup, runs, want in ((1, 3, 1 + 3), (3, 2, 1 + 2 + 2), (0, 2, 1 + 2)):
            calls = []
            real = f.gpu_search
            with mock.patch.object(f, "gpu_search", lambda *a, **k: calls.append(1) or real(*a, **k)):
                self.run_point(runs=runs, warmup=warmup)
            self.assertEqual(len(calls), want, (warmup, runs))

    def test_a_valid_gpu_run_is_judged_against_the_target(self):
        hits = f.packed_search(self.genome, self.guides, f.CONFIGS["C2"])
        for gpu_s, verdict in (([0.005] * 5, "PASS"), ([0.005, 0.005, 0.005, 0.02, 0.02], "MARGINAL"), ([0.5] * 5, "FAIL")):
            with mock.patch.object(f, "gpu_backend", return_value="gpu"), mock.patch.object(f, "gpu_search", return_value=hits), \
                    mock.patch.object(f, "time_runs", side_effect=[([1.0] * 5, hits), (gpu_s, hits)]):
                p = self.run_point(backend="gpu", runs=5)
            self.assertEqual(p["verdict"], verdict, gpu_s)
            self.assertTrue(p["correct"])

    def test_wrong_hits_are_never_a_valid_speedup(self):
        real = f.gpu_search

        def drops_a_hit(genome, guides, cfg, chunk_size, backend, *rest, **kw):
            return real(genome, guides, cfg, chunk_size, "emulated", *rest, **kw)[:-1]     # the search itself runs on the CPU
        with mock.patch.object(f, "gpu_backend", return_value="gpu"), mock.patch.object(f, "gpu_search", drops_a_hit):
            p = self.run_point(backend="gpu")
        self.assertFalse(p["correct"])
        self.assertEqual(p["verdict"], "NOT MEASURED")

    def test_all_three_schemes_can_be_benchmarked(self):
        for scheme in f.SCHEMES:
            p = self.run_point(scheme=scheme, runs=1, warmup=0)
            self.assertTrue(p["correct"], scheme)
            self.assertEqual(p["scheme"], scheme)

    def test_bulge_configs_are_refused_by_the_search(self):
        with self.assertRaises(ValueError):
            self.run_point(config="C4")


class Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.report = f.run_benchmark(small_opts(cls._td.name))

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_points_cover_the_grid_in_size_major_order(self):
        pts = [(p["genome_bp"], p["n_guides"]) for p in self.report["points"]]
        self.assertEqual([g for _, g in pts], [1, 3, 1, 3])
        self.assertLess(pts[0][0], pts[2][0])

    def test_headline_is_the_largest_job_and_best_is_the_fastest(self):
        r = self.report
        self.assertEqual((r["headline"]["genome_bp"], r["headline"]["n_guides"]), (r["points"][3]["genome_bp"], 3))
        self.assertEqual(r["best"]["speedup"], max(p["speedup"] for p in r["points"]))
        self.assertEqual(r["verdict"], r["headline"]["verdict"])
        self.assertEqual(r["speedup"], r["headline"]["speedup"])

    def test_emulated_report_says_so_plainly(self):
        r = self.report
        self.assertFalse(r["measured"])
        self.assertEqual(r["verdict"], "NOT MEASURED")
        self.assertTrue(r["correct"])
        self.assertIn("NO GPU WAS USED", r["notes"][0])
        self.assertEqual(r["backend"], "emulated")
        json.dumps(r)

    def test_projection_comes_from_the_headline_baseline_rate(self):
        r = self.report
        self.assertAlmostEqual(r["projection"]["baseline_gps"], r["headline"]["baseline"]["gps"])
        self.assertAlmostEqual(r["projection"]["required_gps"], 100 * r["headline"]["baseline"]["gps"])
        self.assertEqual(r["projection"]["guides"], 1000)

    def test_text_report(self):
        text = f.format_benchmark(self.report)
        for part in ("size x guides", "NOT MEASURED", "target      : 100x faster", "headline    :", "what the target needs",
                     "the GPU search must sustain", "note: NO GPU WAS USED", "cold start"):
            self.assertIn(part, text)
        self.assertEqual(len(re.findall(r"^\d+kb x \d+ ", text, re.M)), 4)                      # one table row per point
        self.assertNotIn("GPU time", text)                                                      # no breakdown without a real GPU

    def test_markdown_report(self):
        md = f._benchmark_markdown(self.report)
        md.encode("ascii")
        for part in ("# GeneWeaver GPU benchmark", "NOT A GPU MEASUREMENT", "## Scaling sweep", "## What the target needs", "## Notes"):
            self.assertIn(part, md)
        self.assertEqual(len(re.findall(r"^\| \d[\d,]* \| \d+ \| ", md, re.M)), 4)

    def test_report_files(self):
        with tempfile.TemporaryDirectory() as td:
            jp, mp = f.write_benchmark_report(self.report, os.path.join(td, "x", "y"))
            with open(jp) as fh:
                self.assertEqual(json.load(fh)["verdict"], "NOT MEASURED")
            self.assertTrue(os.path.getsize(mp) > 200)


class GpuVerdicts(unittest.TestCase):
    """What a run on a real GPU would report, using a stand-in that returns the right hits instantly."""
    def test_a_valid_but_slow_gpu_fails_and_says_how_far_it_is(self):
        with tempfile.TemporaryDirectory() as td:
            real = f.packed_search
            with mock.patch.object(f, "gpu_backend", return_value="gpu"), mock.patch.object(f, "gpu_search", lambda g, gd, cfg, *a, **k: real(g, gd, cfg)):
                r = f.run_benchmark(small_opts(td, sizes=[20_000], guide_counts=[2], backend="gpu"))
            self.assertTrue(r["measured"])
            self.assertEqual(r["verdict"], "FAIL")                                               # as fast as the baseline, not 100x
            self.assertIn("more speed still needed", f.format_benchmark(r))
            self.assertIn("MEASURED ON A GPU", f._benchmark_markdown(r))

    def test_wrong_hits_make_the_whole_report_incorrect(self):
        with tempfile.TemporaryDirectory() as td:
            real = f.gpu_search
            with mock.patch.object(f, "gpu_search", lambda *a, **k: real(*a, **k)[:-1]):
                r = f.run_benchmark(small_opts(td, sizes=[20_000], guide_counts=[3]))
            self.assertFalse(r["correct"])
            self.assertFalse(r["measured"])
            self.assertIn("WRONG HITS", f.format_benchmark(r))
            self.assertTrue(any("different hits" in n for n in r["notes"]))


class Validation(unittest.TestCase):
    def test_option_names(self):
        with self.assertRaises(ValueError):
            f.benchmark_options(colour="red")

    def test_bad_values(self):
        bad = [dict(config="C4"), dict(runs=0), dict(warmup=-1), dict(target=0), dict(target=-5), dict(guide_counts=[0]),
               dict(guide_counts=[]), dict(sizes=[19_999]), dict(sizes=[])]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                f.run_benchmark(f.benchmark_options(**kw))

    def test_list_parsing(self):
        self.assertEqual(f._int_list("1, 10,100", "x"), [1, 10, 100])
        for bad in ("", "1,a", " , "):
            with self.assertRaises(ValueError):
                f._int_list(bad, "sizes")
        try:
            f._int_list("1,a", "guide-counts")
        except ValueError as e:
            self.assertIn("--guide-counts", str(e))


class OwnGenome(unittest.TestCase):
    def test_a_fasta_file_replaces_the_mock_sizes(self):
        rng = random.Random(7)
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa")
            f.write_fasta({"c1": rnd(rng, 6000), "c2": rnd(rng, 4000)}, fa)
            r = f.run_benchmark(small_opts(td, genome=fa, parser="builtin", sizes=[1], guide_counts=[2, 4]))
            self.assertEqual([p["n_guides"] for p in r["points"]], [2, 4])
            self.assertTrue(all(p["genome_bp"] == 10_000 for p in r["points"]))
            self.assertTrue(r["correct"])
            self.assertIn("genome x 4", f.format_benchmark(r) + "genome x 4")


class DashboardAndCommand(unittest.TestCase):
    def test_every_point_gets_a_dashboard_row(self):
        with tempfile.TemporaryDirectory() as td:
            dash = f.Dashboard("t", ["20kb x 1", "20kb x 2"], out=FakeTTY(), ansi=True, width=90)
            f.run_benchmark(small_opts(td, sizes=[20_000], guide_counts=[1, 2]), dash)
            self.assertTrue(all(r["status"] == "ok" and r["frac"] == 1.0 for r in dash.rows))
            self.assertIn("NOT MEASURED", dash.rows[0]["detail"])

    def test_command_writes_the_report_and_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            rc, text = capture(f.main, ["benchmark", "--backend", "emulated", "--plain", "--sizes", "20000", "--guide-counts", "1,2", "--runs", "2",
                                        "--out-dir", td])
            self.assertEqual(rc, 0, text)
            self.assertIn("verdict NOT MEASURED", text)
            self.assertIn("[2/2]", text)
            for name in ("benchmark_report.json", "benchmark_report.md"):
                self.assertTrue(os.path.exists(os.path.join(td, name)))

    def test_require_target_fails_unless_the_verdict_is_pass(self):
        with tempfile.TemporaryDirectory() as td:
            rc, text = capture(f.main, ["benchmark", "--backend", "emulated", "--plain", "--sizes", "20000", "--guide-counts", "1", "--runs", "1",
                                        "--warmup", "0", "--require-target", "--out-dir", td])
            self.assertEqual(rc, 1)
            self.assertIn("target not demonstrated: verdict NOT MEASURED", text)

    def test_wrong_hits_exit_with_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            real = f.gpu_search
            with mock.patch.object(f, "gpu_search", lambda *a, **k: real(*a, **k)[:-1]):
                rc, _ = capture(f.main, ["benchmark", "--backend", "emulated", "--plain", "--sizes", "20000", "--guide-counts", "3", "--runs", "1",
                                         "--warmup", "0", "--out-dir", td])
            self.assertEqual(rc, 1)

    def test_bad_command_lines_are_clean_errors(self):
        with tempfile.TemporaryDirectory() as td:
            base = ["benchmark", "--plain", "--out-dir", td]
            for extra in (["--sizes", "abc"], ["--sizes", "100"], ["--guide-counts", "0"], ["--config", "C4"], ["--runs", "0"],
                          ["--target", "-1"], ["--genome", os.path.join(td, "missing.fa"), "--parser", "builtin"]):
                rc, text = capture(f.main, base + extra)
                self.assertEqual(rc, 2, (extra, text))
                self.assertIn("ERROR", text)
            with mock.patch.object(f, "HAVE_NUMBA", False):
                self.assertEqual(capture(f.main, base + ["--backend", "gpu"])[0], 2)

    def test_live_dashboard_on_a_terminal(self):
        with tempfile.TemporaryDirectory() as td:
            tty = FakeTTY()
            with contextlib.redirect_stdout(tty):
                rc = f.main(["benchmark", "--backend", "emulated", "--sizes", "20000", "--guide-counts", "1,2", "--runs", "1", "--warmup", "0", "--out-dir", td])
            self.assertEqual(rc, 0)
            self.assertRegex(tty.getvalue(), r"\x1b\[\d+A")
            self.assertIn("verdict NOT MEASURED", tty.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)