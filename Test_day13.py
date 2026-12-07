"""Day 13 tests: balancing chunks across devices, the Dask launcher, and the multi-device == single-device check.

Run from the folder that contains fasta.py and multigpu.py:
    python -m unittest test_day13 -v

The real-Dask test is skipped when dask is not installed. A stand-in Dask module checks the launcher's orchestration
(one worker per device, each device's chunks sent to ITS worker only), but it does not test the real library.
"""
import contextlib, io, random, sys, types, unittest
from unittest import mock

import fasta as f
import multigpu as m

SP = "GACGTCTAGCATCGATCGAA"
C2 = f.CONFIGS["C2"]
C4 = dict(f.CONFIGS["C4"], mm=2)


def rnd(r, n):
    return "".join(r.choice("ACGT") for _ in range(n))


def genome_with_border_sites():
    """Sites on both strands, at chromosome ends and across chunk borders, an N gap, two chromosomes."""
    r = random.Random(f.SEED)
    one = SP[:6] + ("A" if SP[6] != "A" else "C") + SP[7:]
    site = SP + "TGG"
    a = SP + "AGG" + rnd(r, 500) + site + rnd(r, 700) + f.revcomp(one + "CGG") + "N" * 300 + rnd(r, 400) + f.revcomp(site)
    b = rnd(r, 900) + site + rnd(r, 1300) + f.revcomp(site) + rnd(r, 80) + SP + "GGG"
    return {"chrA": a, "chrB": b}, [("g0", SP), ("g1", f.revcomp(SP))]


class Cost(unittest.TestCase):
    def test_pam_cost_is_cheaper_for_gaps_than_for_sequence(self):
        r = random.Random(1)
        self.assertLess(m.estimate_cost("N" * 2000, C2, 5), m.estimate_cost(rnd(r, 2000), C2, 5))

    def test_length_cost_and_bad_mode(self):
        self.assertEqual(m.estimate_cost("ACGT" * 10, C2, 3, "length"), 40.0)
        with self.assertRaises(ValueError):
            m.estimate_cost("ACGT", C2, 3, "nope")


class Balance(unittest.TestCase):
    def setUp(self):
        self.genome, self.guides = genome_with_border_sites()
        self.tasks = m.make_tasks(self.genome, self.guides, C2, 400)
        self.lengths = {c: len(s) for c, s in self.genome.items()}

    def test_tasks_tile_each_chromosome_once(self):
        self.assertEqual(m.validate_assignment(self.tasks, m.balance(self.tasks, 2), self.lengths), [])

    def test_every_strategy_assigns_every_task_once(self):
        for s in m.STRATEGIES:
            for n in (1, 2, 3, 5):
                assign = m.balance(self.tasks, n, s)
                self.assertEqual(sorted(t.id for a in assign for t in a), [t.id for t in self.tasks], (s, n))

    def test_assignment_is_deterministic(self):
        a, b = m.balance(self.tasks, 2), m.balance(self.tasks, 2)
        self.assertEqual([[t.id for t in x] for x in a], [[t.id for t in x] for x in b])

    def test_lpt_beats_naive_strategies_on_skewed_work(self):
        skew = [m.Task(i, "c", i, i + 1, i, i + 1, "A", c) for i, c in enumerate([100, 90, 80, 70, 5, 5, 5, 5, 5, 5, 5, 5])]
        imb = {s: m.balance_report(m.balance(skew, 2, s))["imbalance"] for s in m.STRATEGIES}
        self.assertLessEqual(imb["lpt"], imb["round_robin"])
        self.assertLess(imb["lpt"], imb["contiguous"])
        self.assertLess(imb["lpt"], 1.05)

    def test_lpt_balances_the_real_chunks_well(self):
        self.assertLess(m.balance_report(m.balance(self.tasks, 2))["imbalance"], 1.2)

    def test_speeds_give_faster_device_more_work(self):
        r = m.balance_report(m.balance(self.tasks, 2, "lpt", speeds=[3.0, 1.0]), [3.0, 1.0])
        self.assertGreater(r["loads"][0], 2 * r["loads"][1])
        self.assertLess(r["imbalance"], 1.3)

    def test_bad_arguments(self):
        for args in ((self.tasks, 0), (self.tasks, 2, "nope"), (self.tasks, 2, "lpt", [1.0]), (self.tasks, 2, "lpt", [1.0, 0.0])):
            with self.assertRaises(ValueError):
                m.balance(*args)
        with self.assertRaises(ValueError):
            m.make_tasks(self.genome, [], C2, 400)

    def test_validation_catches_a_lost_duplicated_or_gappy_chunk(self):
        good = m.balance(self.tasks, 2)
        lost = [good[0][1:], good[1]]
        dup = [good[0] + [good[1][0]], good[1]]
        self.assertTrue(m.validate_assignment(self.tasks, lost, self.lengths))
        self.assertTrue(m.validate_assignment(self.tasks, dup, self.lengths))
        gappy = [t for t in self.tasks if t.id != 1]
        self.assertTrue(any("gap" in p for p in m.validate_assignment(gappy, m.balance(gappy, 2), self.lengths)))


class MultiVsSingle(unittest.TestCase):
    def setUp(self):
        self.genome, self.guides = genome_with_border_sites()

    def verify(self, cfg=C2, **kw):
        return m.verify_multi_vs_single(self.genome, self.guides, cfg, kw.pop("chunk_size", 450), **kw)

    def test_two_devices_match_single_device_and_host(self):
        res = self.verify()
        self.assertTrue(res["ok"], res["checks"])
        self.assertGreaterEqual(len(res["multi"]["hits"]), 6)                          # border and strand sites were found

    def test_every_strategy_and_chunk_size_matches(self):
        for s in m.STRATEGIES:
            for cs in (97, 450, 5000):
                self.assertTrue(self.verify(chunk_size=cs, strategy=s)["ok"], (s, cs))

    def test_three_and_five_devices_match(self):
        for n in (3, 5):
            self.assertTrue(self.verify(n_devices=n)["ok"], n)

    def test_bulge_config_matches(self):
        self.assertTrue(self.verify(C4, chunk_size=600)["ok"])

    def test_threads_and_processes_match(self):
        for ex in ("threads", "processes"):
            res = self.verify(executor=ex)
            self.assertTrue(res["ok"], (ex, res["checks"]))

    def test_processes_really_ran_in_two_other_processes(self):
        import os
        res = m.run_pipeline(self.genome, self.guides, C2, 450, 2, "processes")
        pids = {r["pid"] for r in res["results"]}
        self.assertEqual(len(pids), 2)
        self.assertNotIn(os.getpid(), pids)

    def test_more_devices_than_chunks(self):
        res = self.verify(chunk_size=100_000, n_devices=4)                              # 2 chunks, 4 devices: 2 stay idle
        self.assertTrue(res["ok"], res["checks"])

    def test_empty_result_still_matches(self):
        res = m.verify_multi_vs_single({"c": "A" * 3000}, self.guides, C2, 500)
        self.assertTrue(res["ok"])
        self.assertEqual(res["multi"]["hits"], [])

    def test_dropping_a_device_result_is_caught(self):
        multi = m.run_pipeline(self.genome, self.guides, C2, 450, 2)
        broken = dict(multi, results=[multi["results"][0], dict(multi["results"][1], hits=[])])
        broken["hits"], broken["combine"] = m.combine(broken["results"])
        res = m.verify_multi_vs_single(self.genome, self.guides, C2, 450, multi=broken)
        self.assertFalse(res["ok"])
        self.assertTrue(any(n == "combined hits identical to the single-device run" and not p for n, p, _ in res["checks"]))

    def test_double_reporting_is_caught(self):
        multi = m.run_pipeline(self.genome, self.guides, C2, 450, 2)
        r0, r1 = multi["results"]
        dup = [r0, dict(r1, hits=r1["hits"] + r0["hits"][:2])]
        broken = dict(multi, results=dup)
        broken["hits"], broken["combine"] = m.combine(dup)
        res = m.verify_multi_vs_single(self.genome, self.guides, C2, 450, multi=broken)
        self.assertEqual(broken["combine"]["duplicates"], 2)
        self.assertFalse(res["ok"])

    def test_missing_halo_is_caught_by_the_comparison(self):
        def no_halo_kernel(g, guides, cfg):                                             # a kernel that loses sites at chunk borders
            return [h for h in f.packed_search(g, guides, cfg) if 30 <= h.start]
        res = self.verify(kernel=no_halo_kernel)
        self.assertFalse(res["ok"])


class FakeDask(unittest.TestCase):
    """Stand-in for dask.distributed that runs submissions immediately and records which worker each went to."""

    def make_fake(self, names=(0, 1)):
        log = {"cluster_kw": None, "submits": []}

        class Cluster:
            def __init__(self, **kw):
                log["cluster_kw"] = kw
            def __enter__(self): return self
            def __exit__(self, *a): return False

        class Future:
            def __init__(self, v): self.v = v

        class Client:
            def __init__(self, cluster): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def scheduler_info(self):
                return {"workers": {f"tcp://127.0.0.1:{9000 + i}": {"name": n} for i, n in enumerate(names)}}
            def submit(self, fn, *args, workers=None, allow_other_workers=True, pure=True):
                log["submits"].append(dict(workers=workers, allow_other=allow_other_workers, pure=pure, device=args[3]))
                return Future(fn(*args))
            def gather(self, futures): return [x.v for x in futures]

        dist = types.ModuleType("dask.distributed")
        dist.LocalCluster, dist.Client = Cluster, Client
        pkg = types.ModuleType("dask")
        pkg.distributed = dist
        return {"dask": pkg, "dask.distributed": dist}, log

    def test_launcher_sends_each_devices_chunks_to_its_own_worker(self):
        genome, guides = genome_with_border_sites()
        modules, log = self.make_fake()
        with mock.patch.dict(sys.modules, modules):
            res = m.verify_multi_vs_single(genome, guides, C2, 450, executor="dask")
        self.assertTrue(res["ok"], res["checks"])
        self.assertEqual(log["cluster_kw"]["n_workers"], 2)
        self.assertEqual(log["cluster_kw"]["threads_per_worker"], 1)                    # one task at a time per GPU
        self.assertEqual([s["device"] for s in log["submits"]], [0, 1])
        self.assertEqual([s["workers"] for s in log["submits"]], [["tcp://127.0.0.1:9000"], ["tcp://127.0.0.1:9001"]])
        self.assertTrue(all(s["allow_other"] is False and s["pure"] is False for s in log["submits"]))   # no work stealing, no caching

    def test_workers_returned_in_a_different_order_are_still_matched_by_name(self):
        genome, guides = genome_with_border_sites()
        modules, log = self.make_fake(names=(1, 0))                                     # address 9000 is worker 1
        with mock.patch.dict(sys.modules, modules):
            m.run_pipeline(genome, guides, C2, 450, 2, "dask")
        self.assertEqual([s["workers"] for s in log["submits"]], [["tcp://127.0.0.1:9001"], ["tcp://127.0.0.1:9000"]])

    def test_wrong_worker_names_are_refused(self):
        genome, guides = genome_with_border_sites()
        modules, _ = self.make_fake(names=(0, 5))
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaises(RuntimeError):
                m.run_pipeline(genome, guides, C2, 450, 2, "dask")

    def test_missing_dask_gives_install_hint(self):
        with mock.patch.dict(sys.modules, {"dask": None, "dask.distributed": None}):
            with self.assertRaises(RuntimeError) as cm:
                m.run_devices([[]], [("g", SP)], C2, "dask")
        self.assertIn("pip install dask distributed", str(cm.exception))


try:
    import dask.distributed                                                             # noqa: F401
    HAVE_DASK = True
except ImportError:
    HAVE_DASK = False


@unittest.skipUnless(HAVE_DASK, "dask is not installed (pip install dask distributed)")
class RealDask(unittest.TestCase):
    def test_real_local_cluster_matches_single_device(self):
        genome, guides = genome_with_border_sites()
        res = m.verify_multi_vs_single(genome, guides, C2, 450, executor="dask")
        self.assertTrue(res["ok"], res["checks"])


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = m.main(list(argv))
        return rc, out.getvalue()

    def test_demo_passes(self):
        rc, out = self.run_cli("demo", "--chroms", "chr21", "--scale", "0.0003", "--chunk-size", "3000", "--compare-strategies")
        self.assertEqual(rc, 0, out)
        self.assertIn("MULTI-DEVICE CHECK PASSED", out)
        self.assertIn("imbalance", out)

    def test_demo_without_dask_installed_is_a_clean_error(self):
        with mock.patch.dict(sys.modules, {"dask": None, "dask.distributed": None}):
            rc, out = self.run_cli("demo", "--executor", "dask", "--chroms", "chr21", "--scale", "0.0002")
        self.assertEqual(rc, 2)
        self.assertIn("pip install dask distributed", out)

    def test_bad_arguments(self):
        self.assertEqual(self.run_cli("demo", "--gpus", "0")[0], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)