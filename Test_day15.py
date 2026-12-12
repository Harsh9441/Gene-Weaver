"""Day 15 tests: the shared-memory kernel (run on the built-in CUDA emulator) and its host search.

Run from the folder that contains fasta.py and smem_kernel.py:
    python -m unittest test_smem_kernel -v

This file is NOT called test_day15 on purpose, so it cannot overwrite a Test_day15.py you already have.
Tests marked GPU need numba and an NVIDIA GPU and are skipped otherwise. Nothing here measures speed.
"""
import contextlib, io, random, unittest

import numpy as np

import fasta as f
import smem_kernel as sk

SP = "GACGTCTAGCATCGATCGAA"
C2 = f.CONFIGS["C2"]


def ref_triples(sites, guides, length, max_mm):
    mask = int("01" * length, 2)
    out = []
    for i, s in enumerate(sites):
        for g, w in enumerate(guides):
            x = s ^ w
            d = bin((x | (x >> 1)) & mask).count("1")
            if d <= max_mm:
                out.append((i, g, d))
    return sorted(out)


def words(n, length, seed):
    return sk.random_words(n, length, seed)


class EmulatorSemantics(unittest.TestCase):
    def setUp(self):
        self.emu = sk.EmuCuda(sync_timeout=1.0)

    def test_every_thread_runs_once_with_its_own_index(self):
        @self.emu.jit
        def k(out):
            i = self.emu.grid(1)
            out[i] = i + 1
        out = np.zeros(12, np.int64)
        k[3, 4](out)
        self.assertEqual(out.tolist(), list(range(1, 13)))

    def test_shared_memory_is_per_block_and_the_barrier_orders_it(self):
        emu = self.emu

        @emu.jit
        def k(out):
            buf = emu.shared.array(8, np.int64)
            t = emu.threadIdx.x
            buf[t] = emu.blockIdx.x * 100 + t
            emu.syncthreads()                                       # every write above is visible after this
            out[emu.grid(1)] = buf[(t + 1) % 8]                     # read the NEIGHBOUR's value
        out = np.zeros(16, np.int64)
        k[2, 8](out)
        self.assertEqual(out.tolist(), [(b * 100 + (t + 1) % 8) for b in range(2) for t in range(8)])

    def test_atomic_add_hands_out_distinct_slots(self):
        emu = self.emu

        @emu.jit
        def k(counter, slots):
            slots[emu.atomic.add(counter, 0, 1)] = 1
        counter, slots = np.zeros(1, np.int32), np.zeros(64, np.int64)
        k[4, 16](counter, slots)
        self.assertEqual((int(counter[0]), int(slots.sum())), (64, 64))

    def test_a_thread_that_skips_the_barrier_is_reported_not_hung(self):
        emu = self.emu

        @emu.jit
        def k(out):
            if emu.threadIdx.x >= 2:
                return                                              # the classic bug: early return before syncthreads
            emu.syncthreads()
            out[0] = 1
        with self.assertRaises(sk.CudaDeadlock):
            k[1, 4](np.zeros(1, np.int64))

    def test_too_much_shared_memory_is_refused(self):
        emu = sk.EmuCuda(shared_limit=1024)

        @emu.jit
        def k(out):
            emu.shared.array(200, np.int64)                         # 1600 bytes
        with self.assertRaises(sk.SharedMemoryExceeded):
            k[1, 2](np.zeros(1, np.int64))

    def test_indexes_out_of_range_or_negative_fail_like_cuda_would_misbehave(self):
        emu = self.emu

        @emu.jit
        def over(out):
            out[5] = 1

        @emu.jit
        def neg(out):
            out[-1] = 1
        for k in (over, neg):
            with self.assertRaises(IndexError):
                k[1, 1](np.zeros(4, np.int64))

    def test_accesses_are_counted(self):
        emu = self.emu

        @emu.jit
        def k(src, dst):
            i = emu.grid(1)
            dst[i] = src[i] + src[i]
        k[2, 3](np.arange(6, dtype=np.int64), np.zeros(6, np.int64))
        self.assertEqual((emu.last.reads("src"), emu.last.writes("dst")), (12, 6))


class KernelCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.be = sk.EmuBackend()

    def check(self, S, G, block, tile, length=20, max_mm=6, seed=1):
        guides = words(G, length, seed + 1)
        sites = sk.sites_near_guides(S, guides, length, max_mm, seed) if G else words(S, length, seed)
        want = ref_triples(sites, guides, length, max_mm)
        for kind in ("global", "shared"):
            got, _ = sk.run_pairs(self.be, kind, sites, guides, length, max_mm, block, tile)
            self.assertEqual(got, want, (kind, S, G, block, tile))
        return want

    def test_awkward_sizes(self):
        hits = 0
        for S, G, block, tile in ((1, 1, 1, 1), (7, 5, 4, 2), (16, 16, 16, 16), (17, 33, 8, 8), (3, 40, 8, 64), (40, 9, 16, 1),
                                  (5, 10, 32, 4), (24, 24, 8, 5)):
            hits += len(self.check(S, G, block, tile))
        self.assertGreater(hits, 50)                                     # the comparisons were not empty

    def test_other_guide_lengths(self):
        for L in (1, 5, 17, 25, 30):
            self.assertTrue(self.check(12, 6, 4, 3, length=L, max_mm=min(L, 3)), L)

    def test_every_pair_a_hit_when_sites_equal_guides(self):
        g = words(6, 20, 9)
        for kind in ("global", "shared"):
            got, _ = sk.run_pairs(self.be, kind, g, g, 20, 0, 4, 2)
            self.assertEqual(got, sorted((i, i, 0) for i in range(6)))

    def test_empty_inputs(self):
        for kind in ("global", "shared"):
            self.assertEqual(sk.run_pairs(self.be, kind, [], words(3, 20, 1), 20, 4)[0], [])
            self.assertEqual(sk.run_pairs(self.be, kind, words(3, 20, 1), [], 20, 4)[0], [])

    def test_a_full_hit_buffer_grows_and_nothing_is_dropped(self):
        g = words(5, 20, 3)
        s = sk.sites_near_guides(40, g, 20, 4, 3)
        want = ref_triples(s, g, 20, 8)
        self.assertGreater(len(want), 5)
        for kind in ("global", "shared"):
            got, _ = sk.run_pairs(self.be, kind, s, g, 20, 8, 8, 4, cap=1)
            self.assertEqual(got, want)

    def test_tile_is_bounded_by_the_shared_memory_budget(self):
        small = sk.EmuBackend(shared_limit=64)                           # 8 words
        sk.run_pairs(small, "shared", words(4, 20, 1), words(20, 20, 2), 20, 5, 4, 8)         # exactly the cache: fine
        with self.assertRaises(ValueError):
            sk.run_pairs(small, "shared", words(4, 20, 1), words(20, 20, 2), 20, 5, 4, 9)     # one word more: refused
        self.assertEqual(sk.max_tile(48 * 1024), 6144)

    def test_bad_arguments(self):
        for kw in (dict(length=31), dict(length=0), dict(block=0), dict(tile=0)):
            args = dict(length=20, block=4, tile=4)
            args.update(kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                sk.run_pairs(self.be, "shared", [1], [1], args["length"], 1, args["block"], args["tile"])

    def test_a_kernel_with_a_missing_barrier_would_be_caught_by_the_emulator(self):
        # the early-return bug is exactly what the real kernel avoids: threads past the data still reach both barriers
        got, stats = sk.run_pairs(self.be, "shared", words(3, 20, 1), words(10, 20, 2), 20, 8, 8, 4)
        self.assertEqual(stats.barriers, 2 * 3)                          # 3 tile passes x 2 barriers, for ALL 8 threads incl. idle ones


class ExactTraffic(unittest.TestCase):
    def report(self, **kw):
        return sk.traffic_report(**kw)

    def test_global_kernel_reads_every_guide_for_every_site(self):
        r = self.report(n_sites=24, n_guides=10, block=8, tile=4)
        self.assertEqual(r["results"]["global"]["guide_reads"], 24 * 10)
        self.assertEqual(r["results"]["global"]["shared_reads"], 0)

    def test_shared_kernel_reads_every_guide_once_per_block(self):
        r = self.report(n_sites=24, n_guides=10, block=8, tile=4)
        s = r["results"]["shared"]
        self.assertEqual(s["guide_reads"], 3 * 10)                       # 3 blocks x 10 guide words
        self.assertEqual(s["shared_reads"], 24 * 10)                     # the compare loop reads shared memory
        self.assertEqual(s["shared_writes"], 3 * 10)                     # the cooperative loads
        self.assertEqual(s["site_reads"], 24)

    def test_barriers_and_shared_bytes(self):
        r = self.report(n_sites=24, n_guides=10, block=8, tile=4)
        self.assertEqual(r["results"]["shared"]["barriers"], 2 * 3)      # 3 passes x 2 barriers
        self.assertEqual(r["results"]["shared"]["shared_bytes"], 4 * 8)  # tile words x 8 bytes
        self.assertEqual(r["results"]["global"]["barriers"], 0)

    def test_the_reduction_is_about_the_block_size(self):
        r = self.report(n_sites=64, n_guides=20, block=16, tile=8)
        g, s = r["results"]["global"]["guide_reads"], r["results"]["shared"]["guide_reads"]
        self.assertEqual(g // s, 16)
        self.assertEqual(r["model"], dict(global_guide_reads=g, shared_guide_reads=s, shared_reads=64 * 20, passes=3, blocks=4))

    def test_same_hits_and_not_vacuous(self):
        r = self.report(n_sites=48, n_guides=12, block=8, tile=4)
        self.assertTrue(r["same"])
        self.assertGreater(len(r["results"]["shared"]["hits"]), 5)

    def test_report_text(self):
        text = sk.format_traffic(self.report(n_sites=24, n_guides=10, block=8, tile=4))
        self.assertIn("hits identical in both kernels: True", text)
        self.assertIn("not timings", text)


class HostSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.be = sk.EmuBackend()
        r = random.Random(5)
        rnd = lambda n: "".join(r.choice("ACGT") for _ in range(n))
        one = SP[:6] + ("A" if SP[6] != "A" else "C") + SP[7:]
        cls.genome = {"c1": SP + "TGG" + rnd(150) + f.revcomp(one + "AGG") + rnd(120) + SP[:8] + "N" + SP[9:] + "CGG" + rnd(60),
                      "c2": rnd(90) + one + "GGG" + rnd(70) + f.revcomp(SP + "CGG"),
                      "c3": rnd(40) + SP[:5] + "NN" + SP[7:] + "TGG" + rnd(40) + SP + "NGG" + rnd(30)}
        cls.cfg = dict(C2, mm=3)

    def both(self, guides, cfg=None, **kw):
        cfg = cfg or self.cfg
        want = f.packed_search(self.genome, guides, cfg)
        for kind in ("global", "shared"):
            self.assertEqual(sk.device_search(self.genome, guides, cfg, self.be, kind, **kw), want, kind)
        return want

    def test_equals_the_cpu_baseline_with_n_bases_both_strands_and_chromosome_ends(self):
        want = self.both([("g0", SP)], block=8, tile=2)
        self.assertGreaterEqual(len({(h.chrom, h.strand) for h in want}), 3)
        self.assertTrue(any(h.start == 0 for h in want))                 # a site at a chromosome start

    def test_equals_the_oracle(self):
        want = f.oracle_search(self.genome, [("g0", SP)], self.cfg)
        self.assertEqual(sk.device_search(self.genome, [("g0", SP)], self.cfg, self.be, "shared", block=8, tile=3), want)

    def test_many_guides_with_a_tiny_tile(self):
        guides = [("g0", SP), ("g1", f.revcomp(SP)), ("g2", "ACGT" * 5), ("g3", SP[:19] + "A")]
        self.assertGreater(len(self.both(guides, block=16, tile=1)), 3)

    def test_mixed_guide_lengths(self):
        self.both([("a", SP), ("b", SP[:18]), ("c", SP + "ACG")], block=8, tile=2)

    def test_an_iupac_guide_runs_on_the_host_and_still_matches(self):
        self.both([("g0", SP), ("gR", SP[:15] + "RYNWS")], block=8, tile=2)

    def test_nrg_pam_config(self):
        self.both([("g0", SP)], dict(f.CONFIGS["C6"], mm=3), block=8, tile=2)

    def test_no_hits(self):
        self.assertEqual(sk.device_search({"c": "A" * 200}, [("g", SP)], self.cfg, self.be, "shared"), [])

    def test_bulge_configs_and_overlong_guides_are_refused(self):
        with self.assertRaises(ValueError):
            sk.device_search(self.genome, [("g0", SP)], f.CONFIGS["C4"], self.be)
        with self.assertRaises(ValueError):
            sk.device_search(self.genome, [("g0", "A" * 31)], self.cfg, self.be)


class Design(unittest.TestCase):
    def test_design_table(self):
        t = sk.design_table(10_000, 128)
        self.assertIn("6,144", t)
        self.assertIn("reused by 128 threads", t)
        self.assertNotIn("8,192   ", t.split("\n")[-8])                   # no tile row beyond the 48 KiB budget

    def test_design_never_lists_a_tile_over_the_budget(self):
        rows = [l.split()[0] for l in sk.design_table(100, 32, shared_bytes=2048).split("\n")[1:8] if l.strip() and l.split()[0][0].isdigit()]
        self.assertTrue(all(int(r.replace(",", "")) <= 256 for r in rows))


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = sk.main(list(argv))
        return rc, out.getvalue()

    def test_design(self):
        rc, out = self.run_cli("design", "--guides", "500")
        self.assertEqual(rc, 0)
        self.assertIn("barriers per block", out)

    def test_traffic(self):
        rc, out = self.run_cli("traffic", "--sites", "32", "--guides", "12", "--block", "8", "--tile", "4")
        self.assertEqual(rc, 0, out)
        self.assertIn("fewer", out)

    def test_verify(self):
        rc, out = self.run_cli("verify")
        self.assertEqual(rc, 0, out)
        self.assertIn("VERIFY PASSED", out)

    @unittest.skipIf(sk.real_gpu(), "a GPU is present")
    def test_bench_without_a_gpu_says_not_measured_and_exits_3(self):
        rc, out = self.run_cli("bench")
        self.assertEqual(rc, 3)
        self.assertIn("NOT MEASURED", out)

    @unittest.skipIf(sk.real_gpu(), "a GPU is present")
    def test_the_numba_backend_refuses_to_start_without_a_gpu(self):
        with self.assertRaises(RuntimeError):
            sk.NumbaBackend()

    def test_bad_arguments_are_clean_errors(self):
        self.assertEqual(self.run_cli("traffic", "--block", "0")[0], 2)
        self.assertEqual(self.run_cli("traffic", "--tile", "999999")[0], 2)


@unittest.skipUnless(sk.real_gpu(), "GPU: needs numba and an NVIDIA GPU")
class RealGpu(unittest.TestCase):
    def test_both_kernels_equal_the_reference_on_a_real_gpu(self):
        be = sk.NumbaBackend()
        g = words(50, 20, 2)
        s = sk.sites_near_guides(300, g, 20, 4, 2)
        want = ref_triples(s, g, 20, 5)
        for kind in ("global", "shared"):
            self.assertEqual(sk.run_pairs(be, kind, s, g, 20, 5, 128, 16)[0], want, kind)

    def test_bench_runs(self):
        rep = sk.bench_real(n_sites=1 << 14, n_guides=128, tile=64, runs=3)
        self.assertTrue(all(k["valid"] for k in rep["kernels"].values()), rep)


if __name__ == "__main__":
    unittest.main(verbosity=2)