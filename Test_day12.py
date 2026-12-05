"""Day 12 tests: a dataset larger than GPU memory runs without out-of-memory errors (memory ledger, planner, streamed search)."""
import contextlib, io, json, os, random, re, tempfile, unittest
from unittest import mock

import numpy as np

import fasta as f

SPACER = "GACGTCTAGCATCGATCGAA"


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def capture(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*a, **k), out.getvalue()


def rnd(rng, n, alphabet="ACGT"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def planted(rng, guides, n_chroms=2, per_chrom=(4, 9), length=(250, 600), with_n=False, lower=False):
    genome = {}
    for c in range(n_chroms):
        seq = rnd(rng, rng.randint(*length))
        for _ in range(rng.randint(*per_chrom)):
            gid, g = rng.choice(guides)
            site = list(g)
            for p in rng.sample(range(len(g)), rng.randint(0, 3)):
                site[p] = rng.choice([b for b in "ACGT" if b != site[p]])
            site = "".join(site) + rng.choice(["TGG", "AGG", "CGG", "GGG"])
            site = site if rng.random() < 0.5 else f.revcomp(site)
            p = rng.randrange(0, len(seq) - len(site))
            seq = seq[:p] + site + seq[p + len(site):]
        if with_n:
            for _ in range(3):
                p = rng.randrange(0, len(seq) - 4)
                seq = seq[:p] + "N" * rng.randint(1, 3) + seq[p + 3:]
        if lower:
            a = rng.randrange(0, len(seq) - 60)
            seq = seq[:a] + seq[a:a + 50].lower() + seq[a + 50:]
        genome[f"c{c}"] = seq
    return genome


CFG = f.CONFIGS["C2"]


class MemoryLedger(unittest.TestCase):
    def test_live_and_peak_usage(self):
        m = f.DeviceMemory(100)
        m.reserve(60); m.reserve(40)
        self.assertEqual((m.live, m.peak, m.allocations), (100, 100, 2))
        m.release(60)
        self.assertEqual((m.live, m.peak, m.frees), (40, 100, 1))                 # the peak is remembered
        m.release(500)
        self.assertEqual(m.live, 0)                                               # never negative

    def test_exactly_the_capacity_fits_and_one_more_byte_does_not(self):
        m = f.DeviceMemory(100)
        m.reserve(100)
        with self.assertRaises(f.DeviceOutOfMemory) as cm:
            m.reserve(1)
        e = cm.exception
        self.assertEqual((e.requested, e.free, e.capacity), (1, 0, 100))
        self.assertIn("tried to allocate 1 bytes with only 0 of 100 bytes free", str(e))
        self.assertEqual((m.live, m.allocations), (100, 1))                       # a failed request changes nothing

    def test_without_a_capacity_nothing_is_refused(self):
        m = f.DeviceMemory()
        m.reserve(10 ** 12)
        self.assertEqual(m.peak, 10 ** 12)
        self.assertIsInstance(f.DeviceOutOfMemory(5, 0, 0), MemoryError)
        self.assertNotIn("only", str(f.DeviceOutOfMemory(5, 0, 0)))

    def test_summary_dictionary(self):
        m = f.DeviceMemory(50)
        m.reserve(10)
        self.assertEqual(set(m.as_dict()), {"capacity", "live_bytes", "peak_bytes", "allocations", "frees", "retries"})


class SessionAccounting(unittest.TestCase):
    def test_buffers_are_charged_by_size_and_given_back(self):
        m = f.DeviceMemory(10_000)
        s = f.DeviceSession("emulated", memory=m)
        a = s.alloc((100,), np.uint8)                                              # 100
        b = s.alloc((10, 4), np.int32)                                             # 160
        c = s.put(np.zeros(25, np.int64))                                          # 200
        self.assertEqual(m.live, 460)
        s.free(b)
        self.assertEqual(m.live, 300)
        s.free(b)                                                                  # freeing twice must not release twice
        s.free(object())                                                           # an unknown buffer is ignored
        self.assertEqual(m.live, 300)
        s.release_all()
        self.assertEqual((m.live, m.peak), (0, 460))
        self.assertEqual(s.stats.allocs, 3)

    def test_a_huge_request_is_refused_before_any_host_memory_is_touched(self):
        s = f.DeviceSession("emulated", memory=f.DeviceMemory(1000))
        with self.assertRaises(f.DeviceOutOfMemory) as cm:
            s.alloc((10 ** 13,), np.uint8)                                         # ten terabytes
        self.assertIs(type(cm.exception), f.DeviceOutOfMemory)                      # ours, not numpy's MemoryError
        self.assertEqual(s.memory.live, 0)

    def test_freeing_makes_room(self):
        s = f.DeviceSession("emulated", memory=f.DeviceMemory(100))
        a = s.alloc((60,), np.uint8)
        with self.assertRaises(f.DeviceOutOfMemory):
            s.alloc((60,), np.uint8)
        s.free(a)
        s.alloc((60,), np.uint8)                                                    # now it fits

    def test_a_real_cuda_out_of_memory_error_is_translated_and_the_charge_undone(self):
        fake = mock.Mock()
        fake.device_array.side_effect = Exception("[1] Call to cuMemAlloc results in CUDA_ERROR_OUT_OF_MEMORY")
        s = f.DeviceSession("gpu")
        with mock.patch.object(f, "cuda", fake):
            with self.assertRaises(f.DeviceOutOfMemory) as cm:
                s.alloc((1000,), np.uint8)
        self.assertIsInstance(cm.exception.__cause__, Exception)
        self.assertEqual(s.memory.live, 0)

    def test_other_cuda_errors_pass_through_and_the_charge_is_still_undone(self):
        fake = mock.Mock()
        fake.device_array.side_effect = RuntimeError("driver exploded")
        s = f.DeviceSession("gpu")
        with mock.patch.object(f, "cuda", fake):
            with self.assertRaisesRegex(RuntimeError, "driver exploded"):
                s.alloc((1000,), np.uint8)
        self.assertEqual(s.memory.live, 0)

    def test_uploads_can_run_out_of_memory_too(self):
        s = f.DeviceSession("gpu")
        with mock.patch.object(f, "HAVE_NUMBA", True), mock.patch.object(f, "host_to_device", side_effect=MemoryError("no")):
            with self.assertRaises(f.DeviceOutOfMemory):
                s.put(np.zeros(10, np.uint8))
        self.assertEqual(s.memory.live, 0)

    def test_what_counts_as_an_out_of_memory_error(self):
        self.assertTrue(f._is_out_of_memory(MemoryError()))
        self.assertTrue(f._is_out_of_memory(Exception("CUDA_ERROR_OUT_OF_MEMORY")))
        self.assertTrue(f._is_out_of_memory(Exception("Out of memory on device")))
        self.assertFalse(f._is_out_of_memory(Exception("invalid argument")))


class DeviceInfoAndPlanning(unittest.TestCase):
    def test_device_memory_info(self):
        self.assertEqual(f.device_memory_info("emulated", 5000), (5000, 5000))
        with self.assertRaises(ValueError):
            f.device_memory_info("emulated")
        fake = mock.Mock()
        fake.current_context.return_value.get_memory_info.return_value = (7_000, 8_000)
        with mock.patch.object(f, "cuda", fake):
            self.assertEqual(f.device_memory_info("gpu"), (7000, 8000))

    def test_plan_arithmetic(self):
        p = f.plan_memory(240_000, 22, 3, 8)
        self.assertEqual((p["cap_max"], p["guide_batch"], p["cap_init"]), (1500, 8, 1500))
        self.assertEqual(p["chunk_size"], 240_000 - (3 + 4 + 1500 * 16 + 8 * 8) - 2 * 22)
        self.assertEqual(p["peak_bound"], 240_000)                                   # a long genome uses the whole budget

    def test_the_planned_peak_never_exceeds_the_budget(self):
        rng = random.Random(121)
        for _ in range(300):
            budget = rng.randint(2_000, 5_000_000)
            ov, batch = rng.randint(0, 60), rng.choice([None, 1, 7, 4096])
            try:
                p = f.plan_memory(budget, ov, 3, rng.randint(1, 5000), rng.choice([None, 500, 10 ** 9]), batch, rng.choice([None, 50, 10 ** 9]))
            except ValueError:
                continue
            self.assertLessEqual(p["peak_bound"], budget, (budget, ov))
            self.assertGreaterEqual(p["chunk_size"], 1)
            self.assertGreaterEqual(p["cap_max"], 4 * ov + 2)                         # always room for one position and one guide
            self.assertLessEqual(p["cap_init"], p["cap_max"])
            self.assertGreaterEqual(p["span"], min(p["chunk_size"], p["span"]))

    def test_smallest_workable_budget(self):
        p = f.plan_memory(240_000, 22, 3, 8)
        reserved = 3 + 4 + p["cap_max"] * 16 + p["guide_batch"] * 8
        ok = f.plan_memory(reserved + 2 * 22 + 2, 22, 3, 8)                           # the cap_max shrinks with the budget, so test the rule itself
        self.assertGreaterEqual(ok["chunk_size"], 1)
        with self.assertRaises(ValueError) as cm:
            f.plan_memory(1000, 22, 3, 8)
        self.assertRegex(str(cm.exception), r"too small .* at least [\d,]+ bytes")

    def test_limits_and_monotonic_growth(self):
        base = f.plan_memory(400_000, 22, 3, 50)
        self.assertEqual(f.plan_memory(400_000, 22, 3, 50, longest=1000)["chunk_size"], 1000)
        self.assertEqual(f.plan_memory(400_000, 22, 3, 50, longest=1000)["span"], 1000)
        self.assertEqual(f.plan_memory(400_000, 22, 3, 50, want_chunk=777)["chunk_size"], 777)
        self.assertEqual(f.plan_memory(400_000, 22, 3, 50, want_batch=5)["guide_batch"], 5)
        self.assertEqual(f.plan_memory(400_000, 22, 3, 3)["guide_batch"], 3)             # never bigger than the largest group
        sizes = [f.plan_memory(b, 22, 3, 50)["chunk_size"] for b in (50_000, 100_000, 200_000, 400_000, 800_000)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(base["overlap"], 22)


class SyntheticGenome(unittest.TestCase):
    def test_slices_do_not_depend_on_how_they_are_cut(self):
        chrom = f.SyntheticChromosome(200_000, seed=3)
        whole = chrom[0:200_000]
        self.assertEqual(len(whole), 200_000)
        self.assertEqual(set(whole), set("ACGT"))
        rng = random.Random(122)
        for _ in range(40):
            cuts = sorted(rng.sample(range(1, 200_000), rng.randint(1, 6)))
            pieces = [chrom[a:b] for a, b in zip([0] + cuts, cuts + [200_000])]
            self.assertEqual("".join(pieces), whole)
        self.assertEqual(chrom[65_530:65_545], whole[65_530:65_545])                  # across a block boundary

    def test_seed_decides_the_content_and_a_warm_cache_changes_nothing(self):
        a, b, c = (f.SyntheticChromosome(100_000, seed=s) for s in (1, 1, 2))
        self.assertEqual(a[0:5000], b[0:5000])
        self.assertNotEqual(a[0:5000], c[0:5000])
        warm = f.SyntheticChromosome(100_000, seed=1)
        for i in (1, 0, 1):
            warm[i * 65536:i * 65536 + 10]
        self.assertEqual(warm[0:100_000], a[0:100_000])

    def test_bounds_and_errors(self):
        chrom = f.SyntheticChromosome(1000, seed=1)
        self.assertEqual(chrom[990:5000], chrom[0:1000][990:])
        self.assertEqual(chrom[500:500], "")
        self.assertEqual(chrom[-10:], chrom[0:1000][-10:])
        with self.assertRaises(TypeError):
            chrom[5]
        with self.assertRaises(ValueError):
            chrom[0:10:2]
        with self.assertRaises(ValueError):
            f.SyntheticChromosome(0)
        self.assertEqual(len(chrom), 1000)

    def test_base_composition_is_roughly_even(self):
        text = f.SyntheticChromosome(80_000, seed=9)[0:80_000]
        for base in "ACGT":
            self.assertTrue(0.22 < text.count(base) / len(text) < 0.28, base)

    def test_planted_sites_are_laid_over_the_random_bases_even_across_blocks(self):
        site = "TTTTTTTTTTTTTTTTTTTTTTT"
        start = f.SyntheticChromosome.BLOCK - 10                                       # straddles the first block boundary
        chrom = f.SyntheticChromosome(200_000, seed=4, sites=[(start, site)])
        whole = chrom[0:200_000]
        self.assertEqual(whole[start:start + 23], site)
        for a, b in ((start - 5, start + 5), (start + 5, start + 40), (start + 10, start + 11), (0, start + 3)):
            self.assertEqual(chrom[a:b], whole[a:b])
        plain = f.SyntheticChromosome(200_000, seed=4)
        self.assertEqual(plain[0:start], whole[0:start])                                # nothing else changed

    def test_the_truth_table_describes_the_genome(self):
        rng = random.Random(123)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(5)]
        chrom, truth = f.synthetic_dataset(60_000, guides, seed=11)
        self.assertGreater(len(truth), 50)
        spans = []
        for gid, name, start, strand, mm, target in truth:
            window = chrom[start:start + len(target)]
            self.assertEqual(f.revcomp(window) if strand == "-" else window, target)
            guide = dict(guides)[gid]
            self.assertEqual(sum(a != b for a, b in zip(guide, target[:20])), mm)
            spans.append((start, start + len(target)))
        spans.sort()
        self.assertTrue(all(a1 <= b0 for (a0, a1), (b0, b1) in zip(spans, spans[1:])))
        self.assertEqual([t[0] for t in truth[:10]], [f"g{i % 5}" for i in range(10)])
        self.assertTrue({"+", "-"} <= {t[3] for t in truth})

    def test_check_truth_notices_every_kind_of_error(self):
        rng = random.Random(124)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(3)]
        chrom, truth = f.synthetic_dataset(30_000, guides, seed=12)
        hits = f.packed_search({"chrS": chrom[0:30_000]}, guides, CFG)
        self.assertEqual(f.check_truth(hits, truth)[0], len(truth))
        victim = next(h for h in hits if (h.guide_id, h.chrom, h.start, h.strand) == truth[0][:4])
        for bad, why in (([h for h in hits if h is not victim], "missing"),
                         ([f.Hit(h.guide_id, h.chrom, h.start, h.strand, h.mm + 1, 0, 0, h.target) if h is victim else h for h in hits], "wrong mismatches"),
                         ([f.Hit(h.guide_id, h.chrom, h.start, h.strand, h.mm, 0, 0, "A" * len(h.target)) if h is victim else h for h in hits], "wrong target")):
            found, missing = f.check_truth(bad, truth)
            self.assertEqual((found, missing[0]), (len(truth) - 1, truth[0]), why)


class BoundedSearch(unittest.TestCase):
    def test_a_genome_ten_times_the_device_memory_gives_the_right_answer(self):
        rng = random.Random(125)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(6)]
        genome = planted(rng, guides, n_chroms=3, per_chrom=(15, 25), length=(30_000, 40_000))
        size = sum(len(s) for s in genome.values())
        ledger = f.DeviceMemory(size // 10)
        stats, seen = f.TransferStats(), []
        hits = f.gpu_search(genome, guides, CFG, None, "emulated", 128, lambda *a: seen.append(a), "multi", stats,
                            memory_budget=int(ledger.capacity * 0.8), device_memory=ledger)
        self.assertEqual(hits, f.packed_search(genome, guides, CFG))
        self.assertGreater(len(hits), 20)
        self.assertLessEqual(ledger.peak, int(ledger.capacity * 0.8))
        self.assertGreater(len(seen), 10)                                              # it really was streamed in many chunks
        with self.assertRaises(f.DeviceOutOfMemory):                                   # while the obvious approach cannot work
            f.DeviceSession("emulated", memory=f.DeviceMemory(ledger.capacity)).alloc((size,), np.uint8)
        self.assertEqual(ledger.live, 0)                                               # everything was given back

    def test_equals_the_unbounded_search_and_the_oracle_on_awkward_input(self):
        rng = random.Random(126)
        for trial in range(5):
            guides = [(f"a{trial}", rnd(rng, 20)), (f"b{trial}", rnd(rng, 18)), (f"c{trial}", rnd(rng, 23)), (f"d{trial}", rnd(rng, 20))]
            genome = planted(rng, guides, with_n=True, lower=True)
            cfg = dict(CFG, mm=3)
            want = f.oracle_search(genome, guides, cfg)
            for budget in (3_000, 20_000, 10 ** 6):
                got = f.gpu_search(genome, guides, cfg, None, "emulated", 128, None, "multi", memory_budget=budget)
                self.assertEqual(got, want, (trial, budget))
            self.assertEqual(f.gpu_search(genome, guides, cfg, 100, "emulated", scheme="multi"), want)

    def test_the_lazy_genome_streams_and_every_planted_site_is_found(self):
        rng = random.Random(127)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(5)]
        chrom, truth = f.synthetic_dataset(150_000, guides, seed=13)
        ledger = f.DeviceMemory(20_000)
        hits = f.gpu_search({"chrS": chrom}, guides, CFG, None, "emulated", 128, None, "multi", memory_budget=16_000, device_memory=ledger)
        found, missing = f.check_truth(hits, truth)
        self.assertEqual(found, len(truth), missing[:2])
        self.assertTrue({"+", "-"} <= {h.strand for h in hits})
        self.assertLessEqual(ledger.peak, 16_000)
        self.assertEqual(hits, f.packed_search({"chrS": chrom[0:len(chrom)]}, guides, CFG))

    def test_the_peak_stays_inside_the_budget_for_many_budgets_and_the_answer_never_changes(self):
        rng = random.Random(128)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(4)]
        genome = planted(rng, guides, n_chroms=2, per_chrom=(10, 14), length=(8_000, 9_000))
        want = f.packed_search(genome, guides, CFG)
        chunks = set()
        for budget in (2_500, 3_000, 4_000, 6_000, 9_000, 16_000, 60_000):
            ledger, seen = f.DeviceMemory(budget), []
            got = f.gpu_search(genome, guides, CFG, None, "emulated", 128, lambda *a: seen.append(a), "multi", memory_budget=budget, device_memory=ledger)
            self.assertEqual(got, want, budget)
            self.assertLessEqual(ledger.peak, budget, budget)                          # the ledger would have raised otherwise
            self.assertLessEqual(ledger.peak, ledger.plan["peak_bound"])
            chunks.add(len(seen))
        self.assertGreater(len(chunks), 3)                                             # different budgets, different chunking

    def test_an_optimistic_budget_is_corrected_by_retrying_smaller(self):
        rng = random.Random(129)
        guides = [(f"g{i}", rnd(rng, 20)) for i in range(3)]
        genome = planted(rng, guides, n_chroms=2, length=(20_000, 25_000))
        ledger = f.DeviceMemory(6_000)                                                 # the card has 6 KB...
        hits = f.gpu_search(genome, guides, CFG, None, "emulated", 128, None, "multi", memory_budget=40_000, device_memory=ledger)  # ...we claimed 40 KB
        self.assertGreater(ledger.retries, 0)
        self.assertGreater(ledger.plan["attempt"], 0)
        self.assertLessEqual(ledger.peak, 6_000)
        self.assertEqual(hits, f.packed_search(genome, guides, CFG))

    def test_a_card_that_is_simply_too_small_fails_cleanly(self):
        genome, guides = {"c": rnd(random.Random(1), 5000)}, [("g", SPACER)]
        with self.assertRaises((ValueError, f.DeviceOutOfMemory)):
            f.gpu_search(genome, guides, CFG, None, "emulated", 128, None, "multi", memory_budget=500, device_memory=f.DeviceMemory(500))

    def test_dense_hits_split_the_work_instead_of_growing_memory(self):
        guides = [(f"g{i}", "A" * 19 + "ACGT"[i % 4]) for i in range(6)]
        genome = {"c": ("A" * 30 + "TGG") * 60}                                        # every repeat is a hit for every guide
        cfg = dict(CFG, mm=6)
        want = f.packed_search(genome, guides, cfg)
        self.assertGreater(len(want), 300)
        roomy, tight = f.TransferStats(), f.TransferStats()
        f.gpu_search(genome, guides, cfg, None, "emulated", 128, None, "multi", roomy, memory_budget=200_000)
        ledger = f.DeviceMemory(4_000)
        got = f.gpu_search(genome, guides, cfg, None, "emulated", 128, None, "multi", tight, memory_budget=4_000, device_memory=ledger)
        self.assertEqual(got, want)
        self.assertLessEqual(ledger.peak, 4_000)
        self.assertLessEqual(ledger.plan["cap_max"], 100)                              # a small hit buffer...
        self.assertGreater(tight.launches, roomy.launches)                              # ...so the work was split into more launches

    def test_hit_buffer_growth_frees_the_old_buffer_first(self):
        real = f.plan_memory
        starts_small = lambda *a, **k: dict(real(*a, **k), cap_init=4)                 # force the buffer to grow
        chrom, _ = f.synthetic_dataset(120_000, [("g0", SPACER), ("g1", "ACGT" * 5)], seed=14)
        ledger = f.DeviceMemory(16_000)                                                # a long genome uses the whole budget
        with mock.patch.object(f, "plan_memory", starts_small):
            got = f.gpu_search({"chrS": chrom}, [("g0", SPACER), ("g1", "ACGT" * 5)], CFG, None, "emulated", 128, None, "multi",
                               memory_budget=16_000, device_memory=ledger)
        self.assertEqual(ledger.retries, 0)                                            # growing never pushed it over the card
        self.assertLessEqual(ledger.peak, 16_000)
        self.assertEqual(ledger.peak, ledger.plan["peak_bound"])                       # ...and the plan's bound was exactly reached
        self.assertTrue(got)

    def test_many_guides_stream_through_one_small_buffer(self):
        rng = random.Random(130)
        guides = [(f"g{i:03d}", rnd(rng, 20)) for i in range(300)]
        genome = planted(rng, guides, per_chrom=(60, 80))
        ledger, stats = f.DeviceMemory(24_000), f.TransferStats()
        got = f.gpu_search(genome, guides, CFG, None, "emulated", 128, None, "multi", stats, memory_budget=20_000, device_memory=ledger)
        self.assertEqual(got, f.packed_search(genome, guides, CFG))
        self.assertLess(ledger.plan["guide_batch"], 300)                               # the guides did not all fit at once
        self.assertLessEqual(ledger.peak, 20_000)
        self.assertGreater(stats.h2d_calls, 20)                                        # guide batches were uploaded repeatedly

    def test_arguments(self):
        genome, guides = {"c": rnd(random.Random(2), 3000)}, [("g", SPACER)]
        for scheme in ("matrix", "compact"):
            with self.assertRaises(ValueError):
                f.gpu_search(genome, guides, CFG, None, "emulated", scheme=scheme, memory_budget=50_000)
        self.assertEqual(f.gpu_search(genome, [], CFG, None, "emulated", scheme="multi", memory_budget=50_000), [])
        with self.assertRaises(ValueError):
            f.gpu_search(genome, guides, f.CONFIGS["C4"], None, "emulated", scheme="multi", memory_budget=50_000)
        ledger = f.DeviceMemory()
        f.gpu_search(genome, guides, CFG, None, "emulated", scheme="multi", memory_budget=50_000, device_memory=ledger, guide_batch=1)
        self.assertEqual(ledger.plan["guide_batch"], 1)
        self.assertEqual(ledger.live, 0)

    def test_the_other_schemes_can_be_charged_to_a_ledger_too(self):
        rng = random.Random(131)
        genome = {"c": rnd(rng, 40_000)}
        guides = [("g", SPACER)]
        for scheme in ("compact", "multi"):
            with self.assertRaises(f.DeviceOutOfMemory, msg=scheme):                   # one chunk = the whole genome
                f.gpu_search(genome, guides, CFG, 1_000_000, "emulated", scheme=scheme, device_memory=f.DeviceMemory(10_000))
            ledger = f.DeviceMemory(10_000)
            f.gpu_search(genome, guides, CFG, 3_000, "emulated", scheme=scheme, device_memory=ledger)    # smaller chunks fit
            self.assertGreater(ledger.peak, 0)
            self.assertLessEqual(ledger.peak, 10_000)


class Memtest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.opts = f.memtest_options(out_dir=cls._td.name)
        cls.result = f.run_memtest(cls.opts)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_the_proof_run_succeeds(self):
        r = self.result["report"]
        self.assertTrue(self.result["ok"])
        self.assertEqual([s["status"] for s in r["stages"]], ["ok"] * 4)
        self.assertEqual([s["name"] for s in r["stages"]], ["naive", "streamed", "verify", "report"])
        self.assertIn("SIMULATED DEVICE", r["verdict"])
        self.assertIn("not a physical GPU test", r["verdict"])

    def test_the_dataset_really_is_larger_than_the_device(self):
        r = self.result["report"]
        self.assertEqual(r["dataset"]["bases"], 1_200_000)
        self.assertAlmostEqual(r["dataset"]["times_device_memory"], 4.0)
        self.assertGreater(r["dataset"]["bases"], r["device"]["capacity_bytes"])
        self.assertTrue(r["naive"]["out_of_memory"])
        self.assertIn("device out of memory", r["naive"]["message"])

    def test_the_streamed_run_stayed_inside_the_budget_and_the_card(self):
        s, d = self.result["report"]["streamed"], self.result["report"]["device"]
        self.assertLessEqual(s["memory"]["peak_bytes"], d["budget_bytes"])
        self.assertLessEqual(d["budget_bytes"], d["capacity_bytes"])
        self.assertEqual(s["memory"]["live_bytes"], 0)
        self.assertEqual(s["memory"]["retries"], 0)
        self.assertGreater(s["transfers"]["launches"], 1)
        self.assertGreater(s["hits"], 50)

    def test_every_check_passed(self):
        checks = self.result["report"]["verification"]
        self.assertEqual(len(checks), 6)
        self.assertTrue(all(c["ok"] for c in checks))
        self.assertTrue(any("planted sites found" in c["check"] for c in checks))
        self.assertTrue(any("pure-Python baseline" in c["check"] for c in checks))
        self.assertTrue(any("does run out of memory" in c["check"] for c in checks))

    def test_report_files(self):
        jp, mp = self.result["files"]
        with open(jp) as fh:
            rep = json.load(fh)
        self.assertEqual(rep["verdict"], self.result["report"]["verdict"])
        self.assertEqual([s["name"] for s in rep["stages"]], ["naive", "streamed", "verify", "report"])
        with open(mp) as fh:
            md = fh.read()
        md.encode("ascii")
        for part in ("# GeneWeaver device-memory proof", "## Dataset vs device", "## Streamed search", "## Verification", "simulated"):
            self.assertIn(part, md)

    def test_text_summary(self):
        text = f.format_memtest(self.result)
        for part in ("verdict     : PROVEN FOR A SIMULATED DEVICE", "4.0x the device memory", "peak memory :", "[ok]", "note: The device here is a software ledger"):
            self.assertIn(part, text)


class MemtestFailures(unittest.TestCase):
    def opts(self, td, **kw):
        values = dict(out_dir=td, device_memory=120_000, oversubscribe=3.0, n_guides=4)
        values.update(kw)
        return f.memtest_options(**values)

    def test_bad_options_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            for kw in (dict(oversubscribe=1.0), dict(oversubscribe=0.5), dict(memory_fraction=0), dict(memory_fraction=1.5),
                       dict(n_guides=0), dict(config="C4")):
                with self.assertRaises(ValueError, msg=str(kw)):
                    f.run_memtest(self.opts(td, **kw))
            with self.assertRaises(ValueError):
                f.memtest_options(colour="red")
            with self.assertRaises(ValueError):
                f.run_memtest(f.memtest_options(out_dir=td, device_memory=None))      # an emulated card needs a size

    def test_a_card_too_small_for_the_plan_is_reported_not_crashed(self):
        with tempfile.TemporaryDirectory() as td:
            res = f.run_memtest(f.memtest_options(out_dir=td, device_memory=900, oversubscribe=3.0, n_guides=2))
            r = res["report"]
            self.assertFalse(res["ok"])
            self.assertEqual(r["verdict"], "NOT PROVEN")
            self.assertEqual([s["status"] for s in r["stages"]], ["ok", "failed", "skipped", "skipped"])
            self.assertIn("too small", r["stages"][1]["detail"])
            self.assertTrue(os.path.exists(res["files"][0]))                           # the report explains the failure

    def test_a_dataset_that_fits_proves_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            real = f.DeviceSession.alloc
            fits = lambda self, shape, dtype: np.zeros(1, np.uint8) if shape == (360_000,) else real(self, shape, dtype)
            with mock.patch.object(f.DeviceSession, "alloc", fits):
                res = f.run_memtest(self.opts(td))
            self.assertFalse(res["ok"])
            self.assertIn("proves nothing", res["report"]["stages"][0]["detail"])
            self.assertEqual(res["report"]["verdict"], "NOT PROVEN")

    def test_wrong_hits_fail_verification(self):
        with tempfile.TemporaryDirectory() as td:
            real = f.gpu_search
            with mock.patch.object(f, "gpu_search", lambda *a, **k: real(*a, **k)[:-1]):
                res = f.run_memtest(self.opts(td))
            self.assertFalse(res["ok"])
            self.assertEqual([s["status"] for s in res["report"]["stages"]], ["ok", "ok", "failed", "skipped"])
            self.assertIn("planted sites found", res["report"]["stages"][2]["detail"])

    def test_the_naive_demonstration_and_the_baseline_check_are_optional(self):
        with tempfile.TemporaryDirectory() as td:
            res = f.run_memtest(self.opts(td, show_naive=False, verify_limit=0))
            self.assertTrue(res["ok"])
            checks = [c["check"] for c in res["report"]["verification"]]
            self.assertIn("skipped", res["report"]["stages"][0]["detail"])
            self.assertFalse(any("run out of memory" in c for c in checks))
            self.assertFalse(any("pure-Python baseline" in c for c in checks))
            self.assertEqual(len(checks), 4)

    def test_a_real_gpu_is_described_as_one(self):
        with tempfile.TemporaryDirectory() as td:
            fake = mock.Mock()
            fake.current_context.return_value.get_memory_info.return_value = (150_000, 200_000)
            real = f.gpu_search
            with mock.patch.object(f, "gpu_backend", lambda requested="auto": "gpu" if requested == "gpu" else "emulated"), \
                    mock.patch.object(f, "cuda", fake), mock.patch.object(f, "HAVE_NUMBA", True), \
                    mock.patch.object(f.DeviceSession, "alloc", lambda self, shape, dtype: (_ for _ in ()).throw(f.DeviceOutOfMemory(shape[0], 0, 0))), \
                    mock.patch.object(f, "gpu_search", lambda g, gd, c, ch, be, *a, **k: real(g, gd, c, ch, "emulated", *a, **k)):
                res = f.run_memtest(f.memtest_options(out_dir=td, backend="gpu", oversubscribe=2.0, n_guides=3))
            r = res["report"]
            self.assertEqual(r["device"]["capacity_bytes"], 150_000)                   # the card's free memory, as CUDA reports it
            self.assertFalse(r["device"]["simulated"])
            self.assertEqual(r["device"]["total_bytes"], 200_000)


class CommandLine(unittest.TestCase):
    def test_plain_run(self):
        with tempfile.TemporaryDirectory() as td:
            rc, text = capture(f.main, ["memtest", "--plain", "--device-memory", "100000", "--oversubscribe", "3", "--n-guides", "4", "--out-dir", td])
            self.assertEqual(rc, 0, text)
            self.assertNotIn("\x1b", text)
            for i, name in enumerate(f.MEMTEST_STAGES, 1):
                self.assertRegex(text, rf"\[{i}/4\] {name}\s+done")
            self.assertIn("verdict     : PROVEN FOR A SIMULATED DEVICE", text)
            for n in ("memtest_report.json", "memtest_report.md"):
                self.assertTrue(os.path.exists(os.path.join(td, n)))

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            base = ["memtest", "--plain", "--out-dir", td, "--n-guides", "2"]
            self.assertEqual(capture(f.main, base + ["--oversubscribe", "0.5"])[0], 2)
            self.assertEqual(capture(f.main, base + ["--oversubscribe", "1"])[0], 2)
            self.assertEqual(capture(f.main, base + ["--config", "C4"])[0], 2)
            with mock.patch.object(f, "HAVE_NUMBA", False):
                self.assertEqual(capture(f.main, base + ["--backend", "gpu"])[0], 2)
            rc, text = capture(f.main, base + ["--device-memory", "900"])
            self.assertEqual(rc, 1)                                                     # ran, but could not be proven
            self.assertIn("verdict     : NOT PROVEN", text)

    def test_live_dashboard(self):
        with tempfile.TemporaryDirectory() as td:
            tty = FakeTTY()
            with contextlib.redirect_stdout(tty):
                rc = f.main(["memtest", "--device-memory", "100000", "--oversubscribe", "3", "--n-guides", "3", "--out-dir", td])
            self.assertEqual(rc, 0)
            from test_day9 import replay
            rows = [l for l in replay(tty.getvalue()) if re.match(r"\s+\d\s+\w+\s+\[", l)]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all("done" in l and "100%" in l for l in rows), rows)
            self.assertIn("peak", tty.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)