"""Day 13: balance Dask tiles and verify an exact distributed hit merge."""
import random
import unittest

import fasta as f
import day13_dask as d13


class ImmediateFuture:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class ImmediateClient:
    def __init__(self):
        self.submissions = []
        self.payload_lengths = []

    def scheduler_info(self):
        return {"workers": {"gpu-0": {}, "gpu-1": {}}}

    def submit(self, fn, *args, workers, **kwargs):
        self.submissions.append(workers[0])
        self.payload_lengths.append(len(args[1]))
        kwargs.pop("allow_other_workers")
        kwargs.pop("pure")
        return ImmediateFuture(fn(*args, **kwargs))


class DaskChunking(unittest.TestCase):
    def setUp(self):
        rng = random.Random(12)
        sequence = [rng.choice("ACGT") for _ in range(24_000)]
        _, self.guides = f.bench_inputs(20_000, 1, seed=13)
        spacer = self.guides[0][1]
        for start, site in (
            (3_994, spacer + "AGG"),
            (12_005, f.revcomp(spacer + "TGG")),
        ):
            sequence[start:start + len(site)] = site
        self.genome = {"chr1": "".join(sequence)}
        self.cfg = dict(f.CONFIGS["C2"], mm=0)

    def test_schedule_covers_the_genome_and_uses_both_workers(self):
        assignments = d13.plan_balanced_chunks(
            self.genome, 4_000, f.required_overlap(self.cfg), ("gpu-0", "gpu-1"),
            len(self.guides),
        )
        self.assertEqual({row[0] for row in assignments}, {"gpu-0", "gpu-1"})
        self.assertEqual(sum(row[4] - row[3] for row in assignments), 24_000)
        loads = {worker: sum(row[7] for row in assignments if row[0] == worker)
                 for worker in ("gpu-0", "gpu-1")}
        self.assertLessEqual(
            abs(loads["gpu-0"] - loads["gpu-1"]),
            max(row[7] for row in assignments),
        )

    def test_combined_two_worker_hits_equal_single_worker_hits(self):
        client = ImmediateClient()
        distributed, schedule = d13.distributed_gpu_search(
            self.genome, self.guides, self.cfg, client,
            workers=("gpu-0", "gpu-1"), chunk_size=4_000, backend="emulated",
        )
        single = f.gpu_search(
            self.genome, self.guides, self.cfg,
            chunk_size=4_000, backend="emulated", scheme="multi",
        )
        self.assertEqual(distributed, single)
        self.assertEqual(len(client.submissions), schedule["tile_count"])
        self.assertEqual(set(client.submissions), {"gpu-0", "gpu-1"})
        self.assertLess(max(client.payload_lengths), len(self.genome["chr1"]))
        self.assertTrue(any(hit.strand == "-" for hit in distributed))
        self.assertGreaterEqual(len(distributed), 2)

    def test_requires_two_workers_for_day13(self):
        client = ImmediateClient()
        with self.assertRaisesRegex(ValueError, "at least two"):
            d13.distributed_gpu_search(
                self.genome, self.guides, self.cfg, client,
                workers=("gpu-0",), backend="emulated",
            )

    def test_rejects_bulge_configuration(self):
        cfg = dict(f.CONFIGS["C4"])
        with self.assertRaisesRegex(ValueError, "mismatch-only"):
            d13.distributed_gpu_search(
                self.genome, self.guides, cfg, ImmediateClient(),
                workers=("gpu-0", "gpu-1"), backend="emulated",
            )

    def test_plan_rejects_invalid_tile_settings(self):
        with self.assertRaisesRegex(ValueError, "chunk size"):
            d13.plan_balanced_chunks(
                self.genome, 0, 20, ("gpu-0", "gpu-1"), len(self.guides),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
