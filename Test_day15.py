"""Day 15 tests: shared-memory guide caching and its bounded batches."""
import unittest

import fasta as f


class SharedMemoryBatches(unittest.TestCase):
    def test_large_guide_sets_are_cached_in_bounded_batches(self):
        guide = "ACGTACGTACGTACGTACGT"
        guides = [(f"g{i:04d}", guide) for i in range(f.SHARED_CACHE_WORDS + 1)]
        genome = {"chr1": guide + "TGG"}
        expected = f.oracle_search(genome, guides, f.CONFIGS["C2"])

        stats = f.TransferStats()
        actual = f.gpu_search(
            genome, guides, f.CONFIGS["C2"], 100, "emulated",
            scheme="shared", stats=stats, hit_capacity=len(guides),
        )
        self.assertEqual(actual, expected)
        self.assertEqual(stats.launches, 2)

    def test_explicit_batches_work_and_cannot_exceed_the_cache(self):
        guide = "ACGTACGTACGTACGTACGT"
        guides = [(f"g{i:04d}", guide) for i in range(f.SHARED_CACHE_WORDS + 1)]
        genome = {"chr1": guide + "TGG"}
        expected = f.oracle_search(genome, guides, f.CONFIGS["C2"])

        stats = f.TransferStats()
        actual = f.gpu_search(
            genome, guides, f.CONFIGS["C2"], 100, "emulated",
            scheme="shared", guide_batch=300, stats=stats, hit_capacity=len(guides),
        )
        self.assertEqual(actual, expected)
        self.assertEqual(stats.launches, 4)

        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            f.gpu_search(
                genome, guides, f.CONFIGS["C2"], 100, "emulated",
                scheme="shared", guide_batch=f.SHARED_CACHE_WORDS + 1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
