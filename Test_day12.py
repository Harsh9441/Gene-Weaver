"""Day 12: prove searches stream a genome larger than the device-memory budget."""
import unittest
from unittest import mock

import fasta as f


class DeviceMemoryLimit(unittest.TestCase):
    def test_large_genome_is_processed_in_budgeted_tiles_without_losing_hits(self):
        memory_budget = 16 * 1024
        genome, guides = f.bench_inputs(32_000, 1)
        cfg = dict(f.CONFIGS["C2"], mm=0)
        real_session = f.DeviceSession
        sessions = []

        class LimitedDeviceSession(real_session):
            def __init__(self, backend):
                super().__init__(backend)
                self.allocated_bytes = 0
                sessions.append(self)

            def _reserve(self, size):
                if self.allocated_bytes + size > memory_budget:
                    raise MemoryError(
                        f"simulated device budget exceeded: "
                        f"{self.allocated_bytes + size} > {memory_budget}"
                    )
                self.allocated_bytes += size

            def put(self, host):
                self._reserve(f.np.asarray(host).nbytes)
                return super().put(host)

            def alloc(self, shape, dtype=f.np.uint8):
                size = f.np.dtype(dtype).itemsize
                for dimension in shape if isinstance(shape, tuple) else (shape,):
                    size *= dimension
                self._reserve(size)
                return super().alloc(shape, dtype)

        genome_bp = sum(map(len, genome.values()))
        self.assertGreater(genome_bp, memory_budget)

        with mock.patch.object(f, "DeviceSession", LimitedDeviceSession):
            with self.assertRaisesRegex(MemoryError, "simulated device budget exceeded"):
                f.gpu_search(
                    genome, guides, cfg, genome_bp, "emulated", scheme="multi",
                )

            sessions.clear()
            hits = f.gpu_search(
                genome, guides, cfg, genome_bp, "emulated", scheme="multi",
                memory_budget_bytes=memory_budget,
            )

        self.assertGreater(len(sessions), 1)
        self.assertTrue(all(session.allocated_bytes <= memory_budget for session in sessions))
        self.assertEqual(hits, f.oracle_search(genome, guides, cfg))

    def test_budget_too_small_for_one_tile_fails_clearly(self):
        genome, guides = f.bench_inputs(20_000, 1)
        with self.assertRaisesRegex(ValueError, "too small for one search tile"):
            f.gpu_search(
                genome, guides, f.CONFIGS["C2"], backend="emulated",
                scheme="multi", memory_budget_bytes=32,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
