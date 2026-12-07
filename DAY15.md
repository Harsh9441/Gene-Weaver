# Day 15: shared-memory guide cache

The `shared` search scheme caches packed guide words once per CUDA block in a
fixed 1,024-word shared-memory array. Threads synchronize after loading the
cache, then reuse those words while checking candidate sites on both strands.
This reduces repeated guide-word reads from global memory. The cache uses
8 KiB per block; a guide batch cannot exceed 1,024 words.

With `--scheme shared`, guides are automatically split into cache-sized batches
when no `--guide-batch` is specified. An explicit batch size may be used for
tuning, but cannot exceed the cache capacity. Results remain the same as the
multi scheme and CPU oracle.

## Benchmark

Compare the shared-memory kernel with the global-memory `multi` kernel using
the same dataset, guide counts, seed, thread count, and run count:

```shell
python fasta.py benchmark --backend gpu --scheme multi --sizes 20000,100000,1000000 --guide-counts 10,50 --runs 5 --warmup 2 --seed 15 --out-dir results/day15_multi
python fasta.py benchmark --backend gpu --scheme shared --sizes 20000,100000,1000000 --guide-counts 10,50 --runs 5 --warmup 2 --seed 15 --out-dir results/day15_shared
```

Each report records correctness, median GPU time, throughput, and transfer
statistics. Compare `gpu.median_s` for corresponding points; do not treat an
emulated run as a GPU performance measurement. Record the GPU model and CUDA
runtime alongside the reports because shared-memory performance is
hardware-dependent.
