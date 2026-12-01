# Day 13: two-GPU Dask verification

This command runs the same mismatch-only search once on a single GPU and then
as overlapped genome tiles on two Dask-CUDA workers. Tiles are assigned using a
greedy least-loaded schedule weighted by tile length and guide count. Worker
tasks are pinned to their assigned Dask worker; the merged canonical `Hit`
records are compared exactly with the single-GPU result. The JSON report stores
hit counts and SHA-256 digests rather than duplicating potentially large hit
lists.

The current search output contains mismatch and bulge counts; the project does
not define a separate hit-scoring formula. Day 13 therefore compares the full
existing hit records and does not invent or alter a score.

## Environment

Dask-CUDA needs a supported Linux CUDA/RAPIDS environment; use Linux or WSL2
with two visible NVIDIA GPUs. Install Dask Distributed from the optional
requirements file:

```shell
python -m pip install -r requirements-day13.txt
```

Install `dask-cuda` using the RAPIDS installation instructions matching the
machine's CUDA driver/runtime. The project does not install or select a RAPIDS
or CUDA version automatically.

## Run

From the project directory:

```shell
python fasta.py dask-compare --genome path/to/genome.fa --guides path/to/guides.tsv --devices 0,1
```

Omit `--guides` to generate guides from the genome. Set `--chunk-size` to
control the owned bases per tile, `--scheme` to select the existing GPU
transfer/search scheme, and `--out` to change the JSON report path. Exit code
0 means the single-GPU and merged two-GPU `Hit` lists are identical; exit code
1 means they differ; setup or runtime failures return 2.
