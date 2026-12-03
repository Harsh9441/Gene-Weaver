"""Day 13: distribute genome tiles over Dask-CUDA workers and verify exact hits."""
from __future__ import annotations

import heapq
import hashlib
import json
import math
import os
import time

import fasta


TARGET_DASK_TILES = 256


def _default_chunk_size(genome_bp):
    return max(
        fasta.auto_chunk_size(genome_bp),
        math.ceil(genome_bp / TARGET_DASK_TILES),
    )


def plan_balanced_chunks(genome, chunk_size, overlap, workers, guide_count):
    """Assign every overlapped tile once, using greedy least-loaded worker placement."""
    workers = tuple(workers)
    if not workers:
        raise ValueError("at least one Dask worker is required")
    if chunk_size is None or chunk_size < 1:
        raise ValueError("chunk size must be positive")
    if overlap is None or overlap < 0:
        raise ValueError("overlap must be non-negative")
    if guide_count is None or guide_count < 0:
        raise ValueError("guide count must be non-negative")
    if not isinstance(genome, dict):
        raise ValueError("genome must be a chromosome mapping")
    total_bp = sum(map(len, genome.values()))
    if total_bp > 1:
        chunk_size = min(chunk_size, max(1, math.ceil(total_bp / len(workers))))

    chunks = []
    for chrom, seq in genome.items():
        for own_start, own_end, read_start, read_end in fasta.plan_chunks(
            len(seq), chunk_size, overlap
        ):
            weight = (read_end - read_start) * max(1, guide_count)
            chunks.append((weight, chrom, seq, own_start, own_end, read_start, read_end))

    loads = [0] * len(workers)
    heap = [(0, index) for index in range(len(workers))]
    heapq.heapify(heap)
    assignments = []
    for weight, chrom, seq, own_start, own_end, read_start, read_end in sorted(
        chunks, key=lambda row: -row[0]
    ):
        load, worker_index = heapq.heappop(heap)
        assignments.append((
            workers[worker_index], chrom, seq, own_start, own_end,
            read_start, read_end, weight,
        ))
        load += weight
        loads[worker_index] = load
        heapq.heappush(heap, (load, worker_index))
    return assignments


def _search_owned_tile(chrom, tile, own_start, own_end, read_start,
                       guides, cfg, scheme, threads, hit_capacity, backend):
    local_hits = fasta.gpu_search(
        {chrom: tile}, guides, cfg, chunk_size=max(1, len(tile)),
        backend=backend, scheme=scheme, threads=threads, hit_capacity=hit_capacity,
    )
    return [
        fasta.Hit(
            hit.guide_id, chrom, read_start + hit.start, hit.strand,
            hit.mm, hit.db, hit.rb, hit.target,
        )
        for hit in local_hits
        if own_start <= read_start + hit.start < own_end
    ]


def distributed_gpu_search(genome, guides, cfg, client, workers=None, chunk_size=None,
                            scheme="multi", threads=128, hit_capacity=64,
                            backend="gpu"):
    """Search tiles on pinned Dask workers and merge their canonical hit records."""
    if not genome or not guides:
        return [], {"workers": [], "tile_count": 0, "loads": {}}
    if client is None:
        raise ValueError("a Dask client is required")
    if backend not in ("gpu", "emulated"):
        raise ValueError("backend must be gpu or emulated")
    if isinstance(cfg, str):
        cfg = fasta.CONFIGS[cfg]
    if cfg.get("db", 0) or cfg.get("rb", 0):
        raise ValueError("Day 13 supports mismatch-only configurations only")
    if backend == "gpu" and fasta.gpu_backend("gpu") != "gpu":
        raise RuntimeError("a working CUDA GPU is required for Day 13 GPU searches")
    if scheme not in fasta.SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(fasta.SCHEMES)}")
    if chunk_size is None:
        chunk_size = _default_chunk_size(sum(map(len, genome.values())))
    if chunk_size < 1:
        raise ValueError("chunk size must be positive")

    if workers is None:
        workers = sorted(client.scheduler_info()["workers"])
    workers = tuple(workers)
    if len(workers) < 2:
        raise ValueError("Day 13 needs at least two Dask GPU workers")

    overlap = fasta.required_overlap(cfg, max(len(seq) for _, seq in guides))
    assignments = plan_balanced_chunks(
        genome, chunk_size, overlap, workers, len(guides)
    )
    if len({assignment[0] for assignment in assignments}) < 2:
        raise ValueError("the dataset produced fewer than two GPU tiles")

    futures = []
    loads = {worker: 0 for worker in workers}
    for worker, chrom, seq, own_start, own_end, read_start, read_end, weight in assignments:
        future = client.submit(
            _search_owned_tile, chrom, seq[read_start:read_end],
            own_start, own_end, read_start,
            guides, cfg, scheme, threads, hit_capacity, backend,
            workers=[worker], allow_other_workers=False, pure=False,
        )
        futures.append(future)
        loads[worker] += weight
    merged_hits = fasta.normalize(
        hit for future in futures for hit in future.result()
    )
    return merged_hits, {
        "workers": list(workers),
        "tile_count": len(assignments),
        "loads": loads,
    }


def _worker_gpu_info():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device_id = fasta.cuda.current_context().device.id
    return {"visible_device": visible, "device_id": int(device_id)}


def _hit_digest(hits):
    digest = hashlib.sha256()
    for hit in fasta.normalize(hits):
        digest.update(json.dumps(hit.__dict__, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _validate_gpu_workers(client, workers):
    if len(workers) < 2:
        raise RuntimeError("Dask-CUDA must start at least two workers")
    infos = client.run(_worker_gpu_info, workers=list(workers))
    if len(infos) < 2:
        raise RuntimeError("could not inspect two GPU workers")
    if not all(info["device_id"] >= 0 for info in infos.values()):
        raise RuntimeError("one or more Dask workers could not initialize CUDA")
    visible_devices = [info["visible_device"] for info in infos.values()]
    physical_devices = [int(info["device_id"]) for info in infos.values()]
    if len(set(physical_devices)) != len(physical_devices):
        raise RuntimeError("Dask workers are not isolated to distinct CUDA devices")
    if all(visible_devices) and len(set(visible_devices)) != len(visible_devices):
        raise RuntimeError("Dask workers are not isolated to distinct CUDA devices")
    return infos


def compare_two_gpus(genome, guides, cfg, devices=("0", "1"), chunk_size=None,
                     scheme="multi", threads=128, hit_capacity=64, out_path=None,
                     cluster_factory=None, client_factory=None):
    """Compare one-GPU and two-GPU output. Creates and closes a local Dask-CUDA cluster."""
    devices = tuple(str(device).strip() for device in devices)
    if len(devices) != 2 or len(set(devices)) != 2 or not all(devices):
        raise ValueError("exactly two distinct GPU device ids are required")
    if isinstance(cfg, str):
        cfg = fasta.CONFIGS[cfg]
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk size must be positive")
    if cfg.get("db", 0) or cfg.get("rb", 0):
        raise ValueError("Day 13 supports mismatch-only configurations only")
    if fasta.gpu_backend("gpu") != "gpu":
        raise RuntimeError("Day 13 requires two working CUDA GPUs")

    if cluster_factory is None:
        try:
            from dask_cuda import LocalCUDACluster
        except ImportError as exc:
            raise RuntimeError(
                "Day 13 requires Dask Distributed and Dask-CUDA; install them in a "
                "CUDA-compatible Linux/WSL environment"
            ) from exc
        cluster_factory = LocalCUDACluster
    if client_factory is None:
        try:
            from distributed import Client
        except ImportError as exc:
            raise RuntimeError(
                "Day 13 requires Dask Distributed; install dask[distributed]"
            ) from exc
        client_factory = Client

    effective_chunk_size = chunk_size or _default_chunk_size(
        sum(map(len, genome.values()))
    )
    single_hits = fasta.normalize(fasta.gpu_search(
        genome, guides, cfg, chunk_size=effective_chunk_size, backend="gpu",
        scheme=scheme, threads=threads, hit_capacity=hit_capacity,
    ))
    cluster = cluster_factory(
        CUDA_VISIBLE_DEVICES=",".join(devices),
        n_workers=2,
        threads_per_worker=1,
        device_memory_limit="60%",
    )
    client = None
    try:
        client = client_factory(cluster)
        workers = sorted(client.scheduler_info()["workers"])
        if len(workers) != 2:
            raise RuntimeError(f"expected two Dask workers, found {len(workers)}")
        worker_devices = _validate_gpu_workers(client, workers)
        multi_hits, schedule = distributed_gpu_search(
            genome, guides, cfg, client, workers, effective_chunk_size, scheme,
            threads, hit_capacity, backend="gpu",
        )
        same = fasta.normalize(single_hits) == multi_hits
        report = {
            "backend": "dask-cuda",
            "devices": list(devices),
            "worker_devices": worker_devices,
            "chunk_size": effective_chunk_size,
            "single_gpu_hit_count": len(single_hits),
            "multi_gpu_hit_count": len(multi_hits),
            "single_gpu_sha256": _hit_digest(single_hits),
            "multi_gpu_sha256": _hit_digest(multi_hits),
            "identical": same,
            "schedule": schedule,
        }
        if out_path:
            parent = os.path.dirname(os.path.abspath(out_path))
            os.makedirs(parent, exist_ok=True)
            with open(out_path, "w") as stream:
                json.dump(report, stream, indent=2)
        return report
    finally:
        if client is not None:
            client.close()
        cluster.close()
