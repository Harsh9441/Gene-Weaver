"""Balance genome-search tiles across independent workers and verify their results."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import math
import os

import fasta


STRATEGIES = ("lpt", "round_robin", "contiguous")


@dataclass(frozen=True)
class Task:
    id: int
    chrom: str
    start: int
    end: int
    read_start: int
    read_end: int
    sequence: str
    cost: float


def estimate_cost(sequence, cfg, guide_count=1, mode="pam"):
    """Estimate work from tile length or the number of potential sequence candidates."""
    if mode not in ("pam", "length"):
        raise ValueError("mode must be 'pam' or 'length'")
    if not isinstance(sequence, str):
        raise ValueError("sequence must be a string")
    if not isinstance(guide_count, int) or guide_count < 1:
        raise ValueError("guide_count must be a positive integer")
    if mode == "length":
        return float(len(sequence))
    return float(sum(base in "ACGT" for base in sequence.upper()) * guide_count)


def make_tasks(genome, guides, cfg, chunk_size):
    if not isinstance(genome, dict):
        raise ValueError("genome must be a chromosome mapping")
    if not guides:
        raise ValueError("at least one guide is required")
    if chunk_size is None or chunk_size < 1:
        raise ValueError("chunk size must be positive")
    if isinstance(cfg, str):
        try:
            cfg = fasta.CONFIGS[cfg]
        except KeyError as exc:
            raise ValueError(f"unknown configuration {cfg!r}") from exc

    overlap = fasta.required_overlap(cfg, max(len(sequence) for _, sequence in guides))
    tasks = []
    for chrom, sequence in genome.items():
        for start, end, read_start, read_end in fasta.plan_chunks(
            len(sequence), chunk_size, overlap
        ):
            tile = sequence[read_start:read_end]
            tasks.append(Task(
                len(tasks), chrom, start, end, read_start, read_end, tile,
                estimate_cost(tile, cfg, len(guides)),
            ))
    return tasks


def _validate_speeds(n_devices, speeds):
    if speeds is None:
        return [1.0] * n_devices
    if len(speeds) != n_devices:
        raise ValueError("one speed is required for each device")
    normalized = [float(speed) for speed in speeds]
    if any(not math.isfinite(speed) or speed <= 0 for speed in normalized):
        raise ValueError("device speeds must be finite and positive")
    return normalized


def balance(tasks, n_devices, strategy="lpt", speeds=None):
    if not isinstance(n_devices, int) or n_devices < 1:
        raise ValueError("device count must be positive")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    speeds = _validate_speeds(n_devices, speeds)
    assignments = [[] for _ in range(n_devices)]

    if strategy == "round_robin":
        for index, task in enumerate(tasks):
            assignments[index % n_devices].append(task)
    elif strategy == "contiguous":
        quotient, remainder = divmod(len(tasks), n_devices)
        cursor = 0
        for index in range(n_devices):
            count = quotient + (1 if index < remainder else 0)
            assignments[index].extend(tasks[cursor:cursor + count])
            cursor += count
    else:
        loads = [0.0] * n_devices
        for task in sorted(tasks, key=lambda item: (-item.cost, item.id)):
            device = min(range(n_devices), key=lambda index: (loads[index] / speeds[index], index))
            assignments[device].append(task)
            loads[device] += task.cost
    return assignments


def balance_report(assignments, speeds=None):
    n_devices = len(assignments)
    speeds = _validate_speeds(n_devices, speeds)
    loads = [sum(task.cost for task in tasks) for tasks in assignments]
    times = [load / speed for load, speed in zip(loads, speeds)]
    positive = [duration for duration in times if duration > 0]
    imbalance = max(times) / min(positive) if positive else 1.0
    return {"loads": loads, "times": times, "imbalance": imbalance}


def validate_assignment(tasks, assignments, chromosome_lengths):
    errors = []
    expected = {task.id for task in tasks}
    assigned = [task for device_tasks in assignments for task in device_tasks]
    assigned_ids = [task.id for task in assigned]
    if len(assigned_ids) != len(set(assigned_ids)):
        errors.append("a task is assigned more than once")
    if set(assigned_ids) - expected:
        errors.append("assignment contains an unknown task")
    if expected - set(assigned_ids):
        errors.append("assignment is missing one or more tasks")

    by_chrom = {}
    for task in assigned:
        length = chromosome_lengths.get(task.chrom)
        if length is None:
            errors.append(f"unknown chromosome {task.chrom!r}")
            continue
        if not (0 <= task.start <= task.end <= length):
            errors.append(f"invalid owned range for task {task.id}")
        if not (0 <= task.read_start <= task.start <= task.end <= task.read_end <= length):
            errors.append(f"invalid read range for task {task.id}")
        by_chrom.setdefault(task.chrom, []).append((task.start, task.end))

    for chrom, length in chromosome_lengths.items():
        ranges = sorted(by_chrom.get(chrom, []))
        cursor = 0
        for start, end in ranges:
            if start > cursor:
                errors.append(f"gap in {chrom} at {cursor}-{start}")
            elif start < cursor:
                errors.append(f"overlap in {chrom} at {start}-{cursor}")
            cursor = max(cursor, end)
        if cursor < length:
            errors.append(f"gap in {chrom} at {cursor}-{length}")
        elif cursor > length:
            errors.append(f"owned range exceeds {chrom}")
    return errors


def _search_task(task, guides, cfg, kernel):
    search = kernel or fasta.oracle_search
    local_hits = search({task.chrom: task.sequence}, guides, cfg)
    hits = []
    for hit in local_hits:
        start = task.read_start + hit.start
        if task.start <= start < task.end:
            hits.append(fasta.Hit(
                hit.guide_id, task.chrom, start, hit.strand, hit.mm,
                hit.db, hit.rb, hit.target,
            ))
    return hits


def _run_device(tasks, guides, cfg, device, kernel=None):
    hits = []
    for task in tasks:
        hits.extend(_search_task(task, guides, cfg, kernel))
    return {
        "device": device,
        "pid": os.getpid(),
        "task_count": len(tasks),
        "hits": fasta.normalize(hits),
    }


def _dask_devices(assignments, guides, cfg):
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError as exc:
        raise RuntimeError("Dask executor requires dask distributed; install with `pip install dask distributed`") from exc

    with LocalCluster(n_workers=len(assignments), threads_per_worker=1) as cluster:
        with Client(cluster) as client:
            workers = client.scheduler_info().get("workers", {})
            by_device = {}
            for address, info in workers.items():
                try:
                    device = int(info.get("name"))
                except (TypeError, ValueError):
                    continue
                if 0 <= device < len(assignments):
                    by_device[device] = address
            if set(by_device) != set(range(len(assignments))):
                raise RuntimeError("Dask worker names must identify every device from 0 to n-1")

            futures = []
            for device, tasks in enumerate(assignments):
                futures.append(client.submit(
                    _run_device, tasks, guides, cfg, device, None,
                    workers=[by_device[device]], allow_other_workers=False, pure=False,
                ))
            return client.gather(futures)


def run_devices(assignments, guides, cfg, executor="serial", kernel=None):
    if executor == "dask":
        if kernel is not None:
            raise ValueError("custom search kernels are not supported by the Dask executor")
        return _dask_devices(assignments, guides, cfg)
    if executor not in ("serial", "threads", "processes"):
        raise ValueError("executor must be serial, threads, processes, or dask")

    args = [
        (tasks, guides, cfg, device, kernel)
        for device, tasks in enumerate(assignments)
    ]
    if executor == "serial" or len(args) < 2:
        return [_run_device(*item) for item in args]
    pool_type = ThreadPoolExecutor if executor == "threads" else ProcessPoolExecutor
    with pool_type(max_workers=len(args)) as pool:
        futures = [pool.submit(_run_device, *item) for item in args]
        return [future.result() for future in futures]


def combine(results):
    raw_hits = [hit for result in results for hit in result.get("hits", [])]
    hits = fasta.normalize(raw_hits)
    return hits, {"reported": len(raw_hits), "combined": len(hits), "duplicates": len(raw_hits) - len(hits)}


def run_pipeline(genome, guides, cfg, chunk_size=100_000, n_devices=2,
                 executor="serial", strategy="lpt", speeds=None, kernel=None):
    if isinstance(cfg, str):
        try:
            cfg = fasta.CONFIGS[cfg]
        except KeyError as exc:
            raise ValueError(f"unknown configuration {cfg!r}") from exc
    tasks = make_tasks(genome, guides, cfg, chunk_size)
    assignments = balance(tasks, n_devices, strategy, speeds)
    results = run_devices(assignments, guides, cfg, executor, kernel)
    hits, combine_report = combine(results)
    return {
        "results": results,
        "hits": hits,
        "combine": combine_report,
        "assignments": assignments,
        "balance": balance_report(assignments, speeds),
    }


def verify_multi_vs_single(genome, guides, cfg, chunk_size=100_000, n_devices=2,
                           strategy="lpt", executor="serial", speeds=None,
                           kernel=None, multi=None):
    if isinstance(cfg, str):
        try:
            cfg = fasta.CONFIGS[cfg]
        except KeyError as exc:
            raise ValueError(f"unknown configuration {cfg!r}") from exc
    host_hits = fasta.normalize(fasta.oracle_search(genome, guides, cfg))
    single_hits = fasta.normalize(fasta.packed_search(genome, guides, cfg)) if not (
        cfg.get("db", 0) or cfg.get("rb", 0)
    ) else host_hits
    tasks = make_tasks(genome, guides, cfg, chunk_size)
    if multi is None:
        multi = run_pipeline(
            genome, guides, cfg, chunk_size, n_devices, executor,
            strategy, speeds, kernel,
        )
    lengths = {chrom: len(sequence) for chrom, sequence in genome.items()}
    assignment_errors = validate_assignment(tasks, multi["assignments"], lengths)
    combined_matches = fasta.normalize(multi["hits"]) == single_hits
    checks = [
        ("single-device hits match the host oracle", single_hits == host_hits,
         f"{len(single_hits)} single-device hits; {len(host_hits)} host hits"),
        ("device assignments cover each chromosome exactly once", not assignment_errors,
         "; ".join(assignment_errors) if assignment_errors else "all owned ranges are covered"),
        ("combined hits identical to the single-device run", combined_matches,
         f"{len(multi['hits'])} combined hits; {len(single_hits)} single-device hits"),
        ("no device hits were reported more than once", multi["combine"]["duplicates"] == 0,
         f"{multi['combine']['duplicates']} duplicate hits"),
    ]
    return {
        "ok": all(passed for _, passed, _ in checks),
        "checks": checks,
        "host": host_hits,
        "single": single_hits,
        "multi": multi,
    }


def _positive_chrom_names(value):
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("at least one chromosome name is required")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description="Balance and verify parallel genome-search tiles.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run a deterministic multi-worker verification")
    demo.add_argument("--gpus", type=int, default=2, help="number of logical devices")
    demo.add_argument("--chroms", type=_positive_chrom_names, default=["chrS"])
    demo.add_argument("--scale", type=float, default=0.001)
    demo.add_argument("--chunk-size", type=int, default=100_000)
    demo.add_argument("--executor", choices=("serial", "threads", "processes", "dask"), default="serial")
    demo.add_argument("--compare-strategies", action="store_true")
    args = parser.parse_args(argv)

    if args.command != "demo":
        return 2
    if args.gpus < 1 or args.chunk_size < 1 or not math.isfinite(args.scale) or args.scale <= 0:
        print("ERROR: gpus, chunk size, and scale must be positive")
        return 2

    guide = "GACGTCTAGCATCGATCGAA"
    guides = [("g0", guide)]
    total_length = max(3000, int(args.scale * 10_000_000))
    chrom_length = max(1000, total_length // len(args.chroms))
    genome = {}
    for index, chrom in enumerate(args.chroms):
        sequence, _truth = fasta.synthetic_dataset(
            chrom_length, guides, seed=fasta.SEED + index
        )
        genome[chrom] = "".join(sequence)

    try:
        report = verify_multi_vs_single(
            genome, guides, "C2", args.chunk_size, args.gpus, executor=args.executor
        )
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2

    print(f"devices      : {args.gpus}")
    print(f"executor     : {args.executor}")
    print(f"imbalance    : {report['multi']['balance']['imbalance']:.3f}")
    if args.compare_strategies:
        tasks = make_tasks(genome, guides, fasta.CONFIGS["C2"], args.chunk_size)
        for strategy in STRATEGIES:
            result = balance_report(balance(tasks, args.gpus, strategy))
            print(f"{strategy:12}: imbalance {result['imbalance']:.3f}")
    for name, passed, details in report["checks"]:
        print(f"[{'ok' if passed else 'FAIL'}] {name}: {details}")
    if report["ok"]:
        print("MULTI-DEVICE CHECK PASSED")
        return 0
    print("MULTI-DEVICE CHECK FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
