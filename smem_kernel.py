"""GeneWeaver Day 15: a shared-memory kernel, designed, built and benchmarked.

    python smem_kernel.py design                  # tile size vs shared memory, barriers and global reads
    python smem_kernel.py verify                  # both kernels equal the Day 5 CPU search on a mock genome
    python smem_kernel.py traffic                 # exact global-memory traffic of the two kernels (emulated)
    python smem_kernel.py bench                   # REAL GPU timing (needs numba + an NVIDIA GPU); exit 3 if none

THE PROBLEM
  After PAM sites are found, every candidate site (a packed spacer) is compared with every guide: mismatches =
  popcount(fold(site XOR guide)). S sites x G guides pairs. Each pair is trivial arithmetic, so the kernel is limited by
  how often it reads the guide words from global memory.

THE DESIGN
  global kernel : one thread per site loops over ALL guides, reading guides[g] from global memory on every step.
                  Every thread reads every guide word: S x G global reads.
  shared kernel : one thread per site as well, but the guides are processed in TILES.
                    1. the threads of a block cooperatively copy one tile of guide words into shared memory
                       (consecutive threads read consecutive words: coalesced), once per block, not once per thread
                    2. cuda.syncthreads()  - the tile must be complete before anyone reads it
                    3. every thread compares its site with the tile, reading shared memory
                    4. cuda.syncthreads()  - nobody may overwrite the tile while a slower thread still reads it
                  Global guide reads fall to (blocks x G), about a factor `block` fewer.
  Rules the code follows:
    * every thread of a block reaches both barriers, including threads past the end of the data (no early return);
    * the tile is bounded by the shared-memory budget (48 KiB by default = 6144 words), so any number of guides runs in
      passes of at most one tile ("batches"); asking for a bigger tile is an error, not silent corruption;
    * words are int64 and guides at most 30 bases (60 bits): no unsigned/signed mixing, and a hand-written (SWAR)
      popcount that needs no hardware instruction;
    * hits go to a buffer through an atomic counter; the counter keeps counting past the buffer so the host can see the
      overflow and re-run with a bigger buffer, so no hit is ever dropped silently (Rules s9).
    * N bases and IUPAC guides do not fit 2 bits: those pairs are handled on the host, exactly like the Day 5 baseline.

WHAT IS VERIFIED HERE, AND WHAT IS NOT
  * The kernels are written once and run unchanged in two places: Numba CUDA (real GPU) and a small built-in CUDA
    EMULATOR (real threads, a real barrier, shared arrays, atomics). The emulator checks the algorithm: results equal the
    CPU search, barriers are matched, shared memory stays within budget, indexes stay in range. It also counts every
    memory access, which gives EXACT traffic numbers (`traffic`).
  * The emulator cannot tell you how fast anything is. Timing needs a real GPU: `bench` does that (warm-up, 5 timed
    runs, median and IQR, correctness checked first, as the Rules require). THE NUMBA PATH AND `bench` HAVE NOT BEEN
    RUN BY ME (no GPU or Numba in the sandbox this was written in); run them before quoting any speed.
"""
from __future__ import annotations

import argparse
import collections
import inspect
import random
import sys
import threading
import types

import numpy as np

import fasta as f

try:
    import numba as _numba
    from numba import cuda as _numba_cuda
    HAVE_NUMBA = True
except ImportError:
    _numba = _numba_cuda = None
    HAVE_NUMBA = False

MAX_GUIDE_LEN = 30                      # 2 bits per base in an int64 leaves room for 30 bases
WORD_BYTES = 8
DEFAULT_SHARED_BYTES = 48 * 1024        # the usual per-block shared-memory limit
DEFAULT_BLOCK = 128


def real_gpu():
    if not HAVE_NUMBA:
        return False
    try:
        return bool(_numba_cuda.is_available())
    except Exception:
        return False


def max_tile(shared_bytes=DEFAULT_SHARED_BYTES):
    """Most guide words one block can cache."""
    return shared_bytes // WORD_BYTES


# ====================================================================== a small CUDA emulator
class CudaDeadlock(RuntimeError):
    """Threads of one block did not all reach the same barrier (an early return before syncthreads)."""


class SharedMemoryExceeded(RuntimeError):
    """A block asked for more shared memory than the device allows (a launch failure on a real GPU)."""


class _Dim:
    def __init__(self, tl, key):
        self._tl, self._key = tl, key

    @property
    def x(self):
        return getattr(self._tl, self._key)


class _Counted:
    """An array that counts every scalar read and write and refuses out-of-range indexes (real CUDA does not wrap)."""

    def __init__(self, emu, array, name):
        self.a, self.name, self._emu = array, name, emu

    def _chk(self, i):
        if not isinstance(i, (int, np.integer)):
            raise TypeError(f"{self.name}: only scalar integer indexes are supported, got {i!r}")
        if i < 0 or i >= len(self.a):
            raise IndexError(f"{self.name}[{i}] is outside 0..{len(self.a) - 1}")

    def __getitem__(self, i):
        self._chk(i)
        self._emu._tl.counts[(self.name, "r")] += 1
        return int(self.a[i])

    def __setitem__(self, i, v):
        self._chk(i)
        self._emu._tl.counts[(self.name, "w")] += 1
        self.a[i] = v

    def __len__(self):
        return len(self.a)


class _Block:
    def __init__(self, n):
        self.barrier, self.shared, self.lock, self.bytes, self.exited = threading.Barrier(n), {}, threading.Lock(), 0, 0


class LaunchStats:
    def __init__(self, counts, blocks, threads, shared_bytes, barriers):
        self.counts, self.blocks, self.threads, self.shared_bytes, self.barriers = counts, blocks, threads, shared_bytes, barriers

    def reads(self, name):
        return self.counts.get((name, "r"), 0)

    def writes(self, name):
        return self.counts.get((name, "w"), 0)


class _EmuKernel:
    def __init__(self, emu, fn):
        self.emu, self.fn = emu, fn

    def __getitem__(self, cfg):
        grid, block = (cfg if isinstance(cfg, tuple) else (cfg, 1))
        grid = grid[0] if isinstance(grid, tuple) else grid
        block = block[0] if isinstance(block, tuple) else block
        return lambda *args: self.emu._launch(self.fn, int(grid), int(block), args)


class EmuCuda:
    """The part of numba.cuda the kernels use, run on Python threads: threadIdx, blockIdx, blockDim, grid(1),
    shared.array, syncthreads, atomic.add, jit. Every global/shared access is counted."""

    def __init__(self, shared_limit=DEFAULT_SHARED_BYTES, sync_timeout=5.0):
        self._tl = threading.local()
        self.shared_limit, self.sync_timeout, self.last = shared_limit, sync_timeout, None
        self.threadIdx, self.blockIdx = _Dim(self._tl, "tid"), _Dim(self._tl, "bid")
        self.blockDim, self.gridDim = _Dim(self._tl, "bdim"), _Dim(self._tl, "gdim")
        self.shared = types.SimpleNamespace(array=self._shared_array)
        self.atomic = types.SimpleNamespace(add=self._atomic_add)
        self._atomic_lock = threading.Lock()

    def jit(self, fn=None, device=False, **kw):
        if fn is None:
            return lambda g: self.jit(g, device)
        return fn if device else _EmuKernel(self, fn)

    def grid(self, ndim):
        return self._tl.bid * self._tl.bdim + self._tl.tid

    def syncthreads(self):
        self._tl.counts[("barrier", "w")] += 1
        blk = self._tl.block
        if blk.exited:                                           # a thread already left: it can never reach this barrier
            blk.barrier.abort()
            raise CudaDeadlock("syncthreads: a thread of this block returned before reaching this barrier "
                               "(an early return, or the barriers are not matched)")
        try:
            self._tl.block.barrier.wait(timeout=self.sync_timeout)
        except threading.BrokenBarrierError:
            raise CudaDeadlock("syncthreads: the threads of a block did not all reach the barrier "
                               "(a thread returned early, or the barriers are not matched)") from None

    def _shared_array(self, shape, dtype):
        key = sys._getframe(1).f_lineno                          # one array per call site per block, as in CUDA
        blk = self._tl.block
        with blk.lock:
            if key not in blk.shared:
                arr = np.zeros(shape, dtype=dtype)
                if blk.bytes + arr.nbytes > self.shared_limit:
                    raise SharedMemoryExceeded(f"block asks for {blk.bytes + arr.nbytes:,} B of shared memory, the limit is {self.shared_limit:,} B")
                blk.bytes += arr.nbytes
                blk.shared[key] = _Counted(self, arr, "shared")
            return blk.shared[key]

    def _atomic_add(self, arr, idx, val):
        with self._atomic_lock:
            old = int(arr.a[idx])
            arr.a[idx] = old + val
        self._tl.counts[(arr.name, "atomic")] += 1
        return old

    def _launch(self, fn, grid, block, args):
        names = list(inspect.signature(fn).parameters)
        wrapped = [_Counted(self, a, n) if isinstance(a, np.ndarray) else a for a, n in zip(args, names)]
        totals, lock, shared_bytes = collections.Counter(), threading.Lock(), 0
        for b in range(grid):
            blk, errors = _Block(block), []

            def run(tid, b=b, blk=blk, errors=errors):
                tl = self._tl
                tl.tid, tl.bid, tl.bdim, tl.gdim, tl.block, tl.counts = tid, b, block, grid, blk, collections.Counter()
                try:
                    fn(*wrapped)
                    with blk.lock:
                        blk.exited += 1
                        stuck = blk.barrier.n_waiting
                    if stuck:                                    # others wait at a barrier this thread skipped
                        blk.barrier.abort()
                        raise CudaDeadlock("syncthreads: a thread returned while others wait at a barrier it never reached")
                except BaseException as e:                       # noqa: BLE001 - re-raised below
                    errors.append(e)
                    blk.barrier.abort()
                finally:
                    with lock:
                        totals.update(tl.counts)

            threads = [threading.Thread(target=run, args=(t,)) for t in range(block)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                real = [e for e in errors if not isinstance(e, (threading.BrokenBarrierError, CudaDeadlock))]
                raise (real or [e for e in errors if isinstance(e, CudaDeadlock)] or errors)[0]
            shared_bytes = max(shared_bytes, blk.bytes)
        barriers = totals.get(("barrier", "w"), 0) // max(grid * block, 1)
        self.last = LaunchStats(dict(totals), grid, block, shared_bytes, barriers)


# ====================================================================== the kernels (one source, two back ends)
def make_kernels(cuda, i64, tile):
    """Build (global_kernel, shared_kernel) for a given cuda namespace (numba.cuda or EmuCuda) and tile size."""
    jit = cuda.jit

    @jit(device=True)
    def popc(x):                                   # SWAR popcount of a non-negative int64 below 2**62
        x = x - ((x >> 1) & 0x5555555555555555)
        x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
        x = x + (x >> 8)
        x = x + (x >> 16)
        x = x + (x >> 32)
        return x & 0x7F

    @jit
    def k_global(sites, guides, n_sites, n_guides, mask, max_mm, out_site, out_guide, out_d, counter, cap):
        i = cuda.grid(1)
        if i < n_sites:
            s = sites[i]
            for g in range(n_guides):
                x = s ^ guides[g]                                  # a global-memory read for every (site, guide) pair
                d = popc((x | (x >> 1)) & mask)
                if d <= max_mm:
                    k = cuda.atomic.add(counter, 0, 1)
                    if k < cap:
                        out_site[k] = i
                        out_guide[k] = g
                        out_d[k] = d

    @jit
    def k_shared(sites, guides, n_sites, n_guides, mask, max_mm, out_site, out_guide, out_d, counter, cap):
        cache = cuda.shared.array(tile, i64)
        tx = cuda.threadIdx.x
        i = cuda.grid(1)
        s = 0
        if i < n_sites:
            s = sites[i]
        for base in range(0, n_guides, tile):
            n = n_guides - base
            if n > tile:
                n = tile
            j = tx
            while j < n:                                           # cooperative, coalesced load of one tile
                cache[j] = guides[base + j]
                j += cuda.blockDim.x
            cuda.syncthreads()                                     # the tile is complete
            if i < n_sites:
                for j2 in range(n):
                    x = s ^ cache[j2]                              # a shared-memory read
                    d = popc((x | (x >> 1)) & mask)
                    if d <= max_mm:
                        k = cuda.atomic.add(counter, 0, 1)
                        if k < cap:
                            out_site[k] = i
                            out_guide[k] = base + j2
                            out_d[k] = d
            cuda.syncthreads()                                     # nobody still reads the tile: safe to overwrite it

    return k_global, k_shared


class EmuBackend:
    name, is_real = "emulated", False

    def __init__(self, shared_limit=DEFAULT_SHARED_BYTES, sync_timeout=5.0):
        self.cuda, self._kernels = EmuCuda(shared_limit, sync_timeout), {}

    def kernels(self, tile):
        if tile not in self._kernels:
            self._kernels[tile] = make_kernels(self.cuda, np.int64, tile)
        return self._kernels[tile]

    def run(self, kind, tile, sites, guides, mask, max_mm, cap, block):
        n_s, n_g = len(sites), len(guides)
        out = [np.zeros(max(cap, 1), np.int64), np.zeros(max(cap, 1), np.int64), np.zeros(max(cap, 1), np.int64)]
        counter = np.zeros(1, np.int32)
        if n_s == 0 or n_g == 0:
            return out[0][:0], out[1][:0], out[2][:0], 0, None
        kg, ks = self.kernels(tile)
        (kg if kind == "global" else ks)[-(-n_s // block), block](sites, guides, n_s, n_g, mask, max_mm, *out, counter, cap)
        n = min(int(counter[0]), cap)
        return out[0][:n], out[1][:n], out[2][:n], int(counter[0]), self.cuda.last


class NumbaBackend:
    """The same kernels on a real GPU. NOT RUN by me: no GPU in the sandbox this was written in."""
    name, is_real = "numba-cuda", True

    def __init__(self):
        if not real_gpu():
            raise RuntimeError("no CUDA GPU available (needs numba and an NVIDIA GPU with a working driver)")
        self._kernels = {}

    def kernels(self, tile):
        if tile not in self._kernels:
            self._kernels[tile] = make_kernels(_numba_cuda, _numba.int64, tile)
        return self._kernels[tile]

    def _device(self, sites, guides, cap):
        c = _numba_cuda
        return (c.to_device(sites), c.to_device(guides), c.device_array(max(cap, 1), np.int64), c.device_array(max(cap, 1), np.int64),
                c.device_array(max(cap, 1), np.int64), c.to_device(np.zeros(1, np.int32)))

    def run(self, kind, tile, sites, guides, mask, max_mm, cap, block):
        n_s, n_g = len(sites), len(guides)
        if n_s == 0 or n_g == 0:
            z = np.zeros(0, np.int64)
            return z, z, z, 0, None
        d_sites, d_guides, o1, o2, o3, d_cnt = self._device(sites, guides, cap)
        kg, ks = self.kernels(tile)
        (kg if kind == "global" else ks)[-(-n_s // block), block](d_sites, d_guides, n_s, n_g, mask, max_mm, o1, o2, o3, d_cnt, cap)
        _numba_cuda.synchronize()
        count = int(d_cnt.copy_to_host()[0])
        n = min(count, cap)
        return o1.copy_to_host()[:n], o2.copy_to_host()[:n], o3.copy_to_host()[:n], count, None

    def time(self, kind, tile, sites, guides, mask, max_mm, cap, block, runs=5, warmup=1):
        """Seconds per launch measured with CUDA events (counter reset outside the timed window)."""
        c = _numba_cuda
        d_sites, d_guides, o1, o2, o3, d_cnt = self._device(sites, guides, cap)
        kg, ks = self.kernels(tile)
        kern, grid, times, count = (kg if kind == "global" else ks), -(-len(sites) // block), [], 0
        zero = np.zeros(1, np.int32)
        for k in range(warmup + runs):
            d_cnt.copy_to_device(zero)
            a, b = c.event(timing=True), c.event(timing=True)
            a.record()
            kern[grid, block](d_sites, d_guides, len(sites), len(guides), mask, max_mm, o1, o2, o3, d_cnt, cap)
            b.record()
            b.synchronize()
            if k >= warmup:
                times.append(c.event_elapsed_time(a, b) / 1000.0)
        return times, int(d_cnt.copy_to_host()[0])


# ====================================================================== host side
def pair_mask(length):
    return int("01" * length, 2)


def run_pairs(backend, kind, sites, guides, length, max_mm, block=DEFAULT_BLOCK, tile=None, cap=1 << 12):
    """All (site, guide) pairs with at most max_mm mismatches, as sorted (site, guide, d) triples. The hit buffer grows
    and the launch repeats if it overflowed, so nothing is dropped."""
    if not 1 <= length <= MAX_GUIDE_LEN:
        raise ValueError(f"guide length must be 1 to {MAX_GUIDE_LEN}")
    limit = max_tile(getattr(getattr(backend, "cuda", None), "shared_limit", DEFAULT_SHARED_BYTES))
    tile = min(DEFAULT_BLOCK * 8, limit) if tile is None else tile
    if not 1 <= tile <= limit:
        raise ValueError(f"tile of {tile} words does not fit the shared-memory budget ({limit} words)")
    if block < 1:
        raise ValueError("block must be at least 1")
    sites, guides = np.ascontiguousarray(sites, np.int64), np.ascontiguousarray(guides, np.int64)
    while True:
        s, g, d, count, stats = backend.run(kind, tile, sites, guides, pair_mask(length), max_mm, cap, block)
        if count <= cap:
            break
        cap = count                                   # the counter kept counting: re-run with room for every hit
    triples = sorted(zip(s.tolist(), g.tolist(), d.tolist()))
    return triples, stats


def device_search(genome, guides, cfg, backend=None, kind="shared", block=DEFAULT_BLOCK, tile=None):
    """Mismatch-only search, both strands, same hits as fasta.packed_search. Clean sites against clean guides run on
    the device kernels; pairs that involve an N base or an IUPAC guide run on the host (as in the Day 5 baseline)."""
    if cfg["db"] or cfg["rb"]:
        raise ValueError("the shared-memory kernel handles mismatch-only configs; use the CPU oracle for bulges")
    backend = backend or EmuBackend()
    pam, pl, mm = cfg["pam"], len(cfg["pam"]), cfg["mm"]
    rx = f._pam_regex(pam)
    by_len = {}
    for gid, g in guides:
        by_len.setdefault(len(g), []).append((gid, g))
    hits = []
    for L, group in by_len.items():
        if L > MAX_GUIDE_LEN:
            raise ValueError(f"guide {group[0][0]}: {L} bases is more than the {MAX_GUIDE_LEN} that fit in one word")
        clean_g = [(gid, g) for gid, g in group if not f._NON_ACGT.search(g)]
        dirty_g = [(gid, g) for gid, g in group if f._NON_ACGT.search(g)]
        sites, words = [], []                                 # sites: (chrom, strand, start, spacer, pam_text)
        for chrom, seq in genome.items():
            for strand, s in (("+", seq), ("-", f.revcomp(seq))):
                n = len(s)
                for m in rx.finditer(s):
                    p = m.start()
                    if p < L:
                        continue
                    spacer = s[p - L:p]
                    sites.append((chrom, strand, (p - L) if strand == "+" else n - (p + pl), spacer, s[p:p + pl]))
        dev_idx = [i for i, st in enumerate(sites) if not f._NON_ACGT.search(st[3])]
        host_pairs = [(i, gid, g) for i, st in enumerate(sites) if i not in set(dev_idx) for gid, g in group]
        host_pairs += [(i, gid, g) for i in dev_idx for gid, g in dirty_g]
        if dev_idx and clean_g:
            words = [int(sites[i][3].translate(f._TO_DIGIT), 4) for i in dev_idx]
            gwords = [int(g.translate(f._TO_DIGIT), 4) for _, g in clean_g]
            triples, _ = run_pairs(backend, kind, words, gwords, L, mm, block, tile)
            for si, gi, d in triples:
                chrom, strand, start, spacer, pam_text = sites[dev_idx[si]]
                hits.append(f.Hit(clean_g[gi][0], chrom, start, strand, d, 0, 0, spacer + pam_text))
        for i, gid, g in host_pairs:
            chrom, strand, start, spacer, pam_text = sites[i]
            d = f.count_mm(g, spacer, mm)
            if d is not None:
                hits.append(f.Hit(gid, chrom, start, strand, d, 0, 0, spacer + pam_text))
    return f.normalize(hits)


# ====================================================================== benchmarks
def random_words(n, length, seed):
    rng = random.Random(seed)
    return [rng.getrandbits(2 * length) for _ in range(n)]


def sites_near_guides(n, guides, length, max_flips, seed):
    """Half random sites, half guides with 0..max_flips bases changed, so a comparison has real hits to compare."""
    rng, out = random.Random(seed), []
    for i in range(n):
        if i % 2 == 0:
            out.append(rng.getrandbits(2 * length))
            continue
        w = rng.choice(guides)
        for b in rng.sample(range(length), rng.randint(0, max_flips)):
            w ^= rng.randint(1, 3) << (2 * b)
        out.append(w)
    return out


def traffic_report(n_sites=96, n_guides=40, length=20, block=16, tile=16, max_mm=6, seed=15, backend=None):
    """Run both kernels on the emulator with identical data and return exact memory-traffic counts and the model's
    prediction. The two kernels must return identical hits."""
    be = backend or EmuBackend()
    guides = random_words(n_guides, length, seed + 1)
    sites = sites_near_guides(n_sites, guides, length, max_mm, seed)
    out = {}
    for kind in ("global", "shared"):
        triples, st = run_pairs(be, kind, sites, guides, length, max_mm, block, tile, cap=1 << 14)
        out[kind] = dict(hits=triples, guide_reads=st.reads("guides"), site_reads=st.reads("sites"),
                         shared_reads=st.reads("shared"), shared_writes=st.writes("shared"), hit_writes=st.writes("out_site"),
                         barriers=st.barriers, shared_bytes=st.shared_bytes, blocks=st.blocks)
    nb = -(-n_sites // block)
    model = dict(global_guide_reads=n_sites * n_guides, shared_guide_reads=nb * n_guides, shared_reads=n_sites * n_guides,
                 passes=-(-n_guides // tile), blocks=nb)
    return dict(S=n_sites, G=n_guides, block=block, tile=tile, results=out, model=model, same=out["global"]["hits"] == out["shared"]["hits"])


def format_traffic(r):
    g, s, m = r["results"]["global"], r["results"]["shared"], r["model"]
    total = lambda x: x["guide_reads"] + x["site_reads"]
    return "\n".join([
        f"sites S={r['S']}  guides G={r['G']}  block={r['block']} threads  tile={r['tile']} words  blocks={m['blocks']}  passes per block={m['passes']}",
        f"hits identical in both kernels: {r['same']}  ({len(g['hits'])} hits)",
        f"{'':<30}{'global kernel':>15}{'shared kernel':>15}",
        f"{'global reads of guide words':<30}{g['guide_reads']:>15,}{s['guide_reads']:>15,}",
        f"{'global reads of site words':<30}{g['site_reads']:>15,}{s['site_reads']:>15,}",
        f"{'shared-memory reads':<30}{g['shared_reads']:>15,}{s['shared_reads']:>15,}",
        f"{'shared-memory writes':<30}{g['shared_writes']:>15,}{s['shared_writes']:>15,}",
        f"{'barriers per thread':<30}{g['barriers']:>15}{s['barriers']:>15}",
        f"{'shared bytes per block':<30}{g['shared_bytes']:>15,}{s['shared_bytes']:>15,}",
        f"model check: global kernel reads S x G = {m['global_guide_reads']:,}; shared kernel reads blocks x G = {m['shared_guide_reads']:,}",
        f"total global reads (guides + sites): {total(g):,} -> {total(s):,}  = {total(g) / max(total(s), 1):.1f}x fewer "
        f"(guide reads alone: {g['guide_reads'] / max(s['guide_reads'], 1):.1f}x fewer)",
        "These are access COUNTS from the emulator, not timings."])


def design_table(n_guides=10_000, block=DEFAULT_BLOCK, shared_bytes=DEFAULT_SHARED_BYTES):
    rows = [f"tile (words)   shared bytes   passes for G={n_guides:,}   barriers per block   global guide words read per block"]
    for t in (128, 256, 512, 1024, 2048, 4096, max_tile(shared_bytes)):
        if t > max_tile(shared_bytes):
            continue
        passes = -(-n_guides // t)
        rows.append(f"{t:>12,}   {t * WORD_BYTES:>12,}   {passes:>20,}   {2 * passes:>18,}   {n_guides:>34,}")
    rows += ["",
             f"Every block reads all {n_guides:,} guide words once, however large the tile; the tile only trades shared memory for",
             "barriers. A bigger tile means fewer barriers but more shared memory per block, which can limit how many blocks fit on",
             "one multiprocessor at once. The best tile for a given GPU is found by running `bench`, not by this table.",
             f"Block size {block}: each guide word fetched into shared memory is reused by {block} threads."]
    return "\n".join(rows)


def bench_real(n_sites=1 << 20, n_guides=2048, length=20, block=DEFAULT_BLOCK, tile=1024, max_mm=4, runs=5, warmup=1, seed=15):
    """Real-GPU timing of both kernels. Correctness is checked first; a speed number is only reported for a kernel
    whose hits equal the reference (Rules s11)."""
    be = NumbaBackend()
    rng = np.random.default_rng(seed)
    sites = rng.integers(0, 1 << (2 * length), n_sites, dtype=np.int64)
    guides = rng.integers(0, 1 << (2 * length), n_guides, dtype=np.int64)
    mask, cap = pair_mask(length), 1 << 20
    ref_sites = min(n_sites, 256)
    want = sorted((i, g, bin(((int(sites[i]) ^ int(guides[g])) | ((int(sites[i]) ^ int(guides[g])) >> 1)) & mask).count("1"))
                  for i in range(ref_sites) for g in range(n_guides))
    want = [t for t in want if t[2] <= max_mm]
    rep, results = dict(sites=n_sites, guides=n_guides, block=block, tile=tile, kernels={}), {}
    for kind in ("global", "shared"):
        s, g, d, count, _ = be.run(kind, tile, sites, guides, mask, max_mm, cap, block)
        got = sorted((int(a), int(b), int(c)) for a, b, c in zip(s, g, d) if a < ref_sites)
        results[kind] = (count, got == want)
    for kind in ("global", "shared"):
        count, correct = results[kind]
        if not correct or count > cap:
            rep["kernels"][kind] = dict(valid=False, reason="wrong hits" if not correct else "hit buffer overflow", hits=count)
            continue
        times, _ = be.time(kind, tile, sites, guides, mask, max_mm, cap, block, runs, warmup)
        st = f.summarize_times(times)
        rep["kernels"][kind] = dict(valid=True, hits=count, median_s=st["median"], iqr_s=(st["q1"], st["q3"]), unstable=st["unstable"],
                                    pairs_per_s=n_sites * n_guides / st["median"], runs_s=times)
    return rep


def format_bench(rep):
    L = [f"REAL GPU timing: {rep['sites']:,} sites x {rep['guides']:,} guides, block {rep['block']}, tile {rep['tile']}"]
    for kind, k in rep["kernels"].items():
        if not k["valid"]:
            L.append(f"  {kind:<7} NOT VALID ({k['reason']}), no speed reported")
        else:
            L.append(f"  {kind:<7} median {k['median_s'] * 1e3:8.3f} ms  IQR {k['iqr_s'][0] * 1e3:.3f}-{k['iqr_s'][1] * 1e3:.3f} ms  "
                     f"{k['pairs_per_s']:.3e} pairs/s  hits {k['hits']}" + ("  UNSTABLE: re-run on an idle GPU" if k["unstable"] else ""))
    g, s = rep["kernels"].get("global"), rep["kernels"].get("shared")
    if g and s and g["valid"] and s["valid"]:
        L.append(f"  shared kernel speedup over global kernel: {g['median_s'] / s['median_s']:.2f}x (median of {len(g['runs_s'])} runs each)")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeneWeaver Day 15: shared-memory kernel")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design", help="tile size versus shared memory, barriers and reads")
    d.add_argument("--guides", type=int, default=10_000)
    d.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    sub.add_parser("verify", help="both kernels equal the Day 5 CPU search on a mock genome (emulated)")
    t = sub.add_parser("traffic", help="exact global-memory traffic of both kernels (emulated)")
    t.add_argument("--sites", type=int, default=96)
    t.add_argument("--guides", type=int, default=40)
    t.add_argument("--block", type=int, default=16)
    t.add_argument("--tile", type=int, default=16)
    b = sub.add_parser("bench", help="real GPU timing; needs numba and an NVIDIA GPU")
    b.add_argument("--sites", type=int, default=1 << 20)
    b.add_argument("--guides", type=int, default=2048)
    b.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    b.add_argument("--tile", type=int, default=1024)
    b.add_argument("--runs", type=int, default=5)
    a = ap.parse_args(argv)
    try:
        if a.command == "design":
            print(design_table(a.guides, a.block))
            return 0
        if a.command == "traffic":
            r = traffic_report(a.sites, a.guides, 20, a.block, a.tile)
            print(format_traffic(r))
            return 0 if r["same"] else 1
        if a.command == "verify":
            mock = f.generate_mock(scale=0.0001, chroms=["chr21", "chr22"], n_guides=3, copies=3, max_mm=3, bulge_copies=0)
            genome = {c: x.decode() for c, x in mock["genome"].items()}
            want = f.packed_search(genome, mock["guides"], f.CONFIGS["C2"])
            ok = True
            for kind in ("global", "shared"):
                got = device_search(genome, mock["guides"], f.CONFIGS["C2"], EmuBackend(), kind, block=32, tile=2)
                print(f"{kind:<7} kernel (emulated): {len(got)} hits, equal to the CPU search: {got == want}")
                ok &= got == want
            print("VERIFY", "PASSED" if ok else "FAILED")
            return 0 if ok else 1
        if not real_gpu():
            print("NOT MEASURED: this machine has no usable CUDA GPU (numba and an NVIDIA GPU with a driver are required).")
            print("Run `python smem_kernel.py traffic` for emulated traffic counts; they are not timings.")
            return 3
        print(format_bench(bench_real(a.sites, a.guides, 20, a.block, a.tile, runs=a.runs)))
        return 0
    except (ValueError, RuntimeError, OSError) as e:
        print("ERROR:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())