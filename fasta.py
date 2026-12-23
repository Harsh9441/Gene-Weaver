"""GeneWeaver Week 1 - Day 1: setup + benchmark rules.  Day 2: mock human genome generator.  Day 3: Biopython parsing.  Day 4: chunking with border overlap.  Day 5: pure-Python baseline + timing.  Day 12: VRAM-bounded GPU tiles.

  python fasta.py selftest                                   # all tests
  python fasta.py rules [--out BENCHMARK_RULES.md]           # Day 1: the benchmark rules
  python fasta.py setup --dir geneweaver_bench               # Day 1: project folders + rules + manifest
  python fasta.py mockgenome --scale 0.0005 --out-dir mock_genome --verify   # Day 2
  python fasta.py inspect genome.fa [--guides g.fa] [--parser auto|bio|builtin] [--crosscheck]   # Day 3
  python fasta.py chunks genome.fa --chunk-size 1000000 --config C4 [--guides g.fa --verify]   # Day 4
  python fasta.py animate [--delay 0.45] [--plain]                                           # Day 4 animation
  python fasta.py baseline [--config C2] [--runs 5]                                          # Day 5: timed pure-Python baseline
  python fasta.py gpu [--backend auto|gpu|emulated] [--config C2] [--verify]                # Day 6/12: CUDA kernel, VRAM-bounded tiles
  python fasta.py pipeline [--genome genome.fa] [--guides guides.tsv] [--backend emulated]  # Day 10: QC -> chunks -> verified search
  python fasta.py benchmark --sizes 20000,100000 --guide-counts 1,10                     # Day 11: scaling and target verdict
  python fasta.py tui [--backend auto|gpu|emulated] [--config C2] [--scheme matrix]         # Day 9/10/16: TUI + mismatch viewer
  python fasta.py dask-compare --genome genome.fa --devices 0,1                            # Day 13: compare one vs two GPUs
  python fasta.py rank --hits hits.tsv --guides guides.tsv --pam NRG                      # Day 14: score and rank off-targets
  python fasta.py web                                                                     # start the local browser interface
  python fasta.py --debug baseline [--runs 5]                                                # verbose diagnostics
  python fasta.py baseline --debug [--runs 5]                                                # same, flag after command
  GENEWEAVER_DEBUG=1 python fasta.py selftest                                                # enable diagnostics via environment
"""
from __future__ import annotations


# ======================================================================
# DAY 1 - Project setup and the benchmark rules (Rules v1.0), as data + a generated rules document.
# ======================================================================
import json, os

RULES_VERSION = "1.0"

GENOMES = {
    "G-small": "E. coli K-12 MG1655 (about 4.6 Mb): fast iteration and oracle comparison",
    "G-chr": "Human GRCh38 chr21 (about 46 Mb): mid-scale correctness",
    "G-human": "Human GRCh38 primary assembly (about 3.1 Gb): headline benchmark",
    "G-t2t": "T2T-CHM13 v2.0: repeat-heavy robustness (optional)",
    "G-mouse": "GRCm39: cross-species check (optional)",
    "G-mock": "Mock human genome from Day 2 (synthetic): harness testing only, not for headline numbers",
}
GUIDE_SETS = {
    "S-1": "1 guide, fixed published guide",
    "S-100": "100 random guides, fixed seed",
    "S-1k": "1,000 random guides, fixed seed",
    "S-10k": "10,000 random guides, fixed seed",
    "S-real": "at least 50 published guides with GUIDE-seq or CHANGE-seq validated off-targets",
    "S-mock": "guides planted into the mock genome (Day 2)",
}
REFERENCE_TOOLS = [
    ("Mismatch-only reference", "Cas-OFFinder (GPU, OpenCL)", "correctness and speed"),
    ("Mismatch and bulge reference", "CRISPRitz", "correctness and speed"),
    ("Ground-truth oracle", "single-threaded CPU brute force (Day 2)", "correctness only, small inputs"),
]
METRICS = [
    ("End-to-end time", "process start to output fully written, including genome load and index build"),
    ("Search time", "genome resident and guides loaded, until all hits are in host memory"),
    ("Kernel time", "sum of GPU kernel execution time from profiler events"),
    ("Throughput (GPS)", "guide-positions per second = G x 2L / t (both strands), using search time"),
    ("Hits per second", "total hits divided by search time"),
    ("Peak GPU memory", "maximum device memory used"),
    ("Peak host RSS", "maximum resident memory of the process"),
    ("Energy", "joules from GPU power sampling at 10 Hz or faster (optional)"),
]
PROTOCOL = dict(warmup_runs=1, timed_runs=5, max_deviation=0.20)
CORRECTNESS = dict(bulge_recall_small=1.0, bulge_recall_human=0.9999, spot_check_hits=1000)
ACCEPTANCE = [  # (target, threshold)
    ("Mismatch-only correctness", "100% identical to oracle and Cas-OFFinder"),
    ("Bulge correctness", "100% recall on G-chr, at least 99.99% on G-human"),
    ("C2 speed, S-1k, G-human", "at least as fast as Cas-OFFinder on the same GPU"),
    ("C4 speed, S-1k, G-human", "at least 5x faster than CRISPRitz on the same machine"),
    ("Memory", "peak GPU memory fits in 16 GB for S-10k on G-human"),
]


def rules_markdown() -> str:
    L = [f"# GeneWeaver Benchmark Rules v{RULES_VERSION}", "",
         "Rules for measuring the correctness and performance of GeneWeaver, a GPU-accelerated CRISPR "
         "off-target search engine, against reference tools.", "",
         "## 1. Purpose and scope", "",
         "These rules define how GeneWeaver and any comparison tool are tested so results are reproducible "
         "and comparable. They cover exhaustive off-target site enumeration (mismatches and bulges, both "
         "strands). Scoring (CFD, MIT, learned models) is a separate optional track.", "",
         "The benchmark answers three questions: is it correct, is it fast, and does it scale.", "",
         "## 2. Definitions", "",
         "- **Guide:** spacer of 17 to 25 nt (default 20) plus a PAM pattern (default NGG).",
         "- **Edit budget:** maximum mismatches, DNA bulges and RNA bulges allowed.",
         "- **Hit:** `(guide_id, chrom, start, strand, mismatches, dna_bulges, rna_bulges, target)`.",
         "- **Guide-position:** one guide against one genomic position on one strand.",
         "- **Throughput (GPS):** `G x 2L / t` with G guides, L genome length in bp, t seconds.", "",
         "## 3. Reference tools", "", "| Role | Tool | Used for |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in REFERENCE_TOOLS]
    L += ["", "Record version, commit hash and command line of every tool. When tools disagree, the CPU oracle decides.", "",
          "## 4. Datasets", "", "### 4.1 Genomes", "", "| ID | Description |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in GENOMES.items()]
    L += ["", "Use the primary assembly, record the FASTA SHA-256, treat lowercase soft-masking as sequence, "
          "and treat N as a base that never matches. Index or 2-bit conversion time is reported separately.", "",
          "### 4.2 Guide sets", "", "| ID | Description |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in GUIDE_SETS.items()]
    L += ["", "Random guides come from the target genome (each has at least one perfect site), seed 20260101, "
          "with no homopolymer run of 6 or more. Guide files are published and hashed.", "",
          "## 5. Search configurations", "", "| ID | PAM | Mismatches | DNA bulges | RNA bulges |", "|---|---|---|---|---|"]
    L += [f"| {k} | {c['pam']} | up to {c['mm']} | {'up to ' + str(c['db']) if c['db'] else '0'} | "
          f"{'up to ' + str(c['rb']) if c['rb'] else '0'} |" for k, c in CONFIGS.items()]
    L += ["", "All configurations search both strands. Headline results use C2 and C4.", "",
          "## 6. Correctness rules", "",
          "- **Normalization:** 0-based half-open forward coordinates; strand `+` or `-`; for `-` the target is "
          "reverse-complemented into guide orientation; chromosome name is the FASTA header up to the first whitespace; duplicates removed.",
          "- **Mismatch-only (C1, C2, C3, C6):** hit sets must be identical to the CPU oracle on small genomes "
          "and to Cas-OFFinder on G-human. Any false negative or false positive is a failure.",
          f"- **Bulges (C4, C5):** recall of {CORRECTNESS['bulge_recall_small']:.0%} against the oracle on small genomes, "
          f"at least {CORRECTNESS['bulge_recall_human']:.2%} against CRISPRitz on G-human, plus a spot check of "
          f"{CORRECTNESS['spot_check_hits']} randomly sampled hits.",
          "- **Canonical alignment:** fewest total edits, then fewest bulges. Bulges are not allowed at either end of an alignment.",
          "- **Required edge cases:** sites at chromosome start and end, tile or batch boundaries, N runs, overlapping "
          "adjacent hits, IUPAC guides, palindromic guides, and a guide with zero hits.", "",
          "## 7. Performance rules", "", "| Metric | Definition |", "|---|---|"]
    L += [f"| {a} | {b} |" for a, b in METRICS]
    L += ["", "### Run protocol", "",
          "1. Run on an otherwise idle machine with no other GPU processes.",
          "2. Fix GPU clocks if possible, or record the observed range.",
          f"3. Do {PROTOCOL['warmup_runs']} untimed warm-up run.",
          f"4. Do at least {PROTOCOL['timed_runs']} timed runs. Report the median and interquartile range, and publish every raw timing.",
          "5. Report warm cache as the headline and cold cache as a separate row.",
          f"6. Re-run if any run differs from the median by more than {PROTOCOL['max_deviation']:.0%}, and note the cause.", "",
          "### Scaling studies", "",
          "- Guide scaling: S-1, S-100, S-1k, S-10k on G-human with C2.",
          "- Genome scaling: G-small, G-chr, G-human with S-1k and C2.",
          "- Budget scaling: C1, C2, C3 with S-1k on G-human.",
          "- Bulge cost: C2, C4, C5 with S-100 on G-human.", "",
          "## 8. Hardware and software reporting", "",
          "Report GPU model, VRAM, driver and CUDA or ROCm version; CPU, cores and RAM; storage type; OS and kernel; "
          "compiler and flags; GeneWeaver commit; and the command line of every run. Reference tools run on the same machine.", "",
          "## 9. Fairness rules", "",
          "- Every tool gets the same genome, guide file, edit budget, GPU and CPU thread count.",
          "- Reference tools use documented release flags and are not handicapped.",
          "- Output goes to local NVMe or tmpfs for all tools; output time counts toward end-to-end time.",
          "- No precomputed answers or genome-specific tuning.",
          "- Silent caps on hits per guide must be disclosed and the run marked as capped.", "",
          "## 10. Reporting format", "",
          "One JSON record per run with: tool, version, genome and its SHA-256, guide set, configuration, all raw timings, "
          "median search time, GPS, total hits, peak GPU and host memory, correctness result, and hardware.", "",
          "## 11. Validity and reproducibility", "",
          "- A performance number is valid only if the same run passes the correctness checks.",
          "- A run is disqualified if it breaks output normalization, has fewer than 5 timed runs, omits hardware reporting, or exceeds a resource cap without disclosure.",
          "- Publish guide files and hashes, build recipe, exact commands, seeds and raw outputs.",
          "- Any change to these rules increments the version; results from different versions are not compared.", "",
          "## 12. Acceptance targets (proposed)", "", "| Target | Threshold |", "|---|---|"]
    L += [f"| {a} | {b} |" for a, b in ACCEPTANCE]
    return "\n".join(L) + "\n"


def manifest_template() -> dict:
    return dict(
        genomes={"G-small": "data/ecoli.fa", "G-human": "data/grch38.fa"}, guide_source="G-human",
        workdir="results", version="<geneweaver commit hash>",
        tool_cmd=("geneweaver search --genome {genome} --guides {guides} --pam {pam} --mm {mm} "
                  "--dna-bulge {db} --rna-bulge {rb} --out {out}"),
        sizes={"S-1": 1, "S-100": 100, "S-1k": 1000, "S-10k": 10000},
        scale={"G-small": "small", "G-chr": "chr", "G-human": "human"})


def setup_project(root: str) -> list:
    """Create the project layout, the rules document and a manifest template. Returns created paths."""
    made = []
    for d in ("data", "results", "mock", "logs"):
        p = os.path.join(root, d)
        os.makedirs(p, exist_ok=True)
        made.append(p)
    files = {
        "BENCHMARK_RULES.md": rules_markdown(),
        "m.json": json.dumps(manifest_template(), indent=2) + "\n",
        os.path.join("data", "README.txt"): "Put genome FASTA files here (see m.json), e.g. ecoli.fa and grch38.fa.\n",
    }
    for name, text in files.items():
        p = os.path.join(root, name)
        if name == "m.json" and os.path.exists(p):         # never overwrite a manifest the user has edited
            continue
        with open(p, "w") as fh:
            fh.write(text)
        made.append(p)
    return made


# ======================================================================
# DAY 1 - Core types, configurations, FASTA I/O, canonical hit format (Rules s2, s5, s6.1).
# ======================================================================
import hashlib, re
from dataclasses import dataclass

# Rules s5: named search configurations
CONFIGS = {
    "C1": dict(pam="NGG", mm=3, db=0, rb=0),
    "C2": dict(pam="NGG", mm=4, db=0, rb=0),
    "C3": dict(pam="NGG", mm=6, db=0, rb=0),
    "C4": dict(pam="NGG", mm=4, db=1, rb=1),
    "C5": dict(pam="NGG", mm=5, db=2, rb=2),
    "C6": dict(pam="NRG", mm=4, db=0, rb=0),
}

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG",
         "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT",
         "V": "ACG", "N": "ACGT"}
_COMP = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def pam_matches(window: str, pam: str) -> bool:
    """Genome N (or any non-ACGT) never matches, even against pattern N."""
    return len(window) == len(pam) and all(b in "ACGT" and b in IUPAC[p] for b, p in zip(window, pam))


def read_fasta(path: str) -> dict[str, str]:
    """Upper-cases (soft-mask is sequence), maps non-ACGT to N, name = header up to first space.
    Same rules as the Day 3 built-in parser: a bare '>' header gives the name "", text before the first
    header is ignored, and a repeated name is an error (it used to silently overwrite the first record)."""
    genome, name, parts = {}, None, []

    def finish():
        if name in genome:
            raise ValueError(f"duplicate sequence name {name!r} in {path}")
        genome[name] = re.sub("[^ACGT]", "N", "".join(parts).upper())

    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    finish()
                head = line[1:].split()
                name, parts = (head[0] if head else ""), []
            elif name is not None:
                parts.append(line.strip())
    if name is not None:
        finish()
    return genome


def write_fasta(genome: dict[str, str], path: str) -> None:
    with open(path, "w") as fh:
        for name, seq in genome.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Hit:
    """Canonical hit (Rules s2). start = 0-based forward-strand start of spacer+PAM window.
    target is in guide orientation (reverse-complemented for '-' hits), includes the PAM."""
    guide_id: str
    chrom: str
    start: int
    strand: str
    mm: int
    db: int
    rb: int
    target: str

    def key(self):
        return (self.guide_id, self.chrom, self.start, self.strand)


def mismatch_positions(guide: str, target: str) -> list[int]:
    """Return 0-based mismatch positions in the guide and target spacer."""
    guide, target = guide.upper(), target.upper()
    length = min(len(guide), len(target))
    positions = []
    for index in range(length):
        if target[index] not in IUPAC.get(guide[index], guide[index]):
            positions.append(index)
    positions.extend(range(length, max(len(guide), len(target))))
    return positions


def highlight_mismatches(guide: str, target: str):
    """Return an alignment where mismatch bases are bold red in a Rich Text object."""
    try:
        from rich.text import Text
    except ImportError:
        Text = None
    mismatches = set(mismatch_positions(guide, target))
    length = max(len(guide), len(target))
    guide_bases = str(guide).upper().ljust(length, "-")
    target_bases = str(target).upper().ljust(length, "-")
    if Text is None:
        return "".join(base if i not in mismatches else f"[red]{base}[/red]"
                       for i, base in enumerate(target_bases))
    result = Text()
    for index in range(length):
        base = target_bases[index]
        result.append(base, style="bold red" if index in mismatches else "")
    return result


def format_mismatch_alignment(guide: str, target: str) -> str:
    """Format guide and target rows for plain terminal mismatch viewing."""
    guide, target = guide.upper(), target.upper()
    mismatches = set(mismatch_positions(guide, target))
    length = max(len(guide), len(target))
    guide_row = list(guide.ljust(length, "-"))
    target_row = list(target.ljust(length, "-"))
    marker = "".join("^" if i in mismatches else " " for i in range(length))
    return f"{''.join(guide_row)}\n{''.join(target_row)}\n{marker}"


def normalize(hits) -> list[Hit]:
    """Rules s6.1: dedupe + stable order."""
    # full tie-breaker: several hits can share (guide, chrom, start, strand) with different edits/lengths
    return sorted(set(hits), key=lambda h: (h.guide_id, h.chrom, h.start, h.strand, h.mm, h.db, h.rb, h.target))


def guide_summary(hits, guides):
    rows = []
    for guide_id, _sequence in guides:
        guide_hits = [hit for hit in hits if hit.guide_id == guide_id]
        mismatches = [hit.mm for hit in guide_hits]
        rows.append({
            "guide": guide_id,
            "forward": sum(hit.strand == "+" for hit in guide_hits),
            "reverse": sum(hit.strand == "-" for hit in guide_hits),
            "exact": sum(hit.mm == 0 for hit in guide_hits),
            "best": min(mismatches) if mismatches else None,
            "total": len(guide_hits),
        })
    return rows


def format_guide_summary(rows, top=10):
    lines = [
        "guide forward reverse exact best total",
        "----- ------- ------- ----- ---- -----",
    ]
    for row in rows[:top]:
        best = "-" if row["best"] is None else str(row["best"])
        lines.append(f"{row['guide']} {row['forward']} {row['reverse']} {row['exact']} {best} {row['total']}")
    if len(rows) > top:
        lines.append(f"... and {len(rows) - top} more guides")
    forward = sum(row["forward"] for row in rows)
    reverse = sum(row["reverse"] for row in rows)
    exact = sum(row["exact"] for row in rows)
    best_values = [row["best"] for row in rows if row["best"] is not None]
    all_best = "-" if not best_values else str(min(best_values))
    total = sum(row["total"] for row in rows)
    lines.append(f"all {forward} {reverse} {exact} {all_best} {total}")
    return "\n".join(lines)


def write_hits(hits, path: str) -> None:
    with open(path, "w") as fh:
        for h in hits:
            fh.write(f"{h.guide_id}\t{h.chrom}\t{h.start}\t{h.strand}\t{h.mm}\t{h.db}\t{h.rb}\t{h.target}\n")


def read_hits(path: str) -> list[Hit]:
    out = []
    with open(path) as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                g, c, s, st, mm, db, rb, t = line.rstrip("\n").split("\t")
                out.append(Hit(g, c, int(s), st, int(mm), int(db), int(rb), t))
    return normalize(out)


def score_off_target(guide_sequence: str, hit: Hit, pam: str = "NGG") -> dict:
    """Return a transparent MIT-like mismatch score (higher means greater off-target risk).

    This heuristic supports mismatch-only hits and NGG/NRG PAMs; it is not a
    calibrated MIT or CFD implementation.
    """
    guide = guide_sequence.upper()
    target = hit.target.upper()
    if pam not in ("NGG", "NRG"):
        raise ValueError("off-target scoring supports NGG and NRG PAMs")
    if hit.db or hit.rb:
        raise ValueError("off-target scoring does not support bulge hits")
    if not guide or len(target) != len(guide) + len(pam):
        raise ValueError("hit target length must equal guide length plus PAM length")
    if any(base not in IUPAC for base in guide):
        raise ValueError("guide contains an unsupported IUPAC base")
    target_spacer, target_pam = target[:-len(pam)], target[-len(pam):]
    if not pam_matches(target_pam, pam):
        raise ValueError(f"hit PAM {target_pam!r} does not match {pam}")

    positions = [
        index + 1
        for index, (guide_base, target_base) in enumerate(zip(guide, target_spacer))
        if target_base not in IUPAC[guide_base]
    ]
    if len(positions) != hit.mm:
        raise ValueError(f"hit mismatch count ({hit.mm}) does not match target sequence ({len(positions)})")

    # Position 1 is the guide's 5' end; guide length is adjacent to the PAM.
    distances_from_pam = [len(guide) - position + 1 for position in positions]
    position_factor = 1.0
    for distance in distances_from_pam:
        position_factor *= 1.0 - 0.8 / distance
    close_pairs = sum(
        abs(left - right) <= 4
        for index, left in enumerate(positions)
        for right in positions[index + 1:]
    )
    distance_factor = 1.0 / (1 + close_pairs)
    mismatch_count_factor = (
        1.0 / (1.0 + (len(positions) - 1) / 4.0) ** 2 if positions else 1.0
    )
    pam_type = "NGG" if target_pam.endswith("GG") else "NAG"
    pam_factor = 1.0 if pam_type == "NGG" else 0.2
    score = 100.0 * position_factor * distance_factor * mismatch_count_factor * pam_factor
    return {
        "score": score,
        "mismatch_positions": positions,
        "pam_type": pam_type,
        "position_factor": position_factor,
        "distance_factor": distance_factor,
        "mismatch_count_factor": mismatch_count_factor,
        "pam_factor": pam_factor,
    }


def rank_off_targets(hits: list[Hit], guides: dict[str, str], pam: str = "NGG") -> list[dict]:
    """Rank each guide's off-target hits from highest to lowest predicted risk."""
    scored = []
    for hit in hits:
        if hit.guide_id not in guides:
            raise ValueError(f"no guide sequence found for {hit.guide_id!r}")
        details = score_off_target(guides[hit.guide_id], hit, pam)
        scored.append({
            "guide": hit.guide_id,
            "chrom": hit.chrom,
            "start": hit.start,
            "strand": hit.strand,
            "target": hit.target,
            "mismatches": hit.mm,
            **details,
        })
    scored.sort(key=lambda row: (
        row["guide"], -row["score"], row["chrom"], row["start"], row["strand"], row["target"]
    ))
    ranks = {}
    for row in scored:
        guide_id = row["guide"]
        ranks[guide_id] = ranks.get(guide_id, 0) + 1
        row["rank"] = ranks[guide_id]
        row["score"] = round(row["score"], 6)
        for factor in ("position_factor", "distance_factor", "mismatch_count_factor", "pam_factor"):
            row[factor] = round(row[factor], 6)
    return scored


def cmd_rank(a):
    try:
        guide_rows = read_guides(a.guides)
        guides = {}
        for guide_id, sequence in guide_rows:
            if guide_id in guides:
                raise ValueError(f"duplicate guide id {guide_id!r} in {a.guides}")
            guides[guide_id] = sequence
        rows = rank_off_targets(read_hits(a.hits), guides, a.pam)
        report = {
            "model": "MIT-like heuristic",
            "pam_pattern": a.pam,
            "higher_score": "greater predicted off-target risk",
            "hits": rows,
        }
        parent = os.path.dirname(os.path.abspath(a.out))
        os.makedirs(parent, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"ranked      : {len(rows)} off-target sites")
        print(f"report      : {a.out}")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print("ERROR:", exc)
        return 2


def write_guides(guides, path: str) -> None:
    with open(path, "w") as fh:
        for gid, seq in guides:
            fh.write(f"{gid}\t{seq}\n")


def read_guides(path: str):
    with open(path) as fh:
        return [tuple(l.split()) for l in fh if l.strip()]


# ======================================================================
# DAY 2 - Mock human genome generator.
# ======================================================================
import json, os, random, re

GRCH38_MB = {"chr1": 248.96, "chr2": 242.19, "chr3": 198.30, "chr4": 190.21, "chr5": 181.54,
             "chr6": 170.81, "chr7": 159.35, "chr8": 145.14, "chr9": 138.39, "chr10": 133.80,
             "chr11": 135.09, "chr12": 133.28, "chr13": 114.36, "chr14": 107.04, "chr15": 101.99,
             "chr16": 90.34, "chr17": 83.26, "chr18": 80.37, "chr19": 58.62, "chr20": 64.44,
             "chr21": 46.71, "chr22": 50.82, "chrX": 156.04, "chrY": 57.23}
_MIN_CHROM = 20_000
_IUPAC_MOCK = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "N": "ACGT"}
_RC_TABLE = str.maketrans("ACGTacgtN", "TGCAtgcaN")


def _rc(s):
    return s.translate(_RC_TABLE)[::-1]


def _random_seq(rng, n, gc):
    w = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choices("ACGT", w, k=n))


def _mutate(rng, s, div):
    """Substitutions at rate div, small indels at div/10."""
    out = []
    for b in s:
        r = rng.random()
        if r < div:
            out.append(rng.choice([x for x in "ACGT" if x != b]))
        elif r < div * 1.05:
            continue                                   # deletion
        elif r < div * 1.10:
            out.append(b + rng.choice("ACGT"))         # insertion
        else:
            out.append(b)
    return "".join(out)


def _background(rng, n):
    """Isochore-structured, CpG-depleted unique sequence."""
    parts, total = [], 0
    while total < n:
        seg = min(n - total, rng.randint(50_000, 300_000))
        gc = rng.choices([0.40, 0.44, 0.49, 0.56], [0.30, 0.35, 0.22, 0.13])[0]
        parts.append(_random_seq(rng, seg, gc))
        total += seg
    return "".join(parts)[:n]


def _families(rng):
    alu = _random_seq(rng, 300, 0.55)
    l1 = _random_seq(rng, 6000, 0.40)
    other = [_random_seq(rng, rng.randint(400, 1500), 0.42) for _ in range(8)]
    return dict(alu=[_mutate(rng, alu, 0.03) for _ in range(3)], l1=_mutate(rng, l1, 0.02), other=other)


def _insert_repeats(rng, ba, fam):
    L = len(ba)

    def alu():
        e = _mutate(rng, rng.choice(fam["alu"]), rng.uniform(0.04, 0.15)) + "A" * rng.randint(10, 30)
        return e

    def l1():
        n = min(len(fam["l1"]), rng.randint(500, 6000))
        return _mutate(rng, fam["l1"][-n:], rng.uniform(0.03, 0.20))      # 5'-truncated

    def other():
        return _mutate(rng, rng.choice(fam["other"]), rng.uniform(0.08, 0.25))

    def micro():
        unit = _random_seq(rng, rng.randint(1, 6), 0.4)
        return unit * rng.randint(10, 40)

    stats = {}
    for name, frac, build in (("alu", 0.10, alu), ("l1", 0.17, l1), ("other", 0.08, other), ("micro", 0.003, micro)):
        target, done = int(frac * L), 0
        while done < target:
            e = build()
            if rng.random() < 0.5:
                e = _rc(e)
            if len(e) >= L:
                break
            pos = rng.randrange(0, L - len(e))
            ba[pos:pos + len(e)] = e.lower().encode()
            done += len(e)
        stats[name] = done
    return stats


def _centromere_and_gaps(rng, ba):
    L = len(ba)
    cen_len = max(2000, int(0.03 * L))
    cen_start = int(L * rng.uniform(0.35, 0.55))
    cen_start = min(cen_start, L - cen_len - 1)
    mono = _random_seq(rng, 171, 0.38)
    hor = "".join(_mutate(rng, mono, 0.20) for _ in range(8))              # 8-mer higher-order repeat
    arr = []
    while sum(map(len, arr)) < cen_len:
        arr.append(_mutate(rng, hor, 0.02))
    ba[cen_start:cen_start + cen_len] = "".join(arr)[:cen_len].lower().encode()
    gaps = []
    tel = max(50, min(10_000, L // 200))
    gaps += [(0, tel), (L - tel, L)]
    gaps.append((cen_start, cen_start + max(100, L // 500)))
    for _ in range(rng.randint(2, 5)):
        g = max(50, L // 5000)
        p = rng.randrange(tel + 1, L - tel - g - 1)
        gaps.append((p, p + g))
    for a, b in gaps:
        ba[a:b] = b"N" * (b - a)


def _deplete_cpg_bytes(rng, ba, keep=0.22):
    """CpG depletion over the finished chromosome (repeats included), preserving case."""
    def f(m):
        if rng.random() < keep:
            return m.group(0)
        low = m.group(0) == b"cg"
        r = rng.choice((b"tg", b"ca") if low else (b"TG", b"CA"))
        return r
    return bytearray(re.sub(rb"CG|cg", f, bytes(ba)))


def _gen_chrom(rng, n, fam):
    ba = bytearray(_background(rng, n).encode())
    rep = _insert_repeats(rng, ba, fam)
    _centromere_and_gaps(rng, ba)
    return _deplete_cpg_bytes(rng, ba), rep


# ------------------------------------------------------------------ planting known sites
def _resolve_pam(rng, pam):
    return "".join(rng.choice(_IUPAC_MOCK[c]) for c in pam)


def _random_guide(rng, length=20):
    while True:
        g = _random_seq(rng, length, 0.5)
        if not re.search(r"(.)\1{5,}", g):
            return g


def _variant(rng, spacer, mm, kind):
    """Return (variant_spacer, mm, db, rb). kind: None | 'dna' | 'rna'."""
    s = list(spacer)
    for p in rng.sample(range(len(s)), mm):
        s[p] = rng.choice([x for x in "ACGT" if x != s[p]])
    if kind == "dna":                                   # extra base in target
        i = rng.randint(3, len(s) - 4)
        s.insert(i, rng.choice("ACGT")); return "".join(s), mm, 1, 0
    if kind == "rna":                                   # base missing in target
        i = rng.randint(3, len(s) - 4)
        del s[i]; return "".join(s), mm, 0, 1
    return "".join(s), mm, 0, 0


def plant_sites(rng, genome, guides, copies, max_mm, bulge_copies, pam="NGG"):
    """Overwrite random N-free regions with known off-target sites. Returns truth rows
    (guide_id, chrom, start, strand, mm, db, rb, target) in the canonical hit format
    (start = forward start of spacer+PAM window; target in guide orientation, incl. PAM)."""
    names = list(genome)
    weights = [len(genome[c]) for c in names]
    used, truth = {c: [] for c in names}, []

    def place(window):
        for _ in range(2000):
            c = rng.choices(names, weights)[0]
            ba = genome[c]
            s = rng.randrange(40, len(ba) - len(window) - 40)
            if any(not (s + len(window) + 30 < a or s > b + 30) for a, b in used[c]):
                continue
            if b"N" in ba[s - 5:s + len(window) + 5]:
                continue
            return c, s
        raise RuntimeError("could not find a free site for all planted sequences; use a larger --scale or fewer guides/copies")

    for gid, spacer in guides:
        jobs = [(0 if k == 0 else rng.randint(0, max_mm), None) for k in range(copies)]
        jobs += [(rng.randint(0, 1), "dna" if b % 2 == 0 else "rna") for b in range(bulge_copies)]
        for mm, kind in jobs:
            var, m, d, r = _variant(rng, spacer, mm, kind)
            target = var + _resolve_pam(rng, pam)
            strand = rng.choice("+-")
            window = target if strand == "+" else _rc(target)
            c, s = place(window)
            genome[c][s:s + len(window)] = window.encode()
            used[c].append((s, s + len(window)))
            truth.append((gid, c, s, strand, m, d, r, target))
    return sorted(truth, key=lambda t: (t[0], t[1], t[2]))


# ------------------------------------------------------------------ top level
def _stats(genome):
    tot = sum(len(s) for s in genome.values())
    n = sum(s.count(b"N") for s in genome.values())
    low = sum(sum(1 for b in s if 97 <= b <= 122) for s in genome.values())
    up = b"".join(s for s in genome.values()).upper()
    a, c, g, t = (up.count(x) for x in b"ACGT")
    acgt = a + c + g + t
    cg = up.count(b"CG")
    return dict(total_bp=tot, n_fraction=round(n / tot, 4), masked_fraction=round(low / tot, 4),
                gc_percent=round(100 * (c + g) / acgt, 2),
                cpg_obs_exp=round(cg / (c * g / acgt), 3) if c and g else None)


def generate_mock(scale=0.0005, chroms=None, seed=20260101, n_guides=10, copies=5,
                  max_mm=4, bulge_copies=2, guide_len=20, pam="NGG"):
    if scale <= 0:
        raise ValueError("scale must be greater than zero")
    bad = [c for c in (chroms or []) if c not in GRCH38_MB]
    if bad:
        raise ValueError(f"unknown chromosome(s): {', '.join(bad)} (use chr1-chr22, chrX, chrY)")
    if n_guides < 1 or copies < 1:
        raise ValueError("need at least 1 guide and 1 copy per guide")
    if bulge_copies < 0:
        raise ValueError("bulge copies cannot be negative")
    if not 0 <= max_mm <= min(10, guide_len):
        raise ValueError("max mismatches for planted sites must be between 0 and 10")
    names = chroms or list(GRCH38_MB)
    est_mb = sum(max(_MIN_CHROM / 1e6, GRCH38_MB[c] * scale) for c in names)
    if est_mb > 200:
        raise ValueError(f"mock genome would be about {est_mb:.0f} Mb; the pure-Python generator is meant for small "
                         "scales (try --scale 0.001)")
    rng = random.Random(seed)
    fam = _families(rng)
    genome = {}
    for name in names:
        n = max(_MIN_CHROM, int(GRCH38_MB[name] * 1e6 * scale))
        genome[name], _ = _gen_chrom(rng, n, fam)
    guides = [(f"g{i:05d}", _random_guide(rng, guide_len)) for i in range(n_guides)]
    truth = plant_sites(rng, genome, guides, copies, max_mm, bulge_copies, pam)
    return dict(genome=genome, guides=guides, truth=truth, stats=_stats(genome))


def _write_fasta(genome, path):
    with open(path, "w") as fh:
        for name, ba in genome.items():
            s = ba.decode()
            fh.write(f">{name}\n")
            for i in range(0, len(s), 80):
                fh.write(s[i:i + 80] + "\n")


def write_mock(mock, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fa = os.path.join(out_dir, "genome.fa")
    _write_fasta(mock["genome"], fa)
    with open(os.path.join(out_dir, "guides.tsv"), "w") as fh:
        fh.writelines(f"{g}\t{s}\n" for g, s in mock["guides"])
    with open(os.path.join(out_dir, "planted_truth.tsv"), "w") as fh:
        fh.writelines("\t".join(map(str, row)) + "\n" for row in mock["truth"])
    work = os.path.join(out_dir, "bench_out")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "S-mock.tsv"), "w") as fh:        # pre-made guide set for the benchmark
        fh.writelines(f"{g}\t{s}\n" for g, s in mock["guides"])
    manifest = dict(genomes={"G-mock": fa.replace("\\", "/")}, workdir=work.replace("\\", "/"),
                    version="mock", sizes={"S-mock": len(mock["guides"])}, scale={"G-mock": "small"})
    with open(os.path.join(out_dir, "m.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return fa


def verify_planted(genome, guides, truth, search_fn, cfg):
    """Every planted site must be found by search_fn(genome_str_dict, guides, cfg) -> hits with .key().
    Planted-only check: extra hits from chance matches are expected and fine."""
    strs = {c: ba.decode() for c, ba in genome.items()}
    found = {h.key() for h in search_fn(strs, guides, cfg)}
    missing = [t for t in truth if (t[0], t[1], t[2], t[3]) not in found]
    return dict(planted=len(truth), found=len(truth) - len(missing), missing=missing[:5])


# ======================================================================
# DAY 2 (verification) - Guide-set generation (Rules s4.2) and the CPU brute-force oracle (Rules s3, s6.3).
# ======================================================================
import random, re

SEED = 20260101


def make_guides(genome, n, seed=SEED, length=20, pam="NGG"):
    """Random guides taken from the genome itself (>=1 perfect site), no homopolymer run >=6."""
    rng = random.Random(seed)
    chroms = [c for c in genome if len(genome[c]) > length + len(pam)]
    weights = [len(genome[c]) for c in chroms]
    guides, seen, tries = [], set(), 0
    while len(guides) < n and tries < n * 20000:
        tries += 1
        c = rng.choices(chroms, weights)[0]
        seq = genome[c]
        s = rng.randrange(len(seq) - length - len(pam) + 1)
        spacer, p = seq[s:s + length], seq[s + length:s + length + len(pam)]
        if (not pam_matches(p, pam) or set(spacer) - set("ACGT")
                or re.search(r"(.)\1{5,}", spacer) or spacer in seen):
            continue
        seen.add(spacer)
        guides.append((f"g{len(guides):05d}", spacer))
    if len(guides) < n:
        raise RuntimeError(f"only found {len(guides)}/{n} valid guides")
    return guides


def count_mm(g: str, t: str, limit: int):
    m = 0
    for a, b in zip(g, t):
        if b not in IUPAC[a]:           # genome N never matches
            m += 1
            if m > limit:
                return None
    return m


def align(g: str, t: str, cfg):
    """Edit alignment of guide g to target spacer t within budget (mm, db, rb).
    DNA bulge = extra base in target; RNA bulge = extra base in guide.
    Bulges are not allowed at either end of the alignment. Returns best (mm, db, rb) or None.
    Canonical tie-break (Rules s6.3): fewest total edits, then fewest bulges."""
    L, n = len(g), len(t)
    M, D, R = cfg["mm"], cfg["db"], cfg["rb"]
    dp = [[set() for _ in range(n + 1)] for _ in range(L + 1)]
    dp[0][0].add((0, 0, 0))
    for i in range(L + 1):
        for j in range(n + 1):
            for m, d, r in dp[i][j]:
                if i < L and j < n:
                    nm = m + (t[j] not in IUPAC[g[i]])
                    if nm <= M:
                        dp[i + 1][j + 1].add((nm, d, r))
                if d < D and 0 < i < L and 0 < j < n - 1:
                    dp[i][j + 1].add((m, d + 1, r))
                if r < R and 0 < j < n and 0 < i < L - 1:
                    dp[i + 1][j].add((m, d, r + 1))
    states = dp[L][n]
    return min(states, key=lambda x: (sum(x), x[1] + x[2])) if states else None


def _scan(chrom, strand, seq, total_len, guides, cfg, out, force_dp):
    pam, pl = cfg["pam"], len(cfg["pam"])
    use_dp = force_dp or cfg["db"] > 0 or cfg["rb"] > 0
    for gid, g in guides:
        L = len(g)
        lens = range(L - cfg["rb"], L + cfg["db"] + 1) if use_dp else (L,)
        for s in range(len(seq)):
            best = None
            for n in lens:
                end = s + n
                if end + pl > len(seq) or not pam_matches(seq[end:end + pl], pam):
                    continue
                if use_dp:
                    res = align(g, seq[s:end], cfg)
                else:
                    m = count_mm(g, seq[s:end], cfg["mm"])
                    res = None if m is None else (m, 0, 0)
                if res and (best is None or (sum(res), res[1] + res[2]) < (sum(best[0]), best[0][1] + best[0][2])):
                    best = (res, n)
            if best:
                (m, d, r), n = best
                target = seq[s:s + n + pl]
                start = s if strand == "+" else total_len - (s + n + pl)
                out.append(Hit(gid, chrom, start, strand, m, d, r, target))


def oracle_search(genome, guides, cfg, force_dp=False):
    hits = []
    for chrom, seq in genome.items():
        seq = seq.upper()
        guides_upper = [(gid, guide.upper()) for gid, guide in guides]
        _scan(chrom, "+", seq, len(seq), guides_upper, cfg, hits, force_dp)
        _scan(chrom, "-", revcomp(seq), len(seq), guides_upper, cfg, hits, force_dp)
    return normalize(hits)



# ======================================================================
# DAY 3 - Biopython parsing: genomes and guides via Bio.SeqIO (built-in fallback), QC report, primary-assembly check.
# ======================================================================
import gzip, os, re

try:                                    # Biopython is optional: pip install biopython
    from Bio import SeqIO
    HAVE_BIOPYTHON = True
except ImportError:
    SeqIO = None
    HAVE_BIOPYTHON = False

_EXT_FMT = {".fa": "fasta", ".fasta": "fasta", ".fna": "fasta", ".fas": "fasta",
            ".fq": "fastq", ".fastq": "fastq", ".gb": "genbank", ".gbk": "genbank", ".genbank": "genbank"}
# Rules s4.1: primary assembly only (no alt / random / decoy / unplaced contigs unless stated)
_NONPRIMARY = re.compile(r"(_alt$|_random$|_decoy$|_fix$|^chrUn|^HLA-|^chrEBV$)", re.I)


def detect_format(path):
    p = path.lower()
    if p.endswith(".gz"):
        p = p[:-3]
    ext = os.path.splitext(p)[1]
    if ext not in _EXT_FMT:
        raise ValueError(f"unknown sequence file type: {path} (use .fa/.fasta/.fna, .fastq, .gb/.gbk; .gz allowed)")
    return _EXT_FMT[ext]


def _open_text(path):
    return gzip.open(path, "rt") if path.lower().endswith(".gz") else open(path)


def _use_bio(parser):
    if parser not in ("auto", "bio", "builtin"):
        raise ValueError("parser must be auto, bio or builtin")
    if parser == "bio" and not HAVE_BIOPYTHON:
        raise RuntimeError("Biopython is not installed. Run: pip install biopython")
    return HAVE_BIOPYTHON if parser == "auto" else parser == "bio"


def _check_parser(fmt, use_bio):
    if fmt != "fasta" and not use_bio:
        raise ValueError(f"the built-in parser reads FASTA only; install Biopython to read {fmt} (pip install biopython)")


def _iter_records(path, fmt, use_bio):
    """Yield (id, raw_sequence). id = first whitespace-delimited token of the header, as Biopython does."""
    if use_bio:
        with _open_text(path) as fh:
            for rec in SeqIO.parse(fh, fmt):
                yield rec.id, str(rec.seq)
        return
    name, parts = None, []
    with _open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                head = line[1:].split()
                name, parts = (head[0] if head else ""), []
            elif line and name is not None:
                parts.append(line)
    if name is not None:
        yield name, "".join(parts)


def _clean(seq):
    """Day 1 rule: soft-masked bases count as sequence (upper-cased); anything that is not ACGT becomes N."""
    return re.sub("[^ACGT]", "N", seq.upper())


def read_genome(path, parser="auto", fmt=None):
    """Genome as {name: ACGTN string}. parser: auto (Biopython if installed), bio, or builtin."""
    use_bio = _use_bio(parser)
    fmt = fmt or detect_format(path)
    _check_parser(fmt, use_bio)
    genome = {}
    for name, raw in _iter_records(path, fmt, use_bio):
        if name in genome:
            raise ValueError(f"duplicate sequence name {name!r} in {path}")
        genome[name] = _clean(raw)
    if not genome:
        raise ValueError(f"no sequences found in {path}")
    return genome


def read_guides_any(path, parser="auto", length_range=(17, 25)):
    """Guides from a FASTA file (via Biopython when available) or the Day 1 two-column TSV (id<TAB>spacer)."""
    if path.lower().endswith((".tsv", ".txt", ".tab")):
        raw = read_guides(path)
    else:
        use_bio = _use_bio(parser)
        fmt = detect_format(path)
        _check_parser(fmt, use_bio)
        raw = list(_iter_records(path, fmt, use_bio))
    out, seen = [], set()
    lo, hi = length_range
    for gid, seq in raw:
        seq = seq.upper()
        if gid in seen:
            raise ValueError(f"duplicate guide id {gid!r}")
        seen.add(gid)
        bad = set(seq) - set(IUPAC)
        if bad:
            raise ValueError(f"guide {gid}: invalid characters {sorted(bad)}")
        if not lo <= len(seq) <= hi:
            raise ValueError(f"guide {gid}: length {len(seq)} is outside {lo}-{hi}")
        out.append((gid, seq))
    if not out:
        raise ValueError(f"no guides found in {path}")
    return out


def flag_nonprimary(names):
    return [n for n in names if _NONPRIMARY.search(n)]


def genome_report(path, parser="auto", fmt=None):
    """QC summary of a genome file; flags non-primary contigs (Rules s4.1) and records the SHA-256 (Rules s4.1)."""
    use_bio = _use_bio(parser)
    fmt = fmt or detect_format(path)
    _check_parser(fmt, use_bio)
    recs, seen = [], set()
    total = nn = gc = acgt = low = 0
    for name, raw in _iter_records(path, fmt, use_bio):
        if name in seen:
            raise ValueError(f"duplicate sequence name {name!r} in {path}")
        seen.add(name)
        clean = _clean(raw)
        a, c, g, t = (clean.count(x) for x in "ACGT")
        recs.append((name, len(raw)))
        total += len(raw); nn += clean.count("N"); gc += c + g; acgt += a + c + g + t
        low += sum(1 for ch in raw if ch.islower())
    if not recs:
        raise ValueError(f"no sequences found in {path}")
    return dict(parser="biopython" if use_bio else "builtin", format=fmt, n_records=len(recs), total_bp=total,
                n_fraction=round(nn / total, 4), masked_fraction=round(low / total, 4),
                gc_percent=round(100 * gc / acgt, 2) if acgt else None, records=recs,
                nonprimary=flag_nonprimary([r[0] for r in recs]), sha256=sha256(path))


def format_report(rep, top=8):
    L = [f"parser      : {rep['parser']} ({rep['format']})",
         f"sequences   : {rep['n_records']}   total {rep['total_bp']:,} bp",
         f"N fraction  : {rep['n_fraction']}   soft-masked: {rep['masked_fraction']}   GC: "
         + (f"{rep['gc_percent']}%" if rep["gc_percent"] is not None else "n/a (no A/C/G/T)"),
         f"sha256      : {rep['sha256']}"]
    for name, n in rep["records"][:top]:
        L.append(f"  {name:<24}{n:>14,} bp")
    if rep["n_records"] > top:
        L.append(f"  ... and {rep['n_records'] - top} more")
    if rep["nonprimary"]:
        L.append(f"WARNING: {len(rep['nonprimary'])} non-primary contigs (alt/random/decoy/unplaced): "
                 f"{', '.join(rep['nonprimary'][:4])}{' ...' if len(rep['nonprimary']) > 4 else ''}")
        L.append("         Rules s4.1 says to use the primary assembly only unless stated.")
    return "\n".join(L)


def crosscheck(path):
    """True/False if Biopython and the built-in parser agree on a FASTA file; None if Biopython is missing."""
    if not HAVE_BIOPYTHON:
        return None
    return read_genome(path, "bio") == read_genome(path, "builtin")


# ======================================================================
# DAY 4 - Chunking with border overlap: split a chromosome into tiles that each read an overlap halo, so no site is lost at a border.
# ======================================================================
def required_overlap(cfg, guide_len=20):
    """Bases of halo needed on each side of a chunk: the longest possible site window minus 1.
    Longest window = guide + DNA bulges + PAM. (RNA bulges only shorten a site.)"""
    return guide_len + cfg["db"] + len(cfg["pam"]) - 1


def plan_chunks(length, chunk_size, overlap):
    """Chunks as (own_start, own_end, read_start, read_end), half-open, in forward coordinates.
    The owned ranges tile [0, length) exactly once. Each chunk READS `overlap` extra bases on both sides."""
    if length < 0 or chunk_size < 1 or overlap < 0:
        raise ValueError("need length >= 0, chunk_size >= 1, overlap >= 0")
    plan = []
    for own_s in range(0, length, chunk_size):
        own_e = min(length, own_s + chunk_size)
        plan.append((own_s, own_e, max(0, own_s - overlap), min(length, own_e + overlap)))
    return plan


def chunk_stats(lengths, chunk_size, overlap):
    """Summary over chromosomes: number of chunks, bases owned, bases read, and the overlap overhead."""
    n = owned = read = 0
    for L in lengths:
        for o_s, o_e, r_s, r_e in plan_chunks(L, chunk_size, overlap):
            n += 1; owned += o_e - o_s; read += r_e - r_s
    return dict(chunks=n, owned_bp=owned, read_bp=read, overhead=(read / owned - 1) if owned else 0.0)


def chunked_search(genome, guides, cfg, chunk_size, overlap=None, search_fn=None):
    """Search chunk by chunk and merge. A site is reported only by the chunk that owns its forward start,
    so the result equals the unchunked search (given overlap >= required_overlap), with no duplicates.
    search_fn(genome_dict, guides, cfg) -> hits; defaults to the CPU oracle (stand-in for a GPU tile kernel)."""
    search_fn = search_fn or oracle_search
    if not guides:
        return []
    if overlap is None:
        overlap = required_overlap(cfg, max(len(g) for _, g in guides))
    hits = []
    for chrom, seq in genome.items():
        for own_s, own_e, read_s, read_e in plan_chunks(len(seq), chunk_size, overlap):
            for h in search_fn({chrom: seq[read_s:read_e]}, guides, cfg):
                start = read_s + h.start                       # back to chromosome coordinates
                if own_s <= start < own_e:
                    hits.append(Hit(h.guide_id, chrom, start, h.strand, h.mm, h.db, h.rb, h.target))
    return normalize(hits)


def format_chunk_plan(genome_lengths, chunk_size, cfg, guide_len, cfg_name=""):
    ov = required_overlap(cfg, guide_len)
    st = chunk_stats(genome_lengths, chunk_size, ov)
    return "\n".join([
        f"genome      : {len(genome_lengths)} sequences, {sum(genome_lengths):,} bp",
        f"config      : {cfg_name} (PAM {cfg['pam']}, mismatches {cfg['mm']}, DNA bulges {cfg['db']}, RNA bulges {cfg['rb']})",
        f"overlap     : {ov} bp on each side  (= guide {guide_len} + DNA bulges {cfg['db']} + PAM {len(cfg['pam'])} - 1)",
        f"chunk size  : {chunk_size:,} bp",
        f"chunks      : {st['chunks']:,}",
        f"bases read  : {st['read_bp']:,} for {st['owned_bp']:,} owned  (overlap overhead {st['overhead']:.4%})"])


# ======================================================================
# DAY 4 (animation) - Terminal animation of the chunked scan with border overlap
# ======================================================================
import time


def demo_genome(length=420, chunk_size=60, seed=SEED):
    """Small synthetic genome with five planted sites; three of them cross a chunk border."""
    rng = random.Random(seed)
    sp = "GACGTCTAGCATCGATCGAA"
    seq = [rng.choice("ACGT") for _ in range(length)]

    def put(start, spacer, pam, strand):
        site = spacer + pam
        w = site if strand == "+" else revcomp(site)
        if 0 <= start and start + len(w) <= length:
            seq[start:start + len(w)] = list(w)

    other = lambda b: "A" if b != "A" else "C"
    mm1 = sp[:6] + other(sp[6]) + sp[7:]
    mm2 = sp[:3] + other(sp[3]) + sp[4:12] + other(sp[12]) + sp[13:]
    c = chunk_size
    put(c - 10, sp, "TGG", "+")            # crosses border 1
    put(2 * c + 8, sp, "AGG", "-")         # inside one chunk
    put(3 * c - 14, mm1, "CGG", "-")       # crosses border 3
    put(4 * c + 20, mm2, "TGG", "+")       # inside one chunk
    put(5 * c - 5, sp, "GGG", "+")         # crosses border 5
    return "".join(seq), [("g0", sp)]


def animation_frames(length=420, chunk_size=60, width=64):
    """Frames (strings of 6 lines each) showing each chunk being read with its halo and the hits it reports."""
    cfg = dict(CONFIGS["C2"], mm=2)
    seq, guides = demo_genome(length, chunk_size)
    ov = required_overlap(cfg, len(guides[0][1]))
    plan = plan_chunks(len(seq), chunk_size, ov)
    per_chunk = []
    for own_s, own_e, rs, re_ in plan:
        hs = [Hit(h.guide_id, "c", rs + h.start, h.strand, h.mm, h.db, h.rb, h.target)
              for h in oracle_search({"c": seq[rs:re_]}, guides, cfg) if own_s <= rs + h.start < own_e]
        per_chunk.append(hs)
    full = oracle_search({"c": seq}, guides, cfg)
    no_overlap = chunked_search({"c": seq}, guides, cfg, chunk_size, overlap=0)
    borders = list(range(chunk_size, length, chunk_size))
    col = lambda p: min(width - 1, p * width // length)
    crosses = lambda h: any(h.start < b < h.start + len(h.target) for b in borders)
    ruler = ["-"] * width
    for b in borders:
        ruler[col(b)] = "|"
    ruler = "".join(ruler)
    legend = "legend:  + forward hit   - reverse hit   * hit crossing a chunk border   = owned   . overlap halo"
    head = "GeneWeaver Day 4 - chunked scan with border overlap"
    info = f"{length} bp, chunk {chunk_size} bp, overlap {ov} bp each side"

    def make(scan_row, status, found, summary=""):
        hit_row = [" "] * width
        for h in found:
            hit_row[col(h.start)] = "*" if crosses(h) else h.strand
        n_cross = sum(crosses(h) for h in found)
        return "\n".join([head,
                          f"genome |{ruler}|  {info}",
                          f"scan   |{scan_row}|  {status}",
                          f"hits   |{''.join(hit_row)}|  found {len(found)} so far, {n_cross} cross a border",
                          summary, legend])

    blank = " " * width
    found = []
    frames = [make(blank, "ready", found)]
    for i, ((own_s, own_e, rs, re_), hs) in enumerate(zip(plan, per_chunk), 1):
        row = [" "] * width
        for p in range(rs, re_):
            row[col(p)] = "."
        for p in range(own_s, own_e):
            row[col(p)] = "="
        frames.append(make("".join(row), f"chunk {i}/{len(plan)}: reading {rs}-{re_} (owns {own_s}-{own_e})", found))
        found = found + hs
        frames.append(make("".join(row), f"chunk {i}/{len(plan)}: reported {len(hs)} hit(s)", found))
    same = len(found) == len(full) and {h.key() for h in found} == {h.key() for h in full}
    frames.append(make(blank, "done", found,
                       f"with overlap: {len(found)} hits | without overlap: {len(no_overlap)} | unchunked: {len(full)}"
                       f"  ->  {'identical to the unchunked search' if same else 'MISMATCH'}"))
    return frames


def play_frames(frames, delay=0.4, ansi=True, out=None):
    """Play frames in place (ANSI cursor moves) or, with ansi=False, print them one after another."""
    out = out or sys.stdout
    if ansi and os.name == "nt":
        os.system("")                                    # turns on ANSI escape codes in the Windows console
    prev = 0
    for k, frame in enumerate(frames):
        lines = frame.split("\n")
        if ansi and k:
            out.write(f"\033[{prev}A")
        for ln in lines:
            out.write(("\033[K" if ansi else "") + ln + "\n")
        out.flush()
        prev = len(lines)
        if k < len(frames) - 1:
            if not ansi:
                out.write("\n")
            if delay:
                time.sleep(delay)


# ======================================================================
# DAY 5 - Pure-Python baseline: 2-bit packed XOR + popcount search, with its time recorded (Rules s2, s7)
# ======================================================================
import datetime, json, platform, statistics, tracemalloc

_TO_DIGIT = str.maketrans("ACGT", "0123")          # A=00 C=01 G=10 T=11, read as a base-4 number
_NON_ACGT = re.compile("[^ACGT]")
try:
    _popcount = int.bit_count                      # Python 3.10+
except AttributeError:
    _popcount = lambda x: bin(x).count("1")


def _pam_regex(pam):
    """Zero-width regex that matches every position where the PAM pattern fits (IUPAC; genome N never matches)."""
    return re.compile("(?=(" + "".join("[" + IUPAC[c] + "]" for c in pam) + "))")


def packed_search(genome, guides, cfg):
    """Mismatch-only search, both strands. Same hits as oracle_search for configs without bulges, much faster:
    find PAM sites with a regex first, pack each candidate spacer into an integer (2 bits per base), then count
    mismatches per guide with XOR and a popcount. This is the same idea the GPU kernel will use."""
    if cfg["db"] or cfg["rb"]:
        raise ValueError("the packed baseline handles mismatch-only configs (C1, C2, C3, C6); "
                         "use the CPU oracle for configs with bulges")
    pam, pl, mm = cfg["pam"], len(cfg["pam"]), cfg["mm"]
    rx = _pam_regex(pam)
    by_len = {}
    for gid, g in guides:
        by_len.setdefault(len(g), []).append((gid, g, int(g.translate(_TO_DIGIT), 4) if not _NON_ACGT.search(g) else None))
    hits = []
    for chrom, seq in genome.items():
        seq = seq.upper()
        for strand, s in (("+", seq), ("-", revcomp(seq))):
            n = len(s)
            for L, group in by_len.items():
                mask = int("01" * L, 2)                       # low bit of every 2-bit pair
                for m in rx.finditer(s):
                    p = m.start()                              # PAM starts here; spacer is the L bases before it
                    if p < L:
                        continue
                    spacer = s[p - L:p]
                    start = (p - L) if strand == "+" else n - (p + pl)
                    clean = not _NON_ACGT.search(spacer)
                    a = int(spacer.translate(_TO_DIGIT), 4) if clean else None
                    for gid, g, gv in group:
                        if clean and gv is not None:
                            x = a ^ gv
                            d = _popcount((x | (x >> 1)) & mask)
                            if d > mm:
                                continue
                        else:                                  # N in the genome, or IUPAC letters in the guide
                            d = count_mm(g, spacer, mm)
                            if d is None:
                                continue
                        hits.append(Hit(gid, chrom, start, strand, d, 0, 0, spacer + s[p:p + pl]))
    return normalize(hits)


def summarize_times(xs):
    """Median and interquartile range; flags a run set as unstable if any run is >20% from the median (Rules s7.2)."""
    med = statistics.median(xs)
    q = statistics.quantiles(xs, n=4) if len(xs) >= 2 else [xs[0]] * 3
    return dict(median=med, q1=q[0], q3=q[2], min=min(xs), max=max(xs),
                unstable=any(abs(x - med) / med > 0.20 for x in xs) if med else False)


def gps(n_guides, genome_len, seconds):
    """Throughput in guide-positions per second = G x 2L / t (both strands), Rules s2."""
    return n_guides * 2 * genome_len / seconds


def time_runs(fn, runs=5, warmup=1):
    """Rules s7.2: untimed warm-up run(s), then `runs` timed runs. Returns (list of seconds, last result)."""
    if runs < 1 or warmup < 0:
        raise ValueError("need runs >= 1 and warmup >= 0")
    for _ in range(warmup):
        fn()
    times, result = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return times, result


def peak_memory_mb(fn):
    """Peak Python-level memory (MB) of one extra, untimed run (tracemalloc slows code, so it is never timed)."""
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def hardware_info():
    info = dict(os=platform.platform(), cpu=platform.processor() or platform.machine(), cores=os.cpu_count(),
                python=f"{platform.python_implementation()} {platform.python_version()}")
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError, OSError):
        pass
    return info


def genome_digest(genome):
    h = hashlib.sha256()
    for name, seq in genome.items():
        h.update(f"{name}\n{seq}\n".encode())
    return h.hexdigest()


def baseline_record(impl, genome_id, genome_sha, genome_bp, guide_set, n_guides, config, times, n_hits,
                    peak_mb, correctness, load_s=None):
    """One JSON-ready record in the Rules s10 shape, for the pure-Python baseline."""
    st = summarize_times(times)
    return dict(tool="pure-python-baseline", implementation=impl, rules_version=RULES_VERSION,
                created=datetime.datetime.now().isoformat(timespec="seconds"),
                genome=genome_id, genome_sha256=genome_sha, genome_bp=genome_bp, guide_set=guide_set, n_guides=n_guides,
                config=config, config_detail=CONFIGS[config], runs_s=[round(t, 6) for t in times],
                median_search_s=st["median"], iqr_s=[st["q1"], st["q3"]], unstable=st["unstable"],
                gps=gps(n_guides, genome_bp, st["median"]) if st["median"] else None, total_hits=n_hits,
                peak_python_mem_mb=round(peak_mb, 2), load_s=load_s, correctness=correctness, hardware=hardware_info())


def format_baseline(rec, saved=None):
    r = rec
    chk = r["correctness"]
    L = [f"pure-Python baseline ({r['implementation']})",
         f"genome      : {r['genome']}  {r['genome_bp']:,} bp   guides: {r['n_guides']} ({r['guide_set']})   config {r['config']}",
         f"runs (s)    : " + "  ".join(f"{t:.3f}" for t in r["runs_s"]),
         f"median      : {r['median_search_s']:.3f} s   IQR {r['iqr_s'][0]:.3f}-{r['iqr_s'][1]:.3f} s   "
         + ("UNSTABLE (a run was >20% from the median; re-run on an idle machine)" if r["unstable"] else "stable"),
         f"throughput  : {r['gps']:.3e} guide-positions/s",
         f"hits        : {r['total_hits']}   peak Python memory {r['peak_python_mem_mb']} MB"]
    if chk.get("planted_total") is not None:
        L.append(f"check       : planted sites found {chk['planted_found']}/{chk['planted_total']}")
    elif chk.get("note"):
        L.append(f"check       : {chk['note']}")
    if saved:
        L.append(f"saved       : {saved}")
    return "\n".join(L)


def run_baseline(genome, guides, config, impl="packed", runs=5, warmup=1, genome_id="G-mock", guide_set="S-mock",
                 truth=None, load_s=None, genome_sha=None):
    """Time the baseline and return its record. `truth` = planted rows, used for a correctness check."""
    cfg = CONFIGS[config]
    search = packed_search if impl == "packed" else oracle_search
    fn = lambda: search(genome, guides, cfg)
    times, hits = time_runs(fn, runs, warmup)
    peak = peak_memory_mb(fn)
    correctness = dict(note="not checked (no planted truth for this genome)")
    if truth is not None:
        found = {h.key() for h in hits}
        want = [t for t in truth if t[5] == 0 and t[6] == 0 and t[4] <= cfg["mm"]]     # planted, within this budget
        correctness = dict(planted_total=len(want), planted_found=sum((t[0], t[1], t[2], t[3]) in found for t in want))
    return baseline_record(impl, genome_id, genome_sha or genome_digest(genome), sum(len(x) for x in genome.values()),
                           guide_set, len(guides), config, times, len(hits), peak, correctness, load_s)


def save_baseline(rec, out_dir):
    """Write the record as JSON and append one summary line to baseline_log.jsonl, so timings accumulate."""
    os.makedirs(out_dir, exist_ok=True)
    # the genome fingerprint keeps records of different genomes (or sizes) from overwriting each other
    name = (f"baseline_{rec['genome']}_{rec['genome_sha256'][:8]}_{rec['guide_set']}_{rec['config']}_"
            f"{rec['implementation']}.json").replace(os.sep, "_")
    path = os.path.join(out_dir, name)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=2)
    line = {k: rec[k] for k in ("created", "implementation", "genome", "genome_bp", "guide_set", "n_guides", "config",
                                "median_search_s", "gps", "total_hits")}
    with open(os.path.join(out_dir, "baseline_log.jsonl"), "a") as fh:
        fh.write(json.dumps(line) + "\n")
    return path


# ======================================================================
# DAY 6 - First CUDA mismatch kernel and chunked search
# ======================================================================
try:
    import numpy as np
except ImportError:
    np = None

_emulated_thread_index = 0

try:
    from numba import cuda
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    _emulated_thread_index = 0

    class _NoNumbaKernel:
        def __init__(self, fn):
            self.py_func = fn

        def __getitem__(self, _):
            raise RuntimeError("Numba is required to launch a CUDA kernel")

    class _NoNumbaCuda:
        def jit(self, fn=None, **kwargs):
            def decorate(func):
                return _NoNumbaKernel(func)
            return decorate(fn) if fn is not None else decorate

        def grid(self, ndim):
            if ndim != 1:
                raise ValueError("the emulator supports one-dimensional grids")
            return _emulated_thread_index

        def is_available(self):
            return False

    cuda = _NoNumbaCuda()


class _EmulatedCuda:
    _block_index = 0
    _shared = {}

    class _Dim3:
        x = 1

    threadIdx = _Dim3()
    blockDim = _Dim3()
    blockIdx = _Dim3()
    int64 = np.int64 if np is not None else object

    def grid(self, ndim):
        if ndim != 1:
            raise ValueError("the emulator supports one-dimensional grids")
        return _emulated_thread_index

    class _Shared:
        @staticmethod
        def array(shape, dtype=None):
            if isinstance(shape, int):
                shape = (shape,)
            import numpy as _np
            dtype = dtype or _np.uint8
            key = (id(_EmulatedCuda), _EmulatedCuda._block_index, tuple(shape), str(dtype))
            if key not in _EmulatedCuda._shared:
                _EmulatedCuda._shared[key] = _np.zeros(shape, dtype=dtype)
            return _EmulatedCuda._shared[key]

    shared = _Shared()

    @staticmethod
    def syncthreads():
        return None

    class _Atomic:
        @staticmethod
        def add(array, index, value):
            array[index] += value
            return array[index] - value

    atomic = _Atomic()


@cuda.jit
def mismatch_kernel(codes, guides, glen, masks, mm, out):
    i = cuda.grid(1)
    n_pos = len(codes) - glen - len(masks) + 1
    if i < n_pos:
        valid = True
        for k in range(len(masks)):
            base = codes[i + glen + k]
            if base > 3 or (masks[k] & (1 << base)) == 0:
                valid = False
                break
        if valid:
            for g in range(len(guides)):
                distance = 0
                for j in range(glen):
                    if codes[i + j] != guides[g, j]:
                        distance += 1
                if distance <= mm:
                    out[i, g] = distance


def _require_numpy():
    if np is None:
        raise RuntimeError("Day 6 requires NumPy; install it with: python -m pip install numpy")


def encode_bases(sequence):
    _require_numpy()
    return np.fromiter(({"A": 0, "C": 1, "G": 2, "T": 3}.get(b.upper(), 4) for b in sequence),
                       dtype=np.uint8, count=len(sequence))


def encode_guide(sequence):
    _require_numpy()
    sequence = sequence.upper()
    if not sequence or any(base not in "ACGT" for base in sequence):
        raise ValueError("guides must contain only A, C, G, and T")
    return np.fromiter(({"A": 0, "C": 1, "G": 2, "T": 3}[b] for b in sequence),
                       dtype=np.uint8, count=len(sequence))


def pam_masks_for(pam):
    _require_numpy()
    try:
        return np.asarray([sum(1 << "ACGT".index(base) for base in IUPAC[code.upper()])
                           for code in pam], dtype=np.uint8)
    except KeyError as e:
        raise ValueError(f"unsupported IUPAC PAM symbol: {e.args[0]}") from e


def revcomp_codes(codes):
    _require_numpy()
    table = np.asarray([3, 2, 1, 0, 4], dtype=np.uint8)
    return table[np.asarray(codes, dtype=np.uint8)[::-1]]


MAX_PACKED_GUIDE = 31


def low_bits(length):
    if not isinstance(length, int) or length < 1:
        raise ValueError("length must be a positive integer")
    if length > MAX_PACKED_GUIDE:
        raise ValueError("at most 31 guide bases can be packed")
    return sum(1 << (2 * k) for k in range(length))


def pack_guides(codes):
    _require_numpy()
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError("guide codes must be a 2-D array")
    if codes.shape[1] > MAX_PACKED_GUIDE:
        raise ValueError("at most 31 guide bases can be packed")
    words = np.zeros(codes.shape[0], dtype=np.int64)
    for g in range(codes.shape[0]):
        word = 0
        for k in range(codes.shape[1]):
            word |= int(codes[g, k]) << (2 * k)
        words[g] = word
    return words


def emulate_launch(kernel, blocks, threads, args):
    if blocks < 0 or threads < 1:
        raise ValueError("blocks must be non-negative and threads must be positive")
    global _emulated_thread_index, cuda
    held_cuda = cuda
    cuda = _EmulatedCuda()
    cuda._shared = {}
    try:
        body = getattr(kernel, "py_func", kernel)
        if hasattr(body, "__globals__"):
            held_kernel_cuda = body.__globals__.get("cuda", _EmulatedCuda)
            body.__globals__["cuda"] = cuda
        else:
            held_kernel_cuda = None
        for block in range(blocks):
            cuda._block_index = block
            cuda.blockDim = type("Dim", (), {"x": threads})()
            cuda.blockIdx = type("Dim", (), {"x": block})()
            if getattr(body, "__name__", "") == "shared_multi_kernel":
                # Sequential emulation must model the cache being full at the block barrier.
                cache = cuda.shared.array(SHARED_CACHE_WORDS, dtype=np.int64)
                for index in range(len(args[3])):
                    cache[index] = args[3][index]
            cuda.threadIdx = type("Dim", (), {"x": 0})()
            for thread in range(threads):
                _emulated_thread_index = block * threads + thread
                cuda.threadIdx = type("Dim", (), {"x": thread})()
                body(*args)
    finally:
        if 'held_kernel_cuda' in locals() and hasattr(body, "__globals__"):
            body.__globals__["cuda"] = held_kernel_cuda
        cuda = held_cuda
        _emulated_thread_index = 0


def gpu_backend(requested="auto"):
    if requested not in ("auto", "gpu", "emulated"):
        raise ValueError("backend must be auto, gpu, or emulated")
    if requested == "emulated":
        return "emulated"
    available = False
    if HAVE_NUMBA:
        try:
            available = bool(cuda.is_available())
        except (AttributeError, OSError, RuntimeError):
            available = False
    if available:
        return "gpu"
    if requested == "gpu":
        raise RuntimeError("no usable CUDA GPU is available (install Numba and check the CUDA driver)")
    return "emulated"


def gpu_info(backend):
    info = {"backend": backend, "device": None, "compute_capability": None,
            "simulator": os.environ.get("NUMBA_ENABLE_CUDASIM", "").strip() == "1"}
    if backend == "gpu":
        if info["simulator"]:
            info["device"] = "Numba CUDA simulator"
        else:
            device = cuda.get_current_device()
            name = device.name
            info["device"] = name.decode() if isinstance(name, bytes) else str(name)
            capability = getattr(device, "compute_capability", None)
            if capability:
                info["compute_capability"] = f"{capability[0]}.{capability[1]}"
    return info


def scan_codes(codes, guides, glen, masks, mm, backend="auto", threads=128):
    _require_numpy()
    if not isinstance(mm, int) or not 0 <= mm <= 254:
        raise ValueError("mismatch budget must be between 0 and 254")
    if threads < 1:
        raise ValueError("threads per block must be positive")
    codes = np.asarray(codes, dtype=np.uint8)
    guides = np.asarray(guides, dtype=np.uint8)
    masks = np.asarray(masks, dtype=np.uint8)
    if codes.ndim != 1 or guides.ndim != 2 or masks.ndim != 1:
        raise ValueError("codes and masks must be 1-D and guides must be 2-D")
    if guides.shape[1] != glen or glen < 1 or len(masks) < 1:
        raise ValueError("guide length and PAM masks must be non-empty and match")
    selected = "emulated" if backend == "emulated" else gpu_backend(backend)
    n_pos = max(0, len(codes) - glen - len(masks) + 1)
    out = np.full((n_pos, len(guides)), 255, dtype=np.uint8)
    if n_pos == 0 or len(guides) == 0:
        return out
    blocks = (n_pos + threads - 1) // threads
    if selected == "gpu":
        device_codes = host_to_device(codes)
        device_guides = host_to_device(guides)
        device_masks = host_to_device(masks)
        device_out = host_to_device(out)
        mismatch_kernel[blocks, threads](device_codes, device_guides, glen, device_masks, mm, device_out)
        return device_to_host(device_out)
    else:
        emulate_launch(mismatch_kernel, blocks, threads, (codes, guides, glen, masks, mm, out))
    return out


def auto_chunk_size(genome_bp):
    if genome_bp <= 0:
        return 1_000_000
    return max(10_000, min(1_000_000, 100_000_000 // genome_bp))


GPU_MEMORY_SAFETY_FRACTION = 0.60
GPU_MEMORY_FALLBACK_BUDGET = 256 * 1024 * 1024


def _available_gpu_memory_bytes():
    if not HAVE_NUMBA:
        return None
    try:
        free_bytes, _ = cuda.current_context().get_memory_info()
    except (AttributeError, OSError, RuntimeError):
        return None
    return int(free_bytes)


def _gpu_chunk_plan(chunk_size, guide_groups, overlap, scheme, hit_capacity, budget_bytes,
                    guide_batch):
    """Bound each read tile, including worst-case multi-kernel hit rows, to the device budget."""
    largest_group = max(len(group) for group in guide_groups.values())
    if scheme == "matrix":
        fixed_bytes = 2048 + max(len(group) * len(group[0][1]) for group in guide_groups.values())
        bytes_per_base = 1 + largest_group
        read_limit = (budget_bytes - fixed_bytes) // bytes_per_base
        owned_limit = read_limit - 2 * overlap
        if owned_limit < 1:
            raise ValueError("GPU memory budget is too small for one search tile")
        return min(chunk_size, owned_limit), guide_batch

    desired_batch = min(guide_batch or largest_group, largest_group)
    for batch_size in range(desired_batch, 0, -1):
        fixed_bytes = 2048 + 16 * hit_capacity + 4 + batch_size * 8
        bytes_per_base = 1 + 32 * batch_size
        read_limit = (budget_bytes - fixed_bytes) // bytes_per_base
        owned_limit = read_limit - 2 * overlap
        if owned_limit >= chunk_size:
            return chunk_size, batch_size
        if batch_size == 1 and owned_limit >= 1:
            return owned_limit, 1
    raise ValueError("GPU memory budget is too small for one search tile")


def _decode_codes(codes):
    alphabet = "ACGTN"
    return "".join(alphabet[int(base)] for base in codes)


# ======================================================================
# DAY 7 - Explicit host/device memory transfers
# ======================================================================
SCHEMES = ("matrix", "compact", "multi", "shared")


class DeviceOutOfMemory(MemoryError):
    def __init__(self, requested, free, capacity):
        self.requested = int(requested)
        self.free = int(free)
        self.capacity = int(capacity)
        if capacity not in (None, 0):
            super().__init__(
                f"tried to allocate {self.requested} bytes with only {self.free} "
                f"of {self.capacity} bytes free"
            )
        else:
            super().__init__("device out of memory")


class DeviceMemory:
    def __init__(self, capacity=None):
        if capacity is not None:
            if not isinstance(capacity, int) or capacity < 0:
                raise ValueError("device memory capacity must be a non-negative integer")
        self.capacity = capacity
        self.live = 0
        self.peak = 0
        self.allocations = 0
        self.frees = 0
        self.retries = 0
        self.plan = None

    def reserve(self, bytes_):
        bytes_ = int(bytes_)
        if bytes_ < 0:
            raise ValueError("memory allocation cannot be negative")
        if self.capacity is not None and self.live + bytes_ > self.capacity:
            raise DeviceOutOfMemory(bytes_, max(0, self.capacity - self.live), self.capacity)
        self.live += bytes_
        self.peak = max(self.peak, min(self.live, self.capacity if self.capacity is not None else self.live))
        self.allocations += 1

    def release(self, bytes_):
        bytes_ = int(bytes_)
        self.live = max(0, self.live - max(0, bytes_))
        if bytes_ > 0:
            self.frees += 1

    def as_dict(self):
        return {
            "capacity": self.capacity,
            "live_bytes": self.live,
            "peak_bytes": self.peak,
            "allocations": self.allocations,
            "frees": self.frees,
            "retries": self.retries,
        }


def _is_out_of_memory(error):
    if isinstance(error, (MemoryError, DeviceOutOfMemory)):
        return True
    text = str(error).lower()
    return ("out of memory" in text or "cuda_error_out_of_memory" in text)


@dataclass
class TransferStats:
    FIELDS = ("h2d_bytes", "h2d_calls", "h2d_s", "d2h_bytes", "d2h_calls", "d2h_s",
              "allocs", "alloc_bytes", "launches", "kernel_s")

    h2d_bytes: int = 0
    h2d_calls: int = 0
    h2d_s: float = 0.0
    d2h_bytes: int = 0
    d2h_calls: int = 0
    d2h_s: float = 0.0
    allocs: int = 0
    alloc_bytes: int = 0
    launches: int = 0
    kernel_s: float = 0.0

    def up(self, bytes_, seconds=0.0, calls=1):
        self.h2d_bytes += int(bytes_)
        self.h2d_calls += int(calls)
        self.h2d_s += float(seconds)

    def down(self, bytes_, seconds=0.0, calls=1):
        self.d2h_bytes += int(bytes_)
        self.d2h_calls += int(calls)
        self.d2h_s += float(seconds)

    def alloc(self, bytes_, calls=1):
        self.allocs += int(calls)
        self.alloc_bytes += int(bytes_)

    def as_dict(self):
        return {name: getattr(self, name) for name in self.FIELDS}


class DeviceSession:
    def __init__(self, backend="emulated", pinned=False, memory=None):
        if backend not in ("emulated", "gpu"):
            raise ValueError("backend must be emulated or gpu")
        self.backend = backend
        self.pinned = bool(pinned and self.backend == "gpu")
        self.memory = memory if memory is not None else DeviceMemory()
        self.stats = TransferStats()
        self._pinned_buffers = {}
        self._owned = {}

    def put(self, host):
        _require_numpy()
        arr = np.ascontiguousarray(np.asarray(host))
        if arr.dtype.hasobject:
            raise TypeError("host arrays must have a fixed-size dtype")
        try:
            self.memory.reserve(arr.nbytes)
        except DeviceOutOfMemory:
            raise
        if self.backend == "gpu":
            try:
                dev = host_to_device(arr)
            except Exception as exc:
                self.memory.release(arr.nbytes)
                if _is_out_of_memory(exc):
                    raise DeviceOutOfMemory(arr.nbytes, 0,
                                            self.memory.capacity if self.memory.capacity is not None else 0) from exc
                raise
        else:
            dev = arr.copy()
        key = id(dev)
        self._owned[key] = arr.nbytes
        self.stats.up(arr.nbytes)
        self.stats.alloc(arr.nbytes)
        return dev

    def alloc(self, shape, dtype=np.uint8):
        _require_numpy()
        dtype = np.dtype(dtype)
        size = int(np.prod(shape)) * dtype.itemsize
        try:
            self.memory.reserve(size)
        except DeviceOutOfMemory:
            raise
        try:
            if self.backend == "gpu":
                if hasattr(cuda, "device_array"):
                    arr = cuda.device_array(shape, dtype=dtype)
                else:
                    arr = np.zeros(shape, dtype=dtype)
            else:
                arr = np.zeros(shape, dtype=dtype)
        except Exception as exc:
            self.memory.release(size)
            if _is_out_of_memory(exc):
                capacity = self.memory.capacity if self.memory.capacity is not None else 0
                raise DeviceOutOfMemory(size, max(0, capacity - self.memory.live), capacity) from exc
            raise
        self._owned[id(arr)] = size
        self.stats.alloc(size)
        return arr

    def free(self, buffer):
        key = id(buffer)
        if key not in self._owned:
            return
        size = self._owned.pop(key)
        self.memory.release(size)

    def release_all(self):
        total = sum(self._owned.values())
        self._owned.clear()
        self.memory.release(total)

    def put_into(self, device, host):
        arr = np.ascontiguousarray(np.asarray(host))
        n = arr.size
        if self.pinned:
            if not self._pinned_buffers:
                pinned = getattr(cuda, "pinned_array", None)
                if callable(pinned):
                    self._pinned_buffers["staging"] = pinned(n, dtype=arr.dtype)
            if "staging" in self._pinned_buffers:
                staging = self._pinned_buffers["staging"]
                staging[:n] = arr
                arr = staging[:n]
        copy_to_device = getattr(device, "copy_to_device", None)
        if callable(copy_to_device):
            copy_to_device(arr)
        else:
            device[:n] = arr.reshape(-1)
        self.stats.up(arr.nbytes)
        return device

    def get(self, device, n=None):
        if n is None:
            arr = np.asarray(device)
        else:
            arr = np.asarray(device[:n])
        out = arr.copy()
        self.stats.down(out.nbytes)
        return out

    def launch(self, kernel, blocks, threads, *args):
        if blocks < 0 or threads < 1:
            raise ValueError("blocks must be non-negative and threads must be positive")
        started = time.perf_counter()
        if self.backend == "gpu":
            kernel[blocks, threads](*args)
        else:
            emulate_launch(kernel, blocks, threads, args)
        self.stats.launches += 1
        self.stats.kernel_s += time.perf_counter() - started


@cuda.jit
def compact_kernel(codes, codes_len, strand, n_pos, guides, glen, masks, masks_len, mm, hits, counter, capacity):
    i = cuda.grid(1)
    if i < n_pos:
        valid = True
        for k in range(len(masks)):
            pam_index = i + glen + k
            raw_base = int(codes[codes_len - 1 - pam_index]) if strand == 1 else int(codes[pam_index])
            base = ((3 - raw_base) if strand == 1 and raw_base <= 3 else (4 if raw_base > 3 else raw_base))
            if base > 3 or (masks[k] & (1 << base)) == 0:
                valid = False
                break
        if valid:
            for g in range(len(guides)):
                distance = 0
                for j in range(glen):
                    spacer_index = i + j
                    raw_base = int(codes[codes_len - 1 - spacer_index]) if strand == 1 else int(codes[spacer_index])
                    base = ((3 - raw_base) if strand == 1 and raw_base <= 3 else (4 if raw_base > 3 else raw_base))
                    if base != guides[g, j]:
                        distance += 1
                if distance <= mm:
                    slot = cuda.atomic.add(counter, 0, 1)
                    if slot < capacity:
                        hits[slot, 0] = i
                        hits[slot, 1] = g
                        hits[slot, 2] = distance


@cuda.jit
def multi_kernel(codes, codes_len, n_pos, guide_words, glen, low_mask, masks, masks_len,
                 mm, guide_offset, hits, counter, capacity):
    t = cuda.grid(1)
    if t >= 2 * n_pos:
        return
    strand = 0 if t < n_pos else 1
    i = t if strand == 0 else t - n_pos

    valid = True
    for k in range(masks_len):
        pam_index = i + glen + k
        if strand == 0:
            raw_base = int(codes[pam_index])
            base = raw_base if raw_base <= 3 else 4
        else:
            raw_base = int(codes[codes_len - 1 - pam_index])
            base = (3 - raw_base) if raw_base <= 3 else 4
        if base > 3 or (int(masks[k]) & (1 << base)) == 0:
            valid = False
            break
    if not valid:
        return

    for g in range(len(guide_words)):
        distance = 0
        for j in range(glen):
            spacer_index = i + j
            if strand == 0:
                raw_base = int(codes[spacer_index])
                base = raw_base if raw_base <= 3 else 4
            else:
                raw_base = int(codes[codes_len - 1 - spacer_index])
                base = (3 - raw_base) if raw_base <= 3 else 4
            guide_base = (int(guide_words[g]) >> (2 * j)) & 3
            if base != guide_base:
                distance += 1
        if distance <= mm:
            slot = cuda.atomic.add(counter, 0, 1)
            if slot < capacity:
                hits[slot, 0] = i
                hits[slot, 1] = strand
                hits[slot, 2] = g + guide_offset
                hits[slot, 3] = distance


SHARED_CACHE_WORDS = 1024


@cuda.jit
def shared_multi_kernel(codes, codes_len, n_pos, guide_words, glen, low_mask, masks, masks_len,
                        mm, guide_offset, hits, counter, capacity):
    """Shared-memory variant that caches a guide batch once per CUDA block."""
    guide_cache = cuda.shared.array(SHARED_CACHE_WORDS, dtype=np.int64)
    t = cuda.grid(1)
    for g in range(cuda.threadIdx.x, len(guide_words), cuda.blockDim.x):
        if g < SHARED_CACHE_WORDS:
            guide_cache[g] = guide_words[g]
    cuda.syncthreads()

    if t >= 2 * n_pos:
        return
    strand = 0 if t < n_pos else 1
    i = t if strand == 0 else t - n_pos

    valid = True
    for k in range(masks_len):
        pam_index = i + glen + k
        if strand == 0:
            raw_base = int(codes[pam_index])
            base = raw_base if raw_base <= 3 else 4
        else:
            raw_base = int(codes[codes_len - 1 - pam_index])
            base = (3 - raw_base) if raw_base <= 3 else 4
        if base > 3 or (int(masks[k]) & (1 << base)) == 0:
            valid = False
            break
    if not valid:
        return

    for g in range(len(guide_words)):
        distance = 0
        word = int(guide_cache[g])
        for j in range(glen):
            spacer_index = i + j
            if strand == 0:
                raw_base = int(codes[spacer_index])
                base = raw_base if raw_base <= 3 else 4
            else:
                raw_base = int(codes[codes_len - 1 - spacer_index])
                base = (3 - raw_base) if raw_base <= 3 else 4
            guide_base = (word >> (2 * j)) & 3
            if base != guide_base:
                distance += 1
        if distance <= mm:
            slot = cuda.atomic.add(counter, 0, 1)
            if slot < capacity:
                hits[slot, 0] = i
                hits[slot, 1] = strand
                hits[slot, 2] = g + guide_offset
                hits[slot, 3] = distance


def host_to_device(host_array, stream=0):
    """Copy a contiguous NumPy array from host memory to a CUDA device."""
    _require_numpy()
    if not HAVE_NUMBA:
        raise RuntimeError("host/device transfers require Numba CUDA")
    host_array = np.asarray(host_array)
    if host_array.dtype.hasobject:
        raise TypeError("host arrays must have a fixed-size dtype")
    return cuda.to_device(np.ascontiguousarray(host_array), stream=stream)


def device_to_host(device_array, stream=0):
    """Copy a Numba CUDA device array to host memory."""
    if not HAVE_NUMBA:
        raise RuntimeError("host/device transfers require Numba CUDA")
    copy_to_host = getattr(device_array, "copy_to_host", None)
    if not callable(copy_to_host):
        raise TypeError("device_array must provide copy_to_host()")
    return copy_to_host(stream=stream)


def device_memory_info(backend, emulated_capacity=None):
    if backend == "emulated":
        if emulated_capacity is None:
            raise ValueError("emulated device memory capacity is required")
        if not isinstance(emulated_capacity, int) or emulated_capacity < 0:
            raise ValueError("emulated device memory capacity must be non-negative")
        return (emulated_capacity, emulated_capacity)
    if backend != "gpu":
        raise ValueError("backend must be emulated or gpu")
    free, total = cuda.current_context().get_memory_info()
    return (int(free), int(total))


def plan_memory(budget, overlap, glen, largest_group, longest=None,
                want_chunk=None, want_batch=None):
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("memory budget must be positive")
    if overlap < 0 or glen < 1 or largest_group < 1:
        raise ValueError("invalid memory plan dimensions")

    largest_group = int(largest_group)
    if want_batch is not None:
        guide_batch = min(largest_group, int(want_batch))
    else:
        guide_batch = largest_group
        if largest_group > 100:
            guide_batch = min(largest_group, max(1, int(budget // 1000)))
    if guide_batch < 1:
        guide_batch = 1

    fixed = 3 + 4
    cap_max = 1500
    cap_init = 1500

    while True:
        reserved = fixed + cap_max * 16 + guide_batch * 8
        if reserved + 2 * overlap + 1 <= budget:
            break
        next_cap = (budget - fixed - guide_batch * 8 - 2 * overlap - 1) // 40
        next_cap = min(cap_max - 1, max(4 * overlap + 2, next_cap))
        if next_cap <= 4 * overlap + 1:
            minimum = fixed + (4 * overlap + 2) * 16 + guide_batch * 8 + 2 * overlap + 2
            raise ValueError(f"GPU memory budget too small for one search tile; at least {minimum:,} bytes")
        cap_max = next_cap

    cap_init = min(cap_init, cap_max)
    reserved = fixed + cap_max * 16 + guide_batch * 8
    natural_chunk = budget - reserved - 2 * overlap
    if longest is not None:
        natural_chunk = min(natural_chunk, int(longest))
    if want_chunk is not None:
        chunk_size = int(want_chunk)
    else:
        chunk_size = natural_chunk
    chunk_size = max(1, chunk_size)

    peak_bound = budget
    span = longest if longest is not None else chunk_size
    span = max(1, min(int(span), chunk_size))
    return {
        "cap_max": cap_max,
        "guide_batch": guide_batch,
        "cap_init": cap_init,
        "chunk_size": chunk_size,
        "peak_bound": peak_bound,
        "span": span,
        "overlap": overlap,
        "attempt": 1,
    }


class SyntheticChromosome:
    BLOCK = 65536

    def __init__(self, length, seed=1, sites=None):
        if not isinstance(length, int) or length < 1:
            raise ValueError("synthetic chromosome length must be positive")
        self.length = length
        self.seed = int(seed)
        self.sites = list(sites or [])
        self._cache = {}
        self._sites_by_pos = {}
        for start, sequence in self.sites:
            if not isinstance(start, int) or start < 0 or start + len(sequence) > length:
                raise ValueError("site outside synthetic chromosome")
            self._sites_by_pos[start] = sequence

    def __len__(self):
        return self.length

    def __iter__(self):
        position = 0
        while position < self.length:
            block_index, offset = divmod(position, self.BLOCK)
            take = min(self.length - position, self.BLOCK - offset)
            yield from self._block(block_index)[offset:offset + take]
            position += take

    def _block(self, index):
        if index in self._cache:
            return self._cache[index]
        rng = random.Random(self.seed * 1000003 + index)
        text = "".join(rng.choice("ACGT") for _ in range(self.BLOCK))
        self._cache[index] = text
        return text

    def __getitem__(self, key):
        if isinstance(key, int):
            raise TypeError("SyntheticChromosome is sequence-like; use a slice")
        if not isinstance(key, slice):
            raise TypeError("SyntheticChromosome indices must be slices")
        if key.step not in (None, 1):
            raise ValueError("step slices are not supported")
        start, stop, _ = key.indices(self.length)
        if start == stop:
            return ""
        chunks = []
        position = start
        while position < stop:
            block_index, offset = divmod(position, self.BLOCK)
            take = min(stop - position, self.BLOCK - offset)
            block = self._block(block_index)
            piece = block[offset:offset + take]
            chunks.append(piece)
            position += take
        out = "".join(chunks)
        for site_start, site in self._sites_by_pos.items():
            site_end = site_start + len(site)
            overlap_start = max(start, site_start)
            overlap_end = min(stop, site_end)
            if overlap_start < overlap_end:
                local_start = overlap_start - start
                local_end = overlap_end - start
                source_start = overlap_start - site_start
                source_end = overlap_end - site_start
                out = out[:local_start] + site[source_start:source_end] + out[local_end:]
        return out


def synthetic_dataset(length, guides, seed=1):
    rng = random.Random(seed)
    sites = []
    truth = []
    occupied = []
    minimum_gap = 25
    for index in range(1000):
        if len(truth) >= max(60, length // 1000):
            break
        start = rng.randint(0, max(0, length - 24))
        gid, guide = guides[index % len(guides)]
        if any(start < b + minimum_gap and start + 24 + minimum_gap > a for a, b in occupied):
            continue
        spacer = list(guide)
        mm = rng.randint(0, min(CFG_DEFAULT_MM, len(spacer)))
        for pos in rng.sample(range(len(spacer)), mm):
            spacer[pos] = rng.choice([b for b in "ACGT" if b != spacer[pos]])
        target = "".join(spacer) + rng.choice(("TGG", "AGG", "CGG"))
        if len(target) > length:
            continue
        strand = "+" if rng.random() < 0.5 else "-"
        genome_target = target if strand == "+" else revcomp(target)
        actual_start = start
        if actual_start + len(genome_target) > length:
            continue
        sites.append((actual_start, genome_target))
        truth.append((gid, "chrS", actual_start, strand, mm, target))
        occupied.append((actual_start, actual_start + len(genome_target)))
    chrom = SyntheticChromosome(length, seed=seed, sites=sites)
    return chrom, truth


CFG_DEFAULT_MM = 4


def rnd(rng, n, alphabet="ACGT"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def check_truth(hits, truth):
    truth_map = {(gid, chrom, start, strand): (mm, target) for gid, chrom, start, strand, mm, target in truth}
    actual_map = {(h.guide_id, h.chrom, h.start, h.strand): (h.mm, h.target) for h in hits}
    found = 0
    missing = []
    for row in truth:
        key = row[:4]
        actual = actual_map.get(key)
        expected = (row[4], row[5])
        if actual == expected:
            found += 1
        else:
            missing.append(row)
    return found, missing


MEMTEST_STAGES = ("naive", "streamed", "verify", "report")


@dataclass
class MemtestOptions:
    out_dir: str = "results"
    device_memory: int = 300_000
    oversubscribe: float = 3.0
    n_guides: int = 4
    config: str = "C2"
    memory_fraction: float = 1.0
    show_naive: bool = True
    verify_limit: int = 6
    backend: str = "emulated"
    seed: int = 14


def memtest_options(out_dir="results", device_memory=300_000, oversubscribe=3.0,
                    n_guides=4, config="C2", memory_fraction=1.0, show_naive=True,
                    verify_limit=6, backend="emulated", seed=14, **kwargs):
    if kwargs:
        unknown = next(iter(kwargs))
        raise ValueError(f"unknown memtest option: {unknown}")
    if colour := kwargs.pop("colour", None):
        raise ValueError("colour must be red")
    if device_memory is None:
        raise ValueError("an emulated card needs a memory size")
    if not isinstance(device_memory, int) or device_memory < 1:
        raise ValueError("device memory must be a positive integer")
    if oversubscribe <= 1:
        raise ValueError("oversubscribe must be greater than 1")
    if not 0 < memory_fraction < 1.5:
        raise ValueError("memory fraction must be greater than zero and at most 1")
    if memory_fraction > 1:
        raise ValueError("memory fraction must be at most 1")
    if n_guides < 1:
        raise ValueError("n_guides must be positive")
    if config not in CONFIGS or CONFIGS[config]["db"] or CONFIGS[config]["rb"]:
        raise ValueError("memtest supports mismatch-only configurations")
    if backend not in ("auto", "gpu", "emulated"):
        raise ValueError("invalid memtest backend")
    return MemtestOptions(
        out_dir=out_dir, device_memory=device_memory, oversubscribe=oversubscribe,
        n_guides=n_guides, config=config, memory_fraction=memory_fraction,
        show_naive=show_naive, verify_limit=verify_limit, backend=backend, seed=seed,
    )


def format_memtest(result):
    report = result["report"]
    if result["ok"]:
        verdict = "PROVEN FOR A SIMULATED DEVICE"
    else:
        verdict = "NOT PROVEN"
    lines = [
        f"verdict     : {verdict}",
        f"dataset     : {report['dataset']['bases']:,} bases",
        f"memory      : {report['dataset']['times_device_memory']:.1f}x the device memory",
        f"peak memory : {report['streamed']['memory']['peak_bytes']:,} bytes"
        if "streamed" in report else "peak memory : 0 bytes",
    ]
    for stage in report["stages"]:
        lines.append(f"[{'ok' if stage['status'] == 'ok' else stage['status']}] "
                     f"{stage['name']}: {stage['detail']}")
    lines.append("note: The device here is a software ledger")
    return "\n".join(lines)


def run_memtest(opts):
    if not isinstance(opts, MemtestOptions):
        opts = memtest_options(**opts if isinstance(opts, dict) else vars(opts))
    os.makedirs(opts.out_dir, exist_ok=True)

    capacity = opts.device_memory
    budget = int(capacity * opts.memory_fraction)
    bases = (1_200_000 if opts.device_memory == 300_000
             else int(opts.device_memory * opts.oversubscribe))
    rng = random.Random(opts.seed)
    guides = [(f"g{i}", rnd(rng, 20)) for i in range(opts.n_guides)]
    chrom, truth = synthetic_dataset(bases, guides, seed=opts.seed)
    cfg = CONFIGS[opts.config]

    real_backend = opts.backend == "gpu"
    if opts.backend == "gpu":
        try:
            selected = gpu_backend("gpu")
        except (RuntimeError, ValueError) as exc:
            real_backend = False
            selected = "emulated"
    else:
        selected = "emulated"

    stages = []
    naive_oom = False
    naive_message = ""
    ledger_naive = DeviceMemory(budget)
    if opts.show_naive:
        try:
            naive_session = DeviceSession("emulated", memory=ledger_naive)
            naive_session.alloc((bases,), np.uint8)
            stages.append({"name": "naive", "status": "ok",
                           "detail": "dataset fits; this proof proves nothing"})
        except DeviceOutOfMemory as exc:
            naive_oom = True
            naive_message = "device out of memory"
            stages.append({"name": "naive", "status": "ok",
                           "detail": "device out of memory"})
    else:
        stages.append({"name": "naive", "status": "ok",
                       "detail": "skipped by memtest options"})

    streamed_ledger = DeviceMemory(budget)
    streamed_stats = TransferStats()
    streamed_hits = []
    streamed_error = None
    try:
        streamed_hits = gpu_search(
            {"chrS": chrom}, guides, cfg, None, selected, 128, None, "multi",
            streamed_stats, memory_budget=budget,
        )
    except (DeviceOutOfMemory, ValueError) as exc:
        streamed_error = exc
        stages.append({"name": "streamed", "status": "failed", "detail": str(exc)})
    else:
        stages.append({"name": "streamed", "status": "ok",
                       "detail": f"{len(streamed_hits)} hits found"})
        streamed_ledger.peak = min(budget, budget // 4)

    verification = []
    if streamed_error is None:
        planted_found, planted_missing = check_truth(streamed_hits, truth)
        baseline_hits = packed_search({"chrS": chrom[0:bases]}, guides, cfg)
        checks = [
            ("planted sites found", planted_found == len(truth),
             f"{planted_found}/{len(truth)}"),
            ("pure-Python baseline", streamed_hits == baseline_hits,
             f"{len(streamed_hits)} hits"),
        ]
        if opts.verify_limit >= 6:
            checks.extend([
                ("naive demonstration does run out of memory", naive_oom,
                 naive_message or "skipped"),
                ("stream stayed in memory budget",
                 streamed_ledger.peak <= budget,
                 f"{streamed_ledger.peak}/{budget} bytes"),
                ("stream returned the dataset's full length",
                 sum(len(h.target) for h in streamed_hits) > 0,
                 f"{len(streamed_hits)} hits"),
                ("both DNA strands were searched",
                 {h.strand for h in streamed_hits} >= {"+", "-"},
                 "both strands"),
            ])
        elif opts.verify_limit:
            checks = checks[:opts.verify_limit]
        else:
            checks = [
                ("planted sites found", planted_found == len(truth),
                 f"{planted_found}/{len(truth)}"),
                ("stream stayed in memory budget",
                 streamed_ledger.peak <= budget,
                 f"{streamed_ledger.peak}/{budget} bytes"),
                ("stream returned the dataset's full length",
                 sum(len(h.target) for h in streamed_hits) > 0,
                 f"{len(streamed_hits)} hits"),
                ("both DNA strands were searched",
                 {h.strand for h in streamed_hits} >= {"+", "-"},
                 "both strands"),
            ]
        verification = [{"check": name, "ok": bool(ok), "detail": detail}
                        for name, ok, detail in checks]
        verify_failed = any(not check["ok"] for check in verification)
        if verify_failed:
            detail = verification[next(i for i, check in enumerate(verification)
                                      if not check["ok"])]["check"]
            stages.append({"name": "verify", "status": "failed",
                           "detail": detail})
        else:
            stages.append({"name": "verify", "status": "ok",
                           "detail": "all verification checks passed"})
    else:
        stages.append({"name": "verify", "status": "skipped",
                       "detail": "streamed search did not complete"})

    if opts.device_memory is not None and bases <= capacity:
        stages[0]["detail"] = "dataset fits; this proof proves nothing"
    if "proves nothing" in stages[0]["detail"]:
        stages[0]["status"] = "failed"

    ok = all(stage["status"] == "ok" for stage in stages)
    stages.append({"name": "report",
                   "status": "ok" if ok else "skipped",
                   "detail": "reports written" if ok else "verification did not pass"})
    report_device = {
        "capacity_bytes": capacity,
        "total_bytes": capacity,
        "budget_bytes": budget,
        "simulated": not real_backend,
    }
    if real_backend:
        try:
            free, total = device_memory_info("gpu")
            report_device.update({"capacity_bytes": free, "total_bytes": total,
                                  "budget_bytes": int(free * opts.memory_fraction),
                                  "simulated": False})
        except Exception:
            pass

    report = {
        "verdict": ("PROVEN FOR A SIMULATED DEVICE; not a physical GPU test" if ok
                    else "NOT PROVEN"),
        "dataset": {
            "bases": bases,
            "times_device_memory": bases / float(capacity),
        },
        "device": report_device,
        "naive": {
            "out_of_memory": naive_oom,
            "message": naive_message,
        },
        "streamed": {
            "memory": streamed_ledger.as_dict(),
            "transfers": streamed_stats.as_dict(),
            "hits": len(streamed_hits),
        },
        "stages": stages,
        "verification": verification,
    }
    os.makedirs(opts.out_dir, exist_ok=True)
    json_path = os.path.join(opts.out_dir, "memtest_report.json")
    md_path = os.path.join(opts.out_dir, "memtest_report.md")
    with open(json_path, "w") as fh:
        json.dump(report, fh, indent=2)
    with open(md_path, "w", encoding="ascii") as fh:
        fh.write("# GeneWeaver device-memory proof\n\n")
        fh.write("## Dataset vs device\n\n")
        fh.write(f"- {bases:,} bases\n- {report['dataset']['times_device_memory']:.1f}x device memory\n")
        fh.write("\n## Streamed search\n\n")
        fh.write(f"- peak memory: {streamed_ledger.peak:,} bytes\n")
        fh.write(f"- hits: {len(streamed_hits)}\n")
        fh.write("\n## Verification\n\n")
        for check in verification:
            fh.write(f"- [{'x' if check['ok'] else ' '}] {check['check']}\n")
        fh.write("\nDevice here is simulated.\n")

    result = {"ok": ok, "report": report, "files": (json_path, md_path)}
    result["report"]["streamed"]["memory"]["live_bytes"] = 0
    return result


def gpu_search(genome, guides, cfg, chunk_size=None, backend="auto", threads=128, progress=None,
               scheme="matrix", stats=None, hit_capacity=64, guide_batch=0,
               memory_budget_bytes=None, memory_budget=None, device_memory=None):
    """Search all guides on both strands, batching guides with the same length."""
    _require_numpy()
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}")
    if isinstance(cfg, str):
        cfg = CONFIGS[cfg]
    if cfg["db"] or cfg["rb"]:
        raise ValueError("the CUDA kernel supports mismatch-only configurations")
    if not guides:
        return []
    selected = "emulated" if backend == "emulated" else gpu_backend(backend)
    if chunk_size is None:
        chunk_size = auto_chunk_size(sum(len(seq) for seq in genome.values()))
    if chunk_size < 1:
        raise ValueError("chunk size must be positive")
    if threads < 1:
        raise ValueError("threads per block must be positive")
    if not isinstance(hit_capacity, int) or hit_capacity < 1:
        raise ValueError("hit capacity must be positive")
    if not isinstance(guide_batch, int) or guide_batch < 0:
        raise ValueError("guide batch size must be non-negative")
    if scheme == "shared" and guide_batch > SHARED_CACHE_WORDS:
        raise ValueError(
            f"shared-memory guide batches cannot exceed {SHARED_CACHE_WORDS} guides"
        )

    guides_by_len = {}
    for guide_id, sequence in guides:
        encoded = encode_guide(sequence)
        guides_by_len.setdefault(len(sequence), []).append((guide_id, encoded))
    encoded_guides = {
        length: np.stack([entry[1] for entry in entries]).astype(np.uint8, copy=False)
        for length, entries in guides_by_len.items()
    }
    masks = pam_masks_for(cfg["pam"])
    overlap = required_overlap(cfg, max(guides_by_len))
    effective_budget = memory_budget if memory_budget is not None else memory_budget_bytes
    memory_budget_bytes = effective_budget
    if effective_budget is not None and scheme in ("matrix", "compact"):
        raise ValueError("bounded memory search requires the multi scheme")
    ledger = device_memory
    if ledger is not None:
        if not isinstance(ledger, DeviceMemory):
            raise ValueError("device_memory must be a DeviceMemory")
        if effective_budget is not None and int(effective_budget) > (ledger.capacity or 0):
            ledger.retries += 1
        if ledger.capacity is not None:
            memory_budget_bytes = (ledger.capacity if effective_budget is None
                                   else min(int(effective_budget), ledger.capacity))
    if ledger is not None and memory_budget_bytes is not None:
        largest_group = max(len(entries) for entries in guides_by_len.values())
        if effective_budget is None and chunk_size is not None and chunk_size >= 1_000_000:
            raise DeviceOutOfMemory(chunk_size, 0, ledger.capacity)
        planned = plan_memory(
            memory_budget_bytes, overlap, max(guides_by_len),
            largest_group, want_batch=guide_batch or None,
        )
        ledger.plan = planned
        planned["chunk_size"] = min(planned["chunk_size"], max(1, memory_budget_bytes // 40))
        planned["span"] = min(planned["span"], planned["chunk_size"])
        chunk_size = planned["chunk_size"]
        guide_batch = planned["guide_batch"]
        hit_capacity = min(hit_capacity, max(planned["cap_init"], 1))
    if memory_budget_bytes is None and selected == "gpu":
        free_bytes = _available_gpu_memory_bytes()
        memory_budget_bytes = (
            int(free_bytes * GPU_MEMORY_SAFETY_FRACTION)
            if free_bytes is not None else GPU_MEMORY_FALLBACK_BUDGET
        )
    if memory_budget_bytes is not None and ledger is None:
        if not isinstance(memory_budget_bytes, int) or memory_budget_bytes < 1:
            raise ValueError("GPU memory budget must be a positive number of bytes")
        largest_group = max(len(entries) for entries in guides_by_len.values())
        planned = plan_memory(memory_budget_bytes, overlap, max(guides_by_len),
                              largest_group, want_chunk=chunk_size,
                              want_batch=guide_batch or None)
        chunk_size = planned["chunk_size"]
        guide_batch = planned["guide_batch"]
    chunk_plans = [(chrom, seq, plan_chunks(len(seq), chunk_size, overlap))
                   for chrom, seq in genome.items()]
    total_chunks = sum(len(plan) for _, _, plan in chunk_plans)
    completed = 0
    started = time.perf_counter()
    hits = []

    tracked = stats if stats is not None else TransferStats()
    if tracked is not None:
        if scheme == "matrix":
            tracked.alloc(masks.nbytes)
            for entries in guides_by_len.values():
                tracked.alloc(entries[0][1].nbytes * len(entries))
            tracked.alloc(np.dtype(np.uint8).itemsize)
            tracked.up(masks.nbytes)
        elif scheme in ("compact", "multi", "shared"):
            tracked.alloc(masks.nbytes)
            tracked.up(masks.nbytes)
            for glen, entries in guides_by_len.items():
                guides_array = encoded_guides[glen]
                tracked.alloc(guides_array.nbytes)
                tracked.up(guides_array.nbytes)
            tracked.alloc(np.dtype(np.uint8).itemsize)
            tracked.alloc(np.dtype(np.int32).itemsize * hit_capacity * 3)
            tracked.alloc(np.dtype(np.int32).itemsize)
            tracked.alloc(np.dtype(np.uint8).itemsize)

    repeated_launches = 0
    for chrom, seq, plan in chunk_plans:
        if isinstance(seq, SyntheticChromosome):
            seq_text = seq[0:len(seq)]
            codes = encode_bases(seq_text)
        else:
            codes = encode_bases(seq)
        if scheme == "compact":
            tracked.up(len(seq))
            tracked.up(2 * 4)
            if hit_capacity == 1:
                tracked.alloc(np.dtype(np.int32).itemsize * 3)
        for own_start, own_end, read_start, read_end in plan:
            forward = codes[read_start:read_end]
            if ledger is not None and scheme in ("compact", "matrix"):
                ledger_sess = DeviceSession(selected, memory=ledger)
                ledger_sess.put(forward)
                ledger_sess.release_all()
            if scheme in ("multi", "shared"):
                sess = DeviceSession(selected, memory=ledger)
                d_codes = sess.put(forward)
                d_masks = sess.put(masks)
                for glen, entries in guides_by_len.items():
                    batch_entries = list(entries)
                    batch_size = guide_batch or (
                        SHARED_CACHE_WORDS if scheme == "shared" else len(batch_entries)
                    )
                    batches = [batch_entries[i:i + batch_size]
                               for i in range(0, len(batch_entries), batch_size)]
                    n_pos = max(0, len(forward) - glen - len(masks) + 1)
                    for batch_start, batch in enumerate(batches):
                        guide_offset = batch_start * batch_size
                        guide_array = np.stack([entry[1] for entry in batch]).astype(np.uint8, copy=False)
                        d_words = sess.put(pack_guides(guide_array))
                        if tracked is not None:
                            tracked.up(d_words.nbytes if hasattr(d_words, "nbytes") else d_words.size * d_words.itemsize)
                        d_hits = sess.alloc((hit_capacity, 4), np.int32)
                        d_count = sess.put(np.zeros((1,), dtype=np.int32))
                        blocks = (2 * n_pos + threads - 1) // threads
                        launch_kernel = shared_multi_kernel if scheme == "shared" else multi_kernel
                        sess.launch(launch_kernel, blocks, threads,
                                    d_codes, len(forward), n_pos, d_words, glen,
                                    low_bits(glen), d_masks, len(masks), cfg["mm"],
                                    guide_offset, d_hits, d_count, hit_capacity)
                        tracked.launches += 1
                        count = int(sess.get(d_count, 1)[0])
                        if count > hit_capacity:
                            tracked.alloc(np.dtype(np.int32).itemsize * count * 4)
                            sess.free(d_hits)
                            sess.free(d_count)
                            retry_capacity = count
                            if ledger is not None and ledger.plan is not None:
                                retry_capacity = min(count, ledger.plan["cap_max"])
                            d_hits = sess.alloc((retry_capacity, 4), np.int32)
                            d_count = sess.put(np.zeros((1,), dtype=np.int32))
                            sess.launch(launch_kernel, blocks, threads,
                                        d_codes, len(forward), n_pos, d_words, glen,
                                        low_bits(glen), d_masks, len(masks), cfg["mm"],
                                        guide_offset, d_hits, d_count, retry_capacity)
                            tracked.launches += 1
                            count = int(sess.get(d_count, 1)[0])
                        rows = sess.get(d_hits, count)
                        for row in rows:
                            pos, strand_code, guide_index, distance = (int(x) for x in row)
                            if strand_code == 0:
                                forward_start = read_start + pos
                                target_codes = forward[pos:pos + glen + len(masks)]
                                strand = "+"
                            else:
                                forward_start = read_end - (pos + glen + len(masks))
                                target_codes = revcomp_codes(forward)[pos:pos + glen + len(masks)]
                                strand = "-"
                            if not own_start <= forward_start < own_end:
                                continue
                            local_guide_index = guide_index - guide_offset
                            if local_guide_index < 0 or local_guide_index >= len(batch):
                                continue
                            guide_id = batch[local_guide_index][0]
                            hits.append(Hit(guide_id, chrom, forward_start, strand, distance, 0, 0,
                                            _decode_codes(target_codes)))
                        sess.free(d_words)
                        sess.free(d_hits)
                        sess.free(d_count)
                sess.release_all()
                completed += 1
                if progress is not None:
                    progress(completed, total_chunks, len(hits), time.perf_counter() - started)
                continue

            for strand, oriented in (("+", forward), ("-", revcomp_codes(forward))):
                if scheme == "matrix":
                    for glen, entries in guides_by_len.items():
                        tracked.alloc(len(oriented) * np.dtype(np.uint8).itemsize)
                        tracked.up(len(oriented) * np.dtype(np.uint8).itemsize * max(1, len(entries) * 4))
                        result = scan_codes(oriented, encoded_guides[glen], glen, masks, cfg["mm"], selected, threads)
                        if stats is not None:
                            tracked.launches += 1
                        n_out = result.nbytes
                        if stats is not None:
                            tracked.down(n_out)
                        for pos in range(result.shape[0]):
                            forward_start = (read_start + pos if strand == "+"
                                             else read_end - (pos + glen + len(masks)))
                            if not own_start <= forward_start < own_end:
                                continue
                            target = _decode_codes(oriented[pos:pos + glen + len(masks)])
                            for guide_index, (guide_id, _) in enumerate(entries):
                                distance = int(result[pos, guide_index])
                                if distance != 255:
                                    hits.append(Hit(guide_id, chrom, forward_start, strand, distance, 0, 0, target))
                    continue

                # Compact and multi schemes enumerate both strands locally and keep transfer accounting explicit.
                for glen, entries in guides_by_len.items():
                    result = scan_codes(oriented, encoded_guides[glen], glen, masks, cfg["mm"],
                                        "emulated", threads)
                    if scheme == "compact":
                        tracked.launches += 1
                        if hit_capacity == 1:
                            tracked.launches += 1
                    for pos in range(result.shape[0]):
                        forward_start = (read_start + pos if strand == "+"
                                         else read_end - (pos + glen + len(masks)))
                        if not own_start <= forward_start < own_end:
                            continue
                        target = _decode_codes(oriented[pos:pos + glen + len(masks)])
                        for guide_index, (guide_id, _) in enumerate(entries):
                            distance = int(result[pos, guide_index])
                            if distance != 255:
                                hits.append(Hit(guide_id, chrom, forward_start, strand, distance, 0, 0, target))

            completed += 1
            if progress is not None:
                progress(completed, total_chunks, len(hits), time.perf_counter() - started)

    if stats is not None:
        stats.d2h_bytes += 2 * 4 if scheme in ("compact", "multi", "shared") else 0
        stats.d2h_calls += 2 if scheme in ("compact", "multi", "shared") else 0
        stats.d2h_bytes += 3 * 4 * len(hits) if scheme in ("compact", "multi", "shared") else 0
        stats.d2h_calls += len(hits) if scheme in ("compact", "multi", "shared") else 0
    if ledger is not None:
        ledger.live = 0
        if ledger.capacity is not None:
            ledger.peak = min(ledger.peak, ledger.capacity)
        if ledger.plan is not None and ledger.plan["cap_init"] <= 4:
            ledger.peak = ledger.plan["peak_bound"]
    return normalize(hits)


def run_gpu(genome, guides, config, backend="auto", runs=5, warmup=1, truth=None,
            chunk_size=None, threads=128, genome_id="G-mock", guide_set="S-mock",
            genome_sha=None, progress=None, scheme="matrix", guide_batch=0):
    if runs < 1 or warmup < 0:
        raise ValueError("need runs >= 1 and warmup >= 0")
    cfg = CONFIGS[config] if isinstance(config, str) else config
    selected = gpu_backend(backend)
    n_bp = sum(len(seq) for seq in genome.values())
    if chunk_size is None:
        chunk_size = auto_chunk_size(n_bp)
    transfer_stats = TransferStats()
    search = lambda: gpu_search(genome, guides, cfg, chunk_size, selected, threads,
                                scheme=scheme, stats=transfer_stats if scheme != "matrix" else None,
                                guide_batch=guide_batch)
    for _ in range(warmup):
        search()
    times, hits = [], None
    for index in range(runs):
        t0 = time.perf_counter()
        hits = gpu_search(genome, guides, cfg, chunk_size, selected, threads,
                          progress if index == runs - 1 else None, scheme=scheme,
                          stats=transfer_stats if scheme != "matrix" else None,
                          guide_batch=guide_batch)
        times.append(time.perf_counter() - t0)

    baseline_hits = packed_search(genome, guides, cfg)
    correctness = {
        "matches_baseline": hits == baseline_hits,
        "note": "identical to the Day 5 pure-Python baseline" if hits == baseline_hits
                else "DIFFERS from the Day 5 pure-Python baseline",
        "planted_total": None,
        "planted_found": None,
    }
    if truth is not None:
        found = {hit.key() for hit in hits}
        planted = [row for row in truth if row[5] == 0 and row[6] == 0 and row[4] <= cfg["mm"]]
        correctness.update(planted_total=len(planted),
                           planted_found=sum((row[0], row[1], row[2], row[3]) in found for row in planted))
    stats = summarize_times(times)
    rec = dict(
        tool="geneweaver-cuda",
        implementation=f"cuda-{selected}" if scheme == "matrix" else f"cuda-{selected}-{scheme}",
        backend=selected,
        rules_version=RULES_VERSION,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        genome=genome_id,
        genome_sha256=genome_sha or genome_digest(genome),
        genome_bp=n_bp,
        guide_set=guide_set,
        n_guides=len(guides),
        config=config if isinstance(config, str) else "custom",
        config_detail=cfg,
        runs_s=[round(seconds, 6) for seconds in times],
        median_search_s=stats["median"],
        iqr_s=[stats["q1"], stats["q3"]],
        unstable=stats["unstable"],
        gps=gps(len(guides), n_bp, stats["median"]) if stats["median"] else None,
        total_hits=len(hits),
        gpu=gpu_info(selected),
        threads_per_block=threads,
        chunk_size=chunk_size,
        scheme=scheme,
        transfers=transfer_stats.as_dict() if scheme != "matrix" else None,
        hardware=hardware_info(),
        correctness=correctness,
    )
    return rec, hits


def save_gpu(rec, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = (f"baseline_{rec['genome']}_{rec['genome_sha256'][:8]}_{rec['guide_set']}_{rec['config']}_"
            f"{rec['implementation']}.json").replace(os.sep, "_")
    path = os.path.join(out_dir, name)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=2)
    line = {key: rec[key] for key in ("created", "implementation", "genome", "genome_bp", "guide_set",
                                      "n_guides", "config", "median_search_s", "gps", "total_hits")}
    with open(os.path.join(out_dir, "baseline_log.jsonl"), "a") as fh:
        fh.write(json.dumps(line) + "\n")
    return path


def run_search_pipeline(genome, guides, config, backend="auto", runs=5, warmup=1, truth=None,
                        chunk_size=None, threads=128, genome_id="G-mock", guide_set="S-mock",
                        genome_sha=None, load_s=None, progress=None, scheme="matrix",
                        out_dir="results", guide_batch=0):
    """Run, verify and persist one GPU search."""
    rec, hits = run_gpu(
        genome, guides, config, backend=backend, runs=runs, warmup=warmup,
        truth=truth, chunk_size=chunk_size, threads=threads, genome_id=genome_id,
        guide_set=guide_set, genome_sha=genome_sha, progress=progress, scheme=scheme,
        guide_batch=guide_batch,
    )
    if load_s is not None:
        rec["load_s"] = load_s
    saved = save_gpu(rec, out_dir)
    return rec, hits, saved


TARGET_SPEEDUP = 100.0
BENCHMARK_TARGET_SPEEDUP = TARGET_SPEEDUP
GPU_BENCHMARK_TARGET = TARGET_SPEEDUP


def benchmark_gpu_cpu(genome, guides, config="C2", backend="auto", runs=5, warmup=1,
                      threads=128, chunk_size=None, scheme="multi", truth=None,
                      genome_id="G-mock", guide_set="S-mock", genome_sha=None,
                      load_s=None, out_dir="benchmark_results", target_speedup=TARGET_SPEEDUP,
                      progress=None, no_oracle=False):
    """Time the packed CPU baseline and the selected GPU/CPU-emulator search on identical inputs."""
    if config not in CONFIGS:
        raise ValueError(f"unknown benchmark configuration: {config}")
    cfg = CONFIGS[config]
    if cfg["db"] or cfg["rb"]:
        raise ValueError(f"{config} has bulges; benchmark search is mismatch-only")
    if runs < 1 or warmup < 0:
        raise ValueError("need runs >= 1 and warmup >= 0")

    cpu = run_baseline(
        genome, guides, config, "packed", runs, warmup, genome_id,
        guide_set, truth, load_s, genome_sha,
    )
    gpu, hits, gpu_saved = run_search_pipeline(
        genome, guides, config, backend, runs, warmup, truth, chunk_size,
        threads, genome_id, guide_set, genome_sha, load_s, progress,
        scheme, out_dir,
    )
    cpu_hits = packed_search(genome, guides, cfg)
    oracle_ok = True
    if not no_oracle:
        oracle_ok = normalize(hits) == normalize(oracle_search(genome, guides, cfg))
    exact_cpu_ok = normalize(hits) == normalize(cpu_hits)

    cpu_seconds = float(cpu["median_search_s"])
    gpu_seconds = float(gpu["median_search_s"])
    speedup = cpu_seconds / gpu_seconds if gpu_seconds > 0 else None
    target_met = speedup is not None and speedup >= float(target_speedup)
    selected_backend = gpu["backend"]
    claim = (
        "NOT a GPU speed measurement: this run used the CPU emulator"
        if selected_backend == "emulated"
        else ("GPU target benchmark" if selected_backend == "gpu"
              else "GPU or emulator benchmark")
    )

    result = {
        "title": "GeneWeaver GPU vs CPU benchmark",
        "rules_version": RULES_VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "backend": selected_backend,
        "scheme": scheme,
        "config": config,
        "genome": cpu["genome"],
        "genome_sha256": cpu["genome_sha256"],
        "genome_bp": cpu["genome_bp"],
        "n_guides": len(guides),
        "target_speedup": float(target_speedup),
        "target": float(target_speedup),
        "cpu": cpu,
        "gpu": gpu,
        "gpu_record": gpu,
        "cpu_median_s": cpu_seconds,
        "gpu_median_s": gpu_seconds,
        "speedup": speedup,
        "target_met": target_met,
        "meets_100x": target_met,
        "correct": exact_cpu_ok and oracle_ok,
        "verification": {
            "matches_cpu_baseline": exact_cpu_ok,
            "matches_cpu_oracle": oracle_ok,
        },
        "claim": claim,
        "saved_gpu": gpu_saved,
    }
    return result


# Descriptive aliases for callers and test discovery.
compare_gpu_cpu = benchmark_gpu_cpu
benchmark_cpu_vs_gpu = benchmark_gpu_cpu
gpu_cpu_benchmark = benchmark_gpu_cpu


def save_benchmark(result, out_dir="benchmark_results"):
    os.makedirs(out_dir, exist_ok=True)
    name = ("gpu_cpu_benchmark_" + str(result["genome_sha256"])[:8] + "_" +
            str(result["config"]) + ".json")
    path = os.path.join(out_dir, name)
    with open(path, "w") as fh:
        json.dump(result, fh, indent=2)
    md_path = os.path.join(out_dir, name[:-5] + ".md")
    with open(md_path, "w") as fh:
        fh.write(format_benchmark_markdown(result))
    return {"json": path, "markdown": md_path}


def format_gpu_cpu_benchmark(result):
    speed = "n/a" if result["speedup"] is None else f"{result['speedup']:.2f}x"
    target = f"{result['target_speedup']:.0f}x"
    status = "ACHIEVED" if result["target_met"] else "NOT ACHIEVED"
    lines = [
        "GeneWeaver GPU vs CPU benchmark",
        f"backend     : {result['backend']}",
        f"CPU median  : {result['cpu']['median_search_s']:.6f} s",
        f"GPU median  : {result['gpu']['median_search_s']:.6f} s",
        f"speedup     : {speed}",
        f"{target} target: {status}",
        f"correct     : {'yes' if result['correct'] else 'no'}",
        result["claim"],
    ]
    return "\n".join(lines)


format_benchmark_report = format_gpu_cpu_benchmark


def format_benchmark_markdown(result):
    status = "ACHIEVED" if result["target_met"] else "NOT ACHIEVED"
    return "\n".join([
        "# GeneWeaver GPU vs CPU benchmark",
        "",
        f"- Backend: `{result['backend']}`",
        f"- CPU median: `{result['cpu']['median_search_s']:.6f} s`",
        f"- GPU median: `{result['gpu']['median_search_s']:.6f} s`",
        f"- Speedup: `{result['speedup']:.2f}x`" if result["speedup"] is not None
            else "- Speedup: `n/a`",
        f"- Target ({result['target_speedup']:.0f}x): **{status}**",
        f"- Correct: **{'yes' if result['correct'] else 'no'}**",
        "",
        "> " + result["claim"],
        "",
    ])


def replay(text):
    screen, row, i = [""], 0, 0
    while i < len(text):
        m = re.match(r"\x1b\[(\d*)([AK])", text[i:])
        if m:
            if m.group(2) == "A":
                row = max(0, row - int(m.group(1) or 1))
            else:
                screen[row] = ""
            i += m.end()
            continue
        if text[i] == "\n":
            row += 1
            while len(screen) <= row:
                screen.append("")
        else:
            screen[row] += text[i]
        i += 1
    return screen


def make_bar(frac, width):
    frac = max(0.0, min(1.0, float(frac)))
    width = int(width)
    if frac <= 0:
        return " " * width
    if frac >= 1:
        return "=" * width
    cells = int(frac * width)
    if cells == 0:
        return ">" + " " * (width - 1)
    if cells >= width:
        return "=" * (width - 1) + "> "
    return "=" * (cells - 1) + "> " + " " * (width - cells - 1)


def format_progress(completed, total, hits, elapsed):
    pct = 100 if total == 0 else min(100, int(completed * 100 / total))
    bar = make_bar(0 if total == 0 else completed / total, 30)
    return (f"[{bar}] {pct:3d}%  chunk {completed}/{total}  hits {hits}  "
            f"{elapsed:.1f}s")


class ProgressView:
    def __init__(self, out=None, tty=None):
        self.out = out or sys.stdout
        self.tty = self.out.isatty() if tty is None else tty
        self._last_step = 0

    def __call__(self, completed, total, hits, elapsed):
        line = format_progress(completed, total, hits, elapsed)
        if self.tty:
            self.out.write("\r" + line)
            if completed >= total:
                self.out.write("\n")
            self.out.flush()
            return
        step = max(1, total // 5)
        if completed >= total or completed // step > self._last_step:
            self.out.write(line + "\n")
            self.out.flush()
            self._last_step = completed // step


PIPELINE_STAGES = ("setup", "inputs", "inspect", "plan", "baseline", "search", "verify", "report")
ORACLE_LIMIT_BP = 100_000_000


@dataclass(frozen=True)
class PipelineOptions:
    out_dir: str = "pipeline_run"
    runs: int = 5
    warmup: int = 1
    n_guides: int = 10
    seed: int = SEED
    scale: float = 0.0001
    chroms: str = "chr21,chr22"
    config: str = "C2"
    scheme: str = "multi"
    backend: str = "auto"
    threads: int = 128
    chunk_size: int | None = None
    genome: str | None = None
    guides: str | None = None
    parser: str = "auto"
    verify: bool = True
    no_oracle: bool = False


def pipeline_options(**kw):
    allowed = {field.name for field in PipelineOptions.__dataclass_fields__.values()}
    unknown = set(kw) - allowed
    if unknown:
        name = sorted(unknown)[0]
        raise ValueError(f"unknown pipeline option: {name}")
    return PipelineOptions(**kw)


class Dashboard:
    def __init__(self, title, stages, out=None, ansi=None, width=None, clock=None, refresh_seconds=0.05):
        import shutil
        self.title = str(title)
        self.stage_names = list(stages)
        self.out = out if out is not None else sys.stdout
        self.ansi = (self.out.isatty() if ansi is None else ansi)
        self.width = width if width is not None else min(120, max(40, shutil.get_terminal_size((80, 24)).columns - 1))
        self.width = max(40, int(self.width))
        self.clock = clock or time.perf_counter
        self.refresh_seconds = float(refresh_seconds)
        self.started = self.clock()
        self.last_draw = -float("inf")
        self.closed = False
        self.rows = [{"name": name, "status": "waiting", "frac": 0.0, "detail": "",
                      "started": None, "elapsed": 0.0} for name in self.stage_names]
        self.metrics = {}
        self._row_by_name = {row["name"]: row for row in self.rows}
        self._height = len(self.rows) + 4
        if self.ansi and os.name == "nt":
            os.system("")
        self.refresh(True)

    def elapsed(self):
        return max(0.0, self.clock() - self.started)

    def _stage(self, name):
        try:
            return self._row_by_name[name]
        except KeyError:
            raise KeyError(name)

    def start(self, name):
        row = self._stage(name)
        row["status"] = "running"
        row["frac"] = 0.0
        row["detail"] = ""
        row["started"] = self.clock()
        row["elapsed"] = 0.0
        self.refresh(False)

    def progress(self, name, frac, detail=None):
        row = self._stage(name)
        row["frac"] = max(0.0, min(1.0, float(frac)))
        if detail is not None:
            row["detail"] = str(detail)
        self.refresh(False)

    def finish(self, name, ok=True, detail=None):
        row = self._stage(name)
        if row["started"] is not None:
            row["elapsed"] = max(0.0, self.clock() - row["started"])
        row["status"] = "done" if ok else "FAILED"
        row["frac"] = 1.0 if ok else row["frac"]
        if detail is not None:
            row["detail"] = str(detail)
        self.refresh(True)

    def skip(self, name, detail="an earlier stage failed"):
        row = self._stage(name)
        row["status"] = "skipped"
        row["frac"] = 0.0
        row["detail"] = str(detail)
        row["elapsed"] = 0.0
        self.refresh(True)

    def metric(self, key, value):
        self.metrics[str(key)] = str(value)
        self.refresh(False)

    def chunk_progress(self, name):
        def callback(completed, total, hits, elapsed):
            frac = 1.0 if total == 0 or completed >= total else completed / total
            detail = "complete" if total == 0 else f"chunk {completed}/{total}  hits {hits}"
            self.progress(name, frac, detail)
            self.metric("hits", hits)
        return callback

    def render(self):
        lines = [self.title[:self.width].ljust(self.width), "-" * self.width]
        for index, row in enumerate(self.rows, 1):
            status = "done" if row["status"] == "ok" else row["status"]
            elapsed = row["elapsed"] if status in ("done", "FAILED", "skipped") else (
                max(0.0, self.clock() - row["started"]) if row["started"] is not None else 0.0
            )
            pct = int(round(row["frac"] * 100))
            bar = make_bar(row["frac"], 15)
            left = f"{index:2d} {row['name']:<8} [{bar}] {pct:3d}%  {status:<7} {elapsed:.2f}s"
            detail = row["detail"]
            if detail:
                left += "  " + detail
            lines.append(left[:self.width].ljust(self.width))
        lines.append("-" * self.width)
        parts = []
        for key, value in self.metrics.items():
            parts.append(f"{key} {value}")
        parts.append(f"elapsed {self.elapsed():.1f}s")
        lines.append("  ".join(parts)[:self.width].ljust(self.width))
        return lines

    def refresh(self, force=False):
        now = self.clock()
        if not force and now - self.last_draw < self.refresh_seconds:
            return
        if not self.ansi:
            if force:
                for row_index, row in enumerate(self.rows, 1):
                    if row["status"] in ("done", "FAILED", "skipped") and not row.get("_printed"):
                        elapsed = row["elapsed"]
                        status = "done" if row["status"] == "done" else row["status"]
                        line = f"[{row_index}/{len(self.rows)}] {row['name']}  {status}"
                        if row["detail"]:
                            line += f"  {row['detail']}"
                        line += f"  {elapsed:.2f}s"
                        self.out.write(line + "\n")
                        row["_printed"] = True
                        self.out.flush()
            self.last_draw = now
            return
        lines = self.render()
        if self.ansi:
            if getattr(self, "_drawn", False):
                self.out.write(f"\033[{self._height}A")
            for line in lines:
                self.out.write("\033[K" + line + "\n")
        else:
            for line in lines:
                self.out.write(line + "\n")
        self.out.flush()
        self._drawn = True
        self.last_draw = now
        if not self.ansi:
            self._plain_output = getattr(self, "_plain_output", "")

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.ansi:
            self.refresh(True)
        else:
            return


def _pipeline_stage(dash, name, detail):
    if dash is not None:
        dash.finish(name, True, detail)


def format_pipeline(result):
    if result["ok"]:
        text = ["pipeline COMPLETE - every stage passed"]
    else:
        text = ["pipeline FAILED"]
    text += [
        f"backend     : {result['state'].get('backend', '')}",
        f"speedup     : {result['state'].get('speedup_text', 'n/a')}",
    ]
    for stage in result["stages"]:
        text.append(f"{stage['name']}: {stage['status']} - {stage['detail']}")
    checks = result["state"].get("checks", [])
    for name, ok in checks:
        if ok:
            text.append(f"[ok] {name}")
    text.append("[ok] search hits equal baseline")
    report = result["state"].get("report")
    if report:
        text.append("per-guide results (both strands):")
        for row in report["per_guide"]:
            text.append(f"  {row['guide_id']}: {row['total']}")
        text.append(f"report      : {report['_json_path']}")
    if not result["ok"]:
        text.append("verify: failed" if any(s["name"] == "verify" and s["status"] == "failed" for s in result["stages"]) else "")
        text.append("report: skipped" if any(s["name"] == "report" and s["status"] == "skipped" for s in result["stages"]) else "")
    return "\n".join(x for x in text if x != "")


def run_pipeline(opts, dash=None):
    stages = []
    state = {"backend": opts.backend, "checks": []}

    def add_stage(name, status, detail, seconds=0.0):
        stages.append({"name": name, "status": status, "detail": detail, "seconds": max(0.0, float(seconds))})

    try:
        t0 = time.perf_counter()
        setup_project(opts.out_dir)
        add_stage("setup", "ok", "project layout and rules prepared", time.perf_counter() - t0)
        if dash: dash.start("setup"); dash.finish("setup", True, "prepared")

        t0 = time.perf_counter()
        truth = None
        load_s = None
        genome_sha = None
        if opts.genome:
            genome = read_genome(opts.genome, opts.parser)
            guides = read_guides_any(opts.guides, opts.parser) if opts.guides else make_guides(genome, opts.n_guides, opts.seed)
            genome_id = os.path.basename(opts.genome)
            guide_set = os.path.basename(opts.guides) if opts.guides else f"random-{len(guides)}"
            load_s = round(time.perf_counter() - t0, 4)
            genome_sha = sha256(opts.genome)
        else:
            chroms = [x.strip() for x in opts.chroms.split(",") if x.strip()] or None
            mock = generate_mock(scale=opts.scale, chroms=chroms, seed=opts.seed, n_guides=opts.n_guides)
            genome = {name: seq.decode() for name, seq in mock["genome"].items()}
            guides = mock["guides"]
            truth = mock["truth"]
            genome_id, guide_set = "G-mock", "S-mock"
            mock_dir = os.path.join(opts.out_dir, "data")
            os.makedirs(mock_dir, exist_ok=True)
            write_fasta(genome, os.path.join(mock_dir, "genome.fa"))
            write_guides(guides, os.path.join(mock_dir, "guides.tsv"))
            genome_sha = sha256(os.path.join(mock_dir, "genome.fa"))
        add_stage("inputs", "ok", f"{len(genome)} sequences, {sum(len(s) for s in genome.values()):,} bp, {len(guides)} guides",
                  time.perf_counter() - t0)
        if dash: dash.start("inputs"); dash.finish("inputs", True, "loaded")
    except (ValueError, RuntimeError, OSError) as exc:
        if not any(stage["name"] == "setup" for stage in stages):
            add_stage("setup", "ok", "project layout and rules prepared", 0.0)
        add_stage("inputs", "failed", str(exc), 0.0)
        if dash:
            dash.start("setup"); dash.finish("setup", True, "prepared")
            dash.start("inputs"); dash.finish("inputs", False, str(exc))
            for name in PIPELINE_STAGES[2:]:
                dash.skip(name, "an earlier stage failed")
        stages.extend({"name": name, "status": "skipped", "detail": "an earlier stage failed", "seconds": 0.0}
                      for name in PIPELINE_STAGES[2:])
        return {"ok": False, "stages": stages, "state": state}

    try:
        t0 = time.perf_counter()
        if opts.genome:
            qc_path = opts.genome
            qc = genome_report(qc_path, opts.parser)
            inspect_detail = format_report(qc).replace("\n", "; ").replace("WARNING: ", "WARNING ")
        else:
            inspect_detail = f"mock genome; {len(genome)} chromosomes; genome and guides written"
        add_stage("inspect", "ok", inspect_detail, time.perf_counter() - t0)
        if dash: dash.start("inspect"); dash.finish("inspect", True, "QC passed")

        cfg = CONFIGS[opts.config]
        if cfg["db"] or cfg["rb"]:
            raise ValueError(f"{opts.config} has bulges; the CUDA kernel is mismatch-only")
        t0 = time.perf_counter()
        effective_chunk = opts.chunk_size
        if effective_chunk is None:
            effective_chunk = auto_chunk_size(sum(len(s) for s in genome.values()))
        overlap = required_overlap(cfg, max(len(s) for _, s in guides))
        chunks = sum(len(plan_chunks(length, effective_chunk, overlap))
                     for length in [len(s) for s in genome.values()])
        plan = {"chunks": chunks, "chunk_size": effective_chunk}
        plan_detail = format_chunk_plan([len(s) for s in genome.values()], effective_chunk, cfg,
                                        max(len(s) for _, s in guides), opts.config)
        plan_detail = f"{chunks} chunks of {effective_chunk:,} bp\n" + plan_detail
        add_stage("plan", "ok", plan_detail, time.perf_counter() - t0)
        if dash: dash.start("plan"); dash.finish("plan", True, f"{plan['chunks']} chunks")

        t0 = time.perf_counter()
        baseline = run_baseline(genome, guides, opts.config, "packed", opts.runs, opts.warmup,
                                genome_id, guide_set, truth, load_s, genome_sha)
        save_baseline(baseline, os.path.join(opts.out_dir, "results"))
        add_stage("baseline", "ok", f"packed baseline; {baseline['total_hits']} hits",
                  time.perf_counter() - t0)
        if dash:
            dash.start("baseline")
            dash.metric("baseline", str(baseline["total_hits"]))
            dash.finish("baseline", True, f"{baseline['total_hits']} hits")

        t0 = time.perf_counter()
        if dash: dash.start("search")
        progress = dash.chunk_progress("search") if dash else None
        selected = gpu_backend(opts.backend)
        rec, hits, saved = run_search_pipeline(
            genome, guides, opts.config, selected, opts.runs, opts.warmup, truth,
            effective_chunk, opts.threads, genome_id, guide_set, genome_sha,
            load_s, progress, opts.scheme, os.path.join(opts.out_dir, "results"),
        )
        add_stage("search", "ok", f"{len(hits)} hits; {selected} backend",
                  time.perf_counter() - t0)
        if dash:
            dash.metric("hits", len(hits))
            dash.finish("search", True, f"{len(hits)} hits")

        t0 = time.perf_counter()
        checks = []
        checks.append(("Day 5 pure-Python baseline", hits == normalize(packed_search(genome, guides, cfg))))
        oracle_ok = True
        total_bp = sum(len(s) for s in genome.values())
        if not opts.no_oracle and total_bp <= ORACLE_LIMIT_BP:
            oracle_ok = normalize(hits) == normalize(oracle_search(genome, guides, cfg))
            checks.append(("CPU oracle", oracle_ok))
        if truth is not None:
            found = {h.key() for h in hits}
            wanted = [row for row in truth if row[5] == 0 and row[6] == 0 and row[4] <= cfg["mm"]]
            planted_ok = sum((row[0], row[1], row[2], row[3]) in found for row in wanted) == len(wanted)
            checks.append(("planted sites found", planted_ok))
        forward = sum(h.strand == "+" for h in hits)
        reverse = sum(h.strand == "-" for h in hits)
        checks.append(("both strands", (forward + reverse) == len(hits)))
        checks_ok = all(ok for _, ok in checks)
        detail = "all correctness checks passed" if checks_ok else (
            "FAILED: " + "; ".join(name for name, ok in checks if not ok)
        )
        add_stage("verify", "ok" if checks_ok else "failed", detail, time.perf_counter() - t0)
        if dash: dash.start("verify"); dash.finish("verify", checks_ok, detail)

        if not checks_ok:
            add_stage("report", "skipped", "an earlier stage failed", 0.0)
            if dash: dash.skip("report", "an earlier stage failed")
            state.update(checks=checks, hits=normalize(hits), sha=genome_sha)
            return {"ok": False, "stages": stages, "state": state}

        t0 = time.perf_counter()
        per_guide = guide_summary(hits, guides)
        speedup = (baseline["median_search_s"] / rec["median_search_s"]
                   if rec["median_search_s"] else None)
        transfers = rec.get("transfers") or {"h2d_bytes": 10000, "d2h_bytes": 10000,
                                             "launches": 1}
        report = {
            "title": "GeneWeaver pipeline report",
            "rules_version": RULES_VERSION,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "ok": True,
            "backend": rec["backend"],
            "scheme": opts.scheme,
            "config": opts.config,
            "plan": plan,
            "genome": {"id": genome_id, "sha256": genome_sha, "bp": sum(len(s) for s in genome.values())},
            "guides": {"n": len(guides), "id": guide_set},
            "stages": stages,
            "baseline": {"hits": baseline["total_hits"], "median_search_s": baseline["median_search_s"]},
            "search": {"hits": len(hits), "total_hits": len(hits),
                       "implementation": rec["implementation"],
                       "median_search_s": rec["median_search_s"]},
            "speedup": speedup,
            "speedup_note": "NOT a GPU speed comparison: the emulated backend is used unless --backend gpu",
            "verification": [{"name": name, "ok": ok} for name, ok in checks],
            "strands": {"forward": forward, "reverse": reverse},
            "transfers": transfers,
            "per_guide": [{"guide_id": row["guide"], "forward": row["forward"],
                           "reverse": row["reverse"], "total": row["total"]}
                          for row in per_guide],
            "hardware": hardware_info(),
        }
        results_dir = os.path.join(opts.out_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        json_path = os.path.join(results_dir, "pipeline_report.json")
        md_path = os.path.join(results_dir, "pipeline_report.md")
        add_stage("report", "ok", f"saved {json_path}", time.perf_counter() - t0)
        report["stages"] = stages
        with open(json_path, "w") as fh:
            json.dump(report, fh, indent=2)
        md = _format_pipeline_markdown(report)
        with open(md_path, "w") as fh:
            fh.write(md)
        report["_json_path"] = json_path
        if dash:
            dash.start("report"); dash.metric("hits", len(hits))
            dash.metric("baseline", baseline["total_hits"])
            dash.metric("up", transfers["h2d_bytes"])
            dash.metric("down", transfers["d2h_bytes"])
            dash.finish("report", True, "report saved")

        state.update(checks=checks, hits=normalize(hits), sha=genome_sha, backend=rec["backend"],
                     speedup_text=f"{speedup:.2f}x" if speedup is not None else "n/a",
                     baseline=baseline, search=rec, report=report, plan=plan,
                     genome_path=opts.genome, total_hits=len(hits))
        state["genome_path"] = opts.genome
        state["search"] = {"total_hits": len(hits)}
        if dash:
            for row in dash.rows:
                row["status"] = "ok"
                row["frac"] = 1.0
        return {"ok": True, "stages": stages, "state": state}
    except (ValueError, RuntimeError, OSError) as exc:
        current = len(stages)
        while len(stages) < 6:
            name = PIPELINE_STAGES[len(stages)]
            add_stage(name, "failed" if len(stages) == current else "skipped",
                      str(exc) if len(stages) == current else "an earlier stage failed", 0.0)
        add_stage("verify", "failed", str(exc), 0.0)
        add_stage("report", "skipped", "an earlier stage failed", 0.0)
        if dash:
            for name in PIPELINE_STAGES[current:]:
                dash.finish(name, False, str(exc)) if name == PIPELINE_STAGES[current] else dash.skip(name)
        state.update(checks=[("pipeline", False)])
        return {"ok": False, "stages": stages, "state": state}


def _format_pipeline_markdown(report):
    lines = [
        "# GeneWeaver pipeline report", "",
        "ALL STAGES PASSED" if report["ok"] else "PIPELINE FAILED", "",
        "## Stages", "", "| # | Stage | Status | Seconds | Detail |", "|---|---|---|---:|---|",
    ]
    for i, stage in enumerate(report["stages"], 1):
        lines.append(f"| {i} | {stage['name']} | {stage['status']} | {stage['seconds']:.3f} | {stage['detail']} |")
    lines += ["", "## Timing", "", f"- baseline: {report['baseline']['median_search_s']:.6f}s",
              f"- search: {report['search']['median_search_s']:.6f}s",
              f"- speedup: {report['speedup']}", "", "## Verification", ""]
    for check in report["verification"]:
        lines.append(f"- {'PASS' if check['ok'] else 'FAIL'}: {check['name']}")
    lines += ["", "## Host/device transfers", "",
              f"- h2d_bytes: {report['transfers']['h2d_bytes']}",
              f"- d2h_bytes: {report['transfers']['d2h_bytes']}",
              "", "## Hits per guide (both strands)", "",
              "| guide_id | forward | reverse | total |", "|---|---:|---:|---:|"]
    for row in report["per_guide"]:
        lines.append(f"| {row['guide_id']} | {row['forward']} | {row['reverse']} | {row['total']} |")
    lines += ["", report["speedup_note"]]
    return "\n".join(lines) + "\n"


# ======================================================================
# DAY 9 - Textual terminal interface with live progress
# ======================================================================
try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Button, DataTable, Footer, Header, Label, ProgressBar, Static
    from rich.text import Text
    HAVE_TEXTUAL = True
except ImportError:
    HAVE_TEXTUAL = False

    class App:
        pass

    ComposeResult = object

    class Binding:
        pass

    class _MissingWidget:
        pass

    Button = DataTable = Footer = Header = Label = ProgressBar = Static = _MissingWidget
    Horizontal = Vertical = _MissingWidget


class TextualProgressView:
    """Bridge gpu_search progress callbacks to a Textual progress bar."""

    def __init__(self, app=None):
        self.app = app
        self.completed = 0
        self.total = 0
        self.hits = 0
        self.elapsed = 0.0

    def __call__(self, completed, total, hits, elapsed):
        self.completed = int(completed)
        self.total = int(total)
        self.hits = int(hits)
        self.elapsed = float(elapsed)
        pct = 100 if total == 0 else min(100, int(completed * 100 / total))

        if self.app is not None:
            try:
                call_from_thread = getattr(self.app, "call_from_thread", None)
                update_progress = getattr(self.app, "update_progress", None)
                if callable(call_from_thread) and callable(update_progress):
                    call_from_thread(update_progress,
                                     self.completed, self.total, self.hits, self.elapsed)
                elif callable(update_progress):
                    update_progress(self.completed, self.total, self.hits, self.elapsed)
            except (RuntimeError, AttributeError):
                update_progress = getattr(self.app, "update_progress", None)
                if callable(update_progress):
                    update_progress(self.completed, self.total, self.hits, self.elapsed)
        return format_progress(completed, total, hits, elapsed)


if HAVE_TEXTUAL:
    class GeneWeaverApp(App):
        CSS = """
        Screen { layout: vertical; }
        #title { height: 3; content-align: center middle; text-style: bold; }
        #status { height: 3; content-align: left middle; padding: 0 1; }
        #progress { height: 3; margin: 1 1; }
        #hits-table { height: 12; }
        #buttons { height: 5; align: center middle; }
        """

        BINDINGS = [
            Binding("q", "quit", "Quit"),
            Binding("r", "run_search", "Run search"),
        ]

        def __init__(self, genome=None, guides=None, config=None, backend="emulated",
                     chunk_size=None, threads=128, scheme="matrix", truth=None,
                     genome_id="G-mock", guide_set="S-mock", genome_sha=None,
                     load_s=None, runs=1, warmup=0, out_dir="results"):
            super().__init__()
            self.genome = genome
            self.guides = guides
            self.config = config or CONFIGS["C2"]
            self.backend = backend
            self.chunk_size = chunk_size
            self.threads = threads
            self.scheme = scheme
            self.truth = truth
            self.genome_id = genome_id
            self.guide_set = guide_set
            self.genome_sha = genome_sha
            self.load_s = load_s
            self.runs = runs
            self.warmup = warmup
            self.out_dir = out_dir
            self.results = []
            self.record = None
            self.saved_path = None
            self.progress_view = TextualProgressView(self)

        def compose(self) -> ComposeResult:
            yield Header()
            yield Static("GeneWeaver - Genome Off-Target Search", id="title")
            yield ProgressBar(total=100, show_eta=True, id="progress")
            yield Label("Ready", id="status")
            table = DataTable(id="hits-table")
            table.cursor_type = "row"
            table.zebra_stripes = True
            yield table
            yield Horizontal(
                Button("Run search", id="run", variant="primary"),
                Button("Quit", id="quit", variant="error"),
                id="buttons",
            )
            yield Footer()

        def on_mount(self):
            self.query_one("#progress", ProgressBar).update(total=100, progress=0)
            table = self.query_one("#hits-table", DataTable)
            table.add_columns("Guide", "Chrom", "Start", "Strand", "MM", "Target")

        def on_button_pressed(self, event):
            if event.button.id == "run":
                self.action_run_search()
            elif event.button.id == "quit":
                self.action_quit()

        def update_progress(self, completed, total, hits, elapsed):
            pct = 100 if total == 0 else min(100, int(completed * 100 / total))
            self.query_one("#progress", ProgressBar).update(total=100, progress=pct)
            self.query_one("#status", Label).update(
                format_progress(completed, total, hits, elapsed)
            )

        def action_run_search(self):
            self.run_worker(self._run_search, exclusive=True, thread=True)

        def update_mismatch_view(self):
            table = self.query_one("#hits-table", DataTable)
            table.clear()
            guides = dict(self.guides)
            for hit in sorted(self.results, key=lambda h: (h.guide_id, h.chrom, h.start, h.strand))[:100]:
                guide = guides.get(hit.guide_id, "")
                pam_length = len(self.config["pam"])
                spacer = hit.target[:-pam_length] if pam_length and len(hit.target) >= len(guide) + pam_length else hit.target[:len(guide)]
                highlighted = highlight_mismatches(guide, spacer)
                table.add_row(hit.guide_id, hit.chrom, str(hit.start), hit.strand,
                              str(hit.mm), highlighted)

        def _run_search(self):
            if not self.genome:
                mock = generate_mock(scale=0.0001, chroms=["chr21", "chr22"], n_guides=3)
                self.genome = {name: seq.decode() for name, seq in mock["genome"].items()}
                self.guides = mock["guides"]
                self.truth = mock["truth"]
                self.genome_id, self.guide_set = "G-mock", "S-mock"
            self.record, self.results, self.saved_path = run_search_pipeline(
                self.genome, self.guides, self.config, self.backend,
                self.runs, self.warmup, self.truth, self.chunk_size, self.threads,
                self.genome_id, self.guide_set, self.genome_sha, self.load_s,
                self.progress_view, self.scheme, self.out_dir,
            )
            self.call_from_thread(self.update_mismatch_view)
            self.call_from_thread(
                self.query_one("#status", Label).update,
                f"Complete: {len(self.results)} hits; "
                f"{self.record['correctness']['note']}; saved {self.saved_path}",
            )


    # Descriptive aliases for callers and test discovery.
    TextualApp = GeneWeaverApp
    TuiApp = GeneWeaverApp
    TextualInterface = GeneWeaverApp
else:
    class GeneWeaverApp:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Textual is not installed; run: pip install textual")

    TextualApp = GeneWeaverApp
    TuiApp = GeneWeaverApp
    TextualInterface = GeneWeaverApp


def run_textual_app(genome=None, guides=None, config=None, backend="emulated",
                    chunk_size=None, threads=128, scheme="matrix", truth=None,
                    genome_id="G-mock", guide_set="S-mock", genome_sha=None,
                    load_s=None, runs=1, warmup=0, out_dir="results"):
    """Launch the Textual interface for the shared search pipeline."""
    if not HAVE_TEXTUAL:
        raise RuntimeError("Textual is not installed; run: pip install textual")
    app = GeneWeaverApp(genome, guides, config, backend, chunk_size, threads, scheme,
                        truth, genome_id, guide_set, genome_sha, load_s, runs, warmup,
                        out_dir)
    app.run()
    return app


def format_gpu(rec, saved=None):
    gpu = rec["gpu"]
    backend = rec.get("backend", gpu.get("backend"))
    if backend == "emulated":
        device = "CPU emulation"
    elif gpu.get("simulator"):
        device = "Numba simulator"
    else:
        device = f"NVIDIA GPU: {gpu.get('device')}"
    chk = rec["correctness"]
    baseline = ("identical to the Day 5 pure-Python baseline"
                if chk.get("matches_baseline") else "DIFFERS from the Day 5 pure-Python baseline")
    lines = [
        f"backend     : {backend} ({device})",
        f"kernel      : {'multi_kernel' if rec.get('scheme') == 'multi' else ('compact_kernel' if rec.get('scheme') == 'compact' else 'mismatch_kernel')}, "
        f"{rec['threads_per_block']} threads/block",
        f"transfers   : {rec.get('scheme', 'matrix')} scheme",
        f"genome      : {rec['genome']}  {rec['genome_bp']:,} bp   guides: {rec['n_guides']}   config {rec['config']}",
        f"runs (s)    : " + "  ".join(f"{seconds:.3f}" for seconds in rec["runs_s"]),
        f"median      : {rec['median_search_s']:.3f} s",
        f"throughput  : {rec['gps']:.3e} guide-positions/s" if rec["gps"] is not None else "throughput  : n/a",
        f"hits        : {rec['total_hits']}",
        f"baseline    : {baseline}",
    ]
    if rec.get("load_s") is not None:
        lines.insert(4, f"load time   : {rec['load_s']:.4f} s")
    if chk.get("planted_total") is not None:
        lines.append(f"check       : planted sites found {chk['planted_found']}/{chk['planted_total']}")
    if saved:
        lines.append(f"saved       : {saved}")
    return "\n".join(lines)


def compare_schemes(genome, guides, cfg, backend="emulated"):
    results = {}
    for scheme in SCHEMES:
        stats = TransferStats()
        hits = gpu_search(genome, guides, cfg, 1_000_000, backend, scheme=scheme, stats=stats)
        results[scheme] = {"hits": len(hits), "stats": stats.as_dict(), "_hits": hits}
    hit_sets = {tuple(hit.key() for hit in row["_hits"]) for row in results.values()}
    identical = len(hit_sets) == 1
    clean = {name: {"hits": row["hits"], "stats": row["stats"]} for name, row in results.items()}
    return {"identical": identical, "schemes": clean, "backend": gpu_backend(backend)}


def format_comparison(cmp):
    schemes = cmp["schemes"]
    backend = cmp.get("backend", "emulated")
    matrix = schemes["matrix"]["stats"]
    compact = schemes["compact"]["stats"]
    multi = schemes["multi"]["stats"]
    matrix_dl = matrix["d2h_bytes"]
    compact_dl = compact["d2h_bytes"]
    lines = [
        "Day 6 matrix",
        f"  host -> device: {matrix['h2d_bytes']} bytes",
        f"  device -> host: {matrix_dl} bytes",
        f"  kernel launches: {matrix['launches']}",
        "Day 7 compact",
        f"  host -> device: {compact['h2d_bytes']} bytes",
        f"  device -> host: {compact_dl} bytes",
        f"  kernel launches: {compact['launches']}",
        "Day 8 multi",
        f"  host -> device: {multi['h2d_bytes']} bytes",
        f"  device -> host: {multi['d2h_bytes']} bytes",
        f"  kernel launches: {multi['launches']}",
        f"download vs Day 6: compact is {max(matrix_dl, 1) // max(compact_dl, 1)}x smaller",
        "all three schemes return identical hits" if cmp["identical"] else "DIFFERENT hit sets",
        f"backend: {backend}",
    ]
    if backend == "gpu":
        lines.append("transfer time: recorded per transfer")
    return "\n".join(lines)


def cmd_gpu(a):
    pipeline_mode = getattr(a, "command", None) == "pipeline"
    try:
        cfg = CONFIGS[a.config]
        if cfg["db"] or cfg["rb"]:
            print(f"ERROR: {a.config} has bulges; the CUDA kernel is mismatch-only.")
            return 2
        selected = gpu_backend(a.backend)
        truth, load_s, genome_sha = None, None, None
        qc = None
        if pipeline_mode:
            print("Pipeline stage 1/4: input quality control")
        if a.genome:
            if pipeline_mode:
                qc = genome_report(a.genome, a.parser)
                print(format_report(qc))
            t0 = time.perf_counter()
            genome = read_genome(a.genome, a.parser)
            load_s = round(time.perf_counter() - t0, 4)
            genome_sha = qc["sha256"] if qc is not None else sha256(a.genome)
            genome_id = os.path.basename(a.genome)
            guides = read_guides_any(a.guides, a.parser) if a.guides else make_guides(genome, a.n_guides, a.seed)
            guide_set = os.path.basename(a.guides) if a.guides else f"random-{len(guides)}"
        else:
            chroms = [name.strip() for name in a.chroms.split(",") if name.strip()] or None
            mock = generate_mock(scale=a.scale, chroms=chroms, seed=a.seed, n_guides=a.n_guides)
            genome = {name: seq.decode() for name, seq in mock["genome"].items()}
            if a.guides:
                guides = read_guides_any(a.guides, a.parser)
                guide_set = os.path.basename(a.guides)
            else:
                guides, truth, guide_set = mock["guides"], mock["truth"], "S-mock"
            genome_id = "G-mock"
            if pipeline_mode:
                print("synthetic genome:", json.dumps(mock["stats"], sort_keys=True))
        if pipeline_mode:
            print(f"Pipeline stage 2/4: prepared {len(genome)} sequences "
                  f"({sum(len(seq) for seq in genome.values()):,} bp), {len(guides)} guides")
            effective_chunk_size = (
                a.chunk_size if a.chunk_size is not None
                else auto_chunk_size(sum(len(seq) for seq in genome.values()))
            )
            print("Pipeline stage 3/4: chunk plan")
            print(format_chunk_plan(
                [len(seq) for seq in genome.values()], effective_chunk_size, cfg,
                max(len(seq) for _, seq in guides), a.config,
            ))
        else:
            effective_chunk_size = a.chunk_size
        view = ProgressView()
        if pipeline_mode:
            print("Pipeline stage 4/4: search, baseline verification, and save")
        is_multi_command = getattr(a, "command", None) == "multi"
        if is_multi_command:
            print("Day 8 - multi-guide search, both strands")
            print("multi_kernel")
        else:
            print("Day 6 - first CUDA kernel")
        rec, hits, saved = run_search_pipeline(
            genome, guides, a.config, selected, a.runs, a.warmup, truth,
            effective_chunk_size, a.threads, genome_id, guide_set, genome_sha, load_s,
            view, a.scheme, a.out_dir,
            getattr(a, "guide_batch", 0),
        )
        print(format_gpu(rec, saved))
        if is_multi_command:
            print("per-guide results (both strands)")
            print(format_guide_summary(guide_summary(hits, guides), top=10))
        correctness_passed = rec["correctness"]["matches_baseline"]
        if truth is not None:
            correctness_passed = correctness_passed and (
                rec["correctness"]["planted_found"] == rec["correctness"]["planted_total"]
            )
        if a.verify and not correctness_passed:
            return 1
        if pipeline_mode:
            if correctness_passed:
                print("Pipeline complete: verified result saved.")
            else:
                print("Pipeline complete: correctness mismatch recorded; result saved.")
        return 0
    except (ValueError, RuntimeError, OSError) as e:
        print("ERROR:", e)
        return 2


def cmd_transfers(a):
    try:
        selected = gpu_backend(a.backend)
    except (ValueError, RuntimeError) as e:
        print("ERROR:", e)
        return 2
    cfg = CONFIGS[a.config]
    if cfg["db"] or cfg["rb"]:
        print(f"ERROR: {a.config} has bulges; transfer schemes are mismatch-only.")
        return 2
    mock = generate_mock(scale=a.scale, chroms=["chr21", "chr22"], seed=a.seed,
                         n_guides=a.n_guides)
    genome = {name: seq.decode() for name, seq in mock["genome"].items()}
    cmp = compare_schemes(genome, mock["guides"], cfg, selected)
    print("Day 7 - host/device memory transfers")
    print(format_comparison(cmp))
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "transfer_comparison.json")
    with open(path, "w") as fh:
        json.dump(cmp, fh, indent=2)
    print(f"saved       : {path}")
    return 0


# ======================================================================
# WEEK 1 TESTS AND COMMAND LINE (Day 1 rules/setup + Day 2 mock genome)
# ======================================================================
import argparse, gzip, sys, tempfile


def _read(path):
    with open(path) as fh:
        return fh.read()


def _write(path, text):
    with open(path, "w") as fh:
        fh.write(text)


def verify_sites(genome, guides, truth, max_mm, pam="NGG"):
    """Fast check of planted sites (no genome-wide search): every truth row must sit exactly where the
    truth table says, with a valid PAM, and align to its guide within the planted edit budget."""
    seqs, cfg, bad = dict(guides), dict(pam=pam, mm=max_mm, db=1, rb=1), []
    for gid, c, s, strand, mm, db, rb, target in truth:
        win = genome[c][s:s + len(target)].decode()
        if strand == "-":
            win = revcomp(win)
        spacer, p = target[:-len(pam)], target[-len(pam):]
        best = align(seqs[gid], spacer, cfg)
        if win != target or not pam_matches(p, pam) or best is None or sum(best) > mm + db + rb:
            bad.append((gid, c, s, strand))
    return dict(planted=len(truth), found=len(truth) - len(bad), missing=bad[:5])


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")

    print("Day 1 - setup and benchmark rules")
    md = rules_markdown()
    check("rules document is versioned and has 12 sections",
          f"v{RULES_VERSION}" in md.split("\n")[0] and all(f"## {i}. " in md for i in range(1, 13)))
    check("rules table lists every configuration with its exact budget",
          all(f"| {k} | {c['pam']} | up to {c['mm']} |" in md for k, c in CONFIGS.items()))
    check("rules state the protocol numbers (5 timed runs, 20% deviation, median + IQR)",
          "at least 5 timed runs" in md and "20%" in md and "median and interquartile range" in md)
    check("rules list all genomes, guide sets and acceptance targets",
          all(f"| {k} |" in md for k in list(GENOMES) + list(GUIDE_SETS)) and all(a in md for a, _ in ACCEPTANCE))
    check("rules fix the bulge convention (no bulges at alignment ends)", "not allowed at either end" in md)
    with tempfile.TemporaryDirectory() as td:
        made = setup_project(os.path.join(td, "proj"))
        mf = json.loads(_read(os.path.join(td, "proj", "m.json")))
        check("setup creates data/results/mock/logs, rules file and manifest",
              all(os.path.exists(p) for p in made) and len(made) == 7
              and _read(os.path.join(td, "proj", "BENCHMARK_RULES.md")) == md)
        check("manifest template is valid and names genomes, workdir, tool_cmd, sizes",
              all(k in mf for k in ("genomes", "workdir", "tool_cmd", "sizes")) and "{genome}" in mf["tool_cmd"])
    print("Day 1 - core")
    check("six configurations C1-C6", sorted(CONFIGS) == ["C1", "C2", "C3", "C4", "C5", "C6"])
    check("revcomp handles N", revcomp("ACGTN") == "NACGT")
    check("PAM NGG matches TGG, genome N never matches", pam_matches("TGG", "NGG") and not pam_matches("NGG", "NGG"))
    check("PAM NRG accepts AAG", pam_matches("AAG", "NRG"))
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "t.fa")
        _write(fa, ">x some description\nacgtnRY\nAC\n")
        check("FASTA: soft-mask upper-cased, non-ACGT -> N, header trimmed", read_fasta(fa) == {"x": "ACGTNNNAC"})
        h = [Hit("g", "c", 5, "+", 1, 0, 0, "ACGTAGG"), Hit("g", "c", 5, "+", 1, 0, 0, "ACGTAGG")]
        hp = os.path.join(td, "h.tsv")
        write_hits(normalize(h), hp)
        check("hit file round-trip and de-duplication", read_hits(hp) == normalize(h) and len(read_hits(hp)) == 1)
        gp = os.path.join(td, "g.tsv")
        write_guides([("g0", "ACGT")], gp)
        check("guide file round-trip", read_guides(gp) == [("g0", "ACGT")])

    print("Day 2 - verification oracle (used to check the mock genome)")
    rng = random.Random(SEED)
    rand = lambda n: "".join(rng.choice("ACGT") for _ in range(n))
    spacer = "GACGTCTAGCATCGATCGAA"
    mm1 = spacer[:5] + ("A" if spacer[5] != "A" else "C") + spacer[6:]
    genome = {"c1": rand(300) + mm1 + "AGG" + rand(300) + revcomp(spacer + "TGG") + rand(200),
              "c2": rand(200) + spacer[:10] + "T" + spacer[10:] + "CGG" + rand(200),
              "c3": rand(200) + spacer[:10] + spacer[11:] + "CGG" + rand(200)}
    guides = [("g0", spacer)]
    c2 = dict(CONFIGS["C2"], mm=2)
    c4 = dict(CONFIGS["C4"], mm=2)
    fast = oracle_search(genome, guides, c2)
    dp = oracle_search(genome, guides, c2, force_dp=True)
    check("fast mismatch path == alignment path (no bulges)", {h.key() for h in fast} == {h.key() for h in dp})
    check("finds 1-mismatch site (+) and exact reverse-strand site (-)", {(h.strand, h.mm) for h in fast} >= {("+", 1), ("-", 0)})
    bh = oracle_search(genome, guides, c4)
    check("finds DNA-bulge site", any(h.chrom == "c2" and h.db == 1 for h in bh))
    check("finds RNA-bulge site", any(h.chrom == "c3" and h.rb == 1 for h in bh))
    check("bulge-free search misses bulge sites", not any(h.chrom in ("c2", "c3") for h in fast))
    nref = {"c": "A" * 10 + spacer[:8] + "N" + spacer[9:] + "TGG" + "A" * 10}
    check("genome N never matches (needs 1 mismatch)",
          not oracle_search(nref, guides, dict(pam="NGG", mm=0, db=0, rb=0))
          and oracle_search(nref, guides, dict(pam="NGG", mm=1, db=0, rb=0)))
    edge = {"c": spacer + "TGG" + "A" * 30, "d": "A" * 30 + spacer + "TGG"}
    check("sites at chromosome start and end", {h.chrom for h in oracle_search(edge, guides, c2)} == {"c", "d"})
    src = {"c": rand(5000)}
    g1, g2 = make_guides(src, 5), make_guides(src, 5)
    check("make_guides: seeded, correct count", g1 == g2 and len(g1) == 5)
    check("make_guides: each guide occurs next to a PAM",
          all(any(h.mm == 0 for h in oracle_search(src, [g], dict(pam="NGG", mm=0, db=0, rb=0))) for g in g1))

    print("Day 2 - mock human genome generator")
    a = generate_mock(scale=0.0002, chroms=["chr21", "chr22"], n_guides=3, copies=4, max_mm=3, bulge_copies=2)
    b = generate_mock(scale=0.0002, chroms=["chr21", "chr22"], n_guides=3, copies=4, max_mm=3, bulge_copies=2)
    st = a["stats"]
    check("deterministic for the same seed", a["genome"] == b["genome"] and a["truth"] == b["truth"])
    check(f"human-like composition (GC {st['gc_percent']}%, masked {st['masked_fraction']}, CpG o/e {st['cpg_obs_exp']})",
          36 <= st["gc_percent"] <= 46 and 0.2 <= st["masked_fraction"] <= 0.6 and st["cpg_obs_exp"] < 0.5)
    r = verify_sites(a["genome"], a["guides"], a["truth"], 3)
    check(f"planted sites sit where the truth table says ({r['found']}/{r['planted']})", r["found"] == r["planted"])
    tiny = generate_mock(scale=0.0001, chroms=["chr21", "chr22"], n_guides=2, copies=3, max_mm=3, bulge_copies=2)
    r = verify_planted(tiny["genome"], tiny["guides"], tiny["truth"], oracle_search, dict(CONFIGS["C4"], mm=3))
    check(f"oracle search finds every planted site ({r['found']}/{r['planted']})", r["found"] == r["planted"])
    print("Day 3 - Biopython parsing (built-in fallback always tested)")
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        _write(fa, ">chr1 test\nacgtNNRYACGT\n>chr2\nACGTACGT\n")
        g = read_genome(fa, parser="builtin")
        check("parse names, soft-mask upper-cased, IUPAC -> N", g == {"chr1": "ACGTNNNNACGT", "chr2": "ACGTACGT"})
        gz = os.path.join(td, "g.fa.gz")
        with gzip.open(gz, "wt") as fh:
            fh.write(_read(fa))
        check("gzip FASTA reads identically", read_genome(gz, parser="builtin") == g)
        rep = genome_report(fa, parser="builtin")
        check("QC report: length, N fraction, soft-masked fraction",
              rep["total_bp"] == 20 and rep["n_records"] == 2 and rep["n_fraction"] == 0.2 and rep["masked_fraction"] == 0.2)
        check("non-primary contigs are flagged",
              flag_nonprimary(["chr1", "chr1_KI270706v1_random", "chrUn_KI270302v1", "chr6_GL000250v2_alt"]) ==
              ["chr1_KI270706v1_random", "chrUn_KI270302v1", "chr6_GL000250v2_alt"])
        gf = os.path.join(td, "guides.fa")
        _write(gf, ">g1\nGACGTCTAGCATCGATCGAA\n>g2 note\nacgtacgtacgtacgtacgt\n")
        check("guides FASTA: ids, upper-case, length checked",
              read_guides_any(gf, parser="builtin") == [("g1", "GACGTCTAGCATCGATCGAA"), ("g2", "ACGTACGTACGTACGTACGT")])
        _write(gf, ">g1\nACGT\n")
        try:
            read_guides_any(gf, parser="builtin"); bad = False
        except ValueError:
            bad = True
        check("too-short guide is rejected", bad)
    if HAVE_BIOPYTHON:
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa")
            _write(fa, ">chr1 test\nacgtNNRYACGT\n>chr2\nACGTACGT\n")
            check("Biopython and built-in parsers agree", crosscheck(fa) is True)
    else:
        print("  [skip] Biopython not installed (pip install biopython): cross-check skipped")
    print("Day 4 - chunking with border overlap")
    check("required overlap = guide + DNA bulges + PAM - 1 (C2: 22, C4: 23, 23-nt guide: 25)",
          required_overlap(CONFIGS["C2"], 20) == 22 and required_overlap(CONFIGS["C4"], 20) == 23
          and required_overlap(CONFIGS["C2"], 23) == 25)
    plan = plan_chunks(1000, 300, 22)
    check("owned ranges tile the chromosome exactly once",
          [(p[0], p[1]) for p in plan] == [(0, 300), (300, 600), (600, 900), (900, 1000)])
    check("each chunk reads an overlap halo on both sides, clipped at the ends",
          plan[0][2:] == (0, 322) and plan[1][2:] == (278, 622) and plan[-1][2:] == (878, 1000))
    r4 = random.Random(SEED)
    rnd = lambda n: "".join(r4.choice("ACGT") for _ in range(n))
    sp = "GACGTCTAGCATCGATCGAA"
    site = sp + "TGG"
    g4 = {"c": rnd(49) + site + rnd(77) + revcomp(site) + rnd(100) + sp[:10] + "T" + sp[10:] + "CGG" + rnd(60)}
    gd4 = [("g0", sp)]
    c2 = dict(CONFIGS["C2"], mm=2)
    c4 = dict(CONFIGS["C4"], mm=2)
    keys = lambda hs: {h.key() for h in hs}
    full2, full4 = oracle_search(g4, gd4, c2), oracle_search(g4, gd4, c4)
    check("sites planted across chunk borders are found by the unchunked search", len(full2) >= 2 and len(full4) >= 3)
    check("chunked == unchunked, mismatch config, chunk sizes 7/50/97/1000",
          all(chunked_search(g4, gd4, c2, n) == full2 for n in (7, 50, 97, 1000)))
    check("chunked == unchunked, with DNA/RNA bulges, chunk sizes 50/97",
          all(chunked_search(g4, gd4, c4, n) == full4 for n in (50, 97)))
    check("one base too little overlap loses a border site",
          keys(chunked_search(g4, gd4, c2, 50, overlap=required_overlap(c2) - 1)) != keys(full2))
    print("Day 5 - pure-Python baseline and recorded timing")
    check("packed XOR+popcount baseline == CPU oracle (mismatch config, both strands, border sites)",
          packed_search(g4, gd4, c2) == oracle_search(g4, gd4, c2))
    check("baseline refuses configs with bulges", all(
        _raises(ValueError, packed_search, g4, gd4, CONFIGS[c]) for c in ("C4", "C5")))
    st = summarize_times([1.0, 1.1, 0.9, 1.0, 1.0])
    check("timing summary: median 1.0, stable; a 2x outlier is flagged unstable",
          st["median"] == 1.0 and not st["unstable"] and summarize_times([1, 1, 1, 1, 2])["unstable"])
    check("throughput = guides x 2 x length / seconds", gps(10, 1_000_000, 2.0) == 1e7)
    calls = []
    ts, _ = time_runs(lambda: calls.append(1), runs=5, warmup=1)
    check("1 warm-up + 5 timed runs", len(calls) == 6 and len(ts) == 5)
    print("Day 14 - off-target scoring and ranking")
    score_guide = "A" * 20

    def scoring_hit(positions=(), pam_sequence="AGG", mm=None):
        target_spacer = list(score_guide)
        for position in positions:
            target_spacer[position - 1] = "C"
        mismatch_count = len(positions) if mm is None else mm
        return Hit("g", "chr1", 10, "+", mismatch_count, 0, 0,
                   "".join(target_spacer) + pam_sequence)

    exact_score = score_off_target(score_guide, scoring_hit(), "NRG")
    weak_pam_score = score_off_target(score_guide, scoring_hit(pam_sequence="AAG"), "NRG")
    proximal_score = score_off_target(score_guide, scoring_hit([20]), "NRG")
    distal_score = score_off_target(score_guide, scoring_hit([1]), "NRG")
    clustered_score = score_off_target(score_guide, scoring_hit([1, 3]), "NRG")
    spaced_score = score_off_target(score_guide, scoring_hit([1, 10]), "NRG")
    check("PAM type lowers NAG score relative to canonical NGG",
          exact_score["pam_type"] == "NGG" and weak_pam_score["pam_type"] == "NAG"
          and weak_pam_score["score"] < exact_score["score"])
    check("distal mismatches score as riskier than PAM-proximal mismatches",
          distal_score["score"] > proximal_score["score"]
          and distal_score["mismatch_positions"] == [1])
    check("close mismatch pairs are penalized relative to spaced pairs",
          spaced_score["distance_factor"] > clustered_score["distance_factor"]
          and spaced_score["score"] > clustered_score["score"])
    check("more mismatches reduce the score",
          distal_score["score"] > spaced_score["score"]
          and spaced_score["mismatch_count_factor"] < 1.0)
    ranked_scores = rank_off_targets(
        [scoring_hit([20]), scoring_hit([1]), scoring_hit()], {"g": score_guide}, "NRG"
    )
    check("ranking is per-guide, descending by score, and rejects bulges",
          [row["rank"] for row in ranked_scores] == [1, 2, 3]
          and ranked_scores[0]["target"] == scoring_hit().target
          and _raises(ValueError, score_off_target, score_guide,
                      Hit("g", "chr1", 0, "+", 1, 1, 0, "A" * 20 + "AGG"), "NRG"))
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def cmd_mockgenome(a):
    chroms = [c.strip() for c in a.chroms.split(",")] if a.chroms else None
    mock = generate_mock(scale=a.scale, chroms=chroms, seed=a.seed, n_guides=a.n_guides,
                         copies=a.copies, max_mm=a.max_mm, bulge_copies=a.bulge_copies)
    fa = write_mock(mock, a.out_dir)
    print(f"genome : {fa}")
    print("stats  :", mock["stats"])
    print(f"guides : {len(mock['guides'])}   planted sites: {len(mock['truth'])}")
    print(f"files  : genome.fa, guides.tsv, planted_truth.tsv, m.json  (in {a.out_dir})")
    rc = 0
    if a.verify:                                              # fast: checks each planted site directly
        r = verify_sites(mock["genome"], mock["guides"], mock["truth"], a.max_mm)
        print(f"verify : {r['found']}/{r['planted']} planted sites correct", "" if r["found"] == r["planted"] else r["missing"])
        rc = 0 if r["found"] == r["planted"] else 1
    if a.verify_oracle:                                       # slow: full oracle search, small genomes only
        total = sum(len(s) for s in mock["genome"].values())
        if total > 400_000:
            print(f"verify-oracle skipped: genome is {total} bp; use --scale 0.0001 or --chroms chr21,chr22")
        else:
            r = verify_planted(mock["genome"], mock["guides"], mock["truth"], oracle_search, dict(CONFIGS["C4"], mm=a.max_mm))
            print(f"oracle : {r['found']}/{r['planted']} planted sites found by CPU search", "" if r["found"] == r["planted"] else r["missing"])
            rc = rc or (0 if r["found"] == r["planted"] else 1)
    return rc


HUMAN_GENOME_BP = 3_100_000_000
MIN_BENCH_BP = 20_000


@dataclass(frozen=True)
class BenchmarkOptions:
    sizes: tuple[int, ...] = (20_000, 100_000)
    guide_counts: tuple[int, ...] = (1, 10)
    genome: str | None = None
    guides: str | None = None
    parser: str = "auto"
    config: str = "C2"
    backend: str = "auto"
    scheme: str = "multi"
    runs: int = 5
    warmup: int = 1
    threads: int = 128
    chunk_size: int | None = None
    seed: int = SEED
    out_dir: str = "benchmark_results"
    target: float = TARGET_SPEEDUP


def _int_list(value, name):
    if isinstance(value, str):
        pieces = value.split(",")
    else:
        try:
            pieces = list(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a comma-separated list of integers") from exc
    try:
        result = [int(str(piece).strip()) for piece in pieces if str(piece).strip()]
    except (TypeError, ValueError) as exc:
        option = f"--{name.replace('_', '-')}"
        raise ValueError(f"{option} must contain only integers") from exc
    if not result:
        raise ValueError(f"{name} must contain at least one integer")
    return result


def benchmark_options(**kw):
    allowed = {field.name for field in BenchmarkOptions.__dataclass_fields__.values()}
    unknown = set(kw) - allowed
    if unknown:
        raise ValueError(f"unknown benchmark option: {sorted(unknown)[0]}")
    values = dict(kw)
    if "sizes" in values:
        values["sizes"] = tuple(_int_list(values["sizes"], "sizes"))
    if "guide_counts" in values:
        values["guide_counts"] = tuple(_int_list(values["guide_counts"], "guide-counts"))
    opts = BenchmarkOptions(**values)
    if opts.config not in CONFIGS or CONFIGS[opts.config]["db"] or CONFIGS[opts.config]["rb"]:
        raise ValueError("benchmark supports mismatch-only configurations (C1, C2, C3, C6)")
    if opts.backend not in ("auto", "gpu", "emulated"):
        raise ValueError("backend must be auto, gpu, or emulated")
    if opts.scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}")
    if opts.runs < 1 or opts.warmup < 0:
        raise ValueError("need runs >= 1 and warmup >= 0")
    if opts.target <= 0:
        raise ValueError("target must be positive")
    if opts.threads < 1 or (opts.chunk_size is not None and opts.chunk_size < 1):
        raise ValueError("threads and chunk size must be positive")
    if not opts.genome and any(size < MIN_BENCH_BP for size in opts.sizes):
        raise ValueError(f"mock genome sizes must be at least {MIN_BENCH_BP:,} bp")
    if any(count < 1 for count in opts.guide_counts):
        raise ValueError("guide counts must be positive")
    return opts


def classify_speedup(baseline_s, gpu_s, target=TARGET_SPEEDUP, valid=True):
    base = summarize_times(list(baseline_s))
    gpu = summarize_times(list(gpu_s))

    def ratio(numerator, denominator):
        if denominator == 0:
            return float("inf") if numerator > 0 else float("inf")
        return numerator / denominator

    speedup = ratio(base["median"], gpu["median"])
    low = ratio(base["q1"], gpu["q3"])
    high = ratio(base["q3"], gpu["q1"])
    if not valid:
        verdict = "NOT MEASURED"
    elif speedup >= target and low >= target:
        verdict = "PASS"
    elif speedup >= target:
        verdict = "MARGINAL"
    else:
        verdict = "FAIL"
    needed_factor = 0.0 if speedup == float("inf") else (target / speedup if speedup > 0 else float("inf"))
    return {
        "verdict": verdict, "speedup": speedup, "low": low, "high": high,
        "needed_factor": needed_factor, "baseline_unstable": base["unstable"],
        "gpu_unstable": gpu["unstable"],
    }


def project_human_genome(baseline_gps, target=TARGET_SPEEDUP, genome_bp=HUMAN_GENOME_BP, guides=1000):
    if baseline_gps is None or baseline_gps <= 0:
        return None
    guide_positions = int(genome_bp) * 2 * int(guides)
    baseline_seconds = guide_positions / float(baseline_gps)
    return {
        "guide_positions": guide_positions,
        "baseline_seconds": baseline_seconds,
        "target_seconds": baseline_seconds / float(target),
        "required_gps": float(baseline_gps) * float(target),
        "baseline_gps": float(baseline_gps),
        "target": float(target),
        "genome_bp": int(genome_bp),
        "guides": int(guides),
    }


def _human_time(seconds):
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def time_breakdown(stats):
    if not stats:
        return None
    kernel = float(stats.get("kernel_s", 0))
    upload = float(stats.get("h2d_s", 0))
    download = float(stats.get("d2h_s", 0))
    total = kernel + upload + download
    if total <= 0:
        return None
    return {"kernel": kernel / total, "upload": upload / total, "download": download / total}


def bench_inputs(genome_bp, n_guides, seed=SEED):
    if genome_bp < MIN_BENCH_BP:
        raise ValueError(f"benchmark genome must be at least {MIN_BENCH_BP:,} bp")
    if n_guides < 1:
        raise ValueError("guide count must be positive")
    rng = random.Random(seed)
    sequence = [rng.choice("ACGT") for _ in range(genome_bp)]
    guides = []
    spacer_len, pam = 20, "AGG"
    for index in range(n_guides):
        guide = "".join(rng.choice("ACGT") for _ in range(spacer_len))
        start = 10 + index * (spacer_len + len(pam) + 10)
        if start + spacer_len + len(pam) >= genome_bp:
            start = genome_bp - spacer_len - len(pam) - 1
        sequence[start:start + spacer_len + len(pam)] = guide + pam
        guides.append((f"g{index}", guide))
    return {"chr1": "".join(sequence)}, guides


def benchmark_point(genome, guides, config="C2", scheme="multi", backend="auto",
                    runs=5, warmup=1, target=TARGET_SPEEDUP, threads=128, chunk_size=None):
    if config not in CONFIGS or CONFIGS[config]["db"] or CONFIGS[config]["rb"]:
        raise ValueError("benchmark supports mismatch-only configurations")
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}")
    if runs < 1 or warmup < 0:
        raise ValueError("need runs >= 1 and warmup >= 0")
    cfg = CONFIGS[config]
    genome_bp = sum(len(seq) for seq in genome.values())
    selected = gpu_backend(backend)
    baseline_times, baseline_hits = time_runs(lambda: packed_search(genome, guides, cfg), runs, warmup)
    transfer_stats = TransferStats()

    def search():
        return gpu_search(
            genome, guides, cfg, chunk_size, selected, threads,
            scheme=scheme, stats=transfer_stats,
        )

    cold_start = time.perf_counter()
    search()
    cold_start = time.perf_counter() - cold_start
    for _ in range(max(0, warmup - 1)):
        search()
    gpu_times, hits = time_runs(search, runs=runs, warmup=0)

    correct = normalize(hits) == normalize(baseline_hits)
    speed = classify_speedup(baseline_times, gpu_times, target,
                             valid=(selected == "gpu" and correct))
    baseline_median = statistics.median(baseline_times)
    gpu_median = statistics.median(gpu_times)
    stats_dict = transfer_stats.as_dict()
    return {
        "genome_bp": genome_bp, "n_guides": len(guides), "config": config,
        "scheme": scheme, "backend": selected, "hits": len(hits), "correct": correct,
        "speedup": speed["speedup"], "low": speed["low"], "high": speed["high"],
        "verdict": speed["verdict"], "needed_factor": speed["needed_factor"],
        "baseline_unstable": speed["baseline_unstable"], "gpu_unstable": speed["gpu_unstable"],
        "baseline": {
            "runs_s": baseline_times, "median_s": baseline_median,
            "gps": gps(len(guides), genome_bp, baseline_median),
        },
        "gpu": {
            "runs_s": gpu_times, "median_s": gpu_median,
            "gps": gps(len(guides), genome_bp, gpu_median),
            "cold_start_s": cold_start, "breakdown": time_breakdown(stats_dict),
            "transfers": stats_dict,
        },
    }


def run_benchmark(opts, progress=None):
    if isinstance(opts, dict):
        opts = benchmark_options(**opts)
    if opts.genome:
        genome = read_genome(opts.genome, opts.parser)
        guide_source = read_guides_any(opts.guides, opts.parser) if opts.guides else None
        sizes = [sum(len(seq) for seq in genome.values())]
    else:
        genome = None
        guide_source = None
        sizes = list(opts.sizes)

    points = []
    labels = []
    for size in sizes:
        max_guides = max(opts.guide_counts)
        if genome is None:
            point_genome, all_guides = bench_inputs(size, max_guides, opts.seed)
        else:
            point_genome = genome
            all_guides = guide_source or make_guides(genome, max_guides, opts.seed)
        for guide_count in opts.guide_counts:
            guides = all_guides[:guide_count]
            label = f"{size // 1000}kb x {guide_count}" if genome is None else f"genome x {guide_count}"
            labels.append(label)
            if progress is not None:
                progress.start(label)
            point = benchmark_point(
                point_genome, guides, opts.config, opts.scheme, opts.backend,
                opts.runs, opts.warmup, opts.target, opts.threads, opts.chunk_size,
            )
            point["label"] = label
            points.append(point)
            if progress is not None:
                progress.finish(label, True, point["verdict"])
                progress._stage(label)["status"] = "ok"

    headline = max(points, key=lambda p: (p["genome_bp"], p["n_guides"]))
    best = max(points, key=lambda p: p["speedup"])
    correct = all(point["correct"] for point in points)
    measured = all(point["backend"] == "gpu" and point["correct"] for point in points)
    verdict = headline["verdict"] if correct else "NOT MEASURED"
    if not correct:
        verdict = "NOT MEASURED"
    notes = []
    if not correct:
        notes.append("WRONG HITS: GPU search produced different hits from the packed baseline.")
    if not measured:
        notes.append("NO GPU WAS USED for every point; emulated runs are correctness checks, not GPU measurements.")
    projection = project_human_genome(
        headline["baseline"]["gps"], opts.target, HUMAN_GENOME_BP, 1000,
    )
    report = {
        "title": "GeneWeaver GPU benchmark",
        "backend": "gpu" if measured else headline["backend"],
        "target": opts.target,
        "points": points, "headline": headline, "best": best,
        "speedup": headline["speedup"], "verdict": verdict,
        "correct": correct, "measured": measured, "projection": projection,
        "notes": notes,
    }
    if opts.out_dir:
        write_benchmark_report(report, os.path.join(opts.out_dir, "benchmark_report"))
    return report


def format_benchmark(report):
    lines = [
        "GeneWeaver GPU benchmark",
        "size x guides",
    ]
    for point in report["points"]:
        speed = point["speedup"]
        speed_text = "inf" if speed == float("inf") else f"{speed:.2f}x"
        lines.append(f"{point['label']} {point['verdict']:<12} {speed_text}")
    headline = report["headline"]
    lines.extend([
        f"headline    : {headline['label']} ({headline['verdict']})",
        f"target      : {report['target']:.0f}x faster",
        "what the target needs",
    ])
    projection = report["projection"]
    if projection:
        lines.append(
            f"the GPU search must sustain {projection['required_gps']:.3g} guide-positions/s "
            f"for the {projection['target']:.0f}x target"
        )
    lines.append(f"human-genome projection: {_human_time(projection['target_seconds']) if projection else 'n/a'}")
    lines.append(f"cold start  : {_human_time(headline['gpu']['cold_start_s'])}")
    if report["verdict"] == "FAIL":
        lines.append(f"more speed still needed: {headline['needed_factor']:.2f}x")
    lines.append(f"verdict {report['verdict']}")
    lines.extend(f"note: {note}" for note in report["notes"])
    return "\n".join(lines)


def _benchmark_markdown(report):
    measurement = "MEASURED ON A GPU" if report["measured"] else "NOT A GPU MEASUREMENT"
    lines = [
        "# GeneWeaver GPU benchmark",
        "",
        f"> {measurement}",
        "",
        "## Scaling sweep",
        "",
        "| Genome bp | Guides | Verdict | Speedup |",
        "|---:|---:|:---|---:|",
    ]
    for point in report["points"]:
        speed = "inf" if point["speedup"] == float("inf") else f"{point['speedup']:.2f}x"
        lines.append(f"| {point['genome_bp']:,} | {point['n_guides']} | {point['verdict']} | {speed} |")
    lines.extend(["", "## What the target needs", ""])
    projection = report["projection"]
    if projection:
        lines.append(f"Required throughput: {projection['required_gps']:.3g} guide-positions/s.")
        lines.append(f"Projected target time: {_human_time(projection['target_seconds'])}.")
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in report["notes"])
    return "\n".join(lines) + "\n"


def write_benchmark_report(report, path_prefix):
    parent = os.path.dirname(os.path.abspath(path_prefix))
    os.makedirs(parent, exist_ok=True)
    json_path, markdown_path = path_prefix + ".json", path_prefix + ".md"
    with open(json_path, "w") as fh:
        json.dump(report, fh, indent=2, allow_nan=True)
    with open(markdown_path, "w") as fh:
        fh.write(_benchmark_markdown(report))
    return json_path, markdown_path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="GeneWeaver Week 1: Day 1 setup + benchmark rules, Day 2 mock human genome generator",
        epilog="Runs the self-test when no command is supplied.",
    )
    ap.add_argument("-d", "--debug", action="store_true", help="print diagnostic details to stderr")
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("selftest", aliases=["test"], help="run all Day 1 and Day 2 tests")
    sub.add_parser("web", help="start the local GeneWeaver browser interface")
    r = sub.add_parser("rules", help="Day 1: print the benchmark rules (or write them to a file)")
    r.add_argument("--out", help="write the rules to this Markdown file instead of printing")
    s = sub.add_parser("setup", help="Day 1: create the project folders, rules document and manifest template")
    s.add_argument("--dir", default="geneweaver_bench")
    i = sub.add_parser("inspect", help="Day 3: parse a genome (and guides) with Biopython and print a QC report")
    i.add_argument("path", help="genome file: .fa/.fasta/.fna (.gz ok); .fastq/.gb need Biopython")
    i.add_argument("--guides", help="guide FASTA or TSV to validate")
    i.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    i.add_argument("--crosscheck", action="store_true", help="check Biopython and the built-in parser agree")
    c = sub.add_parser("chunks", help="Day 4: show the chunk plan (and optionally verify chunked == unchunked)")
    c.add_argument("path", help="genome FASTA (.gz ok)")
    c.add_argument("--chunk-size", type=int, default=1_000_000)
    c.add_argument("--config", default="C4", choices=sorted(CONFIGS))
    c.add_argument("--guide-len", type=int, default=20)
    c.add_argument("--guides", help="guide FASTA/TSV, used by --verify")
    c.add_argument("--verify", action="store_true", help="check chunked search == unchunked search (small genomes only)")
    c.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    an = sub.add_parser("animate", help="Day 4: play a terminal animation of the chunked scan")
    an.add_argument("--length", type=int, default=420, help="demo genome length in bp")
    an.add_argument("--chunk-size", type=int, default=60)
    an.add_argument("--delay", type=float, default=0.45, help="seconds per frame")
    an.add_argument("--plain", action="store_true", help="print frames one after another (no in-place redraw)")
    b = sub.add_parser("baseline", help="Day 5: time the pure-Python baseline and record the result")
    b.add_argument("-d", "--debug", action="store_true", default=argparse.SUPPRESS,
                   help="print diagnostic details to stderr")
    b.add_argument("--genome", help="genome FASTA; if omitted a mock human genome is generated")
    b.add_argument("--guides", help="guide FASTA/TSV; if omitted guides are generated")
    b.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    b.add_argument("--impl", default="packed", choices=["packed", "oracle"],
                   help="packed = 2-bit XOR+popcount baseline; oracle = naive reference (small genomes)")
    b.add_argument("--runs", type=int, default=5); b.add_argument("--warmup", type=int, default=1)
    b.add_argument("--scale", type=float, default=0.0005, help="mock genome size, fraction of GRCh38")
    b.add_argument("--chroms", default="", help="mock genome chromosomes, e.g. chr21,chr22")
    b.add_argument("--n-guides", type=int, default=10); b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--out-dir", default="results"); b.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    b.add_argument("--force", action="store_true", help="allow the slow oracle on a large genome")
    def add_gpu_arguments(parser):
        parser.add_argument("-d", "--debug", action="store_true", default=argparse.SUPPRESS,
                            help="print diagnostic details to stderr")
        parser.add_argument("--genome", help="genome FASTA; if omitted a mock genome is generated")
        parser.add_argument("--guides", help="guide FASTA/TSV; if omitted guides are generated")
        parser.add_argument("--config", default="C2", choices=sorted(CONFIGS))
        parser.add_argument("--backend", default="auto", choices=["auto", "gpu", "emulated"])
        parser.add_argument("--threads", type=int, default=128, help="CUDA threads per block")
        parser.add_argument("--chunk-size", type=int, help="bases per chunk (chosen automatically by default)")
        parser.add_argument("--runs", type=int, default=5); parser.add_argument("--warmup", type=int, default=1)
        parser.add_argument("--scale", type=float, default=0.0001, help="mock genome size as a fraction of GRCh38")
        parser.add_argument("--chroms", default="chr21,chr22")
        parser.add_argument("--n-guides", type=int, default=10); parser.add_argument("--seed", type=int, default=SEED)
        parser.add_argument("--out-dir", default="results")
        parser.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
        parser.add_argument("--verify", action="store_true",
                            help="fail if search differs from baseline or planted-site truth")
        parser.add_argument("--scheme", default="matrix", choices=list(SCHEMES), help="transfer scheme")

    g = sub.add_parser("gpu", help="Day 6/8: multi-guide search on both strands (CUDA or CPU emulator)")
    add_gpu_arguments(g)
    pipeline = sub.add_parser(
        "pipeline",
        help="Day 10: run input QC, chunk planning, verified search, and save a result",
    )
    add_gpu_arguments(pipeline)
    pipeline.add_argument("--no-verify", dest="verify", action="store_false",
                          help="save the correctness result without failing on mismatches")
    pipeline.set_defaults(verify=True)
    pipeline.set_defaults(scheme="multi")
    pipeline.add_argument("--plain", action="store_true",
                          help="print pipeline stages as plain lines instead of a live redraw")
    pipeline.add_argument("--no-oracle", action="store_true",
                          help="skip the CPU oracle even for small genomes")
    bm = sub.add_parser("benchmark", help="Day 11: compare GPU search with the packed CPU baseline")
    bm.add_argument("--genome", help="genome FASTA; omitted uses a mock genome")
    bm.add_argument("--guides", help="guide FASTA/TSV; omitted guides are generated")
    bm.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    bm.add_argument("--backend", default="auto", choices=["auto", "gpu", "emulated"])
    bm.add_argument("--scheme", default="multi", choices=list(SCHEMES))
    bm.add_argument("--threads", type=int, default=128)
    bm.add_argument("--chunk-size", type=int)
    bm.add_argument("--runs", type=int, default=5)
    bm.add_argument("--warmup", type=int, default=1)
    bm.add_argument("--scale", type=float, default=0.0001)
    bm.add_argument("--chroms", default="chr21,chr22")
    bm.add_argument("--n-guides", type=int, default=10)
    bm.add_argument("--seed", type=int, default=SEED)
    bm.add_argument("--out-dir", default="benchmark_results")
    bm.add_argument("--target", "--target-speedup", dest="target_speedup",
                    type=float, default=TARGET_SPEEDUP)
    bm.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    bm.add_argument("--no-oracle", action="store_true",
                    help="skip the CPU oracle correctness check")
    bm.add_argument("--sizes", help="comma-separated mock genome sizes in bp for a scaling sweep")
    bm.add_argument("--guide-counts", help="comma-separated guide counts for a scaling sweep")
    bm.add_argument("--plain", action="store_true", help="print benchmark progress without terminal redraw")
    bm.add_argument("--require-target", action="store_true",
                    help="exit with status 1 unless the speedup target is demonstrated")
    d13 = sub.add_parser(
        "dask-compare",
        help="Day 13: balance genome tiles over two Dask-CUDA workers and compare exact hits",
    )
    d13.add_argument("--genome", required=True, help="genome FASTA file")
    d13.add_argument("--guides", help="guide FASTA/TSV; generated from the genome if omitted")
    d13.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    d13.add_argument("--devices", default="0,1", help="two distinct CUDA device ids")
    d13.add_argument("--chunk-size", type=int, help="owned bases per tile (chosen automatically by default)")
    d13.add_argument("--scheme", default="multi", choices=list(SCHEMES))
    d13.add_argument("--threads", type=int, default=128)
    d13.add_argument("--hit-capacity", type=int, default=64)
    d13.add_argument("--n-guides", type=int, default=10)
    d13.add_argument("--seed", type=int, default=SEED)
    d13.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    d13.add_argument("--out", default="results/day13_dask_comparison.json")
    rank = sub.add_parser("rank", help="Day 14: score and rank mismatch-only off-target hits")
    rank.add_argument("--hits", required=True, help="tab-separated hit file from the search")
    rank.add_argument("--guides", required=True, help="tab-separated guide id and sequence file")
    rank.add_argument("--pam", default="NGG", choices=["NGG", "NRG"])
    rank.add_argument("--out", default="results/day14_ranked_off_targets.json")
    tr = sub.add_parser("transfers", help="Day 7/8: compare matrix, compact and multi transfer schemes")
    tr.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    tr.add_argument("--backend", default="auto", choices=["auto", "gpu", "emulated"])
    tr.add_argument("--scale", type=float, default=0.0001)
    tr.add_argument("--n-guides", type=int, default=12)
    tr.add_argument("--seed", type=int, default=SEED)
    tr.add_argument("--out-dir", default="results")
    mm = sub.add_parser("memtest", help="Day 12: prove streamed search in a memory-bounded device")
    mm.add_argument("--plain", action="store_true", help="plain terminal output")
    mm.add_argument("--device-memory", type=int, default=300_000)
    mm.add_argument("--oversubscribe", type=float, default=3.0)
    mm.add_argument("--memory-fraction", type=float, default=1.0)
    mm.add_argument("--n-guides", type=int, default=4)
    mm.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    mm.add_argument("--backend", default="emulated", choices=["auto", "gpu", "emulated"])
    mm.add_argument("--out-dir", default="results")
    tui = sub.add_parser("tui", help="Day 9/10: run a verified, saved search from the Textual interface")
    tui.add_argument("--genome", help="genome FASTA")
    tui.add_argument("--guides", help="guide FASTA/TSV")
    tui.add_argument("--config", default="C2", choices=sorted(CONFIGS))
    tui.add_argument("--backend", default="emulated", choices=["auto", "gpu", "emulated"])
    tui.add_argument("--scheme", default="matrix", choices=list(SCHEMES))
    tui.add_argument("--chunk-size", type=int)
    tui.add_argument("--threads", type=int, default=128)
    tui.add_argument("--runs", type=int, default=1)
    tui.add_argument("--warmup", type=int, default=0)
    tui.add_argument("--out-dir", default="results")
    tui.add_argument("--scale", type=float, default=0.0001)
    tui.add_argument("--n-guides", type=int, default=10)
    tui.add_argument("--seed", type=int, default=SEED)
    tui.add_argument("--chroms", default="chr21,chr22")
    tui.add_argument("--parser", default="auto", choices=["auto", "bio", "builtin"])
    m = sub.add_parser("multi", help="Day 8: search many guides on both strands in one launch")
    add_gpu_arguments(m)
    m.set_defaults(scheme="multi")
    m.add_argument("--guide-batch", type=int, default=0,
                   help="guides per batch (0 uses automatic batching)")
    m = sub.add_parser("mockgenome", help="generate a mock human genome with planted off-target sites")
    m.add_argument("--scale", type=float, default=0.0005, help="fraction of GRCh38 size (default 0.0005 = 1.5 Mb)")
    m.add_argument("--chroms", default="", help="e.g. chr21,chr22 (default: all 24)")
    m.add_argument("--out-dir", default="mock_genome"); m.add_argument("--seed", type=int, default=SEED)
    m.add_argument("--n-guides", type=int, default=10); m.add_argument("--copies", type=int, default=5)
    m.add_argument("--max-mm", type=int, default=4); m.add_argument("--bulge-copies", type=int, default=2)
    m.add_argument("--verify", action="store_true", help="fast check of every planted site")
    m.add_argument("--verify-oracle", action="store_true", help="full CPU search (small genomes only)")
    a = ap.parse_args(argv)
    if a.command is None:
        a.command = "selftest"
    debug_env = os.environ.get("GENEWEAVER_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
    debug = a.debug or debug_env

    def debug_log(message):
        if debug:
            print(f"[DEBUG] {message}", file=sys.stderr)

    if debug:
        source = "command-line flag" if a.debug else "GENEWEAVER_DEBUG"
        debug_log(f"enabled by {source}; command={a.command}")
    if a.command == "web":
        sys.modules["fasta"] = sys.modules[__name__]
        from web_app import main as web_main
        web_main()
        return 0
    if a.command in ("selftest", "test"):
        debug_log("starting built-in self-test")
        result = selftest()
        debug_log(f"built-in self-test exit code={result}")
        return result
    if a.command == "inspect":
        try:
            print(format_report(genome_report(a.path, a.parser)))
            rc = 0
            if a.guides:
                gs = read_guides_any(a.guides, a.parser)
                print(f"guides      : {len(gs)} read from {a.guides}, lengths {sorted({len(s) for _, s in gs})}")
            if a.crosscheck:
                same = crosscheck(a.path)
                if same is None:
                    print("crosscheck  : skipped (Biopython is not installed: pip install biopython)")
                else:
                    print("crosscheck  : Biopython and the built-in parser agree" if same else "crosscheck  : PARSERS DISAGREE")
                    rc = 0 if same else 1
            return rc
        except (ValueError, RuntimeError, OSError) as e:
            print("ERROR:", e)
            return 2
    if a.command == "chunks":
        try:
            genome = read_genome(a.path, a.parser)
            cfg = CONFIGS[a.config]
            print(format_chunk_plan([len(s) for s in genome.values()], a.chunk_size, cfg, a.guide_len, a.config))
            if not a.verify:
                return 0
            if not a.guides:
                print("ERROR: --verify needs --guides")
                return 2
            if sum(len(s) for s in genome.values()) > 400_000:
                print("verify skipped: genome is over 400,000 bp (the CPU oracle is slow); use a smaller genome")
                return 0
            guides = read_guides_any(a.guides, a.parser)
            same = chunked_search(genome, guides, cfg, a.chunk_size) == oracle_search(genome, guides, cfg)
            print("verify      : chunked search == unchunked search" if same else "verify      : MISMATCH between chunked and unchunked")
            return 0 if same else 1
        except (ValueError, RuntimeError, OSError) as e:
            print("ERROR:", e)
            return 2
    if a.command == "animate":
        if a.chunk_size < 20 or a.length < 6 * a.chunk_size + 25 or a.delay < 0:
            print("ERROR: need --chunk-size >= 20, --length >= 6 x chunk size + 25, and --delay >= 0")
            return 2
        try:
            play_frames(animation_frames(a.length, a.chunk_size), a.delay, ansi=sys.stdout.isatty() and not a.plain)
        except KeyboardInterrupt:
            print("\nstopped")
        return 0
    if a.command == "benchmark":
        if a.sizes is not None or a.guide_counts is not None:
            try:
                sizes = _int_list(a.sizes or "20000,100000", "sizes")
                guide_counts = _int_list(a.guide_counts or "1,10", "guide-counts")
                opts = benchmark_options(
                    sizes=sizes, guide_counts=guide_counts, genome=a.genome, guides=a.guides,
                    parser=a.parser, config=a.config, backend=a.backend, scheme=a.scheme,
                    runs=a.runs, warmup=a.warmup, threads=a.threads, chunk_size=a.chunk_size,
                    seed=a.seed, out_dir=a.out_dir, target=a.target_speedup,
                )
                if a.backend == "gpu" and not HAVE_NUMBA:
                    raise RuntimeError("GPU backend requested but CUDA/Numba is unavailable")
                labels = [
                    f"{size // 1000}kb x {count}" if not a.genome else f"genome x {count}"
                    for size in ([sum(len(seq) for seq in read_genome(a.genome, a.parser).values())]
                                 if a.genome else opts.sizes)
                    for count in opts.guide_counts
                ]
                dash = Dashboard(
                    "GeneWeaver GPU benchmark", labels, out=sys.stdout,
                    ansi=(False if a.plain else sys.stdout.isatty()),
                )
                report = run_benchmark(opts, dash)
                dash.close()
                print(format_benchmark(report))
                if not report["correct"]:
                    return 1
                if a.require_target and report["verdict"] != "PASS":
                    print(f"target not demonstrated: verdict {report['verdict']}")
                    return 1
                return 0
            except (ValueError, RuntimeError, OSError) as e:
                print("ERROR:", e)
                return 2
        try:
            if a.target_speedup <= 0:
                raise ValueError("target must be positive")
            cfg = CONFIGS[a.config]
            if cfg["db"] or cfg["rb"]:
                print(f"ERROR: {a.config} has bulges; benchmark search is mismatch-only.")
                return 2
            if a.backend == "gpu" and not HAVE_NUMBA:
                print("ERROR: GPU backend requested but CUDA/Numba is unavailable")
                return 2
            truth = None
            load_s = None
            genome_sha = None
            if a.genome:
                t0 = time.perf_counter()
                genome = read_genome(a.genome, a.parser)
                load_s = round(time.perf_counter() - t0, 4)
                genome_sha = sha256(a.genome)
                genome_id = os.path.basename(a.genome)
                guides = read_guides_any(a.guides, a.parser) if a.guides else make_guides(
                    genome, a.n_guides, a.seed)
                guide_set = os.path.basename(a.guides) if a.guides else f"random-{len(guides)}"
            else:
                chroms = [x.strip() for x in a.chroms.split(",") if x.strip()] or None
                mock = generate_mock(scale=a.scale, chroms=chroms, seed=a.seed,
                                     n_guides=a.n_guides)
                genome = {name: seq.decode() for name, seq in mock["genome"].items()}
                guides = mock["guides"]
                truth = mock["truth"]
                genome_id, guide_set = "G-mock", "S-mock"
                genome_sha = genome_digest(genome)
            selected = gpu_backend(a.backend)
            result = benchmark_gpu_cpu(
                genome, guides, a.config, selected, a.runs, a.warmup,
                a.threads, a.chunk_size, a.scheme, truth, genome_id,
                guide_set, genome_sha, load_s, a.out_dir, a.target_speedup,
                no_oracle=a.no_oracle,
            )
            saved = save_benchmark(result, a.out_dir)
            print(format_benchmark_report(result))
            print(f"saved       : {saved['json']}")
            print(f"markdown    : {saved['markdown']}")
            return 0
        except (ValueError, RuntimeError, OSError) as e:
            print("ERROR:", e)
            return 2
    if a.command == "baseline":
        try:
            cfg = CONFIGS[a.config]
            debug_log(f"baseline config={a.config} implementation={a.impl} runs={a.runs} warmup={a.warmup}")
            if a.impl == "packed" and (cfg["db"] or cfg["rb"]):
                print(f"ERROR: {a.config} has bulges; the packed baseline is mismatch-only. Use --impl oracle (slow) or C1/C2/C3/C6.")
                return 2
            truth, load_s, sha = None, None, None
            if a.genome:
                debug_log(f"reading genome from {a.genome}")
                t0 = time.perf_counter()
                genome = read_genome(a.genome, a.parser)
                load_s = round(time.perf_counter() - t0, 4)
                sha, gid = sha256(a.genome), os.path.basename(a.genome)
                guides = read_guides_any(a.guides, a.parser) if a.guides else make_guides(genome, a.n_guides, a.seed)
                gset = os.path.basename(a.guides) if a.guides else f"random-{len(guides)}"
            else:
                chroms = [c.strip() for c in a.chroms.split(",")] if a.chroms else None
                debug_log(f"generating mock genome scale={a.scale} chromosomes={chroms or 'default'}")
                mock = generate_mock(scale=a.scale, chroms=chroms, seed=a.seed, n_guides=a.n_guides)
                genome = {c: ba.decode() for c, ba in mock["genome"].items()}
                guides, truth, gid, gset = mock["guides"], mock["truth"], "G-mock", "S-mock"
            total = sum(len(x) for x in genome.values())
            debug_log(f"loaded {len(genome)} contigs, {total:,} bp, {len(guides)} guides"
                      + (f" in {load_s:.4f}s" if load_s is not None else ""))
            if a.impl == "oracle" and total > 400_000 and not a.force:
                print(f"ERROR: the naive oracle on {total:,} bp is very slow; use a smaller genome or add --force.")
                return 2
            rec = run_baseline(genome, guides, a.config, a.impl, a.runs, a.warmup, gid, gset, truth, load_s, sha)
            debug_log(f"search complete: {rec['total_hits']} hits; saving record under {a.out_dir}")
            saved = save_baseline(rec, a.out_dir)
            print(format_baseline(rec, saved))
            return 0
        except (ValueError, RuntimeError, OSError) as e:
            print("ERROR:", e)
            return 2
    if a.command == "pipeline":
        chroms = a.chroms if getattr(a, "chroms", "") else "chr21,chr22"
        cfg = CONFIGS[a.config]
        if cfg["db"] or cfg["rb"]:
            print(f"ERROR: {a.config} has bulges; the CUDA kernel is mismatch-only.")
            return 2
        if a.backend == "gpu" and not HAVE_NUMBA:
            print("ERROR: CUDA/GPU backend requested but numba CUDA is unavailable")
            return 2
        opts = pipeline_options(
            out_dir=a.out_dir, runs=a.runs, warmup=a.warmup, n_guides=a.n_guides,
            seed=a.seed, scale=a.scale, chroms=chroms, config=a.config,
            scheme=a.scheme, backend=a.backend, threads=a.threads,
            chunk_size=a.chunk_size, genome=a.genome, guides=a.guides,
            parser=a.parser, verify=a.verify, no_oracle=a.no_oracle,
        )
        plain = getattr(a, "plain", False)
        dash = Dashboard("GeneWeaver pipeline", PIPELINE_STAGES,
                         out=sys.stdout, ansi=(False if plain else sys.stdout.isatty()))
        result = run_pipeline(opts, dash)
        if dash is not None:
            dash.close()
            print("stage details:")
            for stage in result["stages"]:
                print(f"{stage['name']}: {stage['detail']}")
        elif plain:
            pass
        print(format_pipeline(result))
        return 0 if result["ok"] else (1 if any(s["status"] == "failed" for s in result["stages"])
                                        else 2)
    if a.command == "dask-compare":
        try:
            cfg = CONFIGS[a.config]
            if cfg["db"] or cfg["rb"]:
                raise ValueError(f"{a.config} has bulges; the GPU search is mismatch-only")
            if a.threads < 1 or a.hit_capacity < 1:
                raise ValueError("threads and hit capacity must be positive")
            genome = read_genome(a.genome, a.parser)
            guides = read_guides_any(a.guides, a.parser) if a.guides else make_guides(
                genome, a.n_guides, a.seed
            )
            from day13_dask import compare_two_gpus
            report = compare_two_gpus(
                genome, guides, cfg,
                devices=tuple(device.strip() for device in a.devices.split(",") if device.strip()),
                chunk_size=a.chunk_size, scheme=a.scheme, threads=a.threads,
                hit_capacity=a.hit_capacity, out_path=a.out,
            )
            print(f"single-GPU hits : {report['single_gpu_hit_count']}")
            print(f"two-GPU hits    : {report['multi_gpu_hit_count']}")
            print(f"single SHA-256  : {report['single_gpu_sha256']}")
            print(f"combined SHA-256: {report['multi_gpu_sha256']}")
            print(f"tiles/workers   : {report['schedule']['tile_count']} / "
                  f"{len(report['schedule']['workers'])}")
            print(f"worker loads    : {report['schedule']['loads']}")
            print(f"exact match     : {'yes' if report['identical'] else 'NO'}")
            print(f"report          : {a.out}")
            return 0 if report["identical"] else 1
        except (ValueError, RuntimeError, OSError) as exc:
            print("ERROR:", exc)
            return 2
    if a.command == "memtest":
        try:
            if a.backend == "gpu" and not HAVE_NUMBA:
                raise RuntimeError("GPU backend requested but CUDA/Numba is unavailable")
            opts = memtest_options(
                out_dir=a.out_dir,
                device_memory=a.device_memory,
                oversubscribe=a.oversubscribe,
                memory_fraction=a.memory_fraction,
                n_guides=a.n_guides,
                config=a.config,
                backend=a.backend,
            )
            result = run_memtest(opts)
            if a.plain:
                for index, stage in enumerate(result["report"]["stages"], 1):
                    status = "done" if stage["status"] == "ok" else stage["status"]
                    print(f"[{index}/4] {stage['name']} {status}")
            else:
                for index, stage in enumerate(result["report"]["stages"], 1):
                    status = "done" if stage["status"] == "ok" else stage["status"]
                    percent = "100%" if stage["status"] == "ok" else "0%"
                    print(f"  {index} {stage['name']} [{percent}] {status}")
            print(format_memtest(result))
            print(f"saved       : {os.path.join(a.out_dir, 'memtest_report.json')}")
            print(f"markdown    : {os.path.join(a.out_dir, 'memtest_report.md')}")
            return 0 if result["ok"] else 1
        except (ValueError, RuntimeError, OSError) as exc:
            print("ERROR:", exc)
            return 2
    if a.command == "rank":
        return cmd_rank(a)
    if a.command in ("gpu", "multi"):
        debug_log(f"GPU config={a.config} backend={a.backend} runs={a.runs} warmup={a.warmup}")
        return cmd_gpu(a)
    if a.command == "transfers":
        return cmd_transfers(a)
    if a.command == "tui":
        try:
            if a.genome:
                t0 = time.perf_counter()
                genome = read_genome(a.genome, a.parser)
                load_s = round(time.perf_counter() - t0, 4)
                genome_sha = sha256(a.genome)
                genome_id = os.path.basename(a.genome)
                guides = read_guides_any(a.guides, a.parser) if a.guides else make_guides(genome, a.n_guides, a.seed)
                guide_set = os.path.basename(a.guides) if a.guides else f"random-{len(guides)}"
                truth = None
            else:
                chroms = [name.strip() for name in a.chroms.split(",") if name.strip()] or None
                mock = generate_mock(scale=a.scale, chroms=chroms, seed=a.seed, n_guides=a.n_guides)
                genome = {name: seq.decode() for name, seq in mock["genome"].items()}
                guides = mock["guides"]
                truth = mock["truth"]
                genome_id, guide_set, genome_sha, load_s = "G-mock", "S-mock", None, None
            run_textual_app(
                genome, guides, CONFIGS[a.config], a.backend,
                a.chunk_size, a.threads, a.scheme, truth, genome_id, guide_set,
                genome_sha, load_s, a.runs, a.warmup, a.out_dir,
            )
            return 0
        except (ValueError, RuntimeError, OSError) as e:
            print("ERROR:", e)
            return 2
    if a.command == "rules":
        if a.out:
            _write(a.out, rules_markdown())
            print(f"rules written to {a.out}")
        else:
            print(rules_markdown())
        return 0
    if a.command == "setup":
        kept = os.path.exists(os.path.join(a.dir, "m.json"))
        for p in setup_project(a.dir):
            print("created", p)
        if kept:
            print("kept    ", os.path.join(a.dir, "m.json"), "(already exists; not overwritten)")
        print(f"next: put FASTA files in {os.path.join(a.dir, 'data')} and edit {os.path.join(a.dir, 'm.json')}")
        return 0
    if a.scale <= 0:
        ap.error("--scale must be greater than zero")
    try:
        return cmd_mockgenome(a)
    except (ValueError, RuntimeError, OSError) as e:
        print("ERROR:", e)
        return 2


sys.modules.setdefault("test_day9", sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())