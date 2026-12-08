"""GeneWeaver Day 14: off-target scoring from mismatch position, distance between mismatches, number of mismatches and
PAM type, then ranking.

    python scoring.py demo                                    # a small genome with known sites: scores, ranking, guide specificity
    python scoring.py explain GACGTCTAGCATCGATCGAA GACGTCTAGCATCGATCGTATGG     # score one guide / target pair step by step
    python scoring.py score --hits hits.tsv --guides guides.tsv --out ranked.tsv --top 20 [--pam-factor NAG=0.2]

The score is the MIT-style model (Hsu et al. 2013), 0 to 100, higher = more likely to be cut:

    score = 100 x T_position x T_distance x T_count x PAM_factor
      T_position = product over mismatches of (1 - weight[position])      mismatches near the PAM weigh more
      T_distance = 1 / (((L-1 - d) / (L-1)) x 4 + 1)  with d = mean gap between neighbouring mismatches
                   (clustered mismatches are penalised more than spread-out ones; 1.0 for 0 or 1 mismatch)
      T_count    = 1 / n^2                                                more mismatches, lower score
      PAM_factor = a lookup by PAM type (NGG 1.0, NAG 0.2 by default)

Positions are 1-based from the 5' end of the spacer, so position 20 touches the PAM.

READ THIS BEFORE TRUSTING THE NUMBERS
  * The 20 position weights are the ones widely used for the MIT score. I wrote them from memory, not from the paper:
    check them against the original publication (or your reference tool) before you publish anything. Change them with
    ScoreModel(weights=...).
  * The PAM factors are illustrative defaults, NOT measured values. Replace them with numbers from your own data
    (for example GUIDE-seq) using --pam-factor or ScoreModel(pam_factors=...). A PAM that is not in the table scores 0.
  * The model scores substitutions only. A hit with a DNA or RNA bulge is NOT scored (its mismatch positions are
    ambiguous); it is ranked after all scored hits and says so.
  * Guides that are not 20 nt use the weights right-aligned to the PAM (an extension of the model that nobody validated);
    such hits carry a note.
  * Scoring never changes which sites are found. It only orders them (Rules s1: scoring is a separate, optional track).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass, replace

import fasta as f

MIT_WEIGHTS = (0, 0, 0.014, 0, 0, 0.395, 0.317, 0, 0.389, 0.079, 0.445, 0.508, 0.613, 0.851, 0.732, 0.828, 0.615, 0.804, 0.685, 0.583)
DEFAULT_PAM_FACTORS = (("NGG", 1.0), ("NAG", 0.2))


@dataclass(frozen=True)
class ScoreModel:
    weights: tuple = MIT_WEIGHTS                 # 20 values, 5' end first
    pam_factors: tuple = DEFAULT_PAM_FACTORS     # ordered (pattern, factor); the first pattern that matches wins
    unknown_pam: float = 0.0                     # factor for a PAM that matches no pattern

    def __post_init__(self):
        if len(self.weights) != 20 or not all(0 <= w <= 1 for w in self.weights):
            raise ValueError("weights must be 20 numbers between 0 and 1")
        if not all(0 <= x <= 1 for _, x in self.pam_factors) or not 0 <= self.unknown_pam <= 1:
            raise ValueError("PAM factors must be between 0 and 1")
        if not self.pam_factors or any(set(p) - set(f.IUPAC) for p, _ in self.pam_factors):
            raise ValueError("need at least one PAM pattern, using only A, C, G, T and IUPAC letters")
        if len({len(p) for p, _ in self.pam_factors}) != 1:
            raise ValueError("all PAM patterns must have the same length")

    @property
    def pam_len(self):
        return len(self.pam_factors[0][0])

    def with_pam_factors(self, updates):
        """New model with `updates` ({pattern: factor}) replacing or adding PAM factors."""
        table = dict(self.pam_factors)
        table.update(updates)
        return replace(self, pam_factors=tuple(table.items()))


@dataclass(frozen=True)
class Scored:
    hit: f.Hit
    guide: str
    score: float | None            # None = not scored (see note)
    positions: tuple               # 1-based mismatch positions from the 5' end
    t_position: float | None
    t_distance: float | None
    t_count: float | None
    pam: str
    pam_class: str
    pam_factor: float | None
    note: str = ""
    rank: int = 0                  # 1 = most dangerous, over all hits
    guide_rank: int = 0            # rank within the hit's own guide
    merged: int = 0                # overlapping hits folded into this one by collapse_overlaps


def mismatch_positions(guide, spacer):
    """1-based positions where the target spacer does not match the guide (IUPAC aware; genome N never matches)."""
    return tuple(i + 1 for i, (a, b) in enumerate(zip(guide, spacer)) if b not in f.IUPAC[a])


def pam_class(pam, model):
    """(pattern, factor) for a PAM sequence; ('other', unknown_pam) when no pattern matches."""
    for pattern, factor in model.pam_factors:
        if f.pam_matches(pam, pattern):
            return pattern, factor
    return "other", model.unknown_pam


def components(positions, length, model):
    """(T_position, T_distance, T_count) for the given 1-based mismatch positions in a spacer of `length` nt."""
    if length < 2:
        raise ValueError("a guide needs at least 2 nt")
    w = model.weights[-length:] if length <= 20 else (0.0,) * (length - 20) + tuple(model.weights)
    n = len(positions)
    t_position = math.prod(1 - w[p - 1] for p in positions)
    if n > 1:
        d = (positions[-1] - positions[0]) / (n - 1)           # mean gap between neighbouring mismatches
        t_distance = 1 / (((length - 1 - d) / (length - 1)) * 4 + 1)
    else:
        t_distance = 1.0
    t_count = 1 / n ** 2 if n else 1.0
    return t_position, t_distance, t_count


def score_hit(hit, guide, model=ScoreModel()):
    """Score one hit against its guide. Hits with bulges are returned unscored with a note."""
    guide = guide.upper()
    plen = model.pam_len
    if len(hit.target) <= plen:
        raise ValueError(f"hit {hit.key()}: target {hit.target!r} is too short")
    spacer, pam = hit.target[:-plen], hit.target[-plen:]          # the PAM is the end of the target, also when a bulge shifts the spacer
    cls, factor = pam_class(pam, model)
    if hit.db or hit.rb:
        return Scored(hit, guide, None, (), None, None, None, pam, cls, factor, "has a bulge: not scored by this model")
    if len(spacer) != len(guide):
        raise ValueError(f"hit {hit.key()}: the spacer has {len(spacer)} nt but the guide has {len(guide)}; is this the right guide file?")
    pos = mismatch_positions(guide, spacer)
    if len(pos) != hit.mm:
        raise ValueError(f"hit {hit.key()}: the search reported {hit.mm} mismatches but the target differs from the guide at "
                         f"{len(pos)} positions; is this the right guide file?")
    t1, t2, t3 = components(pos, len(guide), model)
    notes = []
    if len(guide) != 20:
        notes.append(f"{len(guide)}-nt guide: weights right-aligned (unvalidated extension)")
    if cls == "other":
        notes.append("PAM not in the table: scored 0")
    return Scored(hit, guide, 100.0 * t1 * t2 * t3 * factor, pos, t1, t2, t3, pam, cls, factor, "; ".join(notes))


def score_hits(hits, guides, model=ScoreModel()):
    """Score every hit (guides = [(id, spacer), ...]). Same order as `hits`; not ranked yet."""
    by_id = {gid: seq for gid, seq in guides}
    out = []
    for h in hits:
        if h.guide_id not in by_id:
            raise ValueError(f"hit refers to guide {h.guide_id!r}, which is not in the guide list")
        out.append(score_hit(h, by_id[h.guide_id], model))
    return out


def rank_hits(scored):
    """Most dangerous first. Order: scored before unscored, higher score first, then fewer edits, then guide/location
    so the ranking is deterministic. Fills in `rank` and `guide_rank`."""
    def key(s):
        h = s.hit
        return (s.score is None, -round(s.score or 0.0, 9), h.mm + h.db + h.rb, h.guide_id, h.chrom, h.start, h.strand, h.target)

    ordered, per_guide = [], {}
    for i, s in enumerate(sorted(scored, key=key), 1):
        per_guide[s.hit.guide_id] = per_guide.get(s.hit.guide_id, 0) + 1
        ordered.append(replace(s, rank=i, guide_rank=per_guide[s.hit.guide_id]))
    return ordered


def collapse_overlaps(scored):
    """Fold hits of the same guide and strand whose windows overlap into one, keeping the one with the fewest edits (then
    a scored one, then the higher score, then the lower start). A search that allows bulges also reports slightly shifted
    versions of every real site; this removes that clutter. CAUTION: two genuinely different sites that overlap (tandem
    repeats) are folded into one too. `merged` on the kept hit says how many others it absorbed."""
    groups = {}
    for s in scored:
        groups.setdefault((s.hit.guide_id, s.hit.chrom, s.hit.strand), []).append(s)
    out = []
    for members in groups.values():
        members.sort(key=lambda s: (s.hit.start, s.hit.target))
        cluster, end = [], -1
        for s in members + [None]:
            if s is None or (cluster and s.hit.start >= end):
                best = min(cluster, key=lambda c: (c.hit.mm + c.hit.db + c.hit.rb, c.score is None, -(c.score or 0.0), c.hit.start))
                out.append(replace(best, merged=len(cluster) - 1))
                cluster, end = [], -1
            if s is not None:
                cluster.append(s)
                end = max(end, s.hit.start + len(s.hit.target))
    return out


def guide_specificity(ranked, on_target=None):
    """Per-guide specificity = 100 x 100 / (100 + sum of off-target scores), the usual aggregate of the MIT score.
    The intended on-target site is left out of the sum. Give it as {guide_id: (chrom, start, strand)}; without it the
    best perfect match (0 mismatches) of each guide is assumed to be the on-target. Other perfect matches count as
    off-targets. Unscored (bulge) hits are not in the sum and are counted separately."""
    on_target = on_target or {}
    out = {}
    for s in ranked:                                              # best hits come first, so the assumed on-target is the best one
        g = out.setdefault(s.hit.guide_id, dict(sum_score=0.0, off_targets=0, unscored=0, on_target=None))
        if s.score is None:
            g["unscored"] += 1
            continue
        here = (s.hit.chrom, s.hit.start, s.hit.strand)
        if g["on_target"] is None and ((s.hit.guide_id in on_target and on_target[s.hit.guide_id] == here)
                                       or (s.hit.guide_id not in on_target and s.hit.mm == 0)):
            g["on_target"] = here
            continue
        g["sum_score"] += s.score
        g["off_targets"] += 1
    for g in out.values():
        g["specificity"] = 10000.0 / (100.0 + g["sum_score"])
    return out


def format_ranking(ranked, top=None, labels=None):
    rows = ranked if top is None else ranked[:top]
    lines = [f"{'rank':>4} {'in-g':>4}  {'guide':<7} {'location':<20} {'str':<3} {'mm':>2}  {'positions':<12} {'PAM':<4} {'score':>7}   components"]
    for s in rows:
        h = s.hit
        pos = "bulge" if (h.db or h.rb) else (",".join(map(str, s.positions)) or "-")
        if s.score is None:
            score, comp = "-", s.note
        else:
            score = f"{s.score:7.3f}"
            comp = f"pos {s.t_position:.3f} x dist {s.t_distance:.3f} x n {s.t_count:.3f} x PAM {s.pam_factor:.2f}"
        extra = (f"   [+{s.merged} overlapping merged]" if s.merged else "") + \
                (f"   # {labels[(h.chrom, h.start)]}" if labels and (h.chrom, h.start) in labels else "")
        lines.append(f"{s.rank:>4} {s.guide_rank:>4}  {h.guide_id:<7} {h.chrom + ':' + str(h.start):<20} {h.strand:<3} {h.mm:>2}  "
                     f"{pos:<12} {s.pam:<4} {score:>7}   {comp}{extra}")
    if top is not None and len(ranked) > top:
        lines.append(f"... and {len(ranked) - top} more")
    return "\n".join(lines)


def format_specificity(spec):
    lines = [f"{'guide':<8} {'specificity':>11}  {'off-targets':>11}  {'sum of scores':>13}  {'unscored':>8}  on-target assumed at"]
    for gid, g in sorted(spec.items()):
        at = "-" if g["on_target"] is None else f"{g['on_target'][0]}:{g['on_target'][1]}{g['on_target'][2]}"
        lines.append(f"{gid:<8} {g['specificity']:>11.2f}  {g['off_targets']:>11}  {g['sum_score']:>13.3f}  {g['unscored']:>8}  {at}")
    return "\n".join(lines)


def write_ranked(ranked, path):
    cols = ["rank", "guide_rank", "guide", "chrom", "start", "strand", "mm", "dna_bulges", "rna_bulges", "mismatch_positions",
            "pam", "pam_class", "pam_factor", "t_position", "t_distance", "t_count", "score", "merged", "note"]
    na = lambda v, fmt="{:.6f}": "" if v is None else fmt.format(v)
    with open(path, "w") as fh:
        fh.write("#" + "\t".join(cols) + "\n")
        for s in ranked:
            h = s.hit
            fh.write("\t".join(map(str, [s.rank, s.guide_rank, h.guide_id, h.chrom, h.start, h.strand, h.mm, h.db, h.rb,
                                         ",".join(map(str, s.positions)), s.pam, s.pam_class, na(s.pam_factor, "{:.4f}"),
                                         na(s.t_position), na(s.t_distance), na(s.t_count), na(s.score), s.merged, s.note])) + "\n")


# ---------------------------------------------------------------------- a small genome with known sites (the demo)
DEMO_SPACER = "GACGTCTAGCATCGATCGAA"


def _flip(spacer, positions):
    s = list(spacer)
    for p in positions:
        s[p - 1] = "A" if s[p - 1] != "A" else "C"
    return "".join(s)


def build_demo(seed=f.SEED):
    """One guide and a genome with these sites, in this order, each separated by random filler.
    Returns (genome, guides, labels) where labels maps (chrom, start) to a description."""
    rng = random.Random(seed)
    filler = lambda n: "".join(rng.choice("ACGT") for _ in range(n))
    sp = DEMO_SPACER
    bulge = sp[:10] + "T" + sp[10:]                                           # one extra base in the target
    sites = [
        ("exact match, NGG", sp + "TGG", "+"),
        ("exact match, NAG PAM", sp + "TAG", "+"),
        ("1 mismatch at position 1 (far from the PAM)", _flip(sp, [1]) + "AGG", "+"),
        ("1 mismatch at position 20 (next to the PAM)", _flip(sp, [20]) + "CGG", "+"),
        ("same, on the reverse strand", _flip(sp, [20]) + "CGG", "-"),
        ("2 mismatches at positions 1 and 8 (spread, far from the PAM)", _flip(sp, [1, 8]) + "TGG", "+"),
        ("2 mismatches at positions 18 and 19 (adjacent, near the PAM)", _flip(sp, [18, 19]) + "AGG", "+"),
        ("3 mismatches at positions 2, 9 and 14", _flip(sp, [2, 9, 14]) + "GGG", "+"),
        ("DNA bulge (extra base) with NGG", bulge + "CGG", "+"),
    ]
    parts, labels, pos = [filler(80)], {}, 80
    for label, site, strand in sites:
        window = site if strand == "+" else f.revcomp(site)
        labels[("demo", pos)] = label
        parts += [window, filler(80)]
        pos += len(window) + 80
    return {"demo": "".join(parts)}, [("g0", sp)], labels


DEMO_CONFIG = dict(pam="NRG", mm=4, db=1, rb=1)         # NRG finds NAG as well as NGG; one DNA and one RNA bulge allowed


# ---------------------------------------------------------------------- command line
def _parse_pam_factors(items):
    out = {}
    for item in items or []:
        pattern, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--pam-factor needs PATTERN=VALUE, got {item!r}")
        try:
            out[pattern.upper()] = float(value)
        except ValueError:
            raise ValueError(f"--pam-factor {item!r}: {value!r} is not a number") from None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeneWeaver Day 14: off-target scoring and ranking")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="score and rank a small genome with known sites")
    d.add_argument("--top", type=int)
    d.add_argument("--raw", action="store_true", help="do not merge overlapping hits (shows every shifted bulge variant)")
    d.add_argument("--pam-factor", action="append", metavar="PATTERN=VALUE")
    e = sub.add_parser("explain", help="score one guide / target pair step by step (target = spacer + PAM)")
    e.add_argument("guide")
    e.add_argument("target")
    e.add_argument("--pam-factor", action="append", metavar="PATTERN=VALUE")
    s = sub.add_parser("score", help="score and rank a hits file (Day 1 TSV) against its guide file")
    s.add_argument("--hits", required=True)
    s.add_argument("--guides", required=True, help="guide TSV or FASTA")
    s.add_argument("--out", help="write the ranked table as TSV")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--collapse", action="store_true", help="merge overlapping hits of the same guide and strand (see collapse_overlaps)")
    s.add_argument("--pam-factor", action="append", metavar="PATTERN=VALUE")
    a = ap.parse_args(argv)
    try:
        model = ScoreModel().with_pam_factors(_parse_pam_factors(a.pam_factor))
        if a.command == "explain":
            guide, target = a.guide.upper(), a.target.upper()
            if len(target) != len(guide) + model.pam_len:
                raise ValueError(f"the target must be the {len(guide)}-nt spacer followed by the {model.pam_len}-nt PAM")
            pos = mismatch_positions(guide, target[:len(guide)])
            h = f.Hit("g", "c", 0, "+", len(pos), 0, 0, target)
            r = score_hit(h, guide, model)
            print(f"guide     : {guide}\ntarget    : {target[:len(guide)]} + PAM {target[len(guide):]}")
            print(f"mismatches: {len(pos)} at positions {list(pos) or 'none'} (1 = 5' end, {len(guide)} = next to the PAM)")
            print(f"T_position: {r.t_position:.4f}   (product of 1 - weight at each mismatch)")
            print(f"T_distance: {r.t_distance:.4f}   (mean gap between neighbouring mismatches: "
                  f"{'n/a' if len(pos) < 2 else (pos[-1] - pos[0]) / (len(pos) - 1)})")
            print(f"T_count   : {r.t_count:.4f}   (1 / n^2, n = {len(pos)})")
            print(f"PAM       : {r.pam} -> {r.pam_class}, factor {r.pam_factor}")
            print(f"SCORE     : {r.score:.3f} out of 100" + (f"   [{r.note}]" if r.note else ""))
            return 0
        if a.command == "demo":
            genome, guides, labels = build_demo()
            hits = f.oracle_search(genome, guides, DEMO_CONFIG)
            scored = score_hits(hits, guides, model)
            ranked = rank_hits(scored if a.raw else collapse_overlaps(scored))
            print(f"guide {guides[0][0]} = {guides[0][1]}; {len(genome['demo']):,} bp with 9 planted sites; config NRG, up to 4 mismatches, 1 DNA + 1 RNA bulge")
            print(f"{len(hits)} hits reported by the search" + ("" if a.raw else f", {len(ranked)} after merging overlapping ones") + "\n")
            print(format_ranking(ranked, a.top, labels))
            print("\n" + format_specificity(guide_specificity(ranked)))
            found = {(h.chrom, h.start) for h in hits}
            missing = [lab for k, lab in labels.items() if k not in found]
            print("\nall 9 planted sites found" if not missing else f"\nMISSING planted sites: {missing}")
            return 0 if not missing else 1
        hits = f.read_hits(a.hits)
        guides = f.read_guides_any(a.guides)
        scored = score_hits(hits, guides, model)
        ranked = rank_hits(collapse_overlaps(scored) if a.collapse else scored)
        print(format_ranking(ranked, a.top))
        print("\n" + format_specificity(guide_specificity(ranked)))
        if a.out:
            write_ranked(ranked, a.out)
            print(f"\nranked table written to {a.out}")
        return 0
    except (ValueError, OSError) as ex:
        print("ERROR:", ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())