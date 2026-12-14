"""GeneWeaver Day 16: a terminal mismatch viewer. Every off-target is drawn under its guide and the mismatches are red.

    python viewer.py demo                                         # nine known sites, drawn and ranked
    python viewer.py show   --hits hits.tsv --guides guides.tsv   # print the alignments (colour on a terminal)
    python viewer.py browse --hits hits.tsv --guides guides.tsv   # interactive screen (curses, or a plain prompt)

What a hit looks like on screen (the demo's 2-mismatch site; on a colour terminal the two 'x' columns are red):

    guide  5' GACGTCTAGCATCGATCGAA        pos    1    5    10   15   20
              |||||||||||||||||xx
    target 5' GACGTCTAGCATCGATCG TA TGG   (colours: red = mismatch, yellow = bulge, cyan = PAM)

  * Position 1 is the 5' end of the guide, the last position touches the PAM (the same numbering as scoring.py).
  * Mismatch = red; DNA/RNA bulge = yellow with a '-' in the other row; PAM = cyan. Colour is never the only signal: the middle
    row always marks a mismatch with 'x', so the screen still reads with NO_COLOR, --color never, or a colour-blind eye.
  * A hit only stores counts (mismatches, bulges), so for bulged hits the viewer re-aligns the guide to the target. Where
    several alignments are equally good it shows one of them.
  * If scoring.py (Day 14) is next to this file, hits are ranked and scored with it; without it they are ordered by edits.

Interactive keys: j/k or arrows move, PgUp/PgDn jump, Home/End, s = change sort, g = filter by guide, m = minimum mismatches,
? = help, q = quit.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
from dataclasses import dataclass

import fasta as f

try:                                    # optional: scores and ranking from Day 14
    import scoring as sc
except ImportError:
    sc = None

# ---------------------------------------------------------------------- styled text
ANSI = {"mismatch": "\033[1;31m", "bulge": "\033[1;33m", "pam": "\033[36m", "head": "\033[1m", "dim": "\033[2m", "sel": "\033[7m"}
RESET = "\033[0m"
S = lambda text, style="": (text, style)


def plain(line):
    return "".join(t for t, _ in line)


def to_ansi(line, color=True):
    if not color:
        return plain(line)
    return "".join((ANSI[st] + t + RESET) if st in ANSI else t for t, st in line)


def fit(line, width):
    """Cut a styled line to `width` characters."""
    out, used = [], 0
    for text, st in line:
        if used >= width:
            break
        out.append((text[:width - used], st))
        used += len(text[:width - used])
    return out


def color_wanted(mode, stream=None):
    if mode == "always":
        return True
    if mode == "never" or os.environ.get("NO_COLOR"):
        return False
    return bool((stream or sys.stdout).isatty())


# ---------------------------------------------------------------------- the alignment
@dataclass(frozen=True)
class Alignment:
    ops: tuple            # (op, guide_char, target_char); op: M match, X mismatch, D extra base in target, R extra base in guide
    positions: tuple      # 1-based guide positions of the mismatches

    @property
    def counts(self):
        c = {k: 0 for k in "MXDR"}
        for op, _, _ in self.ops:
            c[op] += 1
        return c["X"], c["D"], c["R"]


def align_path(guide, spacer, mm, db, rb):
    """Align `guide` to `spacer` using exactly the budget (mm, db, rb) of the hit and return the path. Same rules as the Day 2
    oracle: DNA bulge = extra base in the target, RNA bulge = extra base in the guide, no bulge at either end, genome N never
    matches. Raises ValueError if no alignment fits (the hit and the guide do not belong together)."""
    guide, spacer = guide.upper(), spacer.upper()
    L, n = len(guide), len(spacer)
    dp = [[{} for _ in range(n + 1)] for _ in range(L + 1)]
    dp[0][0][(0, 0, 0)] = None
    for i in range(L + 1):
        for j in range(n + 1):
            for st in list(dp[i][j]):
                m, d, r = st
                if i < L and j < n:
                    bad = spacer[j] not in f.IUPAC[guide[i]]
                    if m + bad <= mm:
                        dp[i + 1][j + 1].setdefault((m + bad, d, r), (i, j, st, "X" if bad else "M"))
                if d < db and 0 < i < L and 0 < j < n - 1:
                    dp[i][j + 1].setdefault((m, d + 1, r), (i, j, st, "D"))
                if r < rb and 0 < j < n and 0 < i < L - 1:
                    dp[i + 1][j].setdefault((m, d, r + 1), (i, j, st, "R"))
    final = dp[L][n]
    if not final:
        raise ValueError(f"no alignment of the guide to {spacer!r} within {mm} mismatches, {db} DNA and {rb} RNA bulges; "
                         "is this the right guide file?")
    st = (mm, db, rb) if (mm, db, rb) in final else min(final, key=lambda x: (sum(x), x[1] + x[2]))
    ops, i, j = [], L, n
    while dp[i][j][st] is not None:
        pi, pj, pst, op = dp[i][j][st]
        ops.append((op, guide[pi] if op != "D" else "-", spacer[pj] if op != "R" else "-"))
        i, j, st = pi, pj, pst
    ops.reverse()
    pos, g = [], 0
    for op, _, _ in ops:
        if op in "MXR":
            g += 1
        if op == "X":
            pos.append(g)
    return Alignment(tuple(ops), tuple(pos))


def split_target(hit, guide):
    """(spacer, pam) of a hit: the spacer is as long as the guide plus DNA bulges minus RNA bulges."""
    k = len(guide) + hit.db - hit.rb
    if not 0 < k < len(hit.target):
        raise ValueError(f"hit {hit.key()}: target {hit.target!r} does not fit a {len(guide)}-nt guide with these bulges")
    return hit.target[:k], hit.target[k:]


def alignment_lines(hit, guide, pam_label=""):
    """The ruler, guide row, marks row and target row for a hit, as styled lines."""
    guide = guide.upper()
    spacer, pam = split_target(hit, guide)
    al = align_path(guide, spacer, hit.mm, hit.db, hit.rb)
    pre = lambda name: f"{name:<7}5' "
    blank = " " * len(pre(""))
    ruler = [S(blank, "dim")]
    g_row, m_row, t_row = [S(pre("guide"), "dim")], [S(blank, "dim")], [S(pre("target"), "dim")]
    marks = {1, len(guide)} | set(range(5, len(guide) + 1, 5))
    col, gpos = 0, 0
    cells = []
    for op, gc, tc in al.ops:
        if op in "MXR":
            gpos += 1
        cells.append((op, gc, tc, gpos if op in "MXR" else None))
    ruler_chars = [" "] * (len(cells) + 2)                       # room for a two-digit label on the last cell
    for c, (_, _, _, gp) in enumerate(cells):
        if gp in marks:
            for k, ch in enumerate(str(gp)):
                ruler_chars[c + k] = ch
    ruler.append(S("".join(ruler_chars), "dim"))
    for op, gc, tc, _ in cells:
        st = {"X": "mismatch", "D": "bulge", "R": "bulge"}.get(op, "")
        g_row.append(S(gc, st if gc != "-" or op != "D" else "bulge"))
        m_row.append(S({"M": "|", "X": "x"}.get(op, " "), st))
        t_row.append(S(tc, st if op != "R" else "bulge"))
    g_row.append(S("  3'", "dim"))
    m_row.append(S("", ""))
    t_row += [S(" ", ""), S(pam, "pam"), S(" 3'", "dim")]
    return [ruler, g_row, m_row, t_row], al, pam


# ---------------------------------------------------------------------- items, state and screens
@dataclass
class Item:
    hit: f.Hit
    guide: str
    rank: int = 0
    score: float | None = None
    components: tuple | None = None
    pam_class: str = ""
    note: str = ""


def pam_class_of(pam):
    if sc is not None:
        return sc.pam_class(pam, sc.ScoreModel())[0]
    return "NGG" if pam.endswith("GG") else "NAG" if pam.endswith("AG") else "other"


def load_items(hits, guides, collapse=False):
    """Items in ranked order (best first). Uses scoring.py when it is available."""
    by_id = dict(guides)
    for h in hits:
        if h.guide_id not in by_id:
            raise ValueError(f"hit refers to guide {h.guide_id!r}, which is not in the guide file")
    if sc is not None:
        scored = sc.score_hits(hits, guides)
        ranked = sc.rank_hits(sc.collapse_overlaps(scored) if collapse else scored)
        return [Item(r.hit, r.guide, r.rank, r.score, (r.t_position, r.t_distance, r.t_count, r.pam_factor) if r.score is not None else None,
                     r.pam_class, r.note) for r in ranked]
    ordered = sorted(hits, key=lambda h: (h.mm + h.db + h.rb, h.guide_id, h.chrom, h.start, h.strand, h.target))
    return [Item(h, by_id[h.guide_id], i + 1, None, None, pam_class_of(split_target(h, by_id[h.guide_id])[1])) for i, h in enumerate(ordered)]


def detail_lines(item, color_hint=True):
    h = item.hit
    lines, al, pam = alignment_lines(h, item.guide)
    edits = f"{h.mm} mismatch(es)" + (f", {h.db} DNA bulge" if h.db else "") + (f", {h.rb} RNA bulge" if h.rb else "")
    head = [S(f"#{item.rank}  {h.guide_id}  {h.chrom}:{h.start} ({h.strand})  PAM {pam} = {item.pam_class}  {edits}", "head")]
    if item.score is not None:
        t1, t2, t3, pf = item.components
        sline = [S(f"score {item.score:.3f}", "head"), S(f" = position {t1:.3f} x distance {t2:.3f} x count {t3:.3f} x PAM {pf:.2f}", "dim")]
    else:
        sline = [S(item.note or ("no score (scoring.py not found)" if sc is None else "not scored"), "dim")]
    where = f"mismatches at positions {', '.join(map(str, al.positions))}" if al.positions else "no mismatches in the spacer"
    legend = [S("red", "mismatch"), S(" = mismatch (also 'x')   ", "dim"), S("yellow", "bulge"), S(" = bulge   ", "dim"), S("cyan", "pam"),
              S(f" = PAM      {where}", "dim")]
    return [head, sline] + lines + [legend]


class ViewerState:
    SORTS = ("score", "mismatches", "location")

    def __init__(self, items):
        self.items, self.sort, self.guide, self.min_mm = list(items), "score", None, 0
        self.cursor, self.top, self.help = 0, 0, False

    def guides(self):
        return sorted({i.hit.guide_id for i in self.items})

    def visible(self):
        rows = [i for i in self.items if (self.guide is None or i.hit.guide_id == self.guide) and i.hit.mm >= self.min_mm]
        edits = lambda i: i.hit.mm + i.hit.db + i.hit.rb
        keys = {"score": lambda i: (i.score is None, -(i.score or 0.0), edits(i), i.rank),
                "mismatches": lambda i: (edits(i), i.score is None, -(i.score or 0.0), i.rank),
                "location": lambda i: (i.hit.chrom, i.hit.start, i.hit.strand, i.hit.guide_id)}
        return sorted(rows, key=keys[self.sort])

    def current(self):
        v = self.visible()
        return v[self.cursor] if v else None

    def _restore(self, item):
        v = self.visible()
        self.cursor = v.index(item) if item in v else min(self.cursor, max(len(v) - 1, 0))

    def key(self, k):
        """Handle one key. Returns False when the user quits."""
        if k in ("q", "esc"):
            return False
        n, here = len(self.visible()), self.current()
        if k in ("down", "j"):
            self.cursor = min(self.cursor + 1, max(n - 1, 0))
        elif k in ("up", "k"):
            self.cursor = max(self.cursor - 1, 0)
        elif k == "pgdn":
            self.cursor = min(self.cursor + 10, max(n - 1, 0))
        elif k == "pgup":
            self.cursor = max(self.cursor - 10, 0)
        elif k in ("home", "<"):
            self.cursor = 0
        elif k in ("end", ">"):
            self.cursor = max(n - 1, 0)
        elif k == "s":
            self.sort = self.SORTS[(self.SORTS.index(self.sort) + 1) % len(self.SORTS)]
            self._restore(here)
        elif k == "g":
            opts = [None] + self.guides()
            self.guide = opts[(opts.index(self.guide) + 1) % len(opts)]
            self._restore(here)
        elif k == "m":
            top = max((i.hit.mm for i in self.items), default=0)
            self.min_mm = (self.min_mm + 1) % (top + 2)
            self._restore(here)
        elif k == "?":
            self.help = not self.help
        return True


HELP = ["j / k or arrows   move          PgUp / PgDn   jump 10        Home / End   first / last",
        "s   change the sort (score, mismatches, location)        g   filter by guide (cycles)",
        "m   only hits with at least N mismatches (cycles)        ?   close this help         q   quit"]


def list_line(item, selected, width):
    h = item.hit
    score = "  -  " if item.score is None else f"{item.score:5.1f}"
    text = f"{item.rank:>4} {h.guide_id:<7} {h.chrom + ':' + str(h.start):<18} {h.strand} mm{h.mm}{'+b' if h.db or h.rb else '  '} {score} {item.pam_class}"
    return fit([S(text.ljust(width), "sel" if selected else "")], width)


def render_screen(state, width, height):
    """Exactly `height` styled lines of at most `width` characters."""
    vis = state.visible()
    status = (f"GeneWeaver mismatch viewer   hit {state.cursor + 1 if vis else 0}/{len(vis)} (of {len(state.items)})   "
              f"sort: {state.sort}   guide: {state.guide or 'all'}   min mismatches: {state.min_mm}")
    lines = [[S(status, "head")]]
    if state.help:
        lines += [[S(t, "")] for t in HELP]
    list_rows = max(1, height - 10 - (len(lines) - 1))        # status, separator, 7 detail lines and the footer take the rest
    list_rows = min(list_rows, max(len(vis), 1))
    if state.cursor < state.top:
        state.top = state.cursor
    if state.cursor >= state.top + list_rows:
        state.top = state.cursor - list_rows + 1
    for k in range(state.top, min(state.top + list_rows, len(vis))):
        lines.append(list_line(vis[k], k == state.cursor, width))
    if not vis:
        lines.append([S("no hits match the filters (press g or m to change them)", "dim")])
    lines.append([S("-" * min(width, 60), "dim")])
    cur = state.current()
    if cur:
        lines += detail_lines(cur)
    footer = [S("j/k move   s sort   g guide   m min-mm   ? help   q quit", "dim")]
    body = lines[:max(height - 1, 0)]
    body += [[] for _ in range(height - 1 - len(body))]
    return [fit(l, width) for l in body + [footer]][:height]


# ---------------------------------------------------------------------- running it
def run_plain(state, input_fn=input, out=print, color=False):
    """A prompt for terminals without curses; input callbacks may accept a prompt or no arguments."""
    names = {"": "down", "n": "down", "next": "down", "p": "up", "prev": "up", "b": "up", "first": "home", "last": "end"}
    try:
        input_signature = inspect.signature(input_fn)
    except (TypeError, ValueError):
        accepts_prompt = True
    else:
        try:
            input_signature.bind("> ")
        except TypeError:
            accepts_prompt = False
        else:
            accepts_prompt = True
    while True:
        cur = state.current()
        out("\n".join(to_ansi(l, color) for l in (detail_lines(cur) if cur else [[S("no hits match the filters", "dim")]])))
        out(f"[{state.cursor + 1 if cur else 0}/{len(state.visible())}]  n next  p prev  s sort ({state.sort})  g guide ({state.guide or 'all'})  "
            f"m min-mm ({state.min_mm})  q quit")
        try:
            cmd = (input_fn("> ") if accepts_prompt else input_fn()).strip().lower()
        except EOFError:
            return
        if not state.key(names.get(cmd, cmd)):
            return


def run_curses(state):
    import curses

    def keyname(code):
        table = {curses.KEY_DOWN: "down", curses.KEY_UP: "up", curses.KEY_NPAGE: "pgdn", curses.KEY_PPAGE: "pgup",
                 curses.KEY_HOME: "home", curses.KEY_END: "end", 27: "esc"}
        return table.get(code, chr(code) if 0 < code < 256 else "")

    def main(scr):
        curses.curs_set(0)
        curses.use_default_colors()
        for n, c in enumerate((curses.COLOR_RED, curses.COLOR_YELLOW, curses.COLOR_CYAN), 1):
            curses.init_pair(n, c, -1)
        attrs = {"mismatch": curses.color_pair(1) | curses.A_BOLD, "bulge": curses.color_pair(2) | curses.A_BOLD,
                 "pam": curses.color_pair(3), "head": curses.A_BOLD, "dim": curses.A_DIM, "sel": curses.A_REVERSE, "": 0}
        while True:
            h, w = scr.getmaxyx()
            scr.erase()
            for y, line in enumerate(render_screen(state, max(w - 1, 1), h)):
                x = 0
                for text, st in line:
                    try:
                        scr.addstr(y, x, text, attrs.get(st, 0))
                    except curses.error:
                        pass                                   # writing the last cell of the screen raises; harmless
                    x += len(text)
            scr.refresh()
            if not state.key(keyname(scr.getch())):
                return
    curses.wrapper(main)


def interactive(state, color):
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import curses  # noqa: F401
        except ImportError:
            print("(curses is not available here, using the plain prompt; on Windows: pip install windows-curses)")
        else:
            return run_curses(state)
    run_plain(state, color=color)


# ---------------------------------------------------------------------- demo data and command line
DEMO_SPACER = "GACGTCTAGCATCGATCGAA"


def _flip(s, positions):
    s = list(s)
    for p in positions:
        s[p - 1] = "A" if s[p - 1] != "A" else "C"
    return "".join(s)


def demo_hits():
    sp = DEMO_SPACER
    sites = [(sp + "TGG", 0, 0, 0), (sp + "TAG", 0, 0, 0), (_flip(sp, [1]) + "AGG", 1, 0, 0), (_flip(sp, [20]) + "CGG", 1, 0, 0),
             (_flip(sp, [1, 8]) + "TGG", 2, 0, 0), (_flip(sp, [18, 19]) + "AGG", 2, 0, 0), (_flip(sp, [2, 9, 14]) + "GGG", 3, 0, 0),
             (sp[:10] + "T" + sp[10:] + "CGG", 0, 1, 0), (_flip(sp[:10] + sp[11:], [4]) + "TGG", 1, 0, 1)]
    return [f.Hit("g0", "demo", 100 * (i + 1), "+" if i % 4 else "-", mm, db, rb, t) for i, (t, mm, db, rb) in enumerate(sites)], [("g0", sp)]


def print_hits(items, color, out=print):
    for it in items:
        out("\n".join(to_ansi(l, color) for l in detail_lines(it)))
        out("")


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeneWeaver Day 16: terminal mismatch viewer")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, help_ in (("demo", "draw nine known sites"), ("show", "print the alignments"), ("browse", "interactive viewer")):
        p = sub.add_parser(name, help=help_)
        if name != "demo":
            p.add_argument("--hits", required=True)
            p.add_argument("--guides", required=True, help="guide TSV or FASTA")
        p.add_argument("--collapse", action="store_true", help="merge overlapping hits of one guide and strand (needs scoring.py)")
        p.add_argument("--color", default="auto", choices=["auto", "always", "never"])
        if name == "show":
            p.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)
    try:
        if a.command == "demo":
            hits, guides = demo_hits()
        else:
            hits, guides = f.read_hits(a.hits), f.read_guides_any(a.guides)
        if a.collapse and sc is None:
            raise ValueError("--collapse needs scoring.py next to viewer.py")
        items = load_items(hits, guides, a.collapse)
        color = color_wanted(a.color)
        if a.command == "browse":
            interactive(ViewerState(items), color)
        else:
            shown = items if a.command == "demo" else items[:a.top]
            print_hits(shown, color)
            print(f"{len(shown)} of {len(items)} hits shown" + ("" if color else "   (no colour: 'x' marks every mismatch)"))
        return 0
    except BrokenPipeError:                                       # e.g. `viewer.py demo | head`
        return 0
    except (ValueError, OSError) as e:
        print("ERROR:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())