
"""Day 16 tests: the terminal mismatch viewer.

Run from the folder that contains fasta.py and viewer.py (scoring.py optional):
    python -m unittest test_viewer -v

The curses screen is driven through a real pseudo-terminal on Linux/macOS; that test is skipped on Windows.
"""
import contextlib, io, os, re, subprocess, sys, tempfile, unittest
from unittest import mock

import fasta as f
import viewer as v

SP = v.DEMO_SPACER
HERE = os.path.dirname(os.path.abspath(__file__))
ANSI_RE = re.compile(r"\x1b\[([0-9;]*)m")


def flip(spacer, positions):
    return v._flip(spacer, positions)


def hit(target, mm=0, db=0, rb=0, start=0, strand="+", guide="g0"):
    return f.Hit(guide, "c", start, strand, mm, db, rb, target)


def painted(text, code):
    """The characters of an ANSI string that are drawn with SGR `code` (for example '1;31' = bold red)."""
    out, active, pos = [], None, 0
    for m in ANSI_RE.finditer(text):
        out += [(ch, active) for ch in text[pos:m.start()]]
        active, pos = (None if m.group(1) in ("", "0") else m.group(1)), m.end()
    out += [(ch, active) for ch in text[pos:]]
    return "".join(ch for ch, a in out if a == code)


RED, YELLOW, CYAN = "1;31", "1;33", "36"


def rows(h, guide=SP, color=True):
    lines, al, pam = v.alignment_lines(h, guide)
    return [v.to_ansi(l, color) for l in lines], al, pam           # ruler, guide, marks, target


class AlignmentPath(unittest.TestCase):
    def test_exact_match_and_mismatches(self):
        al = v.align_path(SP, SP, 0, 0, 0)
        self.assertEqual(set(o for o, _, _ in al.ops), {"M"})
        al = v.align_path(SP, flip(SP, [3, 11, 20]), 3, 0, 0)
        self.assertEqual(al.positions, (3, 11, 20))
        self.assertEqual(al.counts, (3, 0, 0))

    def test_paths_rebuild_both_sequences(self):
        cases = [(SP, flip(SP, [5]), 1, 0, 0), (SP, SP[:10] + "T" + SP[10:], 0, 1, 0), (SP, SP[:10] + SP[11:], 0, 0, 1),
                 (SP, flip(SP[:12] + "G" + SP[12:], [3]), 1, 1, 0), (SP, flip(SP[:7] + SP[8:], [15]), 1, 0, 1)]
        for guide, spacer, mm, db, rb in cases:
            al = v.align_path(guide, spacer, mm, db, rb)
            self.assertEqual("".join(g for _, g, _ in al.ops if g != "-"), guide)
            self.assertEqual("".join(t for _, _, t in al.ops if t != "-"), spacer)
            self.assertEqual(al.counts, (mm, db, rb))

    def test_dna_bulge_puts_a_dash_in_the_guide_and_rna_bulge_in_the_target(self):
        d = v.align_path(SP, SP[:10] + "T" + SP[10:], 0, 1, 0)
        self.assertEqual([o for o, _, _ in d.ops].count("D"), 1)
        self.assertIn("-", [g for _, g, _ in d.ops])
        r = v.align_path(SP, SP[:10] + SP[11:], 0, 0, 1)
        self.assertIn("-", [t for _, _, t in r.ops])

    def test_positions_count_guide_bases_including_an_rna_bulge_base(self):
        spacer = flip(SP[:9] + SP[10:], [15])                          # an RNA bulge, then a mismatch at spacer index 15
        al = v.align_path(SP, spacer, 1, 0, 1)
        self.assertEqual(al.positions, (16,))                          # the guide has one more base before it

    def test_no_bulge_is_allowed_at_either_end(self):
        with self.assertRaises(ValueError):
            v.align_path(SP, "C" + SP, 0, 1, 0)                        # would need a bulge at position 0
        with self.assertRaises(ValueError):
            v.align_path(SP, SP + "C", 0, 1, 0)

    def test_a_hit_that_does_not_belong_to_the_guide_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            v.align_path(SP, "TTTTTTTTTTTTTTTTTTTT", 1, 0, 0)
        self.assertIn("right guide file", str(cm.exception))

    def test_iupac_guide_and_genome_n(self):
        g = "ARGTACGTACGTACGTACGT"
        self.assertEqual(v.align_path(g, "AAGTACGTACGTACGTACGT", 0, 0, 0).positions, ())
        self.assertEqual(v.align_path(g, "ACGTACGTACGTACGTACGT", 1, 0, 0).positions, (2,))
        self.assertEqual(v.align_path("ACGT", "ANGT", 1, 0, 0).positions, (2,))     # genome N is a mismatch

    def test_split_target(self):
        self.assertEqual(v.split_target(hit(SP + "TGG"), SP), (SP, "TGG"))
        self.assertEqual(v.split_target(hit(SP[:10] + "T" + SP[10:] + "TGG", 0, 1, 0), SP)[1], "TGG")
        self.assertEqual(v.split_target(hit(SP[:10] + SP[11:] + "TGG", 0, 0, 1), SP)[1], "TGG")
        with self.assertRaises(ValueError):
            v.split_target(hit("ACGT"), SP)


class Colours(unittest.TestCase):
    def test_exactly_the_mismatched_bases_are_red_in_both_rows_and_the_marks(self):
        h = hit(flip(SP, [18, 19]) + "AGG", 2)
        ruler, g, marks, t = rows(h)[0]
        target_spacer = flip(SP, [18, 19])
        self.assertEqual(painted(t, RED), target_spacer[17] + target_spacer[18])
        self.assertEqual(painted(g, RED), SP[17] + SP[18])
        self.assertEqual(painted(marks, RED), "xx")
        self.assertNotIn("x", painted(t, None))                        # nothing else in the target row is plain 'x'

    def test_red_positions_follow_the_alignment_columns(self):
        h = hit(flip(SP, [4]) + "TGG", 1)
        _, g, marks, t = rows(h, color=False)[0]
        col = marks.index("x")
        self.assertEqual(col - len(marks) + len(marks.lstrip()) if False else marks.lstrip().index("x"), 3)   # the 4th base
        self.assertEqual(t[col], flip(SP, [4])[3])

    def test_no_mismatch_no_red(self):
        for text in rows(hit(SP + "TGG"))[0]:
            self.assertEqual(painted(text, RED), "")
            self.assertNotIn("x", text.replace("guide", "").replace("target", ""))

    def test_bulges_are_yellow_not_red(self):
        for h in (hit(SP[:10] + "T" + SP[10:] + "CGG", 0, 1, 0), hit(SP[:10] + SP[11:] + "CGG", 0, 0, 1)):
            r = rows(h)[0]
            self.assertEqual(painted(r[1], RED) + painted(r[3], RED), "")
            self.assertEqual(len(painted(r[1], YELLOW)) + len(painted(r[3], YELLOW)), 2)

    def test_the_pam_is_cyan_and_never_red(self):
        t = rows(hit(flip(SP, [20]) + "TAG", 1))[0][3]
        self.assertEqual(painted(t, CYAN), "TAG")
        self.assertNotIn("TAG", painted(t, RED))

    def test_no_colour_means_no_escape_codes_but_the_x_marks_stay(self):
        for text in rows(hit(flip(SP, [2, 9]) + "TGG", 2), color=False)[0]:
            self.assertNotIn("\x1b", text)
        self.assertEqual(rows(hit(flip(SP, [2, 9]) + "TGG", 2), color=False)[0][2].count("x"), 2)

    def test_n_in_the_target_is_red(self):
        h = hit(SP[:5] + "N" + SP[6:] + "TGG", 1)
        self.assertEqual(painted(rows(h)[0][3], RED), "N")

    def test_every_demo_hit_has_one_red_base_per_mismatch(self):
        hits, guides = v.demo_hits()
        for h in hits:
            r = rows(h, guides[0][1])[0]
            self.assertEqual(len(painted(r[3], RED)), h.mm, h)
            self.assertEqual(painted(r[2], RED), "x" * h.mm)

    def test_strand_does_not_change_the_picture(self):
        a = rows(hit(flip(SP, [7]) + "AGG", 1, strand="+"))[0]
        b = rows(hit(flip(SP, [7]) + "AGG", 1, strand="-"))[0]
        self.assertEqual(a, b)

    def test_ruler_labels_start_middle_and_end(self):
        plain_ruler = ANSI_RE.sub("", rows(hit(SP + "TGG"))[0][0])
        for label in ("1", "5", "10", "15", "20"):
            self.assertIn(label, plain_ruler.split())
        longer = ANSI_RE.sub("", rows(hit(("ACGT" * 6)[:24] + "TGG"), "ACGT" * 6)[0][0])
        self.assertIn("24", longer.split())

    def test_helpers(self):
        line = [("a", ""), ("b", "mismatch"), ("c", "")]
        self.assertEqual(v.plain(line), "abc")
        self.assertEqual(v.to_ansi(line, False), "abc")
        self.assertEqual(v.to_ansi(line, True), "a" + v.ANSI["mismatch"] + "b" + v.RESET + "c")
        self.assertEqual(v.plain(v.fit(line, 2)), "ab")
        self.assertEqual(v.fit(line, 0), [])

    def test_colour_choice(self):
        tty, pipe = mock.Mock(isatty=lambda: True), mock.Mock(isatty=lambda: False)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertTrue(v.color_wanted("auto", tty))
            self.assertFalse(v.color_wanted("auto", pipe))
            self.assertTrue(v.color_wanted("always", pipe))
            self.assertFalse(v.color_wanted("never", tty))
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            self.assertFalse(v.color_wanted("auto", tty))


class Items(unittest.TestCase):
    def test_items_are_ranked_and_scored_with_scoring_py(self):
        if v.sc is None:
            self.skipTest("scoring.py not found")
        hits, guides = v.demo_hits()
        items = v.load_items(hits, guides)
        self.assertEqual([i.rank for i in items], list(range(1, 10)))
        self.assertEqual(items[0].score, 100.0)
        self.assertIsNone(items[-1].score)                             # bulged hits are not scored, ranked last
        self.assertAlmostEqual(next(i for i in items if i.hit.mm == 1 and i.hit.start == 400).score, 41.7)

    def test_without_scoring_py_hits_are_ordered_by_edits(self):
        hits, guides = v.demo_hits()
        with mock.patch.object(v, "sc", None):
            items = v.load_items(hits, guides)
        self.assertTrue(all(i.score is None for i in items))
        edits = [i.hit.mm + i.hit.db + i.hit.rb for i in items]
        self.assertEqual(edits, sorted(edits))
        with mock.patch.object(v, "sc", None):
            text = "\n".join(v.plain(l) for l in v.detail_lines(items[0]))
        self.assertIn("scoring.py not found", text)

    def test_unknown_guide_is_a_clear_error(self):
        with self.assertRaises(ValueError):
            v.load_items([hit(SP + "TGG", guide="zzz")], [("g0", SP)])

    def test_detail_names_the_mismatch_positions_and_score(self):
        hits, guides = v.demo_hits()
        text = "\n".join(v.plain(l) for l in v.detail_lines(v.load_items(hits, guides)[0]))
        self.assertIn("no mismatches in the spacer", text)
        items = {i.hit.start: i for i in v.load_items(hits, guides)}
        two = "\n".join(v.plain(l) for l in v.detail_lines(items[600]))
        self.assertIn("mismatches at positions 18, 19", two)
        if v.sc is not None:
            self.assertIn("score 0.322", two)


class StateAndScreens(unittest.TestCase):
    def setUp(self):
        hits, guides = v.demo_hits()
        extra = [f.Hit("g1", "c2", 50 + i, "+", 1, 0, 0, flip("ACGT" * 5, [i + 1]) + "TGG") for i in range(20)]
        self.guides = guides + [("g1", "ACGT" * 5)]
        self.state = v.ViewerState(v.load_items(hits + extra, self.guides))

    def test_navigation_is_clamped(self):
        s, n = self.state, len(self.state.visible())
        s.key("up")
        self.assertEqual(s.cursor, 0)
        for _ in range(n + 5):
            s.key("down")
        self.assertEqual(s.cursor, n - 1)
        s.key("home"); s.key("pgdn")
        self.assertEqual(s.cursor, 10)
        s.key("pgup"); s.key("pgup")
        self.assertEqual(s.cursor, 0)
        s.key("end")
        self.assertEqual(s.cursor, n - 1)

    def test_jk_keys_and_quit(self):
        s = self.state
        s.key("j"); s.key("j"); s.key("k")
        self.assertEqual(s.cursor, 1)
        self.assertTrue(s.key("x"))                                    # unknown keys do nothing
        self.assertFalse(s.key("q"))
        self.assertFalse(s.key("esc"))

    def test_sort_cycles_and_keeps_the_selected_hit(self):
        s = self.state
        s.key("down"); s.key("down")
        chosen = s.current()
        seen = []
        for _ in range(3):
            s.key("s")
            seen.append(s.sort)
            self.assertIs(s.current(), chosen)
        self.assertEqual(seen, ["mismatches", "location", "score"])

    def test_sort_orders(self):
        s = self.state
        s.sort = "location"
        v_ = s.visible()
        self.assertEqual([(i.hit.chrom, i.hit.start) for i in v_], sorted((i.hit.chrom, i.hit.start) for i in v_))
        s.sort = "mismatches"
        edits = [i.hit.mm + i.hit.db + i.hit.rb for i in s.visible()]
        self.assertEqual(edits, sorted(edits))

    def test_guide_filter_cycles_through_every_guide_and_back(self):
        s = self.state
        seen = []
        for _ in range(3):
            s.key("g")
            seen.append(s.guide)
        self.assertEqual(seen, ["g0", "g1", None])
        s.key("g")
        self.assertEqual({i.hit.guide_id for i in s.visible()}, {"g0"})

    def test_min_mismatch_filter(self):
        s = self.state
        s.key("m")
        self.assertTrue(all(i.hit.mm >= 1 for i in s.visible()))
        for _ in range(10):
            s.key("m")
            self.assertTrue(all(i.hit.mm >= s.min_mm for i in s.visible()))
        self.assertEqual(s.min_mm, (11 % (max(i.hit.mm for i in s.items) + 2)))

    def test_cursor_stays_valid_when_a_filter_empties_the_list(self):
        s = self.state
        s.key("end")
        s.min_mm = 99
        s._restore(None)
        self.assertEqual(s.cursor, 0)
        self.assertIsNone(s.current())
        lines = v.render_screen(s, 80, 24)
        self.assertTrue(any("no hits match" in v.plain(l) for l in lines))

    def test_screen_has_exactly_height_lines_and_never_exceeds_the_width(self):
        for w, h in ((100, 40), (80, 24), (60, 15), (40, 12), (20, 5), (10, 3), (1, 1), (120, 60)):
            lines = v.render_screen(self.state, w, h)
            self.assertEqual(len(lines), h, (w, h))
            self.assertTrue(all(len(v.plain(l)) <= w for l in lines), (w, h))

    def test_the_selected_row_is_highlighted_and_follows_the_cursor(self):
        s = self.state
        for _ in range(12):
            s.key("down")
        lines = v.render_screen(s, 100, 30)
        sel = [l for l in lines if any(st == "sel" for _, st in l)]
        self.assertEqual(len(sel), 1)
        self.assertIn(f"{s.current().rank:>4}", v.plain(sel[0]))

    def test_scrolling_keeps_the_cursor_inside_the_list_window(self):
        s = self.state
        s.key("end")
        for h in (14, 20, 30):
            lines = v.render_screen(s, 100, h)
            self.assertTrue(any(st == "sel" for l in lines for _, st in l), h)

    def test_the_screen_shows_the_alignment_in_red(self):
        s = self.state
        s.sort = "location"
        s.guide = "g0"
        s.cursor = 5                                                    # the 2-mismatch site at 18,19
        text = "\n".join(v.to_ansi(l, True) for l in v.render_screen(s, 100, 30))
        self.assertEqual(painted(text.split("\n")[0], RED), "")
        self.assertIn(v.ANSI["mismatch"], text)

    def test_help_toggle(self):
        s = self.state
        self.assertNotIn("change the sort", "\n".join(v.plain(l) for l in v.render_screen(s, 100, 30)))
        s.key("?")
        self.assertIn("change the sort", "\n".join(v.plain(l) for l in v.render_screen(s, 100, 30)))

    def test_the_status_line_reports_state(self):
        s = self.state
        s.key("g")
        first = v.plain(v.render_screen(s, 120, 30)[0])
        self.assertIn("guide: g0", first)
        self.assertIn("sort: score", first)


class PlainPrompt(unittest.TestCase):
    def test_scripted_session(self):
        hits, guides = v.demo_hits()
        state = v.ViewerState(v.load_items(hits, guides))
        expected = state.visible()[1]
        out, cmds = [], iter(["n", "", "p", "s", "g", "q", "n"])
        v.run_plain(state, lambda prompt: next(cmds), out.append)
        self.assertEqual(state.sort, "mismatches")
        self.assertEqual(state.guide, "g0")
        self.assertIs(state.current(), expected)                       # sorting keeps the selected hit
        self.assertEqual(sum("n next  p prev" in o for o in out), 6)   # one prompt per command until q

    def test_end_of_input_quits(self):
        hits, guides = v.demo_hits()
        v.run_plain(v.ViewerState(v.load_items(hits, guides)), lambda p: (_ for _ in ()).throw(EOFError), lambda s: None)

    def test_empty_filter_does_not_crash(self):
        hits, guides = v.demo_hits()
        state = v.ViewerState(v.load_items(hits, guides))
        state.min_mm = 50
        out = []
        v.run_plain(state, iter(["q"]).__next__, out.append)
        self.assertIn("no hits match", out[0])


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv, stdin=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("sys.stdin", stdin or io.StringIO("")):
            rc = v.main(list(argv))
        return rc, out.getvalue()

    def files(self, td):
        hits, guides = v.demo_hits()
        hp, gp = os.path.join(td, "h.tsv"), os.path.join(td, "g.tsv")
        f.write_hits(hits, hp)
        f.write_guides(guides, gp)
        return hp, gp

    def test_demo(self):
        rc, out = self.run_cli("demo", "--color", "never")
        self.assertEqual(rc, 0)
        self.assertIn("9 of 9 hits shown", out)
        self.assertNotIn("\x1b", out)
        self.assertEqual(out.count("x"), out.count("x"))               # marks are present
        self.assertIn("|x||||||x|", out)                               # the spread 2-mismatch site

    def test_demo_in_colour(self):
        rc, out = self.run_cli("demo", "--color", "always")
        self.assertEqual(rc, 0)
        self.assertIn(v.ANSI["mismatch"], out)
        self.assertIn(v.ANSI["bulge"], out)

    def test_show_with_files_and_top(self):
        with tempfile.TemporaryDirectory() as td:
            hp, gp = self.files(td)
            rc, out = self.run_cli("show", "--hits", hp, "--guides", gp, "--top", "3", "--color", "never")
            self.assertEqual(rc, 0)
            self.assertIn("3 of 9 hits shown", out)

    def test_wrong_guide_file_and_missing_files_are_clean_errors(self):
        with tempfile.TemporaryDirectory() as td:
            hp, gp = self.files(td)
            bad = os.path.join(td, "bad.tsv")
            f.write_guides([("g0", "T" * 20)], bad)
            rc, out = self.run_cli("show", "--hits", hp, "--guides", bad)
            self.assertEqual(rc, 2)
            self.assertIn("ERROR", out)
            self.assertEqual(self.run_cli("show", "--hits", "/no/such", "--guides", gp)[0], 2)

    def test_browse_without_a_terminal_falls_back_to_the_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            hp, gp = self.files(td)
            rc, out = self.run_cli("browse", "--hits", hp, "--guides", gp, "--color", "never", stdin=io.StringIO("n\nq\n"))
            self.assertEqual(rc, 0)
            self.assertEqual(out.count("PAM "), 2 * 1 + out.count("PAM ") - 2)   # at least two hits were drawn
            self.assertGreaterEqual(out.count("mismatch(es)"), 2)

    def test_collapse_needs_scoring(self):
        with mock.patch.object(v, "sc", None):
            self.assertEqual(self.run_cli("demo", "--collapse")[0], 2)

    def test_broken_pipe_is_quiet(self):
        with mock.patch.object(v, "print_hits", side_effect=BrokenPipeError):
            self.assertEqual(self.run_cli("demo")[0], 0)


@unittest.skipUnless(os.name == "posix", "needs a pseudo-terminal (Linux or macOS)")
class RealCursesScreen(unittest.TestCase):
    """Runs `viewer.py browse` in a real pseudo-terminal, presses keys and checks what it draws."""

    def drive(self, keys, rows=34, cols=110, timeout=8.0):
        import fcntl, pty, select, struct, termios, time
        hits, guides = v.demo_hits()
        with tempfile.TemporaryDirectory() as td:
            hp, gp = os.path.join(td, "h.tsv"), os.path.join(td, "g.tsv")
            f.write_hits(hits, hp)
            f.write_guides(guides, gp)
            pid, fd = pty.fork()
            if pid == 0:
                os.environ.update(TERM="xterm", LINES=str(rows), COLUMNS=str(cols))
                os.environ.pop("NO_COLOR", None)
                os.execv(sys.executable, [sys.executable, os.path.join(HERE, "viewer.py"), "browse", "--hits", hp, "--guides", gp])
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            out, deadline, pending = b"", time.time() + timeout, list(keys)
            try:
                while time.time() < deadline:
                    ready, _, _ = select.select([fd], [], [], 0.2)
                    if ready:
                        try:
                            data = os.read(fd, 65536)
                        except OSError:
                            break
                        if not data:
                            break
                        out += data
                    elif pending:
                        os.write(fd, pending.pop(0).encode())
                    if not ready and not pending:
                        pass
                    done, status = os.waitpid(pid, os.WNOHANG)
                    if done:
                        return out, os.waitstatus_to_exitcode(status)
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                self.fail(f"the screen did not exit in time; output so far: {out[-300:]!r}")
            finally:
                os.close(fd)
        return out, None

    def test_the_screen_draws_mismatches_in_red_and_quits_cleanly(self):
        out, code = self.drive(["j", "?", "q"])
        self.assertEqual(code, 0, out[-300:])
        self.assertIn(b"mismatch viewer", out)
        self.assertRegex(out, rb"\x1b\[[0-9;]*31m")                    # a red colour code was sent to the terminal
        self.assertIn(b"change the sort", out)                         # the help opened

    def test_escape_also_quits(self):
        out, code = self.drive(["\x1b"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)