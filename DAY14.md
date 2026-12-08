"""Day 14 tests: off-target scoring and ranking.

Run from the folder that contains fasta.py and scoring.py:
    python -m unittest test_day14 -v

These tests check that the code implements the stated model correctly (formula, ordering, edge cases). They cannot check that
the model's published weights are right: compare MIT_WEIGHTS with the original paper yourself.
"""
import contextlib, io, os, random, tempfile, unittest

import fasta as f
import scoring as sc

SP = sc.DEMO_SPACER
W = [0, 0, 0.014, 0, 0, 0.395, 0.317, 0, 0.389, 0.079, 0.445, 0.508, 0.613, 0.851, 0.732, 0.828, 0.615, 0.804, 0.685, 0.583]


def reference_score(positions, length=20, pam=1.0):
    """A second, deliberately plain implementation of the model for 20-nt guides (positions are 1-based)."""
    t1 = 1.0
    for p in positions:
        t1 *= 1 - W[p - 1]
    n = len(positions)
    if n > 1:
        gaps = [b - a for a, b in zip(positions, positions[1:])]
        d = sum(gaps) / len(gaps)
        t2 = 1 / ((19 - d) / 19 * 4 + 1)
    else:
        t2 = 1.0
    t3 = 1 / (n * n) if n else 1.0
    return 100 * t1 * t2 * t3 * pam


def flip(spacer, positions):
    s = list(spacer)
    for p in positions:
        s[p - 1] = "A" if s[p - 1] != "A" else "C"
    return "".join(s)


def hit(target, mm=0, db=0, rb=0, start=0, strand="+", guide="g0", chrom="c"):
    return f.Hit(guide, chrom, start, strand, mm, db, rb, target)


def score_of(positions, pam="TGG", model=sc.ScoreModel()):
    t = flip(SP, positions) + pam
    return sc.score_hit(hit(t, len(positions)), SP, model)


class Model(unittest.TestCase):
    def test_default_weights_and_pam_table(self):
        self.assertEqual(list(sc.MIT_WEIGHTS), W)
        self.assertEqual(dict(sc.DEFAULT_PAM_FACTORS), {"NGG": 1.0, "NAG": 0.2})

    def test_validation(self):
        for kw in (dict(weights=(0,) * 19), dict(weights=(0,) * 19 + (1.5,)), dict(pam_factors=()),
                   dict(pam_factors=(("NGG", 1.0), ("NG", 0.5))), dict(pam_factors=(("NGG", 1.5),)),
                   dict(pam_factors=(("NGX", 1.0),)), dict(unknown_pam=2)):
            with self.assertRaises(ValueError, msg=str(kw)):
                sc.ScoreModel(**kw)

    def test_with_pam_factors_replaces_and_adds(self):
        m = sc.ScoreModel().with_pam_factors({"NAG": 0.35, "NGA": 0.1})
        self.assertEqual(dict(m.pam_factors), {"NGG": 1.0, "NAG": 0.35, "NGA": 0.1})
        self.assertEqual(dict(sc.ScoreModel().pam_factors)["NAG"], 0.2)                 # the original is untouched

    def test_pam_length_comes_from_the_table(self):
        self.assertEqual(sc.ScoreModel().pam_len, 3)


class Pieces(unittest.TestCase):
    def test_mismatch_positions_are_one_based_from_the_5_prime_end(self):
        self.assertEqual(sc.mismatch_positions("ACGT", "ACGT"), ())
        self.assertEqual(sc.mismatch_positions("ACGT", "TCGA"), (1, 4))

    def test_iupac_guide_and_genome_n(self):
        self.assertEqual(sc.mismatch_positions("ARGT", "AAGT"), ())                      # R matches A or G
        self.assertEqual(sc.mismatch_positions("ARGT", "AGGT"), ())
        self.assertEqual(sc.mismatch_positions("ARGT", "ACGT"), (2,))                    # but not C
        self.assertEqual(sc.mismatch_positions("ANGT", "ANGT"), (2,))                    # genome N never matches, even against guide N

    def test_pam_classes(self):
        m = sc.ScoreModel()
        for pam in ("AGG", "TGG", "CGG", "GGG"):
            self.assertEqual(sc.pam_class(pam, m), ("NGG", 1.0))
        self.assertEqual(sc.pam_class("TAG", m), ("NAG", 0.2))
        self.assertEqual(sc.pam_class("ATG", m), ("other", 0.0))
        self.assertEqual(sc.pam_class("NGG", m), ("other", 0.0))                         # genome N never matches

    def test_hand_computed_components(self):
        m = sc.ScoreModel()
        self.assertEqual(sc.components((), 20, m), (1.0, 1.0, 1.0))
        t1, t2, t3 = sc.components((20,), 20, m)
        self.assertAlmostEqual(t1, 1 - 0.583)
        self.assertEqual((t2, t3), (1.0, 1.0))
        t1, t2, t3 = sc.components((1, 8), 20, m)
        self.assertAlmostEqual(t2, 1 / (12 / 19 * 4 + 1))
        self.assertEqual(t3, 0.25)

    def test_hand_computed_scores(self):
        self.assertAlmostEqual(score_of([20]).score, 41.7, places=6)
        self.assertAlmostEqual(score_of([19]).score, 31.5, places=6)
        self.assertAlmostEqual(score_of([1]).score, 100.0, places=6)
        self.assertAlmostEqual(score_of([1, 8]).score, 7.0896, places=3)
        self.assertAlmostEqual(score_of([18, 19]).score, 0.32226, places=4)

    def test_agrees_with_an_independent_implementation_on_random_input(self):
        rng = random.Random(14)
        for _ in range(300):
            pos = tuple(sorted(rng.sample(range(1, 21), rng.randint(0, 8))))
            self.assertAlmostEqual(score_of(list(pos)).score, reference_score(pos), places=9, msg=str(pos))

    def test_pam_factor_scales_the_score(self):
        ngg, nag = score_of([20], "TGG").score, score_of([20], "TAG").score
        self.assertAlmostEqual(nag, 0.2 * ngg)
        custom = sc.ScoreModel().with_pam_factors({"NAG": 0.5})
        self.assertAlmostEqual(score_of([20], "TAG", custom).score, 0.5 * ngg)

    def test_unknown_pam_scores_zero_with_a_note(self):
        r = score_of([20], "ATG")
        self.assertEqual(r.score, 0.0)
        self.assertIn("PAM not in the table", r.note)

    def test_exact_match_is_100(self):
        self.assertEqual(score_of([]).score, 100.0)

    def test_the_four_inputs_each_move_the_score_the_right_way(self):
        self.assertLess(score_of([20]).score, score_of([1]).score)                       # position: near the PAM is worse for the guide
        self.assertLess(score_of([1, 2]).score, score_of([1, 8]).score)                  # distance: clustered mismatches score lower
        self.assertLess(score_of([4, 5]).score, score_of([1, 8]).score)
        s1, s2, s3 = score_of([1]).score, score_of([1, 8]).score, score_of([1, 5, 8]).score
        self.assertTrue(s1 > s2 > s3)                                                    # count: more mismatches, lower score
        self.assertLess(score_of([20], "TAG").score, score_of([20], "TGG").score)        # PAM type

    def test_non_20_nt_guides_are_scored_with_a_note(self):
        g19 = SP[:19]
        r = sc.score_hit(hit(flip(g19, [19]) + "TGG", 1), g19)
        self.assertAlmostEqual(r.score, 100 * (1 - 0.583))                               # last position uses the last weight
        self.assertIn("19-nt guide", r.note)
        g22 = "AC" + SP
        r = sc.score_hit(hit(flip(g22, [1, 22]) + "TGG", 2), g22)
        self.assertAlmostEqual(r.t_position, 1 - 0.583)                                  # extra 5' positions weigh nothing

    def test_bulged_hits_are_not_scored_but_keep_their_pam(self):
        for db, rb in ((1, 0), (0, 1)):
            t = SP[:10] + "T" + SP[10:] + "TAG" if db else SP[:10] + SP[11:] + "TAG"
            r = sc.score_hit(hit(t, 0, db, rb), SP)
            self.assertIsNone(r.score)
            self.assertIn("bulge", r.note)
            self.assertEqual((r.pam, r.pam_class), ("TAG", "NAG"))

    def test_wrong_guide_is_detected(self):
        with self.assertRaises(ValueError) as cm:
            sc.score_hit(hit(flip(SP, [3, 7, 9]) + "TGG", 3), SP[::-1])
        self.assertIn("right guide file", str(cm.exception))
        with self.assertRaises(ValueError):
            sc.score_hit(hit(SP[:15] + "TGG"), SP)                                        # wrong length without a bulge
        with self.assertRaises(ValueError):
            sc.score_hits([hit(SP + "TGG", guide="nope")], [("g0", SP)])


class Ranking(unittest.TestCase):
    def setUp(self):
        s = lambda pos, pam="TGG", **kw: sc.score_hit(hit(flip(SP, pos) + pam, len(pos), **kw), SP)
        self.items = [s([20], start=5), s([], start=1), s([1], start=9), s([20], "TAG", start=3), s([1, 8], start=7),
                      sc.score_hit(hit(SP[:10] + "T" + SP[10:] + "TGG", 0, 1, 0, start=2), SP)]

    def test_order_ties_and_unscored_last(self):
        r = sc.rank_hits(self.items)
        self.assertEqual([x.rank for x in r], [1, 2, 3, 4, 5, 6])
        starts = [x.hit.start for x in r]
        self.assertEqual(starts, [1, 9, 5, 3, 7, 2])      # exact (100), 1mm@pos1 (100, tie -> fewer mismatches first), 41.7, 20.0, 7.09, unscored
        self.assertIsNone(r[-1].score)

    def test_ranking_does_not_depend_on_input_order(self):
        want = [(x.hit.start, x.rank) for x in sc.rank_hits(self.items)]
        rng = random.Random(3)
        for _ in range(10):
            shuffled = self.items[:]
            rng.shuffle(shuffled)
            self.assertEqual([(x.hit.start, x.rank) for x in sc.rank_hits(shuffled)], want)

    def test_guide_rank_counts_within_each_guide(self):
        a = sc.score_hit(hit(flip(SP, [20]) + "TGG", 1, guide="g0", start=1), SP)
        b = sc.score_hit(hit(flip("A" * 20, [20]) + "TGG", 1, guide="g1", start=2), "A" * 20)
        c = sc.score_hit(hit(flip(SP, [19]) + "TGG", 1, guide="g0", start=3), SP)
        r = sc.rank_hits([a, b, c])
        self.assertEqual([(x.hit.guide_id, x.rank, x.guide_rank) for x in r], [("g0", 1, 1), ("g1", 2, 1), ("g0", 3, 2)])

    def test_empty(self):
        self.assertEqual(sc.rank_hits([]), [])
        self.assertEqual(sc.guide_specificity([]), {})


class Collapse(unittest.TestCase):
    def mk(self, start, edits_mm=0, db=0, strand="+", guide="g0"):
        t = SP[:10] + "T" + SP[10:] + "TGG" if db else flip(SP, list(range(1, edits_mm + 1))) + "TGG"
        return sc.score_hit(hit(t, edits_mm, db, 0, start=start, strand=strand, guide=guide), SP)

    def test_overlapping_hits_fold_into_the_one_with_fewest_edits(self):
        a, b, c = self.mk(100), self.mk(99, 1, db=1), self.mk(101, 1, db=1)
        out = sc.collapse_overlaps([b, a, c])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].hit.start, out[0].merged), (100, 2))

    def test_separate_sites_strands_and_guides_stay_separate(self):
        hits = [self.mk(100), self.mk(500), self.mk(100, strand="-"), self.mk(100, guide="g1")]
        self.assertEqual(len(sc.collapse_overlaps(hits)), 4)

    def test_touching_windows_are_not_merged(self):
        a = self.mk(100)
        b = self.mk(100 + len(a.hit.target))                                              # starts exactly where the first ends
        self.assertEqual(len(sc.collapse_overlaps([a, b])), 2)

    def test_a_scored_hit_beats_an_unscored_one_with_the_same_edits(self):
        mm1, bulge = self.mk(100, 1), self.mk(101, 0, db=1)                               # both 1 edit
        out = sc.collapse_overlaps([bulge, mm1])
        self.assertEqual((len(out), out[0].hit.start, out[0].score is not None), (1, 100, True))

    def test_empty(self):
        self.assertEqual(sc.collapse_overlaps([]), [])


class Specificity(unittest.TestCase):
    def ranked(self, specs, guide="g0"):
        return sc.rank_hits([sc.score_hit(hit(flip(SP, p) + "TGG", len(p), start=i, guide=guide), SP) for i, p in enumerate(specs)])

    def test_formula_and_assumed_on_target(self):
        r = self.ranked([[], [20], [19]])                                                 # one perfect match, two off-targets
        spec = sc.guide_specificity(r)["g0"]
        off = score_of([20]).score + score_of([19]).score
        self.assertAlmostEqual(spec["sum_score"], off)
        self.assertAlmostEqual(spec["specificity"], 10000 / (100 + off))
        self.assertEqual((spec["off_targets"], spec["unscored"]), (2, 0))

    def test_a_second_perfect_match_is_an_off_target(self):
        spec = sc.guide_specificity(self.ranked([[], []]))["g0"]
        self.assertEqual((spec["off_targets"], spec["sum_score"]), (1, 100.0))
        self.assertAlmostEqual(spec["specificity"], 50.0)

    def test_explicit_on_target(self):
        r = self.ranked([[], [20]])
        spec = sc.guide_specificity(r, {"g0": ("c", 1, "+")})["g0"]                       # the 1-mismatch site is the intended one
        self.assertAlmostEqual(spec["sum_score"], 100.0)
        self.assertEqual(spec["on_target"], ("c", 1, "+"))

    def test_no_off_targets_gives_100(self):
        self.assertAlmostEqual(sc.guide_specificity(self.ranked([[]]))["g0"]["specificity"], 100.0)

    def test_unscored_hits_are_counted_apart(self):
        r = sc.rank_hits([sc.score_hit(hit(SP + "TGG"), SP),
                          sc.score_hit(hit(SP[:10] + "T" + SP[10:] + "TGG", 0, 1, 0, start=9), SP)])
        spec = sc.guide_specificity(r)["g0"]
        self.assertEqual((spec["off_targets"], spec["unscored"], spec["sum_score"]), (0, 1, 0.0))


class DemoGenome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.genome, cls.guides, cls.labels = sc.build_demo()
        cls.hits = f.oracle_search(cls.genome, cls.guides, sc.DEMO_CONFIG)
        cls.scored = sc.score_hits(cls.hits, cls.guides)
        cls.ranked = sc.rank_hits(sc.collapse_overlaps(cls.scored))
        cls.by_label = {cls.labels[(r.hit.chrom, r.hit.start)]: r for r in cls.ranked if (r.hit.chrom, r.hit.start) in cls.labels}

    def test_every_planted_site_is_found_and_ranked_once(self):
        self.assertEqual(len(self.labels), 9)
        self.assertEqual(len(self.by_label), 9)
        self.assertEqual(len(self.ranked), 9)

    def test_known_scores(self):
        b = self.by_label
        self.assertEqual(b["exact match, NGG"].score, 100.0)
        self.assertAlmostEqual(b["exact match, NAG PAM"].score, 20.0)
        self.assertAlmostEqual(b["1 mismatch at position 20 (next to the PAM)"].score, 41.7)
        self.assertAlmostEqual(b["1 mismatch at position 1 (far from the PAM)"].score, 100.0)
        self.assertIsNone(b["DNA bulge (extra base) with NGG"].score)

    def test_strand_does_not_change_the_score(self):
        b = self.by_label
        self.assertEqual(b["same, on the reverse strand"].hit.strand, "-")
        self.assertAlmostEqual(b["same, on the reverse strand"].score, b["1 mismatch at position 20 (next to the PAM)"].score)

    def test_ranking_follows_the_model(self):
        order = [self.labels[(r.hit.chrom, r.hit.start)] for r in self.ranked]
        self.assertEqual(order[0], "exact match, NGG")
        self.assertEqual(order[1], "1 mismatch at position 1 (far from the PAM)")      # ties the exact match at 100, more mismatches
        self.assertEqual(set(order[2:4]), {"1 mismatch at position 20 (next to the PAM)", "same, on the reverse strand"})
        self.assertEqual(order[4], "exact match, NAG PAM")                             # 20.0: perfect but a weak PAM
        self.assertEqual(order[-1], "DNA bulge (extra base) with NGG")                 # unscored goes last
        scores = [r.score for r in self.ranked if r.score is not None]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_adjacent_seed_mismatches_rank_below_spread_distal_ones(self):
        b = self.by_label
        self.assertLess(b["2 mismatches at positions 18 and 19 (adjacent, near the PAM)"].score,
                        b["2 mismatches at positions 1 and 8 (spread, far from the PAM)"].score)

    def test_a_search_with_bulges_reports_shifted_copies_that_collapse_removes(self):
        self.assertGreater(len(self.hits), 9)
        self.assertEqual(sum(r.merged for r in self.ranked) + len(self.ranked), len(self.hits))

    def test_mismatch_search_hits_all_score_without_error(self):
        mock = f.generate_mock(scale=0.0002, chroms=["chr21", "chr22"], n_guides=3, copies=3, max_mm=3, bulge_copies=0)
        genome = {c: b.decode() for c, b in mock["genome"].items()}
        hits = f.packed_search(genome, mock["guides"], f.CONFIGS["C2"])
        ranked = sc.rank_hits(sc.score_hits(hits, mock["guides"]))
        self.assertEqual(len(ranked), len(hits))
        self.assertTrue(all(r.score is not None and 0 <= r.score <= 100 for r in ranked))
        exact = [r for r in ranked if r.hit.mm == 0]
        self.assertTrue(exact and all(r.score == 100.0 for r in exact))                # planted PAMs are NGG


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = sc.main(list(argv))
        return rc, out.getvalue()

    def test_demo(self):
        rc, out = self.run_cli("demo")
        self.assertEqual(rc, 0, out)
        self.assertIn("specificity", out)
        self.assertIn("all 9 planted sites found", out)
        self.assertIn("9 after merging", out)

    def test_demo_raw_shows_every_hit(self):
        rc, out = self.run_cli("demo", "--raw", "--top", "5")
        self.assertEqual(rc, 0)
        self.assertIn("more", out)

    def test_explain(self):
        rc, out = self.run_cli("explain", SP, flip(SP, [19]) + "TGG")
        self.assertEqual(rc, 0)
        self.assertIn("SCORE     : 31.500", out)
        self.assertIn("positions [19]", out)

    def test_explain_with_a_custom_pam_factor(self):
        rc, out = self.run_cli("explain", SP, SP + "TAG", "--pam-factor", "NAG=0.5")
        self.assertEqual(rc, 0)
        self.assertIn("SCORE     : 50.000", out)

    def test_explain_errors(self):
        self.assertEqual(self.run_cli("explain", SP, SP)[0], 2)                           # no PAM
        self.assertEqual(self.run_cli("explain", SP, SP + "TGG", "--pam-factor", "NAG")[0], 2)
        self.assertEqual(self.run_cli("explain", SP, SP + "TGG", "--pam-factor", "NAG=x")[0], 2)
        self.assertEqual(self.run_cli("explain", SP, SP + "TGG", "--pam-factor", "NAG=1.5")[0], 2)

    def test_score_command_writes_the_ranked_table(self):
        with tempfile.TemporaryDirectory() as td:
            genome, guides, _ = sc.build_demo()
            hits = f.oracle_search(genome, guides, sc.DEMO_CONFIG)
            hp, gp, out = (os.path.join(td, n) for n in ("h.tsv", "g.tsv", "r.tsv"))
            f.write_hits(hits, hp)
            f.write_guides(guides, gp)
            rc, text = self.run_cli("score", "--hits", hp, "--guides", gp, "--out", out, "--top", "3")
            self.assertEqual(rc, 0, text)
            with open(out) as fh:
                lines = fh.read().splitlines()
            self.assertEqual(len(lines), 1 + len(hits))                                   # header + every hit
            self.assertTrue(lines[0].startswith("#rank\t"))
            self.assertEqual(lines[1].split("\t")[0], "1")
            rc, _ = self.run_cli("score", "--hits", hp, "--guides", gp, "--out", out, "--collapse")
            with open(out) as fh:
                self.assertEqual(len(fh.read().splitlines()), 1 + 9)

    def test_score_command_with_the_wrong_guide_file_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as td:
            genome, guides, _ = sc.build_demo()
            hp, gp = os.path.join(td, "h.tsv"), os.path.join(td, "g.tsv")
            f.write_hits(f.oracle_search(genome, guides, sc.DEMO_CONFIG), hp)
            f.write_guides([("g0", "TTTTTTTTTTTTTTTTTTTA")], gp)
            rc, text = self.run_cli("score", "--hits", hp, "--guides", gp)
            self.assertEqual(rc, 2)
            self.assertIn("right guide file", text)

    def test_missing_file(self):
        self.assertEqual(self.run_cli("score", "--hits", "/no/such.tsv", "--guides", "/no/such.tsv")[0], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)