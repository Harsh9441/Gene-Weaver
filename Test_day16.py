"""Day 16 tests: mismatch alignment rendering in the Textual viewer."""
import unittest

import fasta as f


class MismatchViewer(unittest.TestCase):
    def test_mismatch_positions_handle_iupac_and_lengths(self):
        self.assertEqual(f.mismatch_positions("ACGT", "AGGN"), [1, 3])
        self.assertEqual(f.mismatch_positions("AC", "ACGT"), [2, 3])

    def test_highlighted_target_uses_bold_red_for_mismatches(self):
        text = f.highlight_mismatches("ACGT", "AGGT")
        self.assertEqual(text.plain, "AGGT")
        mismatch_spans = [(span.start, span.end, span.style) for span in text.spans]
        self.assertIn((1, 2, "bold red"), mismatch_spans)

    def test_plain_alignment_marks_mismatches(self):
        self.assertEqual(
            f.format_mismatch_alignment("ACGT", "AGGT"),
            "ACGT\nAGGT\n ^  ",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
