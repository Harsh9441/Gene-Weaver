import tempfile
import unittest
from pathlib import Path

import fasta
import data_loader
import genome_parser
import chunking
import sequence_array
import alignment
import off_target
import benchmark
import gpu_info
import gpu_matcher
import pu_alignment
import main


class ModularModuleTests(unittest.TestCase):
    def test_project_loaders_read_sample_data(self):
        genome = data_loader.load_fasta(Path("sample.fasta"))
        guides = data_loader.load_guides(Path("sample_guides.tsv"))
        self.assertIn("chr1", genome)
        self.assertEqual(guides[0][0], "guide_alpha")

    def test_wrapper_search_matches_packed_search(self):
        genome = data_loader.load_fasta(Path("sample.fasta"))
        guides = data_loader.load_guides(Path("sample_guides.tsv"))
        cfg = fasta.CONFIGS["C2"]
        want = fasta.packed_search(genome, guides, cfg)
        self.assertEqual(off_target.packed_search(genome, guides, cfg), want)
        self.assertEqual(genome_parser.read_fasta(Path("sample.fasta")), genome)

    def test_sequence_encoding_and_chunking(self):
        encoded = sequence_array.encode_sequence("ACGTN")
        self.assertEqual(list(encoded), [0, 1, 2, 3, 4])
        ranges = list(chunking.chunk_ranges(10, 4, overlap=2))
        self.assertEqual(ranges[0]["owned_start"], 0)
        self.assertEqual(ranges[-1]["owned_end"], 10)
        self.assertGreater(ranges[-1]["read_end"], ranges[-1]["owned_end"] - 1)

    def test_alignment_and_gpu_aliases_are_connected(self):
        cfg = fasta.CONFIGS["C2"]
        self.assertIsNotNone(alignment.align("ACGTACGTACGTACGTACGT", "ACGTACGTACGTACGTACGG", cfg))
        self.assertTrue(callable(gpu_matcher.gpu_search))
        self.assertTrue(callable(pu_alignment.gpu_search))
        self.assertIn("backend", gpu_info.gpu_info(gpu_info.gpu_backend("emulated")))

    def test_inventory_and_cli_inventory(self):
        files = data_loader.list_project_files()
        self.assertIn("sample.fasta", files)
        self.assertIn("mock_genome/genome.fa", files)
        with tempfile.TemporaryDirectory() as td:
            rc = main.main(["inventory"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
