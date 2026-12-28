"""Project data loading helpers."""
from pathlib import Path
import json

import fasta


ROOT = Path(__file__).resolve().parent


def load_fasta(path):
    """Load a FASTA genome using the project parser."""
    return fasta.read_genome(str(path), parser="auto")


def load_guides(path):
    """Load guide FASTA or TSV data."""
    return fasta.read_guides_any(str(path), parser="auto")


def load_project_dataset(name="mock"):
    """Load a named sequence dataset included with the project."""
    if name == "20m":
        genome_path = ROOT / "data" / "genome20m.fa"
    elif name == "mock":
        genome_path = ROOT / "mock_genome" / "genome.fa"
    else:
        raise ValueError("dataset must be 'mock' or '20m'")
    return load_fasta(genome_path), load_guides(ROOT / "mock_genome" / "guides.tsv")


def list_project_files():
    """Return project-owned data files, excluding virtual environments and caches."""
    roots = (
        ROOT / "mock_genome",
        ROOT / "data",
        ROOT / "results",
        ROOT / "benchmark_results",
        ROOT / "gpu_test_results",
    )
    result = []
    for root in roots:
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    result.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    for name in ("geneweaver-hits.tsv", "Day5_pure_python_baseline.json", "sample.fasta", "sample_guides.tsv"):
        if (ROOT / name).exists():
            result.append(name)
    return sorted(set(result))

