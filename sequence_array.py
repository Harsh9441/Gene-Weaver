"""NumPy-friendly sequence encodings."""
import fasta

try:
    import numpy as np
except ImportError:
    np = None


BASE_CODES = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}


def encode_sequence(sequence):
    sequence = str(sequence).upper()
    if np is None:
        return [BASE_CODES.get(base, 4) for base in sequence]
    return np.fromiter((BASE_CODES.get(base, 4) for base in sequence),
                       dtype=np.uint8, count=len(sequence))


def encode_genome(genome):
    return {name: encode_sequence(sequence) for name, sequence in genome.items()}


revcomp = fasta.revcomp

