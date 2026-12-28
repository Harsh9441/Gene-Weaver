"""Genome chunk planning and chunked search helpers."""
import fasta


def chunk_ranges(sequence_length, chunk_size, overlap=0):
    if chunk_size < 1:
        raise ValueError("chunk size must be positive")
    overlap = max(0, overlap)
    for owned_start in range(0, sequence_length, chunk_size):
        owned_end = min(sequence_length, owned_start + chunk_size)
        read_start = max(0, owned_start - overlap)
        read_end = min(sequence_length, owned_end + overlap)
        yield {"owned_start": owned_start, "owned_end": owned_end,
               "read_start": read_start, "read_end": read_end}


chunked_search = fasta.chunked_search

