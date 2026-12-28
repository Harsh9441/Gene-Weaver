"""Unified command entry point for the GeneWeaver modules."""
import argparse
import json

import fasta
from data_loader import load_fasta, load_guides, load_project_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="GeneWeaver unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("web", help="start the local browser interface")

    search = sub.add_parser("search", help="run a mismatch search")
    search.add_argument("genome", help="genome FASTA file")
    search.add_argument("guides", help="guide FASTA or TSV file")
    search.add_argument("--config", choices=fasta.CONFIGS, default="C2")
    search.add_argument("--backend", choices=("cpu", "gpu", "emulated"), default="cpu")
    search.add_argument("--out", help="write hits as TSV")

    sub.add_parser("selftest", help="run the built-in test suite")
    sub.add_parser("inventory", help="list project-owned data files")

    args = parser.parse_args(argv)
    if args.command == "web":
        from web_app import main as web_main
        web_main()
        return 0
    if args.command == "selftest":
        return 0 if fasta.selftest() else 1
    if args.command == "inventory":
        from data_loader import list_project_files
        print("\n".join(list_project_files()))
        return 0

    genome = load_fasta(args.genome)
    guides = load_guides(args.guides)
    cfg = fasta.CONFIGS[args.config]
    if args.backend == "cpu":
        hits = fasta.packed_search(genome, guides, cfg)
    else:
        hits = fasta.gpu_search(genome, guides, cfg, backend="gpu" if args.backend == "gpu" else "emulated")
    if args.out:
        fasta.write_hits(hits, args.out)
    else:
        for hit in hits:
            print("\t".join(map(str, (
                hit.guide_id, hit.chrom, hit.start, hit.strand,
                hit.mm, hit.db, hit.rb, hit.target,
            ))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
