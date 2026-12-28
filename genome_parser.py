"""FASTA and guide parsing compatibility module."""
from data_loader import load_fasta, load_guides
import fasta


read_fasta = load_fasta
read_genome = fasta.read_genome
read_guides = load_guides
read_guides_any = fasta.read_guides_any
genome_report = fasta.genome_report

