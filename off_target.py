"""Off-target search and hit ranking helpers."""
import fasta


oracle_search = fasta.oracle_search
packed_search = fasta.packed_search
rank_off_targets = fasta.rank_off_targets
score_off_target = fasta.score_off_target
write_hits = fasta.write_hits
read_hits = fasta.read_hits

