# Day 14: off-target scoring and ranking

Day 14 adds an optional ranking step for existing mismatch-only hit files. Hit
enumeration and correctness comparisons are unchanged. The score is a
transparent MIT-like heuristic, not a calibrated MIT or CFD score; higher
values indicate greater predicted off-target risk.

For each hit, mismatch positions are 1-based from the guide's 5' end. The
PAM-proximal position is the final spacer base. With `n` mismatches:

- Position factor: multiply `1 - 0.8 / d` for each mismatch, where `d` is its
  1-based distance from the PAM-proximal end.
- Distance factor: `1 / (1 + close_pairs)`, where a close pair is separated by
  four or fewer spacer bases.
- Mismatch-count factor: `1 / (1 + (n - 1) / 4)^2`; use `1` when `n` is zero.
- PAM factor: `1.0` for canonical `NGG`, `0.2` for weaker `NAG`.

The final score is `100 x position factor x distance factor x mismatch-count
factor x PAM factor`. The `NRG` pattern accepts both `NGG` and `NAG` subtypes.
Ranking is performed independently for each guide, highest risk first. Bulge
hits are rejected because mismatch positions cannot be inferred correctly from
the current hit record alone.

Run the ranking step with a tab-separated hit file and a tab-separated
`guide_id sequence` file:

```shell
python fasta.py rank --hits results/hits.tsv --guides guides.tsv --pam NRG
```

The JSON report is written to
`results/day14_ranked_off_targets.json` by default; `--out` changes the path.
Each ranked row includes the score, mismatch positions, PAM subtype, and the
individual score factors for inspection.
