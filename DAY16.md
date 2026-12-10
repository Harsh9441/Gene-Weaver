# Day 16: TUI mismatch viewer

The Textual `tui` interface includes a hit table beneath the search status.
For each guide hit, it displays the guide ID, chromosome, start, strand,
mismatches, and the target spacer with mismatch bases highlighted in bold red.

Run the viewer with:

```shell
python fasta.py tui --backend emulated --config C2 --scheme shared
```
