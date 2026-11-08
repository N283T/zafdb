# zafpipeline

Zig tools to speed up the AlphaFold 3 protein MSA and template search pipeline
(protein chains only; RNA databases are out of scope).

The current reference pipeline runs `jackhmmer -N 1` separately against
UniRef90, UniProt, MGnify and small BFD for every query, re-reading about
330 GB of text FASTA each time. zafpipeline replaces the text databases with a
merged binary store so that one scan can serve all databases and queries.

## Status

- `zafdb build` — merge protein FASTA databases into one store of unique
  sequences, keeping every record's header and database membership.
- `zafdb dump` — reconstruct one database as FASTA, used to verify a build.

The search itself (SSV/MSV filters and the rest of the HMMER pipeline) is not
implemented yet. The format is described in [docs/format.md](docs/format.md).

## Build

Requires Zig 0.16.

```bash
zig build -Doptimize=ReleaseFast
zig build test
```

## Usage

```bash
zafdb build --out /path/to/zafdb \
  uniprot=uniprot_all_2021_04.fa uniref90=uniref90_2022_05.fa \
  small_bfd=bfd-first_non_consensus_sequences.fasta mgnify=mgy_clusters_2022_05.fa
```

`meta.json` in the output directory records per-database counts, residue
composition and the overlap between databases (`mask_groups`).

The hash table holds up to `0.75 * 2^N` distinct sequences for
`--capacity-log2 N` (default 31, enough for the four AF3 protein databases,
about 24 GB of RAM plus 13 bytes per distinct sequence).

### Verifying a build

```bash
zafdb dump /path/to/zafdb small_bfd \
  | python3 -I tools/verify_roundtrip.py bfd-first_non_consensus_sequences.fasta
```

The script normalizes the source like Easel's FASTA reader and checks that
every header and sequence matches, in order. `--count-unique` also reports
the number of distinct sequences for comparison with `meta.json`.
