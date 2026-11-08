# zafpipeline

Zig tools to speed up the AlphaFold 3 protein MSA and template search pipeline
(protein chains only; RNA databases are out of scope).

The reference pipeline runs `jackhmmer -N 1` separately against UniRef90,
UniProt, MGnify and small BFD for every query, re-reading about 330 GB of
text FASTA each time, and spends most of that time in HMMER's MSV filter.
zafpipeline merges the databases into one binary store, runs the MSV filter
itself over all databases and queries in one pass, and hands only the
candidates to jackhmmer with `-Z` set to the original database size.

## How it stays identical to the full search

- With `-N 1` a target's score depends only on its own sequence; the filter
  thresholds `--F1/--F2/--F3` are P-values and do not depend on the database
  size. Only E-values do, through `Z`, which `-Z` restores.
- `zafdb msv` reproduces HMMER 3.4's 8-bit MSV filter (third-bit byte scores,
  base 190, saturating arithmetic) on the model `hmmbuild --singlemx` builds,
  which is the same model jackhmmer uses in its first iteration. On PDB
  seqres its pass set matched jackhmmer's exactly for three queries.
- The default cutoff (`--max-p 0.005`) is ten times looser than AF3's
  `--F1 0.0005`, so jackhmmer re-applies the real filter to a superset.
- Candidates are written in source order with their original headers.

For three queries (42, 150 and 337 residues) against all four databases,
the resulting `hits.tbl` and `hits.sto` were byte-identical to full jackhmmer
runs in all 12 cases (`tools/hybrid_search.py`).

## Commands

- `zafdb build` — merge protein FASTA databases into one store of unique
  sequences with headers and database membership ([docs/format.md](docs/format.md)).
- `zafdb msv` — multithreaded, multi-query MSV scan; writes the ids of
  passing sequences per query.
- `zafdb extract` — write a database's records whose sequence passed, as FASTA.
- `zafdb dump` — reconstruct one database as FASTA, used to verify a build.
- `zafdb --passive-io COMMAND` — on macOS, make disk I/O passive
  (`IOPOL_PASSIVE`) so the process does not throttle an on-access file
  scanner such as Microsoft Defender, which file opens wait for (see the
  zsasa paper, Supplementary Note S2).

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

hmmbuild --singlemx --amino q1.hmm q1.fasta
zafdb --passive-io msv --db /path/to/zafdb --out msv q1.hmm q2.hmm
zafdb extract /path/to/zafdb uniref90 msv/q1.pass > q1.uniref90.fa
jackhmmer -N 1 --F1 0.0005 --F2 0.00005 --F3 0.0000005 -E 0.0001 --incE 0.0001 \
  -Z <uniref90 records from meta.json> -A hits.sto --tblout hits.tbl q1.fasta q1.uniref90.fa
```

`tools/hybrid_search.py` runs the extract and jackhmmer steps for several
queries and databases and compares the outputs with a reference run.

The hash table of `build` holds up to `0.75 * 2^N` distinct sequences for
`--capacity-log2 N` (default 31, enough for the four AF3 protein databases;
peak RSS was 34.6 GB).

### Verifying a build

```bash
zafdb dump /path/to/zafdb small_bfd \
  | python3 -I tools/verify_roundtrip.py bfd-first_non_consensus_sequences.fasta
```

## Measurements (Apple M2 Max, 12 cores, 96 GB)

| Step | Result |
|---|---|
| `build`, four databases (327 GB FASTA) | 612 s; 922 M unique sequences, 214.8 G residues (262.3 G summed per database) |
| `msv`, small BFD, one 150-residue query | 14.8 s (HMMER's full search: 115 s on 2 threads) |
| `msv`, all four databases, three queries | 622 s, 183 Gcells/s, cold from SSD |
| MSV kernel, one thread | 23 Gcells/s with six targets interleaved per thread (4.3 Gcells/s one at a time) |
