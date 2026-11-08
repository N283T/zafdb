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
- The default cutoff (`--max-p 0.001`) is twice as loose as AF3's
  `--F1 0.0005`, so jackhmmer re-applies the real filter to a superset.
- Candidates are written in source order with their original headers.

For three queries (42, 150 and 337 residues) against all four databases,
the resulting `hits.tbl` and `hits.sto` were byte-identical to full jackhmmer
runs in all 12 cases, with `--max-p` 0.001 and 0.005 (`tools/af3_search.py
--compare`).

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

python3 -I tools/af3_search.py --zafdb /path/to/zafdb --out run1 \
  --query crbn_43_427=crbn.fasta --query zmym2_421_462=zmym2.fasta
```

`tools/af3_search.py` writes `run1/<label>/<db>/hits.sto` and `hits.tbl` in
the layout of crbn-mg-surf's `run_search.py`, so `assemble.py` can read them.
It builds each query model with `hmmbuild --singlemx`, runs one `zafdb msv`
pass for all queries, then for each label and database runs `zafdb extract`
and jackhmmer (AF3 flags, `-Z` from `meta.json`, all CPUs split over
`--jobs` runs). `--compare ROOT` checks every output against
`ROOT/<label>/<db>/` from a full search. jackhmmer's output does not depend
on `--cpu`; it scaled from 67 s on 2 threads to 18 s on 8 for 380 k
candidates.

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
| MSV kernel, one thread | 23 Gcells/s with six targets interleaved per thread (4.3 Gcells/s one at a time); 16, 32 and 64 lanes perform the same |
| `af3_search.py`, three queries, four databases, `--max-p 0.005` | 1181 s end to end (MSV 633 s); the reference jackhmmer runs total 8208 s of 2-thread jobs, about 2050 s with four in parallel |
