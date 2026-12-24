# zafdb

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25596520.svg)](https://doi.org/10.5281/zenodo.25596520)

Zig tools to speed up the AlphaFold 3 protein and RNA MSA (and protein
template) search pipeline.

The reference pipeline runs `jackhmmer -N 1` separately against UniRef90,
UniProt, MGnify and small BFD (and `nhmmer --rna` against Rfam, RNAcentral and
NT-RNA) for every query, re-reading hundreds of gigabytes of text FASTA each
time, and spends most of that time in HMMER's MSV/SSV filter. zafdb merges the
databases into one compressed binary store per alphabet, runs the MSV/SSV
filter itself over all databases and queries in one pass (on CPU, Metal GPU,
CUDA GPU, or both), and hands only the candidates to `jackhmmer`/`nhmmer` with
`-Z` set to the original database size.

## How it stays identical to the full search

- **Protein**: With `-N 1` a target's score depends only on its own sequence;
  the filter thresholds `--F1/--F2/--F3` are P-values and do not depend on the
  database size. Only E-values do, through `Z`, which `-Z <records>` restores.
  `zafdb msv` reproduces HMMER 3.4's 8-bit MSV filter (third-bit byte scores,
  base 190, saturating arithmetic) on the model `hmmbuild --singlemx` builds.
  The default cutoff (`--max-p 0.001`) is twice as loose as AF3's
  `--F1 0.0005`.
- **RNA**: `zafdb msv` reproduces HMMER 3.4's `p7_SSVFilter_longtarget`
  (fixed `MAXL` threshold, constant `xb`, early exit) on both strands
  (`--strand both|watson|crick`, default `both`), splitting long contigs into
  uniform 4 KiB overlapping segments on Metal GPU (grouped `W = 4/8` kernels
  with atomic `first_hit` strand coordinates), followed by Stage 2 16-bit
  Viterbi (`p7_ViterbiFilter_longtarget` with fused 8-lane Hillis-Steele
  `D->D` prefix-max, `neg_inf`-absorbing `addInf` when forbidden transitions
  exist, zero-overhead fast path otherwise, 4-slot interleaved single-window
  batching, `--nobias`, asymmetric padded hit windows) to prune false
  positives by 8–12×. Defaults are `--max-p 0.025` (looser than `nhmmer`'s
  `--F1 0.02`) and `--vit-p 0.006` (2× looser than `--F2 0.003`; pass
  `--vit-p 0` to disable Stage 2). `tools/af3_search.py` passes
  `-Z <residues / 1e6>` (single-strand megabases; `nhmmer` doubles it
  internally when searching both strands) and `--F3 0.02` for queries shorter
  than 50 nt (`0.00001` otherwise).
- Candidates are written in source order with their original headers.

For three queries (42, 150 and 337 residues) against all four databases,
the resulting `hits.tbl` and `hits.sto` were byte-identical to full jackhmmer
runs in all 12 cases, with `--max-p` 0.001 and 0.005 (`tools/af3_search.py
--compare`).

## Commands

- `zafdb build` — merge protein (`--alphabet amino`, default) or RNA
  (`--alphabet rna`) FASTA databases into one v0 store of unique sequences with
  headers and database membership ([docs/format.md](docs/format.md)).
- `zafdb compact` — convert a v0 store into a searchable compressed v1 store
  (`(mask, length, middle)` sorted, zstd-1 or protein-only base20 sequences,
  block-compressed headers with automatic MGnify `mgyp` codec; 275 GiB → 106 GiB
  protein, 87 GiB → 24 GiB RNA on AF3 v3.0).
- `zafdb info` — summarize a store's `meta.json` (`--json` prints raw JSON).
- `zafdb msv` — multithreaded, multi-query MSV (protein) or dual-strand SSV +
  Stage 2 16-bit Viterbi (RNA, `--strand both|watson|crick`, `--vit-p P`) scan;
  writes the ids of passing sequences per query. `--dbs` accepts
  comma-separated database names (e.g. `uniprot,uniref90` or `rfam,rnacentral`)
  or an integer bitmask. `--gpu` scans on the Metal GPU (macOS) or NVIDIA CUDA
  GPU (Linux, zero compile-time SDK dependency via `dlopen` of `libcuda.so.1` +
  `libnvrtc.so` + PTX disk cache under `~/.cache/zafdb`; `--gpu-cpu-threads N`
  adds CPU workers, default `CPUs - 1`; `0` for GPU only).
- `zafdb extract` — write a database's records whose sequence passed, as FASTA.
- `zafdb dump` — reconstruct one database as FASTA (batched parallel chunk
  prefetch on v1 stores), used to verify a build.
- `zafdb --passive-io COMMAND` — on macOS, make disk I/O passive
  (`IOPOL_PASSIVE`) so the process does not throttle an on-access file
  scanner such as Microsoft Defender, which file opens wait for (see the
  zsasa paper, Supplementary Note S2).

## Build

Requires Zig 0.17.1.

```bash
zig build -Doptimize=ReleaseFast
zig build test
```

## Usage

```bash
zafdb build --out "$HOME/pdb/af3/v3.0/zafdb" \
  "uniprot=$HOME/pdb/af3/v3.0/uniprot_all_2021_04.fa" \
  "uniref90=$HOME/pdb/af3/v3.0/uniref90_2022_05.fa" \
  "small_bfd=$HOME/pdb/af3/v3.0/bfd-first_non_consensus_sequences.fasta" \
  "mgnify=$HOME/pdb/af3/v3.0/mgy_clusters_2022_05.fa"

python3 -I tools/af3_search.py --zafdb "$HOME/pdb/af3/v3.0/zafdb" --out run1 \
  --query prot1=prot1.fasta --fasta more_queries.fasta \
  --pdb-seqres "$HOME/pdb/af3/v3.0/pdb_seqres_2022_09_28.fasta" --gpu
```

`tools/af3_search.py` writes per-database `run1/<label>/<db>/hits.sto` and
`hits.tbl`, assembles AF3-style `run1/<label>/unpaired.a3m` and `paired.a3m`
(disable with `--no-a3m`), and when `--pdb-seqres` is given runs AF3's
`hmmbuild` + `hmmsearch` template search from the `uniref90` MSA into
`run1/<label>/pdb_seqres/`. Queries can be passed with `--query LABEL=FASTA`,
`--query FASTA`, or multi-FASTA `--fasta FILE`.
It builds each query model with `hmmbuild --singlemx`, runs one `zafdb msv`
pass for all queries, then for each label and database runs `zafdb extract`
and jackhmmer (AF3 flags, `-Z` from `meta.json`, all CPUs split over
`--jobs` runs; pass `--dom-z` to also set `--domZ`). `--compare ROOT` checks
every output against `ROOT/<label>/<db>/` from a full search. With `--gpu` it
runs one GPU pass per query, longest first (Hybrid GPU + CPU on the first
pass, GPU-only on subsequent passes so CPU cores overlap `jackhmmer`/`nhmmer`
runs from earlier passes). jackhmmer's output does not depend on `--cpu`; it
scaled from 67 s on 2 threads to 18 s on 8 for 380 k candidates.

`tools/af3_json.py` wraps `af3_search.py` for AlphaFold 3 input JSON files
(`dialect: "alphafold3"`), deduplicating protein and RNA chains (including
homomers where `id` is a list), preserving DNA/ligand/modification fields, and
writing inline `unpairedMsa`/`pairedMsa` or `*Path` equivalents (`--use-paths`,
automatically bumping `version` to at least 2).

### Formal verification (Lean 4)

Pure Lean 4 (`v4.36.0`, no Mathlib) proofs in `proofs/` verify:
- `ZafdbProofs/Base20Codec.lean` — `base20` triple packing (`20^3 = 8000 < 2^13`), exact roundtrip, and byte coverage.
- `ZafdbProofs/HillisSteeleDD.lean` — raw `+|` non-absorption / non-associativity counterexamples, `addSat16 = addInf16` fast-path soundness (`b ≤ 0 ∧ b ≠ negInf`), underflow counterexample, and 8-lane Hillis-Steele `D->D` equivalence to the sequential recurrence under `NoBlockUnderflow`.
- `ZafdbProofs/SsvWindowEquiv.lean` — 8-bit saturating SSV monotonicity, `M - 1` diagonal horizon, overlapping segment equivalence, `rnaComplement` involution, and short-sequence / single-hit bypass soundness.

```bash
cd proofs && lake build
```

The hash table of `build` holds up to `0.75 * 2^N` distinct sequences for
`--capacity-log2 N` (default 31, enough for the four AF3 protein databases;
peak RSS was 34.6 GB).

### GPU kernel

One SIMD-group scores one target (32 lanes over the model), or for models of
up to 192 / 384 positions groups of 4 / 8 lanes score separate targets;
targets over 512 residues always use whole SIMD-groups so they do not hold
up a dispatch. DP values are the same saturating byte arithmetic as the CPU
kernel, and per-length thresholds come from the CPU, so pass sets are
identical. Work is split into command buffers of about 4×10^9 cells; a buffer
the window server's watchdog aborts ("Impacting Interactivity") is run again.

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
| `msv --gpu`, all four databases, one query each | 160 s (337 residues), 114 s (150), 88 s (42) |
| `af3_search.py --gpu`, same three queries, `--max-p 0.001` | 599 s end to end, all 12 outputs byte-identical (CPU mode: 1181 s; reference: about 2050 s) |

## Measurements (Apple M5 Ultra, 30 CPU cores, 64 GPU cores, 96 GB)

Full AF3 v3.0 store (`922,207,758` unique sequences, `214.76 G` residues; `262.31 G` summed separately, `-18.1%`). Queries: `1apo_A` (42), `1ash_A` (150), `1b4k_A` (337), `--max-p 0.001`. All `.pass` files matched byte-for-byte across CPU, GPU, and hybrid runs; `small_bfd` roundtrip verified all `65,984,053` records.

| Step | Result |
|---|---|
| `build`, four databases (327 GB FASTA) | 1004 s (16m44s) |
| `msv`, `small_bfd`, one 150-residue query (CPU, 30 cores) | 9.1 s (275.1 Gcells/s) |
| `msv`, `small_bfd`, three queries, one pass (GPU, `cells=4e9`) | 18.2 s (487.2 Gcells/s; 25.9 s before empty-chunk skip & `cells=4e9`) |
| `msv`, all four databases, three queries, one pass (CPU, 30 cores) | 132.8 s (855.4 Gcells/s; 28.77 Gcells/s per core) |
| `msv --gpu --gpu-cpu-threads 0`, all four databases, three queries (`cells=1e9` / `4e9`) | 193.6 s (586.8 Gcells/s) / **134.4 s (845.2 Gcells/s)**, 0 retries |
| `msv --gpu` (default: 29 CPU + GPU), all four databases, three queries (`cells=1e9` / `4e9`) | 79.6 s (1428.0 Gcells/s) / **68.6 s (1656.0 Gcells/s)**, 0 retries, GPU took 443/880 chunks |

### v1 searchable compressed store (`zafdb compact`, same M5 Ultra & queries)

All four databases' extracted candidate FASTAs (`1,529,787` records for `1ash_A`) matched v0 byte-for-byte. For reference, Google DeepMind's official `.fa.zst` distribution for these four protein databases totals `161.2 GB` (not directly searchable).

| Variant | `seq.res` | Total store | vs v0 (`275 GiB`) | `small_bfd` GPU | Full 4-DB GPU | Full 4-DB Hybrid (GPU+29 CPU) |
|---|---:|---:|---:|---:|---:|---:|
| `v0` (`source/raw`) | `200 GiB` (`8.000 b/r`) | `275 GiB` (`295.4 GB`) | `100%` | `18.2 s` (`487 Gcells/s`) | `134.4 s` (`845 Gcells/s`) | `68.6 s` (`1656 Gcells/s`) |
| `v1` (`mask_len/base20`) | `108.5 GiB` (`4.352 b/r`) | `122 GiB` (`130.7 GB`) | `-55.8%` | — | — | `72.6 s` (`1565 Gcells/s`) |
| `v1` (`mask_len/zstd-1`) | `99.1 GiB` (`3.963 b/r`) | `113 GiB` (`121.5 GB`) | `-58.9%` | **`7.7 s` (`1150 Gcells/s`)** | **`101.1 s` (`1124 Gcells/s`)** | **`63.5 s` (`1788 Gcells/s`)** |
| `v1` (`mask_len+mid/zstd-1`, default) | **`93.1 GiB` (`3.722 b/r`)** | **`106 GiB` (`113.8 GB`)** | **`-61.5%`** | — | `102.7 s` (`1106 Gcells/s`) | `65.4 s` (`1737 Gcells/s`) |

Header + offset compression in v1 (`hdr_level=9`, `hdr_block_recs=16384`): `68.06 GB` → `9.58 GB` (`-85.9%`: `uniprot` `4.25 GB` / 15.2%, `uniref90` `3.41 GB` / 18.7%, `small_bfd` `0.44 GB` / 35.6%, `mgnify` `mgyp` `1.48 GB` / 12.2%). Sequence metadata (`seq.off` + `seq.mask`): `8.30 GB` → `753 KB`. Extract times on v1 (`1ash_A`): `uniprot` 5.0 s, `uniref90` 3.3 s, `small_bfd` 1.8 s, `mgnify` 11.2 s (faster than v0's 14.0 s). Full `small_bfd` `v1` dump roundtrip verified all `65,984,053` records (`zafdb dump` 17.5 s user / 10.4 s sys).

### RNA store (AF3 v3.0 `rfam`, `rnacentral`, `nt_rna`, same M5 Ultra)

`49,106,921` unique sequences, `87.91 G` unique residues (`90.16 G` summed separately, `-2.5%`). `max_len`: `rfam` `10,656`, `rnacentral` `985,945`, `nt_rna` `2,480,592`.

| Step | Result |
|---|---|
| `build --alphabet rna` (95.1 GB FASTA) | `257 s` (4m17s), `87 GiB` v0 |
| `compact` (`mask_len+mid/zstd-1`, `hdr L9/16k`) | `66.1 s`; `24 GiB` v1 (`-72.4%`, `seq.res.zst` `25.37 GB` = `2.309 b/nt`, headers `4.74 GB` → `0.59 GB`) |
| `dump` roundtrip (`--alphabet rna`) | `rfam`: `ok records=871599`; `rnacentral`: `ok records=15630712` (~67 s) |
| `af3_search.py --compare` on real `rfam` (4 queries: 99 nt, 80 nt RC, 48 nt, 33 nt; defaults `--max-p 0.025 --vit-p 0.006`) | **8/8 `identical=True`** (CPU 5 s, GPU hybrid **4 s**) |
| `af3_search.py --compare` on real `rnacentral` (15.6M records, 13 GiB, 2 queries: 99 nt, 48 nt) | Raw `nhmmer` (30 CPU): `129.3 s`; zafdb CPU: **`24 s` (`5.4×`)**, GPU hybrid: **`26 s` (`5.0×`)** — **4/4 `identical=True`** (`262k` / `358k` candidates) |
| `msv`, full `zafdb-rna`, 3 queries (99, 80, 48 nt), dual-strand, Stage 1 only (`--max-p 0.04 --vit-p 0`) | CPU (30 cores): `32.5 s` (`614.5 Gcells/s`); GPU-only: `64.7 s` (`308.4 Gcells/s`, 0 retries); Hybrid (GPU+29 CPU): **`21.7 s` (`918.1 Gcells/s`, 0 retries)** — `22.1M / 15.6M / 25.1M` passed |
| `msv`, full `zafdb-rna`, 3 queries (99, 80, 48 nt), dual-strand, Stage 1+2 (`--max-p 0.025 --vit-p 0.006`) | CPU (30 cores): **`92.3 s` (`216.2 Gcells/s`)**; GPU-only: **`136.8 s` (`145.8 Gcells/s`, 0 retries)**; Hybrid (GPU+29 CPU): **`82.6 s` (`241.7 Gcells/s`, 0 retries)** — **`1.79M / 2.00M / 2.83M` passed (`-87%` to `-92%`)**, all `.pass` byte-identical |
| `af3_search.py --gpu` end-to-end, all 3 RNA DBs (95.1 GB FASTA), 1 query (99 nt, incl. A3M assembly) | **`80 s`** (`msv` **54 s**, `extract+nhmmer`: `rfam` 1.8 s / `52k` cand, `rnacentral` 8.6 s / `262k` cand, `nt_rna` 19.0 s / `1.53M` cand; down from `94.6 s` / `msv` `69.9 s`) |
| `af3_json.py --gpu --use-paths`, mixed AF3 JSON (`1ash_A` homomer + `rna_norm` + ATP, all 7 DBs = 422 GB FASTA) | **`116 s`** (protein 4-DB **`47 s`**, `msv` 31 s, `unpaired` `213` / `paired` `265` seqs; RNA 3-DB **`69 s`**, `msv` 43 s, `unpaired` `17,130` seqs; outputs AF3 JSON v2) |

Note: the throughput figure above counts single-strand residues × model length; both strands are scanned in dual-strand mode.
