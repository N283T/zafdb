# zafdb on-disk format (versions 0 and 1)

A zafdb directory holds several FASTA databases (protein or RNA, recorded by
`alphabet` in `meta.json`) merged into one store of unique sequences.
`meta.json` records the format version, layout options, source files and counts
needed to interpret the binary files.

`zafdb msv`, `zafdb extract`, `zafdb dump`, and `zafdb info` read both v0 and
v1 transparently.

## Why one merged store

AF3 runs `jackhmmer -N 1` (protein) or `nhmmer --rna` (RNA) against each
database. For a single non-iterative search, a target's score depends only on
its own sequence, and the filter thresholds (`--F1/--F2/--F3`) are P-values
independent of database size. Only E-values depend on the database, through
`Z` (original record count for `jackhmmer`, single-strand megabases
`residues / 1e6` for `nhmmer`). A single scan over the unique sequences can
therefore produce the per-database results, provided the per-database counts
and the record-to-sequence mapping are kept. `db.<name>.ids` keeps every
original record in source file order, including duplicates within one database.

## Version 0 (uncompressed, build output)

Every array file is raw little-endian with no header, so it can be
memory-mapped and indexed directly.

| File | Element | Count | Meaning |
|---|---|---|---|
| `seq.res` | `u8` | total unique residues | Digitized residues of all unique sequences, concatenated |
| `seq.off` | `u64` | `n_unique + 1` | Start offset of unique sequence `i` in `seq.res`; entry `n_unique` is the total length |
| `seq.mask` | `u8` | `n_unique` | Bit `k` is set when database `k` (order in `meta.json`) contains the sequence |
| `db.<name>.ids` | `u32` | `n_records` | Unique sequence id of each record, in source file order |
| `db.<name>.hdr` | bytes | — | Header lines without the leading `>` and newline, concatenated |
| `db.<name>.hdroff` | `u64` | `n_records + 1` | Start offset of each header in `db.<name>.hdr` |

## Version 1 (searchable compressed, `zafdb compact`)

`zafdb compact` converts a v0 store into a v1 store that is **~2.6× smaller**
(106 GiB / 113.8 GB vs 275 GiB / 295.4 GB on AF3 v3.0 — also 30% smaller than
DeepMind's official `.fa.zst` distribution archives) while staying directly
searchable and **faster** on GPU MSV scans.

### Sequence ordering (`seq_order` in `meta.json`)

- **`mask_len`** (default): Unique sequences are sorted by `(mask, length)`,
  and within each equal-length run by a conserved middle-of-sequence key
  (`--within-run mid`, default). `db.<name>.ids` is remapped to the new unique
  ids, preserving source record order on `extract`/`dump`.
  - Replaces `seq.mask` (922 MB) with `mask_groups` ranges in `meta.json`.
  - Replaces `seq.off` (7.38 GB) with `seq.runs` (`struct { len: u32, count: u32 }`,
    < 1 MB total on AF3 v3.0).
  - Makes single-database scans contiguous, eliminates Metal SIMD-group warp
    divergence within chunks, and clusters equal-length homologs for zstd
    (bringing `seq.res.zst` to **3.722 bits/residue**, below the ~4.15 b/r
    i.i.d. amino-acid entropy floor).
- **`source`**: Preserves v0 unique ids (`seq.off` and `seq.mask` kept as-is).

### Sequence codec (`seq_codec` in `meta.json`)

Sequences are split into independent chunks (~64 MiB uncompressed by default)
indexed by `seq.chunks` (`struct { id_start: u32, id_count: u32, comp_off: u64,
comp_len: u64, raw_len: u64, exc_off: u64, exc_len: u64 }`):

- **`zstd`** (default, `seq.res.zst`): Each chunk is an independent Zstandard
  frame (level 1 by default: faster and smaller than levels 3–12 on dense
  amino-acid bytes; ~93 GiB / 99.9 GB on AF3 v3.0). Decompressed via `libzstd`
  when available (`$ZAFDB_LIBZSTD`, standard paths, `$PATH` `zstd` `../lib`,
  or `/nix/store/*-zstd-*/lib`), with a pure-Zig `std.compress.zstd` fallback.
- **`base20`** (`seq.res.b20` + `seq.exc`, protein stores only): Pure-Zig fixed
  packing of 3 canonical residues (`0..19`) into 13 bits (`20^3 = 8000 < 2^13`,
  4.333 b/r), with non-canonical codes (`>= 20`, ~0.11%) stored as
  `(uvarint delta_pos, u8 code)` in `seq.exc` (~108.5 GiB / 116.8 GB on AF3
  v3.0).

### Header codec (`hdr_codec` per database in `meta.json`)

Replaces `db.<name>.hdr` and `db.<name>.hdroff` (68.1 GB on AF3 v3.0) with
block-compressed `db.<name>.hdr.zst` (~9.6 GB) and `db.<name>.hdr.idx`
(`struct { off: u64, raw_len: u32, _pad: u32 }`, `n_blocks + 1` entries,
~1 MB total; default 16,384 headers per block, level 9):

- **`zstd`**: Uncompressed block contains `[uvarint len][bytes]` per header,
  compressed as a zstd frame.
- **`mgyp`**: Auto-selected when every header in the database strictly matches
  `^MGYP[0-9]{12}( FL=[01])?$` (100% of MGnify's 623.8M headers). Encodes each
  record as zigzag delta-varint `(delta << 2) | flag` (`0`=none, `1`=`FL=0`,
  `2`=`FL=1`) inside a zstd frame (12.13 GB → 1.48 GB, 12.2%).

## Residue codes

- **Amino (`--alphabet amino`, default)**: Easel amino alphabet
  `ACDEFGHIKLMNPQRSTVWY-BJZOUX*~` (0–28). Letters are case-insensitive; `.`
  and `_` map to the gap code 20.
- **RNA (`--alphabet rna`)**: Easel `eslRNA` alphabet
  `ACGU-RYMKSWHBVDN*~` (0–17). Letters are case-insensitive; `T`/`t` map to
  `U` (3), `X`/`x` map to `N` (15), `I`/`i` map to `A` (0), and `.`/`_` map to
  the gap code 4.

Digits, spaces, tabs and CR inside sequence lines are ignored, as in Easel's
FASTA reader. Any other byte, and a carriage return in a header, is an error.

## Identity of sequences

Two records share a unique id when their digitized sequences are equal. The
builder compares two independent 64-bit XXH3 hashes (the second seeded with
the length) and does not compare residues, so a false merge requires a
128-bit collision.
