# zafdb on-disk format (version 0)

A zafdb directory holds several protein FASTA databases merged into one store
of unique sequences. Every array file is raw little-endian with no header, so
it can be memory-mapped and indexed directly. `meta.json` records the format
version, the source files and the counts needed to interpret the arrays.

## Why one merged store

AF3 runs `jackhmmer -N 1` (a single, non-iterative search) against each
database. With one iteration a target's score depends only on its own
sequence, and the filter thresholds (`--F1/--F2/--F3`) are P-values, so they
do not depend on database size either. Only E-values depend on the database,
through the number of target sequences `Z`. A single scan over the unique
sequences can therefore produce the per-database results, provided the
per-database record counts and the record-to-sequence mapping are kept.
`seq.mask` says which databases contain a sequence; `db.<name>.ids` keeps
every original record, including duplicates within one database.

## Files

| File | Element | Count | Meaning |
|---|---|---|---|
| `seq.res` | `u8` | total unique residues | Digitized residues of all unique sequences, concatenated |
| `seq.off` | `u64` | `n_unique + 1` | Start offset of unique sequence `i` in `seq.res`; entry `n_unique` is the total length |
| `seq.mask` | `u8` | `n_unique` | Bit `k` is set when database `k` (order in `meta.json`) contains the sequence |
| `db.<name>.ids` | `u32` | `n_records` | Unique sequence id of each record, in source file order |
| `db.<name>.hdr` | bytes | — | Header lines without the leading `>` and newline, concatenated |
| `db.<name>.hdroff` | `u64` | `n_records + 1` | Start offset of each header in `db.<name>.hdr` |

## Residue codes

Codes follow the Easel amino alphabet `ACDEFGHIKLMNPQRSTVWY-BJZOUX*~`
(0–28). Letters are case-insensitive; `.` and `_` map to the gap code 20.
Digits, spaces and tabs inside sequence lines are ignored, as in Easel's
FASTA reader. Any other byte, and a carriage return in a header, is an error.

## Identity of sequences

Two records share a unique id when their digitized sequences are equal. The
builder compares two independent 64-bit XXH3 hashes (the second seeded with
the length) and does not compare residues, so a false merge requires a
128-bit collision.
