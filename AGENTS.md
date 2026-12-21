# zafdb — Merged binary protein and RNA databases and 8-bit MSV/SSV prefilter for AlphaFold 3 (follows HMMER 3.4 / AlphaFold 3 DataPipeline)

## Checks

- `zig fmt --check build.zig build.zig.zon src/*.zig`
- `zig build test` — unit tests plus CPU/Metal GPU end-to-end pass-set equivalence (protein and RNA)
- `zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast` — non-macOS portability check
- `zig build -Doptimize=ReleaseFast` — run after the cross-build before Python E2E tests
- `python3 -I tools/test_af3_search.py -v` — end-to-end byte-identity against full `jackhmmer`, `nhmmer --rna`, A3M assembly, `pdb_seqres` template search, and `tools/af3_json.py`
- `cd proofs && lake build` — pure Lean 4 (`v4.36.0`, no Mathlib) formal proofs (`Base20Codec`, `HillisSteeleDD`, `SsvWindowEquiv`)
- Full-store roundtrip check: `zafdb dump STORE NAME | python3 -I tools/verify_roundtrip.py SOURCE.fasta [--alphabet amino|rna]`

## Reference & data

- Oracle tools: HMMER 3.4 (`hmmbuild`, `jackhmmer`, `hmmsearch`, `nhmmer`, `hmmalign`)
- AF3 v3.0 sequence databases (read-only, managed by `~/datasets`): `$HOME/pdb/af3/v3.0/`
- Default built stores: `$HOME/pdb/af3/v3.0/zafdb/` (protein v1, 106 GiB), `$HOME/pdb/af3/v3.0/zafdb-rna/` (RNA v1, 24 GiB)

## Invariants

- Protein: `jackhmmer -N 1` scores each target independently, so scanning unique sequences once and restoring `-Z <original records>` reproduces full `jackhmmer` `hits.sto` and non-comment `hits.tbl` rows byte-for-byte.
- RNA: `nhmmer --rna` expects `-Z <total_residues / 1e6>` (single-strand megabases; `nhmmer` doubles it internally when searching both strands) and `--F3 0.02` for queries `< 50 nt` (`0.00001` otherwise). Reproduces `nhmmer` `hits.sto` and non-comment `hits.tbl` rows byte-for-byte.
- `tools/af3_search.py` omits `--domZ` by default so outputs stay byte-identical to unsharded `jackhmmer`; pass `--dom-z` only when matching AF3 sharded `--domZ` behavior.
- CPU and Metal GPU MSV/SSV (+ RNA Stage 2 Viterbi) kernels must produce identical `.pass` sets (same 8-bit saturating third-bit arithmetic, base 190, CPU-precomputed per-length `tjb`/`minPassingXj` for protein, `ssvXb`/`ssvMinXe` and deterministic `passSsvWindows` for RNA).
- `zafdb extract` must emit candidate records in source file order with their original headers.
- On-disk binary layout is specified in `docs/format.md`.

## Gotchas

- `hmmbuild --singlemx` ignores `-n` and names the model after the input record header; `tools/af3_search.py` writes `model.fasta` with `><label>` so `.pass` files do not collide.
- `hmmalign` rejects `-` and `.` characters; `tools/af3_search.py` strips gaps before aligning RNA hits to the query profile.
- On macOS with on-access scanners (e.g., Microsoft Defender), pass `--passive-io` (`IOPOL_PASSIVE`) so large reads do not throttle the scanner that `open()` waits on.
- The macOS window server watchdog can abort long Metal command buffers ("Impacting Interactivity"); `gpu_scan.zig` splits work into ~4×10^9-cell command buffers (and uniform 4 KiB overlapping segments on grouped `W = 4/8` kernels for RNA, emitting atomic `first_hit` strand coordinates) and retries aborted chunks.
- `src/zstd.zig` auto-discovers `libzstd` via `$ZAFDB_LIBZSTD`, standard library paths, `$PATH` `zstd` (`realpath` → `../lib`), and `/nix/store/*-zstd-*/lib` (skipping `.drv`), falling back to Zig's pure `std.compress.zstd` for decompression.
- `src/viterbi.zig` uses `addInf`/`addDdV` to absorb `neg_inf` (`-32768`) in `D->D` transitions when forbidden `*` transitions exist, with a zero-overhead `!has_forbidden_dd` fast path proven equivalent in `proofs/ZafdbProofs/HillisSteeleDD.lean`.
- System `/usr/bin/python3` on macOS is 3.9; keep `tools/*.py` Python 3.9-compatible (`from __future__ import annotations`, avoid `zip(..., strict=True)`).

## Do not

- Do not modify files under `$HOME/pdb/` directly; manage raw datasets via `~/datasets`.
