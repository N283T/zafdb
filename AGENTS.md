# zafdb — Merged binary protein database and 8-bit MSV prefilter for AlphaFold 3 (follows HMMER 3.4 / AlphaFold 3 DataPipeline)

## Checks

- `zig fmt --check build.zig build.zig.zon src/*.zig`
- `zig build test` — unit tests plus CPU/Metal GPU end-to-end pass-set equivalence
- `zig build -Doptimize=ReleaseFast`
- `zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast` — non-macOS portability check
- `python3 -I tools/test_af3_search.py -v` — end-to-end byte-identity against full `jackhmmer`, A3M assembly, and `pdb_seqres` template search
- Full-store roundtrip check: `zafdb dump STORE NAME | python3 -I tools/verify_roundtrip.py SOURCE.fasta`

## Reference & data

- Oracle tools: HMMER 3.4 (`hmmbuild`, `jackhmmer`, `hmmsearch`)
- AF3 v3.0 sequence databases (read-only, managed by `~/datasets`): `$HOME/pdb/af3/v3.0/`
- Default built store path: `$HOME/pdb/af3/v3.0/zafdb/`

## Invariants

- Protein chains only; `jackhmmer -N 1` scores each target independently, so scanning unique sequences once and restoring `-Z <original records>` reproduces full `jackhmmer` `hits.sto` and non-comment `hits.tbl` rows byte-for-byte.
- `tools/af3_search.py` omits `--domZ` by default so outputs stay byte-identical to unsharded `jackhmmer`; pass `--dom-z` only when matching AF3 sharded `--domZ` behavior.
- CPU and Metal GPU MSV kernels must produce identical `.pass` sets (same 8-bit saturating third-bit arithmetic, base 190, CPU-precomputed per-length `tjb` and `minPassingXj`).
- `zafdb extract` must emit candidate records in source file order with their original headers.
- On-disk binary layout is specified in `docs/format.md`.

## Gotchas

- `hmmbuild --singlemx` ignores `-n` and names the model after the input record header; `tools/af3_search.py` writes `model.fasta` with `><label>` so `.pass` files do not collide.
- On macOS with on-access scanners (e.g., Microsoft Defender), pass `--passive-io` (`IOPOL_PASSIVE`) so large reads do not throttle the scanner that `open()` waits on.
- The macOS window server watchdog can abort long Metal command buffers ("Impacting Interactivity"); `gpu_scan.zig` splits work into ~4×10^9-cell command buffers and retries aborted chunks.

## Do not

- Do not modify files under `$HOME/pdb/` directly; manage raw datasets via `~/datasets`.
