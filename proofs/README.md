# zafdb Lean 4 Formal Proofs

Pure Lean 4 (`v4.36.0`, no Mathlib dependency) proofs verifying core algebraic
invariants of `zafdb`:

- `ZafdbProofs/Base20Codec.lean`: `base20` triple packing (`20^3 = 8000 < 2^13`),
  exact encode/decode roundtrip, and packed byte length coverage.
- `ZafdbProofs/HillisSteeleDD.lean`: Counterexamples showing raw signed 16-bit
  saturating addition (`+|`) violates `neg_inf` absorption and associativity
  (`addSat16_not_absorbing`, `addSat16_not_assoc`), proof that `addSat16` equals
  `addInf16` when `b ≤ 0 ∧ b ≠ negInf` (`addSat16_eq_addInf16_of_nonpos_ne`,
  justifying the zero-overhead `!has_forbidden_dd` fast path in
  `src/viterbi.zig`), underflow counterexample
  (`addInf16_underflow_counterexample`), and proof that the fused 8-lane
  Hillis-Steele update equals the sequential `D->D` recurrence across all 8
  lanes under `NoBlockUnderflow`.
- `ZafdbProofs/SsvWindowEquiv.lean`: 8-bit saturating SSV monotonicity, the
  `M - 1` diagonal horizon property, overlapping segment equivalence,
  `rnaComplement` involution, and short-sequence / single-hit window bypass
  soundness.

## Build

```sh
cd proofs && lake build
```
