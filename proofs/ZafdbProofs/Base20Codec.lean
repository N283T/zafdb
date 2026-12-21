/-!
Formal verification of the `base20` triple codec used in `zafdb v1` (`src/codec.zig`).
Three canonical amino acid codes (0..19) are packed into 13 bits (`20^3 = 8000 < 8192`).
-/

namespace ZafdbProofs.Base20Codec

/-- Pack three canonical residue codes into a single integer (`src/codec.zig:89`). -/
def packTriple (a b c : Nat) : Nat :=
  a + b * 20 + c * 400

/-- Unpack a triple integer back into three residue codes (`src/codec.zig:104-108`). -/
def unpackTriple (v : Nat) : Nat × Nat × Nat :=
  (v % 20, (v / 20) % 20, v / 400)

/-- Exact packed byte length for `rawLen` residues (`src/codec.zig:52-56`). -/
def base20PackedBytes (rawLen : Nat) : Nat :=
  let triples := (rawLen + 2) / 3
  let totalBits := triples * 13
  (totalBits + 7) / 8

theorem packTriple_lt_8000 {a b c : Nat} (ha : a < 20) (hb : b < 20) (hc : c < 20) :
    packTriple a b c < 8000 := by
  unfold packTriple
  omega

theorem packTriple_fits_13bits {a b c : Nat} (ha : a < 20) (hb : b < 20) (hc : c < 20) :
    packTriple a b c < 2 ^ 13 := by
  have h := packTriple_lt_8000 ha hb hc
  omega

theorem unpack_packTriple {a b c : Nat} (ha : a < 20) (hb : b < 20) (_hc : c < 20) :
    unpackTriple (packTriple a b c) = (a, b, c) := by
  unfold unpackTriple packTriple
  simp only [Prod.mk.injEq]
  omega

theorem pack_unpackTriple {v : Nat} (hv : v < 8000) :
    let (a, b, c) := unpackTriple v
    a < 20 ∧ b < 20 ∧ c < 20 ∧ packTriple a b c = v := by
  unfold unpackTriple packTriple
  omega

theorem base20PackedBytes_covers_bits (rawLen : Nat) :
    base20PackedBytes rawLen * 8 ≥ ((rawLen + 2) / 3) * 13 := by
  dsimp only [base20PackedBytes]
  omega

theorem base20Triples_cover_len (rawLen : Nat) :
    ((rawLen + 2) / 3) * 3 ≥ rawLen := by
  omega

end ZafdbProofs.Base20Codec
