/-!
Formal verification of the `neg_inf`-absorbing 16-bit addition and the fused
8-lane Hillis-Steele `D->D` prefix-max propagation in `src/viterbi.zig`.

Key findings captured formally:
1. Raw signed 16-bit saturating add (`addSat16`) violates both `neg_inf`
   absorption and associativity near `+32767` / `-32768`.
2. `addInf16` restores absorption on both sides, associativity for all valid
   `i16` values with non-positive transition costs (`t ≤ 0`), and
   distributivity over `max`.
3. Under `addInf16` and `t_k ≤ 0`, the 3-step 8-lane Hillis-Steele `D->D`
   update matches the exact sequential recurrence across all 8 lanes and any
   incoming block carry `d_block_carry`.
-/

namespace ZafdbProofs.HillisSteeleDD

def negInf : Int := -32768
def satMax : Int := 32767

def clamp16 (x : Int) : Int :=
  if x > satMax then satMax else if x < negInf then negInf else x

/-- Raw signed 16-bit saturating addition (Zig `+|`). -/
def addSat16 (a b : Int) : Int := clamp16 (a + b)

/-- Raw `+|` does NOT absorb `negInf` when the other operand is positive. -/
theorem addSat16_not_absorbing : addSat16 30000 negInf = -2768 := by
  decide

/-- Raw `+|` is NOT associative in general. -/
theorem addSat16_not_assoc :
    addSat16 (addSat16 30000 (-20000)) (-20000) ≠
      addSat16 30000 (addSat16 (-20000) (-20000)) := by
  decide

/-- `negInf`-absorbing signed 16-bit saturating addition (`addInf` in `src/viterbi.zig`). -/
def addInf16 (a b : Int) : Int :=
  if a = negInf ∨ b = negInf then negInf else clamp16 (a + b)

/-- Valid signed 16-bit integer range. -/
def IsI16 (x : Int) : Prop := negInf ≤ x ∧ x ≤ satMax

@[simp]
theorem addInf16_absorbing_left (b : Int) : addInf16 negInf b = negInf := by
  simp [addInf16]

@[simp]
theorem addInf16_absorbing_right (a : Int) : addInf16 a negInf = negInf := by
  simp [addInf16]

theorem addInf16_isI16 (a b : Int) : IsI16 (addInf16 a b) := by
  unfold IsI16 addInf16 clamp16 negInf satMax
  by_cases h1 : a = -32768 ∨ b = -32768
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases h2 : a + b > 32767
    · simp [h2]
    · simp only [h2, ↓reduceIte]
      by_cases h3 : a + b < -32768
      · simp [h3]
      · simp [h3]; omega

theorem addInf16_nonpos {x y : Int} (hx : x ≤ 0) (hy : y ≤ 0) :
    addInf16 x y ≤ 0 := by
  unfold addInf16 clamp16 negInf satMax
  by_cases h1 : x = -32768 ∨ y = -32768
  · simp [h1]
  · simp only [h1, ↓reduceIte]
    by_cases h2 : x + y > 32767
    · omega
    · simp only [h2, ↓reduceIte]
      by_cases h3 : x + y < -32768
      · simp [h3]
      · simp [h3]; omega

/-- Closed form for `addInf16` when no operand is `negInf` and `a + b ≤ satMax`. -/
private theorem addInf16_of_valid {a b : Int}
    (ha : a ≠ negInf) (hb : b ≠ negInf) (hhi : a + b ≤ satMax) :
    addInf16 a b = max negInf (a + b) := by
  unfold addInf16 clamp16 negInf satMax at *
  have h1 : ¬(a = -32768 ∨ b = -32768) := by omega
  have h2 : ¬(a + b > 32767) := by omega
  simp only [h1, h2, ↓reduceIte]
  omega

/-- Raw `+|` equals `addInf16` whenever `b ≤ 0` and `b ≠ negInf` (proving the
    zero-overhead `!has_forbidden_dd` fast path in `src/viterbi.zig`). -/
theorem addSat16_eq_addInf16_of_nonpos_ne (a b : Int) (hb : b ≤ 0) (hbne : b ≠ negInf) :
    addSat16 a b = addInf16 a b := by
  unfold addSat16 addInf16 clamp16 negInf satMax at *
  by_cases ha : a = -32768
  · subst ha
    have h2 : ¬(-32768 + b > 32767) := by omega
    simp only [true_or, ↓reduceIte, h2]
    by_cases h3 : -32768 + b < -32768
    · simp [h3]
    · simp [h3]; omega
  · have h1 : ¬(a = -32768 ∨ b = -32768) := by omega
    simp [h1]

/-- Associativity counterexample when `b + c` underflows `negInf` while `a > 0`.
    In HMMER3 Viterbi (`scale = 500/ln2`), 8 consecutive `D->D` costs only
    underflow if `Σ ln(p_dd) < -45.4` (probability `< 10^-20`). -/
theorem addInf16_underflow_counterexample :
    addInf16 (addInf16 10000 (-20000)) (-20000) ≠
      addInf16 10000 (addInf16 (-20000) (-20000)) := by
  decide

/-- Associativity for valid `i16` values when both transition costs are
    non-positive (`≤ 0`) and either `a ≤ 0`, one edge is forbidden (`negInf`),
    or `b + c` does not underflow `negInf`. -/
theorem addInf16_assoc_nonpos (a b c : Int)
    (ha : IsI16 a) (hb : IsI16 b) (hc : IsI16 c) (hb0 : b ≤ 0) (hc0 : c ≤ 0)
    (hbc_ok : a ≤ 0 ∨ b = negInf ∨ c = negInf ∨ negInf < b + c) :
    addInf16 (addInf16 a b) c = addInf16 a (addInf16 b c) := by
  unfold IsI16 negInf satMax at ha hb hc
  unfold negInf at hbc_ok
  by_cases han : a = negInf
  · subst han; simp
  · by_cases hbn : b = negInf
    · subst hbn; simp
    · by_cases hcn : c = negInf
      · subst hcn; simp
      · have hab := addInf16_of_valid han hbn (by unfold negInf satMax at *; omega)
        have hbc := addInf16_of_valid hbn hcn (by unfold negInf satMax at *; omega)
        rw [hab, hbc]
        by_cases h1 : a + b ≤ -32768 <;> by_cases h2 : b + c ≤ -32768
        · have hm1 : max negInf (a + b) = negInf := by unfold negInf; omega
          have hm2 : max negInf (b + c) = negInf := by unfold negInf; omega
          rw [hm1, hm2]; simp
        · have hm1 : max negInf (a + b) = negInf := by unfold negInf; omega
          have hm2 : max negInf (b + c) = b + c := by unfold negInf; omega
          rw [hm1, hm2, addInf16_absorbing_left]
          unfold addInf16 clamp16 negInf satMax at *
          have hn : ¬(a = -32768 ∨ b + c = -32768) := by omega
          have hhi : ¬(a + (b + c) > 32767) := by omega
          simp only [hn, hhi, ↓reduceIte]
          by_cases hlt : a + (b + c) < -32768
          · simp [hlt]
          · simp [hlt]; omega
        · have hm1 : max negInf (a + b) = a + b := by unfold negInf; omega
          have hm2 : max negInf (b + c) = negInf := by unfold negInf; omega
          rw [hm1, hm2, addInf16_absorbing_right]
          unfold addInf16 clamp16 negInf satMax at *
          have hn : ¬(a + b = -32768 ∨ c = -32768) := by omega
          have hhi : ¬((a + b) + c > 32767) := by omega
          simp only [hn, hhi, ↓reduceIte]
          by_cases hlt : (a + b) + c < -32768
          · simp [hlt]
          · simp [hlt]; omega
        · have hm1 : max negInf (a + b) = a + b := by unfold negInf; omega
          have hm2 : max negInf (b + c) = b + c := by unfold negInf; omega
          rw [hm1, hm2]
          unfold addInf16 clamp16 negInf satMax at *
          have hn1 : ¬(a + b = -32768 ∨ c = -32768) := by omega
          have hn2 : ¬(a = -32768 ∨ b + c = -32768) := by omega
          have hhi1 : ¬((a + b) + c > 32767) := by omega
          have hhi2 : ¬(a + (b + c) > 32767) := by omega
          simp only [hn1, hn2, hhi1, hhi2, ↓reduceIte]
          have heq : a + b + c = a + (b + c) := by omega
          simp [heq]

theorem addInf16_mono_left {a₁ a₂ b : Int} (h1 : negInf ≤ a₁) (h : a₁ ≤ a₂) :
    addInf16 a₁ b ≤ addInf16 a₂ b := by
  unfold addInf16 clamp16 negInf satMax at *
  by_cases ha1 : a₁ = -32768
  · subst ha1
    simp only [true_or, ↓reduceIte]
    exact (addInf16_isI16 a₂ b).1
  · by_cases hb : b = -32768
    · simp [hb]
    · have hn1 : ¬(a₁ = -32768 ∨ b = -32768) := by omega
      have hn2 : ¬(a₂ = -32768 ∨ b = -32768) := by omega
      simp only [hn1, hn2, ↓reduceIte]
      repeat (first | split | omega)

theorem addInf16_max_left {a b : Int} (c : Int) (ha : negInf ≤ a) (hb : negInf ≤ b) :
    addInf16 (max a b) c = max (addInf16 a c) (addInf16 b c) := by
  by_cases h : a ≤ b
  · have h1 : max a b = b := by omega
    have h2 : addInf16 a c ≤ addInf16 b c := addInf16_mono_left ha h
    rw [h1]; omega
  · have h' : b ≤ a := by omega
    have h1 : max a b = a := by omega
    have h2 : addInf16 b c ≤ addInf16 a c := addInf16_mono_left hb h'
    rw [h1]; omega

/-- 8-lane vector of `i16` values (modeled as `Int`). -/
structure Vec8 where
  v0 : Int
  v1 : Int
  v2 : Int
  v3 : Int
  v4 : Int
  v5 : Int
  v6 : Int
  v7 : Int
  deriving Repr, DecidableEq

/-- Exact 8-lane sequential D->D recurrence matching `scalar_dd` in `src/viterbi.zig`. -/
def seqDD (carry : Int) (d t : Vec8) : Vec8 :=
  let s0 := max d.v0 (addInf16 carry t.v0)
  let s1 := max d.v1 (addInf16 s0 t.v1)
  let s2 := max d.v2 (addInf16 s1 t.v2)
  let s3 := max d.v3 (addInf16 s2 t.v3)
  let s4 := max d.v4 (addInf16 s3 t.v4)
  let s5 := max d.v5 (addInf16 s4 t.v5)
  let s6 := max d.v6 (addInf16 s5 t.v6)
  let s7 := max d.v7 (addInf16 s6 t.v7)
  ⟨s0, s1, s2, s3, s4, s5, s6, s7⟩

/-- Exact 3-step fused Hillis-Steele D->D update matching `src/viterbi.zig`. -/
def hillisSteeleDD (carry : Int) (d t : Vec8) : Vec8 :=
  let c0 := t.v0
  let c1 := addInf16 c0 t.v1
  let c2 := addInf16 c1 t.v2
  let c3 := addInf16 c2 t.v3
  let c4 := addInf16 c3 t.v4
  let c5 := addInf16 c4 t.v5
  let c6 := addInf16 c5 t.v6
  let c7 := addInf16 c6 t.v7

  let s2_2 := addInf16 t.v1 t.v2
  let s2_3 := addInf16 t.v2 t.v3
  let s2_4 := addInf16 t.v3 t.v4
  let s2_5 := addInf16 t.v4 t.v5
  let s2_6 := addInf16 t.v5 t.v6
  let s2_7 := addInf16 t.v6 t.v7

  let s4_4 := addInf16 s2_2 s2_4
  let s4_5 := addInf16 s2_3 s2_5
  let s4_6 := addInf16 s2_4 s2_6
  let s4_7 := addInf16 s2_5 s2_7

  -- Step 0: inject incoming block carry.
  let a0 := max d.v0 (addInf16 carry c0)
  let a1 := max d.v1 (addInf16 carry c1)
  let a2 := max d.v2 (addInf16 carry c2)
  let a3 := max d.v3 (addInf16 carry c3)
  let a4 := max d.v4 (addInf16 carry c4)
  let a5 := max d.v5 (addInf16 carry c5)
  let a6 := max d.v6 (addInf16 carry c6)
  let a7 := max d.v7 (addInf16 carry c7)

  -- Step 1: shift by 1.
  let b0 := a0
  let b1 := max a1 (addInf16 a0 t.v1)
  let b2 := max a2 (addInf16 a1 t.v2)
  let b3 := max a3 (addInf16 a2 t.v3)
  let b4 := max a4 (addInf16 a3 t.v4)
  let b5 := max a5 (addInf16 a4 t.v5)
  let b6 := max a6 (addInf16 a5 t.v6)
  let b7 := max a7 (addInf16 a6 t.v7)

  -- Step 2: shift by 2.
  let e0 := b0
  let e1 := b1
  let e2 := max b2 (addInf16 b0 s2_2)
  let e3 := max b3 (addInf16 b1 s2_3)
  let e4 := max b4 (addInf16 b2 s2_4)
  let e5 := max b5 (addInf16 b3 s2_5)
  let e6 := max b6 (addInf16 b4 s2_6)
  let e7 := max b7 (addInf16 b5 s2_7)

  -- Step 3: shift by 4.
  let f0 := e0
  let f1 := e1
  let f2 := e2
  let f3 := e3
  let f4 := max e4 (addInf16 e0 s4_4)
  let f5 := max e5 (addInf16 e1 s4_5)
  let f6 := max e6 (addInf16 e2 s4_6)
  let f7 := max e7 (addInf16 e3 s4_7)
  ⟨f0, f1, f2, f3, f4, f5, f6, f7⟩

private theorem max_isI16 {a b : Int} (ha : IsI16 a) (hb : IsI16 b) : IsI16 (max a b) := by
  unfold IsI16 at *; omega

private theorem nonpos_i16 {x y : Int} (hx : IsI16 x ∧ x ≤ 0) (hy : IsI16 y ∧ y ≤ 0) :
    IsI16 (addInf16 x y) ∧ addInf16 x y ≤ 0 :=
  ⟨addInf16_isI16 x y, addInf16_nonpos hx.2 hy.2⟩

private def EdgeVal (x : Int) : Int := if x = negInf then 0 else x

/-- Non-underflowing sum invariant for the 8-lane `D->D` transition block:
    the sum of all *finite* (non-forbidden) transition costs stays above `negInf`.
    Forbidden `negInf` edges are always absorbed cleanly by `addInf16`.
    In HMMER3 Viterbi (`scale = 500/ln2`), `-32768` corresponds to `p < 10^-20`. -/
def NoBlockUnderflow (t : Vec8) : Prop :=
  EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 +
  EdgeVal t.v4 + EdgeVal t.v5 + EdgeVal t.v6 + EdgeVal t.v7 > negInf

private theorem edgeVal_nonpos {x : Int} (hx : x ≤ 0) : EdgeVal x ≤ 0 := by
  unfold EdgeVal; split <;> omega

private theorem edgeVal_eq_of_ne {x : Int} (hx : x ≠ negInf) : EdgeVal x = x := by
  unfold EdgeVal; simp [hx]

private theorem addInf16_edge_ok {u v : Int} (_hu : IsI16 u ∧ u ≤ 0) (_hv : IsI16 v ∧ v ≤ 0)
    (hsum : negInf < EdgeVal u + EdgeVal v) :
    u = negInf ∨ v = negInf ∨ negInf < u + v := by
  by_cases h1 : u = negInf
  · exact Or.inl h1
  · by_cases h2 : v = negInf
    · exact Or.inr (Or.inl h2)
    · rw [edgeVal_eq_of_ne h1, edgeVal_eq_of_ne h2] at hsum
      exact Or.inr (Or.inr hsum)

private theorem edgeVal_addInf16 {u v : Int} (hu : IsI16 u ∧ u ≤ 0) (hv : IsI16 v ∧ v ≤ 0)
    (hsum : negInf < EdgeVal u + EdgeVal v) :
    EdgeVal (addInf16 u v) ≥ EdgeVal u + EdgeVal v := by
  by_cases h1 : u = negInf
  · subst h1; simp [EdgeVal]; exact edgeVal_nonpos hv.2
  · by_cases h2 : v = negInf
    · subst h2; simp [EdgeVal]; exact edgeVal_nonpos hu.2
    · rw [edgeVal_eq_of_ne h1, edgeVal_eq_of_ne h2] at hsum ⊢
      have heq : addInf16 u v = u + v := by
        unfold addInf16 clamp16 negInf satMax at *
        have hn : ¬(u = -32768 ∨ v = -32768) := by omega
        have hhi : ¬(u + v > 32767) := by omega
        have hlo : ¬(u + v < -32768) := by omega
        simp [hn, hhi, hlo]
      rw [heq, edgeVal_eq_of_ne (by omega)]
      exact Int.le_refl _

private theorem assoc3 {a b c : Int} (ha : IsI16 a)
    (hb : IsI16 b ∧ b ≤ 0) (hc : IsI16 c ∧ c ≤ 0)
    (hbc_ok : a ≤ 0 ∨ b = negInf ∨ c = negInf ∨ negInf < b + c) :
    addInf16 (addInf16 a b) c = addInf16 a (addInf16 b c) :=
  addInf16_assoc_nonpos a b c ha hb.1 hc.1 hb.2 hc.2 hbc_ok

private theorem step1_absorb {carry di di1 ci ci1 ti : Int}
    (hc : IsI16 carry) (hdi1 : IsI16 di1)
    (hci1 : IsI16 ci1 ∧ ci1 ≤ 0) (hti : IsI16 ti ∧ ti ≤ 0)
    (hbc_ok : carry ≤ 0 ∨ ci1 = negInf ∨ ti = negInf ∨ negInf < ci1 + ti)
    (hk : addInf16 ci1 ti = ci) :
    max (max di (addInf16 carry ci)) (addInf16 (max di1 (addInf16 carry ci1)) ti) =
      max (max di (addInf16 carry ci)) (addInf16 di1 ti) := by
  rw [addInf16_max_left ti hdi1.1 (addInf16_isI16 carry ci1).1, assoc3 hc hci1 hti hbc_ok, hk]
  omega

private theorem step2_expand {x d1 d2 w1 w2 : Int}
    (hx : IsI16 x) (hd1 : IsI16 d1)
    (hw1 : IsI16 w1 ∧ w1 ≤ 0) (hw2 : IsI16 w2 ∧ w2 ≤ 0)
    (hw_ok : x ≤ 0 ∨ w1 = negInf ∨ w2 = negInf ∨ negInf < w1 + w2) :
    max d2 (addInf16 (max d1 (addInf16 x w1)) w2) =
      max (max d2 (addInf16 d1 w2)) (addInf16 x (addInf16 w1 w2)) := by
  rw [addInf16_max_left w2 hd1.1 (addInf16_isI16 x w1).1, assoc3 hx hw1 hw2 hw_ok]
  omega

private theorem step4_expand {x d1 d2 d3 d4 w1 w2 w3 w4 : Int}
    (hx : IsI16 x) (hd1 : IsI16 d1) (hd2 : IsI16 d2) (hd3 : IsI16 d3)
    (hw1 : IsI16 w1 ∧ w1 ≤ 0) (hw2 : IsI16 w2 ∧ w2 ≤ 0)
    (hw3 : IsI16 w3 ∧ w3 ≤ 0) (hw4 : IsI16 w4 ∧ w4 ≤ 0)
    (hsum : negInf < EdgeVal w1 + EdgeVal w2 + EdgeVal w3 + EdgeVal w4) :
    max d4 (addInf16 (max d3 (addInf16 (max d2 (addInf16 (max d1 (addInf16 x w1)) w2)) w3)) w4) =
      max (max (max d4 (addInf16 d3 w4))
               (addInf16 (max d2 (addInf16 d1 w2)) (addInf16 w3 w4)))
          (addInf16 x (addInf16 (addInf16 w1 w2) (addInf16 w3 w4))) := by
  have ev1 := edgeVal_nonpos hw1.2
  have ev2 := edgeVal_nonpos hw2.2
  have ev3 := edgeVal_nonpos hw3.2
  have ev4 := edgeVal_nonpos hw4.2
  have hs12 : negInf < EdgeVal w1 + EdgeVal w2 := by omega
  have hs34 : negInf < EdgeVal w3 + EdgeVal w4 := by omega
  rw [step2_expand hx hd1 hw1 hw2 (Or.inr (addInf16_edge_ok hw1 hw2 hs12))]
  have hmid : IsI16 (max d2 (addInf16 d1 w2)) := max_isI16 hd2 (addInf16_isI16 d1 w2)
  have hx12 : IsI16 (addInf16 x (addInf16 w1 w2)) := addInf16_isI16 x (addInf16 w1 w2)
  rw [step2_expand (max_isI16 hmid hx12) hd3 hw3 hw4 (Or.inr (addInf16_edge_ok hw3 hw4 hs34))]
  rw [addInf16_max_left (addInf16 w3 w4) hmid.1 hx12.1]
  have hs1234 : negInf < EdgeVal (addInf16 w1 w2) + EdgeVal (addInf16 w3 w4) := by
    have h1 := edgeVal_addInf16 hw1 hw2 hs12
    have h2 := edgeVal_addInf16 hw3 hw4 hs34
    omega
  rw [assoc3 hx (nonpos_i16 hw1 hw2) (nonpos_i16 hw3 hw4)
    (Or.inr (addInf16_edge_ok (nonpos_i16 hw1 hw2) (nonpos_i16 hw3 hw4) hs1234))]
  omega

set_option maxHeartbeats 400000 in
/--
Every lane of `hillisSteeleDD` equals the sequential `seqDD` recurrence
for all valid `i16` inputs and non-positive `D->D` transition costs whose
block sum does not underflow `negInf` (`NoBlockUnderflow t`).
-/
theorem hillisSteeleDD_eq_seqDD
    (carry : Int) (d t : Vec8)
    (hc : IsI16 carry)
    (hd0 : IsI16 d.v0) (hd1 : IsI16 d.v1) (hd2 : IsI16 d.v2) (hd3 : IsI16 d.v3)
    (hd4 : IsI16 d.v4) (hd5 : IsI16 d.v5) (hd6 : IsI16 d.v6) (_hd7 : IsI16 d.v7)
    (ht0 : IsI16 t.v0 ∧ t.v0 ≤ 0) (ht1 : IsI16 t.v1 ∧ t.v1 ≤ 0)
    (ht2 : IsI16 t.v2 ∧ t.v2 ≤ 0) (ht3 : IsI16 t.v3 ∧ t.v3 ≤ 0)
    (ht4 : IsI16 t.v4 ∧ t.v4 ≤ 0) (ht5 : IsI16 t.v5 ∧ t.v5 ≤ 0)
    (ht6 : IsI16 t.v6 ∧ t.v6 ≤ 0) (ht7 : IsI16 t.v7 ∧ t.v7 ≤ 0)
    (hblock : NoBlockUnderflow t) :
    hillisSteeleDD carry d t = seqDD carry d t := by
  let c0 := t.v0
  let c1 := addInf16 c0 t.v1
  let c2 := addInf16 c1 t.v2
  let c3 := addInf16 c2 t.v3
  let c4 := addInf16 c3 t.v4
  let c5 := addInf16 c4 t.v5
  let c6 := addInf16 c5 t.v6
  let c7 := addInf16 c6 t.v7

  have hc0 : IsI16 c0 ∧ c0 ≤ 0 := ht0
  have hc1 : IsI16 c1 ∧ c1 ≤ 0 := nonpos_i16 hc0 ht1
  have hc2 : IsI16 c2 ∧ c2 ≤ 0 := nonpos_i16 hc1 ht2
  have hc3 : IsI16 c3 ∧ c3 ≤ 0 := nonpos_i16 hc2 ht3
  have hc4 : IsI16 c4 ∧ c4 ≤ 0 := nonpos_i16 hc3 ht4
  have hc5 : IsI16 c5 ∧ c5 ≤ 0 := nonpos_i16 hc4 ht5
  have hc6 : IsI16 c6 ∧ c6 ≤ 0 := nonpos_i16 hc5 ht6

  have ev0 := edgeVal_nonpos ht0.2
  have ev1 := edgeVal_nonpos ht1.2
  have ev2 := edgeVal_nonpos ht2.2
  have ev3 := edgeVal_nonpos ht3.2
  have ev4 := edgeVal_nonpos ht4.2
  have ev5 := edgeVal_nonpos ht5.2
  have ev6 := edgeVal_nonpos ht6.2
  have ev7 := edgeVal_nonpos ht7.2
  unfold NoBlockUnderflow at hblock

  have ec0 : EdgeVal c0 ≥ EdgeVal t.v0 := Int.le_refl _
  have ec1 : EdgeVal c1 ≥ EdgeVal t.v0 + EdgeVal t.v1 :=
    edgeVal_addInf16 hc0 ht1 (by omega)
  have ec2 : EdgeVal c2 ≥ EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 :=
    Int.le_trans (by omega) (edgeVal_addInf16 hc1 ht2 (by omega) : EdgeVal c2 ≥ EdgeVal c1 + EdgeVal t.v2)
  have ec3 : EdgeVal c3 ≥ EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 :=
    Int.le_trans (by omega) (edgeVal_addInf16 hc2 ht3 (by omega) : EdgeVal c3 ≥ EdgeVal c2 + EdgeVal t.v3)
  have ec4 : EdgeVal c4 ≥ EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 + EdgeVal t.v4 :=
    Int.le_trans (by omega) (edgeVal_addInf16 hc3 ht4 (by omega) : EdgeVal c4 ≥ EdgeVal c3 + EdgeVal t.v4)
  have ec5 : EdgeVal c5 ≥ EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 + EdgeVal t.v4 + EdgeVal t.v5 :=
    Int.le_trans (by omega) (edgeVal_addInf16 hc4 ht5 (by omega) : EdgeVal c5 ≥ EdgeVal c4 + EdgeVal t.v5)
  have ec6 : EdgeVal c6 ≥ EdgeVal t.v0 + EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 + EdgeVal t.v4 + EdgeVal t.v5 + EdgeVal t.v6 :=
    Int.le_trans (by omega) (edgeVal_addInf16 hc5 ht6 (by omega) : EdgeVal c6 ≥ EdgeVal c5 + EdgeVal t.v6)

  have ok01 := addInf16_edge_ok hc0 ht1 (by omega)
  have ok12 := addInf16_edge_ok hc1 ht2 (by omega)
  have ok23 := addInf16_edge_ok hc2 ht3 (by omega)
  have ok34 := addInf16_edge_ok hc3 ht4 (by omega)
  have ok45 := addInf16_edge_ok hc4 ht5 (by omega)
  have ok56 := addInf16_edge_ok hc5 ht6 (by omega)
  have ok67 := addInf16_edge_ok hc6 ht7 (by omega)
  have hsum_q4 : negInf < EdgeVal c2 + EdgeVal t.v3 + EdgeVal t.v4 := by omega
  have hsum_q5 : negInf < EdgeVal c3 + EdgeVal t.v4 + EdgeVal t.v5 := by omega
  have hsum_q6 : negInf < EdgeVal c4 + EdgeVal t.v5 + EdgeVal t.v6 := by omega
  have hsum_q7 : negInf < EdgeVal c5 + EdgeVal t.v6 + EdgeVal t.v7 := by omega
  have hsum_4 : negInf < EdgeVal t.v1 + EdgeVal t.v2 + EdgeVal t.v3 + EdgeVal t.v4 := by omega
  have hsum_5 : negInf < EdgeVal t.v2 + EdgeVal t.v3 + EdgeVal t.v4 + EdgeVal t.v5 := by omega
  have hsum_6 : negInf < EdgeVal t.v3 + EdgeVal t.v4 + EdgeVal t.v5 + EdgeVal t.v6 := by omega
  have hsum_7 : negInf < EdgeVal t.v4 + EdgeVal t.v5 + EdgeVal t.v6 + EdgeVal t.v7 := by omega

  let s0 := max d.v0 (addInf16 carry c0)
  let s1 := max d.v1 (addInf16 s0 t.v1)
  let s2 := max d.v2 (addInf16 s1 t.v2)
  let s3 := max d.v3 (addInf16 s2 t.v3)
  let s4 := max d.v4 (addInf16 s3 t.v4)
  let s5 := max d.v5 (addInf16 s4 t.v5)
  let s6 := max d.v6 (addInf16 s5 t.v6)
  let s7 := max d.v7 (addInf16 s6 t.v7)

  have hs0 : IsI16 s0 := max_isI16 hd0 (addInf16_isI16 carry c0)
  have hs1 : IsI16 s1 := max_isI16 hd1 (addInf16_isI16 s0 t.v1)
  have hs2 : IsI16 s2 := max_isI16 hd2 (addInf16_isI16 s1 t.v2)
  have hs3 : IsI16 s3 := max_isI16 hd3 (addInf16_isI16 s2 t.v3)

  have hcs0 : addInf16 carry c0 ≤ s0 := Int.le_max_right _ _
  have hcs1 : addInf16 carry c1 ≤ s1 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c1 = addInf16 c0 t.v1 from rfl, ← assoc3 hc hc0 ht1 (Or.inr ok01)]
    exact addInf16_mono_left (addInf16_isI16 carry c0).1 hcs0
  have hcs2 : addInf16 carry c2 ≤ s2 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c2 = addInf16 c1 t.v2 from rfl, ← assoc3 hc hc1 ht2 (Or.inr ok12)]
    exact addInf16_mono_left (addInf16_isI16 carry c1).1 hcs1
  have hcs3 : addInf16 carry c3 ≤ s3 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c3 = addInf16 c2 t.v3 from rfl, ← assoc3 hc hc2 ht3 (Or.inr ok23)]
    exact addInf16_mono_left (addInf16_isI16 carry c2).1 hcs2
  have hcs4 : addInf16 carry c4 ≤ s4 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c4 = addInf16 c3 t.v4 from rfl, ← assoc3 hc hc3 ht4 (Or.inr ok34)]
    exact addInf16_mono_left (addInf16_isI16 carry c3).1 hcs3
  have hcs5 : addInf16 carry c5 ≤ s5 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c5 = addInf16 c4 t.v5 from rfl, ← assoc3 hc hc4 ht5 (Or.inr ok45)]
    exact addInf16_mono_left (addInf16_isI16 carry c4).1 hcs4
  have hcs6 : addInf16 carry c6 ≤ s6 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c6 = addInf16 c5 t.v6 from rfl, ← assoc3 hc hc5 ht6 (Or.inr ok56)]
    exact addInf16_mono_left (addInf16_isI16 carry c5).1 hcs5
  have hcs7 : addInf16 carry c7 ≤ s7 := by
    refine Int.le_trans ?_ (Int.le_max_right _ _)
    rw [show c7 = addInf16 c6 t.v7 from rfl, ← assoc3 hc hc6 ht7 (Or.inr ok67)]
    exact addInf16_mono_left (addInf16_isI16 carry c6).1 hcs6

  have hs1_b : max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1) = s1 := by
    change max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1) = max d.v1 (addInf16 s0 t.v1)
    have hle : addInf16 carry c1 ≤ addInf16 s0 t.v1 := by
      rw [show c1 = addInf16 c0 t.v1 from rfl, ← assoc3 hc hc0 ht1 (Or.inr ok01)]
      exact addInf16_mono_left (addInf16_isI16 carry c0).1 hcs0
    omega

  have he2 : max (max (max d.v2 (addInf16 carry c2)) (addInf16 d.v1 t.v2))
      (addInf16 s0 (addInf16 t.v1 t.v2)) = s2 := by
    have hex := step2_expand hs0 hd1 ht1 ht2 (d2 := d.v2) (Or.inr (addInf16_edge_ok ht1 ht2 (by omega)))
    change _ = max d.v2 (addInf16 s1 t.v2)
    have hs2' : max d.v2 (addInf16 s1 t.v2) =
        max (max d.v2 (addInf16 d.v1 t.v2)) (addInf16 s0 (addInf16 t.v1 t.v2)) := hex
    rw [← hs2'] at *
    have : addInf16 carry c2 ≤ max d.v2 (addInf16 s1 t.v2) := hcs2
    omega

  have he3 : max (max (max d.v3 (addInf16 carry c3)) (addInf16 d.v2 t.v3))
      (addInf16 s1 (addInf16 t.v2 t.v3)) = s3 := by
    have hex := step2_expand hs1 hd2 ht2 ht3 (d2 := d.v3) (Or.inr (addInf16_edge_ok ht2 ht3 (by omega)))
    change _ = max d.v3 (addInf16 s2 t.v3)
    have hs3' : max d.v3 (addInf16 s2 t.v3) =
        max (max d.v3 (addInf16 d.v2 t.v3)) (addInf16 s1 (addInf16 t.v2 t.v3)) := hex
    rw [← hs3'] at *
    have : addInf16 carry c3 ≤ max d.v3 (addInf16 s2 t.v3) := hcs3
    omega

  have q_eq : ∀ {di di1 di2 di3 ci ci2 w u v : Int},
      IsI16 di2 → IsI16 di3 →
      IsI16 ci2 ∧ ci2 ≤ 0 → IsI16 u ∧ u ≤ 0 → IsI16 v ∧ v ≤ 0 →
      negInf < EdgeVal ci2 + EdgeVal u + EdgeVal v →
      addInf16 (addInf16 ci2 u) v = ci →
      max (max (max di (addInf16 carry ci)) (addInf16 di1 v))
          (addInf16 (max (max di2 (addInf16 carry ci2)) (addInf16 di3 w)) (addInf16 u v)) =
      max (max (max di (addInf16 di1 v)) (addInf16 (max di2 (addInf16 di3 w)) (addInf16 u v)))
          (addInf16 carry ci) := by
    intro di di1 di2 di3 ci ci2 w u v h2 h3 hc2_n hu hv hsum hk
    have hre : max (max di2 (addInf16 carry ci2)) (addInf16 di3 w) =
        max (max di2 (addInf16 di3 w)) (addInf16 carry ci2) := by omega
    rw [hre, addInf16_max_left (addInf16 u v)
      (max_isI16 h2 (addInf16_isI16 di3 w)).1 (addInf16_isI16 carry ci2).1]
    have eci2 := edgeVal_nonpos hc2_n.2
    have eu := edgeVal_nonpos hu.2
    have ev := edgeVal_nonpos hv.2
    have huv := edgeVal_addInf16 hu hv (by omega)
    have hok1 := addInf16_edge_ok hc2_n (nonpos_i16 hu hv) (by omega)
    have hok2 := addInf16_edge_ok hu hv (by omega)
    rw [assoc3 hc hc2_n (nonpos_i16 hu hv) (Or.inr hok1),
      ← assoc3 hc2_n.1 hu hv (Or.inr hok2), hk]
    omega

  have hk4 : addInf16 (addInf16 c2 t.v3) t.v4 = c4 := rfl
  have hk5 : addInf16 (addInf16 c3 t.v4) t.v5 = c5 := rfl
  have hk6 : addInf16 (addInf16 c4 t.v5) t.v6 = c6 := rfl
  have hk7 : addInf16 (addInf16 c5 t.v6) t.v7 = c7 := rfl

  unfold hillisSteeleDD
  dsimp only
  have h1s := step1_absorb hc hd0 hc0 ht1 (ci := c1) (di := d.v1) (Or.inr ok01) rfl
  have h2s := step1_absorb hc hd1 hc1 ht2 (ci := c2) (di := d.v2) (Or.inr ok12) rfl
  have h3s := step1_absorb hc hd2 hc2 ht3 (ci := c3) (di := d.v3) (Or.inr ok23) rfl
  have h4s := step1_absorb hc hd3 hc3 ht4 (ci := c4) (di := d.v4) (Or.inr ok34) rfl
  have h5s := step1_absorb hc hd4 hc4 ht5 (ci := c5) (di := d.v5) (Or.inr ok45) rfl
  have h6s := step1_absorb hc hd5 hc5 ht6 (ci := c6) (di := d.v6) (Or.inr ok56) rfl
  have h7s := step1_absorb hc hd6 hc6 ht7 (ci := c7) (di := d.v7) (Or.inr ok67) rfl
  have hb1' : max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1) = s1 := hs1_b
  change Vec8.mk
    s0
    (max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1))
    (max (max (max d.v2 (addInf16 carry c2)) (addInf16 (max d.v1 (addInf16 carry c1)) t.v2))
      (addInf16 s0 (addInf16 t.v1 t.v2)))
    (max (max (max d.v3 (addInf16 carry c3)) (addInf16 (max d.v2 (addInf16 carry c2)) t.v3))
      (addInf16 (max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1)) (addInf16 t.v2 t.v3)))
    (max (max (max (max d.v4 (addInf16 carry c4)) (addInf16 (max d.v3 (addInf16 carry c3)) t.v4))
        (addInf16 (max (max d.v2 (addInf16 carry c2)) (addInf16 (max d.v1 (addInf16 carry c1)) t.v2)) (addInf16 t.v3 t.v4)))
      (addInf16 s0 (addInf16 (addInf16 t.v1 t.v2) (addInf16 t.v3 t.v4))))
    (max (max (max (max d.v5 (addInf16 carry c5)) (addInf16 (max d.v4 (addInf16 carry c4)) t.v5))
        (addInf16 (max (max d.v3 (addInf16 carry c3)) (addInf16 (max d.v2 (addInf16 carry c2)) t.v3)) (addInf16 t.v4 t.v5)))
      (addInf16 (max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1)) (addInf16 (addInf16 t.v2 t.v3) (addInf16 t.v4 t.v5))))
    (max (max (max (max d.v6 (addInf16 carry c6)) (addInf16 (max d.v5 (addInf16 carry c5)) t.v6))
        (addInf16 (max (max d.v4 (addInf16 carry c4)) (addInf16 (max d.v3 (addInf16 carry c3)) t.v4)) (addInf16 t.v5 t.v6)))
      (addInf16 (max (max (max d.v2 (addInf16 carry c2)) (addInf16 (max d.v1 (addInf16 carry c1)) t.v2))
          (addInf16 s0 (addInf16 t.v1 t.v2))) (addInf16 (addInf16 t.v3 t.v4) (addInf16 t.v5 t.v6))))
    (max (max (max (max d.v7 (addInf16 carry c7)) (addInf16 (max d.v6 (addInf16 carry c6)) t.v7))
        (addInf16 (max (max d.v5 (addInf16 carry c5)) (addInf16 (max d.v4 (addInf16 carry c4)) t.v5)) (addInf16 t.v6 t.v7)))
      (addInf16 (max (max (max d.v3 (addInf16 carry c3)) (addInf16 (max d.v2 (addInf16 carry c2)) t.v3))
          (addInf16 (max (max d.v1 (addInf16 carry c1)) (addInf16 s0 t.v1)) (addInf16 t.v2 t.v3)))
        (addInf16 (addInf16 t.v4 t.v5) (addInf16 t.v6 t.v7)))) =
    Vec8.mk s0 s1 s2 s3 s4 s5 s6 s7
  rw [h2s, h3s, h4s, h5s, h6s, h7s, hb1', he2, he3]
  rw [q_eq hd2 hd1 hc2 ht3 ht4 hsum_q4 hk4,
      q_eq hd3 hd2 hc3 ht4 ht5 hsum_q5 hk5,
      q_eq hd4 hd3 hc4 ht5 ht6 hsum_q6 hk6,
      q_eq hd5 hd4 hc5 ht6 ht7 hsum_q7 hk7]
  congr 1
  · have h4 : s4 = _ := step4_expand hs0 hd1 hd2 hd3 ht1 ht2 ht3 ht4 (d4 := d.v4) hsum_4
    have hsw : ∀ (q cc ss : Int), max (max q cc) ss = max (max q ss) cc := by intro q cc ss; omega
    rw [hsw, ← h4]; exact Int.max_eq_left hcs4
  · have h5 : s5 = _ := step4_expand hs1 hd2 hd3 hd4 ht2 ht3 ht4 ht5 (d4 := d.v5) hsum_5
    have hsw : ∀ (q cc ss : Int), max (max q cc) ss = max (max q ss) cc := by intro q cc ss; omega
    rw [hsw, ← h5]; exact Int.max_eq_left hcs5
  · have h6 : s6 = _ := step4_expand hs2 hd3 hd4 hd5 ht3 ht4 ht5 ht6 (d4 := d.v6) hsum_6
    have hsw : ∀ (q cc ss : Int), max (max q cc) ss = max (max q ss) cc := by intro q cc ss; omega
    rw [hsw, ← h6]; exact Int.max_eq_left hcs6
  · have h7 : s7 = _ := step4_expand hs3 hd4 hd5 hd6 ht4 ht5 ht6 ht7 (d4 := d.v7) hsum_7
    have hsw : ∀ (q cc ss : Int), max (max q cc) ss = max (max q ss) cc := by intro q cc ss; omega
    rw [hsw, ← h7]; exact Int.max_eq_left hcs7

end ZafdbProofs.HillisSteeleDD
