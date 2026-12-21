/-!
Formal verification of RNA 8-bit saturating SSV arithmetic, the `M - 1`
diagonal horizon property, overlapping segment equivalence, Easel RNA
complement involution, and short-sequence window bypass soundness
(`src/msv.zig`, `src/viterbi.zig`, `src/alphabet.zig`, `src/gpu_scan.zig`).
-/

namespace ZafdbProofs.SsvWindowEquiv

/-- 8-bit saturating addition (`+|` on `u8`). -/
def satAdd8 (a b : Nat) : Nat := min 255 (a + b)

/-- 8-bit saturating subtraction (`-|` on `u8`). -/
def satSub8 (a b : Nat) : Nat := a - b

/-- One SSV DP cell update matching `msv.zig` / `viterbi.zig` / `ssv.metal`. -/
def ssvCell (xb bias cost prev : Nat) : Nat :=
  satSub8 (satAdd8 (max prev xb) bias) cost

theorem ssvCell_mono {xb bias cost p₁ p₂ : Nat} (h : p₁ ≤ p₂) :
    ssvCell xb bias cost p₁ ≤ ssvCell xb bias cost p₂ := by
  unfold ssvCell satSub8 satAdd8
  omega

/-- One SSV row update over model positions `k : Nat`, with `prev` zero-padded at `k = 0`. -/
def ssvStep (xb bias : Nat) (cost : Nat → Nat → Nat) (x : Nat) (prev : Nat → Nat) : Nat → Nat
  | 0 => ssvCell xb bias (cost x 0) 0
  | k + 1 => ssvCell xb bias (cost x (k + 1)) (prev k)

/-- Run SSV over a list of digitized residues starting from row `r`. -/
def ssvRun (xb bias : Nat) (cost : Nat → Nat → Nat) : (Nat → Nat) → List Nat → Nat → Nat
  | r, [] => r
  | r, x :: xs => ssvRun xb bias cost (ssvStep xb bias cost x r) xs

theorem ssvStep_mono {xb bias : Nat} {cost : Nat → Nat → Nat} {x : Nat}
    {r₁ r₂ : Nat → Nat} (h : ∀ k, r₁ k ≤ r₂ k) :
    ∀ k, ssvStep xb bias cost x r₁ k ≤ ssvStep xb bias cost x r₂ k
  | 0 => Nat.le_refl _
  | k + 1 => ssvCell_mono (h k)

theorem ssvRun_mono_init {xb bias : Nat} {cost : Nat → Nat → Nat}
    (xs : List Nat) {r₁ r₂ : Nat → Nat} (h : ∀ k, r₁ k ≤ r₂ k) :
    ∀ k, ssvRun xb bias cost r₁ xs k ≤ ssvRun xb bias cost r₂ xs k := by
  induction xs generalizing r₁ r₂ with
  | nil => exact h
  | cons x xs ih =>
    exact ih (ssvStep_mono h)

/-- Starting from the zero row always yields a lower bound on any full-strand SSV run. -/
theorem ssvRun_zero_le {xb bias : Nat} {cost : Nat → Nat → Nat}
    (xs : List Nat) (r : Nat → Nat) (k : Nat) :
    ssvRun xb bias cost (fun _ => 0) xs k ≤ ssvRun xb bias cost r xs k :=
  ssvRun_mono_init xs (fun _ => Nat.zero_le _) k

/--
`M - 1` diagonal horizon theorem: after processing `xs`, lane `k` depends ONLY
on the last `k + 1` residues of `xs` and is completely independent of the
initial DP row whenever `k < xs.length`.
-/
theorem ssvRun_horizon {xb bias : Nat} {cost : Nat → Nat → Nat}
    (xs : List Nat) (r₁ r₂ : Nat → Nat) :
    ∀ k, k < xs.length →
      ssvRun xb bias cost r₁ xs k = ssvRun xb bias cost r₂ xs k := by
  induction xs generalizing r₁ r₂ with
  | nil =>
    intro k hk
    cases hk
  | cons x xs ih =>
    intro k hk
    cases xs with
    | nil =>
      have hk0 : k = 0 := by simp at hk; omega
      subst hk0
      simp [ssvRun, ssvStep]
    | cons x' xs' =>
      -- Step once: lane 0 agrees immediately, and all lanes `k + 1` agree
      -- on the remaining tail `x' :: xs'` by induction? Wait: at length 1 we only
      -- know lane 0 agrees; by proving the stronger invariant on `r₁, r₂` agreeing
      -- on lanes `< d`, after `n` steps they agree on lanes `< d + n`!
      simp [ssvRun]
      exact (by
        have gen : ∀ (ys : List Nat) (d : Nat) (a b : Nat → Nat),
            (∀ j, j < d → a j = b j) →
            ∀ j, j < d + ys.length →
              ssvRun xb bias cost a ys j = ssvRun xb bias cost b ys j := by
          intro ys
          induction ys with
          | nil =>
            intro d a b hab j hj
            exact hab j (by simpa using hj)
          | cons y ys' ihy =>
            intro d a b hab j hj
            apply ihy (d + 1) (ssvStep xb bias cost y a) (ssvStep xb bias cost y b)
            · intro i hi
              cases i with
              | zero => simp [ssvStep]
              | succ i' =>
                simp [ssvStep]
                rw [hab i' (by omega)]
            · simp at hj ⊢; omega
        exact gen (x' :: xs') 1 (ssvStep xb bias cost x r₁) (ssvStep xb bias cost x r₂)
          (by intro j hj; cases j with | zero => simp [ssvStep] | succ j' => omega)
          k (by simp at hk ⊢; omega))

/--
Overlapping segment equivalence: for a model of length `m`, if a fresh segment
starts `m - 1` (or more) residues before position `p`, every model lane `k < m`
reaches the exact same SSV score as a full-strand scan from position `0`.
-/
theorem ssvOverlap_equiv {xb bias m : Nat} {cost : Nat → Nat → Nat}
    (overlapSeq : List Nat) (h_len : m ≤ overlapSeq.length)
    (fullPrefixRow : Nat → Nat) :
    ∀ k, k < m →
      ssvRun xb bias cost (fun _ => 0) overlapSeq k =
        ssvRun xb bias cost fullPrefixRow overlapSeq k := by
  intro k hk
  exact ssvRun_horizon overlapSeq (fun _ => 0) fullPrefixRow k (Nat.lt_of_lt_of_le hk h_len)

/-- Easel RNA Watson-Crick complement map (`src/alphabet.zig:55-74`). -/
def rnaComplement : Nat → Nat
  | 0 => 3  -- A -> U
  | 1 => 2  -- C -> G
  | 2 => 1  -- G -> C
  | 3 => 0  -- U -> A
  | 4 => 4  -- - -> -
  | 5 => 6  -- R -> Y
  | 6 => 5  -- Y -> R
  | 7 => 8  -- M -> K
  | 8 => 7  -- K -> M
  | 9 => 9  -- S -> S
  | 10 => 10 -- W -> W
  | 11 => 14 -- H -> D
  | 12 => 13 -- B -> V
  | 13 => 12 -- V -> B
  | 14 => 11 -- D -> H
  | 15 => 15 -- N -> N
  | 16 => 16 -- * -> *
  | 17 => 17 -- ~ -> ~
  | n => n

theorem rnaComplement_involutive (c : Nat) :
    rnaComplement (rnaComplement c) = c := by
  match c with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
  | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 => rfl
  | n + 18 => rfl

/-- Short-sequence fast path soundness (`collectSsvWindows` / `passSsvWindows`). -/
theorem short_seq_window_covers {seqLen padLeft padRight hit : Nat}
    (h_short : seqLen ≤ min padLeft padRight + 1)
    (h_hit : hit < seqLen) :
    hit - padLeft = 0 ∧ min seqLen (hit + padRight + 1) = seqLen := by
  omega

/-- Single-hit full-coverage fast path soundness (`collectSsvWindows` / `passSsvWindows`). -/
theorem single_hit_window_covers {seqLen padLeft padRight hit : Nat}
    (h_left : hit ≤ padLeft)
    (h_right : hit + padRight + 1 ≥ seqLen) :
    hit - padLeft = 0 ∧ min seqLen (hit + padRight + 1) = seqLen := by
  omega

end ZafdbProofs.SsvWindowEquiv
