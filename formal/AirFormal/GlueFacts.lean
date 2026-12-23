module

public import AirFormal.ChanRange

namespace AirFormal

@[expose] public section

open Chan

/-! # Facts about the extraction's arithmetic

The extraction (`Instance.lean`, `ChanGlue.lean`) is trusted glue. The parts of it that compute
which elements an access touches are pure functions; here they are proven against their
specifications, so a race check cannot miss an element through them.

- `runsOf`: the ranges it builds cover exactly the positions given (`cov_runsOf_iff`,
  `elems_runsOf`), so every footprint built from positions is exact.

A view's positions (`viewPositions`) are computed by the specifications themselves:
`subviewFrom` (upstream `memref.subview`) after `inDims`, whose check and bounds are proven in
`Pattern.lean` (`inDim_iff`, `subviewFrom_bounds`), and `positionsFrom` (D14) for
`memref.reinterpret_cast`.
-/

/-- One step of `runsOf`'s fold. -/
def runsStep (acc : List (Int × Int)) (q : Int) : List (Int × Int) :=
  match acc with
  | (lo, hi) :: rest => if q == hi then (lo, hi + 1) :: rest else (q, q + 1) :: acc
  | [] => [(q, q + 1)]

theorem runsOf_eq (ps : List Int) : runsOf ps = (ps.foldl runsStep []).reverse := rfl

/-- Every range is nonempty. -/
def Proper (acc : List (Int × Int)) : Prop := ∀ r ∈ acc, r.1 < r.2

theorem proper_runsStep {acc : List (Int × Int)} (h : Proper acc) (q : Int) :
    Proper (runsStep acc q) := by
  intro r hr
  unfold runsStep at hr
  split at hr
  · next lo hi rest =>
    have hlh := h (lo, hi) (List.mem_cons_self ..)
    simp only at hlh
    split at hr
    · simp only [List.mem_cons] at hr
      rcases hr with rfl | hr
      · simp only; omega
      · exact h r (List.mem_cons_of_mem _ hr)
    · simp only [List.mem_cons] at hr
      rcases hr with rfl | rfl | hr
      · simp only; omega
      · exact hlh
      · exact h r (List.mem_cons_of_mem _ hr)
  · simp only [List.mem_singleton] at hr
    subst hr; simp only; omega

theorem cov_cons (r : Int × Int) (rs : List (Int × Int)) (x : Int) :
    Cov (r :: rs) x ↔ (r.1 ≤ x ∧ x < r.2) ∨ Cov rs x := by
  simp [Cov]

/-- One step adds exactly `q` to what the ranges cover. -/
theorem cov_runsStep {acc : List (Int × Int)} (h : Proper acc) (q x : Int) :
    Cov (runsStep acc q) x ↔ Cov acc x ∨ x = q := by
  unfold runsStep
  split
  · next lo hi rest =>
    have hlh := h (lo, hi) (List.mem_cons_self ..)
    simp only at hlh
    split
    · next hq =>
      simp only [beq_iff_eq] at hq
      subst hq
      rw [cov_cons, cov_cons]
      by_cases hc : Cov rest x <;> simp only [hc, or_true, or_false, true_or, iff_true] <;> omega
    · rw [cov_cons, cov_cons]
      by_cases hc : Cov rest x <;> simp only [hc, or_true, or_false, true_or, iff_true] <;> omega
  · rw [cov_cons]
    simp only [Cov, List.not_mem_nil, false_and, exists_false, or_false, false_or]
    omega

theorem cov_foldl_runsStep (ps : List Int) {acc : List (Int × Int)} (h : Proper acc) (x : Int) :
    Cov (ps.foldl runsStep acc) x ↔ Cov acc x ∨ x ∈ ps := by
  induction ps generalizing acc with
  | nil => simp
  | cons q ps ih =>
    rw [List.foldl_cons, ih (proper_runsStep h q), cov_runsStep h]
    simp only [List.mem_cons]
    constructor
    · rintro ((h1 | h1) | h1) <;> simp [h1]
    · rintro (h1 | h1 | h1) <;> simp [h1]

/-- **`runsOf` covers exactly its positions.** -/
theorem cov_runsOf_iff (ps : List Int) (x : Int) : Cov (runsOf ps) x ↔ x ∈ ps := by
  have hrev : Cov (runsOf ps) x ↔ Cov (ps.foldl runsStep []) x := by
    simp [runsOf_eq, Cov]
  rw [hrev, cov_foldl_runsStep ps (fun _ h => by simp at h)]
  simp [Cov]

/-- An access built from positions with `runsOf` touches exactly those positions. -/
theorem elems_runsOf (b : Nat) (k : AccessKind) (ps : List Int) (x : Int) :
    x ∈ (⟨b, k, runsOf ps⟩ : RAcc).elems ↔ x ∈ ps := by
  rw [Chan.elems_cov]
  exact cov_runsOf_iff ps x

end

end AirFormal
