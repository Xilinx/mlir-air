module

public import AirFormal.ChanBlock
public import AirFormal.ChanRange
public import AirFormal.Pattern

namespace AirFormal

@[expose] public section

/-! # A pattern's positions, one at a time and over an interval (phase 1b)

A block's members are consecutive indices of its endpoints' patterns. `posAt` gives the position
of one index without listing the pattern (`getElem?_positionsFrom`), and `patRanges` the positions
of an interval of indices as ranges, a row of the innermost dimension at stride 1 as one range,
covering each (`patRanges_cov`).
-/

/-- How many positions a pattern lists. -/
def inner (ds : List Dim) : Nat := (ds.map Dim.size).prod

/-- The position of index `j` of a pattern from `base`, as `positionsFrom` lists it. -/
def posAt (base : Int) : List Dim → Nat → Int
  | [], _ => base
  | d :: ds, j => posAt (base + (d.offset + ((j / inner ds : Nat) : Int)) * d.stride) ds (j % inner ds)

namespace Chan

theorem offs_uniform {F : Nat → List α} {L : Nat} (h : ∀ i, (F i).length = L) (k : Nat) :
    offs F k = k * L := by
  induction k with
  | zero => simp [offs]
  | succ k ih => rw [offs_succ, ih, h, Nat.succ_mul]

end Chan

theorem length_positionsFrom' (base : Int) (ds : List Dim) :
    (positionsFrom base ds).length = inner ds := length_positionsFrom base ds

/-- **`posAt` is the listed position.** -/
theorem getElem?_positionsFrom (base : Int) (ds : List Dim) {j : Nat} (h : j < inner ds) :
    (positionsFrom base ds)[j]? = some (posAt base ds j) := by
  induction ds generalizing base j with
  | nil => simp [inner] at h; subst h; simp [positionsFrom, posAt]
  | cons d ds ih =>
    have hB : inner (d :: ds) = d.size * inner ds := by simp [inner]
    rw [hB] at h
    have hpos : 0 < inner ds := Nat.pos_of_ne_zero (by intro h0; rw [h0] at h; omega)
    let F : Nat → List Int := fun k => positionsFrom (base + (d.offset + (k : Int)) * d.stride) ds
    have hF : ∀ i, (F i).length = inner ds := fun i => length_positionsFrom' _ _
    have hk : j / inner ds < d.size := by
      rw [Nat.div_lt_iff_lt_mul hpos]; exact h
    have ha : j % inner ds < (F (j / inner ds)).length := by rw [hF]; exact Nat.mod_lt _ hpos
    have hj : j = Chan.offs F (j / inner ds) + j % inner ds := by
      rw [Chan.offs_uniform hF]; exact (Nat.div_add_mod' j (inner ds)).symm
    show ((List.range d.size).flatMap F)[j]? = _
    rw [hj, Chan.getElem?_flatMap_range F hk ha, ← hj]
    simp only [F, posAt]
    exact ih _ (Nat.mod_lt _ hpos)

/-- The positions of indices `[lo, hi)` of a pattern from `base`, as ranges: a row of the innermost
dimension at stride 1 is one range, other positions one range each. -/
def patRanges (base : Int) : List Dim → Nat → Nat → List (Int × Int)
  | [], lo, hi => if lo < hi then [(base, base + 1)] else []
  | d :: ds, lo, hi =>
    match ds with
    | [] =>
      if d.stride = 1 then
        if lo < hi then [(base + d.offset + lo, base + d.offset + hi)] else []
      else (List.range' lo (hi - lo)).map fun (k : Nat) =>
        let p := base + (d.offset + (k : Int)) * d.stride
        (p, p + 1)
    | e :: es =>
      let B := inner (e :: es)
      if B = 0 then [] else
      (List.range' (lo / B) ((hi + B - 1) / B - lo / B)).flatMap fun (k : Nat) =>
        patRanges (base + (d.offset + (k : Int)) * d.stride) (e :: es) (max lo (k * B) - k * B)
          (min hi ((k + 1) * B) - k * B)

/-- **Every index of the interval is in the ranges.** -/
theorem patRanges_cov (base : Int) (ds : List Dim) {lo hi j : Nat} (h1 : lo ≤ j) (h2 : j < hi)
    (h3 : j < inner ds) : Chan.Cov (patRanges base ds lo hi) (posAt base ds j) := by
  induction ds generalizing base lo hi j with
  | nil =>
    simp [inner] at h3; subst h3
    exact ⟨(base, base + 1), by simp [patRanges]; omega, by simp [posAt], by simp [posAt] <;> omega⟩
  | cons d ds ih =>
    cases ds with
    | nil =>
      simp [inner] at h3
      simp only [posAt, inner, List.map_nil, List.prod_nil, Nat.div_one]
      simp only [patRanges]
      split
      · rename_i hs
        refine ⟨(base + d.offset + lo, base + d.offset + hi), by simp; omega, ?_, ?_⟩ <;>
          simp [hs] <;> omega
      · refine ⟨(base + (d.offset + (j : Int)) * d.stride, base + (d.offset + (j : Int)) * d.stride + 1),
          ?_, by simp, by simp <;> omega⟩
        simp only [List.mem_map, List.mem_range'_1]
        exact ⟨j, ⟨by omega, by omega⟩, rfl⟩
    | cons e es =>
      have hB : inner (d :: e :: es) = d.size * inner (e :: es) := by simp [inner]
      rw [hB] at h3
      obtain ⟨B, hBdef⟩ : ∃ B, inner (e :: es) = B := ⟨_, rfl⟩
      rw [hBdef] at h3 ih
      have hpos : 0 < B := Nat.pos_of_ne_zero (by intro h0; rw [h0] at h3; omega)
      have hBne : B ≠ 0 := by omega
      have hm : j % B < B := Nat.mod_lt _ hpos
      have hdiv := Nat.div_add_mod j B
      have hle := Nat.div_mul_le_self j B
      have hk1 : lo / B ≤ j / B := Nat.div_le_div_right h1
      have hk2 : j / B < (hi + B - 1) / B := by
        rw [Nat.lt_div_iff_mul_lt hpos]
        rw [Nat.mul_comm] at hdiv
        omega
      have ih' := ih (base + (d.offset + ((j / B : Nat) : Int)) * d.stride)
        (lo := max lo (j / B * B) - j / B * B) (hi := min hi ((j / B + 1) * B) - j / B * B)
        (j := j % B) (by rw [Nat.mul_comm] at hdiv; omega)
        (by rw [Nat.succ_mul]; rw [Nat.mul_comm] at hdiv; omega) hm
      obtain ⟨r, hr, hr1, hr2⟩ := ih'
      refine ⟨r, ?_, by simpa [posAt, hBdef] using hr1, by simpa [posAt, hBdef] using hr2⟩
      simp only [patRanges, hBdef, hBne, ↓reduceIte, List.mem_flatMap, List.mem_range'_1]
      exact ⟨j / B, ⟨hk1, by omega⟩, hr⟩

/-- Where an endpoint's elements lie, by index: a pattern (its positions shifted), or a list
(`none`: a padded zero), for views and padding. -/
inductive PosSrc where
  | dims (shift : Int) (ds : List Dim)
  | list (ps : Array (Option Int))
deriving Inhabited, Repr

namespace PosSrc

/-- How many elements. -/
def count : PosSrc → Nat
  | dims _ ds => inner ds
  | list ps => ps.size

/-- The position of element `j`. -/
def posOf : PosSrc → Nat → Option Int
  | dims s ds, j => if j < inner ds then some (posAt 0 ds j + s) else none
  | list ps, j => (ps[j]?).join

/-- The positions of elements `[lo, hi)`, as ranges. -/
def ranges : PosSrc → Nat → Nat → List (Int × Int)
  | dims s ds, lo, hi => (patRanges 0 ds lo hi).map fun r => (r.1 + s, r.2 + s)
  | list ps, lo, hi => ((List.range' lo (hi - lo)).filterMap fun j => (ps[j]?).join).map fun q => (q, q + 1)

/-- Every element's position, listed (for what needs them all: bare pointers' extents). -/
def toList (P : PosSrc) : List (Option Int) := (List.range P.count).map P.posOf

/-- **Every position of the interval is in its ranges.** -/
theorem ranges_cov (P : PosSrc) {lo hi j : Nat} {q : Int} (h1 : lo ≤ j) (h2 : j < hi)
    (h : P.posOf j = some q) : Chan.Cov (P.ranges lo hi) q := by
  cases P with
  | dims s ds =>
    simp only [posOf] at h
    split at h
    · rename_i hj
      cases h
      obtain ⟨r, hr, hr1, hr2⟩ := patRanges_cov 0 ds h1 h2 hj
      exact ⟨(r.1 + s, r.2 + s), List.mem_map.mpr ⟨r, hr, rfl⟩, by simp; omega, by simp; omega⟩
    · cases h
  | list ps =>
    simp only [posOf] at h
    refine ⟨(q, q + 1), ?_, by simp, by simp <;> omega⟩
    simp only [ranges, List.mem_map, List.mem_filterMap, List.mem_range'_1]
    exact ⟨q, ⟨j, ⟨h1, by omega⟩, h⟩, rfl⟩

end PosSrc

end

end AirFormal
