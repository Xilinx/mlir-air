module

public import AirFormal.Derive

namespace AirFormal

open Veir

@[expose] public section

/-! # The reduction of D77's edges keeps the rule's order (D77: rules for an optimisation's order)

`DeriveInput.edges` does not give every pair the rule orders (`DeriveInput.fullEdge`): scanning
back, it stops at a covering write. `DeriveInput.reach_edges_iff` proves the two orders the same:
added to any graph, the edges reach exactly what the rule's every edge reaches. -/

/-- Position `x` lies in one of the ranges `[lo, hi)`. -/
def InR (x : Int) (rs : List (Int × Int)) : Prop := ∃ r ∈ rs, r.1 ≤ x ∧ x < r.2

theorem rangesMeet_of_inR {x : Int} {as bs : List (Int × Int)} (ha : InR x as) (hb : InR x bs) :
    rangesMeet as bs = true := by
  obtain ⟨⟨a0, a1⟩, ha, ha0, ha1⟩ := ha
  obtain ⟨⟨b0, b1⟩, hb, hb0, hb1⟩ := hb
  simp only [rangesMeet, List.any_eq_true, decide_eq_true_eq]
  exact ⟨(a0, a1), ha, (b0, b1), hb, by simp only at *; omega⟩

theorem inR_of_rangesMeet {as bs : List (Int × Int)} (h : rangesMeet as bs = true) :
    ∃ x, InR x as ∧ InR x bs := by
  simp only [rangesMeet, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨a0, a1⟩, ha, ⟨b0, b1⟩, hb, hm⟩ := h
  exact ⟨max a0 b0, ⟨(a0, a1), ha, by simp only at *; omega⟩, ⟨(b0, b1), hb, by simp only at *; omega⟩⟩

theorem not_isEmpty_of_inR {x : Int} {rs : List (Int × Int)} (h : InR x rs) : rs.isEmpty = false := by
  obtain ⟨r, hr, _⟩ := h
  cases rs with
  | nil => simp at hr
  | cons => rfl

/-- One range less, a position outside it is kept. -/
theorem inR_minusOne {x : Int} {acc : List (Int × Int)} {b0 b1 : Int} (h : InR x acc)
    (hb : ¬ (b0 ≤ x ∧ x < b1)) :
    InR x (acc.flatMap fun (lh : Int × Int) =>
      if b1 ≤ lh.1 || lh.2 ≤ b0 then [(lh.1, lh.2)]
      else (if lh.1 < b0 then [(lh.1, b0)] else []) ++ (if b1 < lh.2 then [(b1, lh.2)] else [])) := by
  obtain ⟨⟨l, hi⟩, hr, hl, hh⟩ := h
  simp only at hl hh
  by_cases hd : b1 ≤ l ∨ hi ≤ b0
  · exact ⟨(l, hi), List.mem_flatMap.mpr ⟨(l, hi), hr, by simp [hd]⟩, hl, hh⟩
  · have hd' : ¬ (b1 ≤ l ∨ hi ≤ b0) := hd
    by_cases hx : x < b0
    · refine ⟨(l, b0), List.mem_flatMap.mpr ⟨(l, hi), hr, ?_⟩, hl, hx⟩
      have : l < b0 := by omega
      simp [hd', this]
    · have hx1 : b1 ≤ x := by omega
      refine ⟨(b1, hi), List.mem_flatMap.mpr ⟨(l, hi), hr, ?_⟩, hx1, hh⟩
      have : b1 < hi := by omega
      simp [hd', this]

theorem inR_rangesMinus {x : Int} {as bs : List (Int × Int)} (ha : InR x as) (hb : ¬ InR x bs) :
    InR x (rangesMinus as bs) := by
  obtain ⟨r, hr, hx⟩ := ha
  have key : ∀ (bs : List (Int × Int)) (acc : List (Int × Int)), InR x acc → ¬ InR x bs →
      InR x (bs.foldl (init := acc) fun acc (b0, b1) =>
        acc.flatMap fun (l, h) =>
          if b1 ≤ l || h ≤ b0 then [(l, h)]
          else (if l < b0 then [(l, b0)] else []) ++ (if b1 < h then [(b1, h)] else [])) := by
    intro bs
    induction bs with
    | nil => intro acc h _; simpa using h
    | cons b rest ih =>
      intro acc h hn
      simp only [List.foldl_cons]
      apply ih
      · exact inR_minusOne h (fun hx => hn ⟨b, List.mem_cons_self, hx⟩)
      · exact fun ⟨r, hr, hx⟩ => hn ⟨r, List.mem_cons_of_mem _ hr, hx⟩
  obtain ⟨r', hr', hx'⟩ := key bs [r] ⟨r, List.mem_singleton_self _, hx⟩ hb
  exact ⟨r', List.mem_flatMap.mpr ⟨r, hr, hr'⟩, hx'⟩

/-- Concurrent with a prefix of `c`, concurrent with `c`. -/
theorem threadsConcurrent_prefix {a b c : List (Bool × Nat × List Int)} (hbc : b <+: c)
    (h : threadsConcurrent a b = true) : threadsConcurrent a c = true := by
  induction b generalizing a c with
  | nil => cases a <;> simp [threadsConcurrent] at h
  | cons y bs ih =>
    obtain ⟨t, rfl⟩ := hbc
    cases a with
    | nil => simp [threadsConcurrent] at h
    | cons x as =>
      simp only [threadsConcurrent, List.cons_append] at h ⊢
      split at h
      · rename_i hxy
        simp only [hxy, ite_true]
        exact ih ⟨t, rfl⟩ h
      · rename_i hxy
        simp only [hxy]
        exact h

/-! ### Pattern ranges -/

/-- Every range is well formed. -/
def ValidRuns (rs : List (Int × Int)) : Prop := ∀ r ∈ rs, r.1 ≤ r.2

theorem inR_cons {x : Int} {r : Int × Int} {rs : List (Int × Int)} :
    InR x (r :: rs) ↔ (r.1 ≤ x ∧ x < r.2) ∨ InR x rs := by
  simp [InR]

theorem inR_append {x : Int} {as bs : List (Int × Int)} : InR x (as ++ bs) ↔ InR x as ∨ InR x bs := by
  simp only [InR, List.mem_append]
  constructor
  · rintro ⟨r, hr | hr, h⟩
    · exact .inl ⟨r, hr, h⟩
    · exact .inr ⟨r, hr, h⟩
  · rintro (⟨r, hr, h⟩ | ⟨r, hr, h⟩)
    · exact ⟨r, .inl hr, h⟩
    · exact ⟨r, .inr hr, h⟩

theorem inR_reverse {x : Int} {rs : List (Int × Int)} : InR x rs.reverse ↔ InR x rs := by
  simp [InR]

/-- One step of `joinRuns`: the positions are those of the ranges before and the new one. -/
theorem joinStep_inR {x : Int} (acc : List (Int × Int)) (hacc : ValidRuns acc) (lo hi : Int)
    (hv : lo ≤ hi) :
    (InR x (joinStep acc (lo, hi)) ↔ InR x acc ∨ (lo ≤ x ∧ x < hi)) ∧
      ValidRuns (joinStep acc (lo, hi)) := by
  match acc with
  | [] =>
    refine ⟨by simp [joinStep, InR], ?_⟩
    intro r hr; simp [joinStep] at hr; subst hr; exact hv
  | (l, h) :: rest =>
    have hlh : l ≤ h := hacc (l, h) List.mem_cons_self
    by_cases he : lo = h
    · subst he
      simp only [joinStep, beq_self_eq_true, ↓reduceIte]
      refine ⟨?_, ?_⟩
      · rw [inR_cons, inR_cons]
        constructor
        · rintro (⟨h1, h2⟩ | h)
          · by_cases hx : x < lo
            · exact .inl (.inl ⟨h1, hx⟩)
            · exact .inr ⟨by omega, h2⟩
          · exact .inl (.inr h)
        · rintro ((⟨h1, h2⟩ | h) | ⟨h1, h2⟩)
          · exact .inl ⟨h1, by simp only at *; omega⟩
          · exact .inr h
          · exact .inl ⟨by simp only at *; omega, h2⟩
      · intro r hr
        rcases List.mem_cons.mp hr with rfl | hr
        · simp only; omega
        · exact hacc r (List.mem_cons_of_mem _ hr)
    · have : (lo == h) = false := by simpa using he
      simp only [joinStep, this, Bool.false_eq_true, ↓reduceIte]
      refine ⟨?_, ?_⟩
      · rw [inR_cons (rs := (l, h) :: rest)]
        constructor
        · rintro (h | h)
          · exact .inr h
          · exact .inl h
        · rintro (h | h)
          · exact .inr h
          · exact .inl h
      · intro r hr
        rcases List.mem_cons.mp hr with rfl | hr
        · exact hv
        · exact hacc r hr

theorem joinFold_inR {x : Int} : ∀ (rs acc : List (Int × Int)), ValidRuns acc → ValidRuns rs →
    (InR x (rs.foldl joinStep acc) ↔ InR x acc ∨ InR x rs)
  | [], acc, _, _ => by simp [InR]
  | (lo, hi) :: rs, acc, hacc, hrs => by
    have hv : lo ≤ hi := hrs (lo, hi) List.mem_cons_self
    have hrs' : ValidRuns rs := fun r hr => hrs r (List.mem_cons_of_mem _ hr)
    obtain ⟨hstep, hval⟩ := joinStep_inR (x := x) acc hacc lo hi hv
    rw [List.foldl_cons, joinFold_inR rs _ hval hrs', hstep, inR_cons]
    constructor
    · rintro ((h | h) | h)
      · exact .inl h
      · exact .inr (.inl h)
      · exact .inr (.inr h)
    · rintro (h | h | h)
      · exact .inl (.inl h)
      · exact .inl (.inr h)
      · exact .inr h

/-- **`joinRuns` keeps the positions.** -/
theorem inR_joinRuns {x : Int} {rs : List (Int × Int)} (hv : ValidRuns rs) :
    InR x (joinRuns rs) ↔ InR x rs := by
  unfold joinRuns
  rw [inR_reverse, joinFold_inR rs [] (by intro r hr; simp at hr) hv]
  simp [InR]

theorem dimRuns_valid : ∀ (base : Int) (ds : List Dim), ValidRuns (dimRuns base ds)
  | base, [] => by intro r hr; simp [dimRuns] at hr; subst hr; simp only; omega
  | base, [d] => by
    intro r hr
    simp only [dimRuns] at hr
    split at hr
    · split at hr
      · simp at hr
      · simp at hr; subst hr; simp only; omega
    · obtain ⟨k, -, rfl⟩ := List.mem_map.mp hr; simp only; omega
  | base, d :: e :: ds => by
    intro r hr
    simp only [dimRuns] at hr
    obtain ⟨k, -, hk⟩ := List.mem_flatMap.mp hr
    exact dimRuns_valid _ (e :: ds) r hk

/-- **`dimRuns` touches exactly the positions of the pattern.** -/
theorem inR_dimRuns {x : Int} : ∀ (base : Int) (ds : List Dim),
    InR x (dimRuns base ds) ↔ x ∈ positionsFrom base ds
  | base, [] => by simp [dimRuns, positionsFrom, InR]; omega
  | base, [d] => by
    simp only [dimRuns, positionsFrom, List.mem_flatMap, List.mem_range, List.mem_singleton]
    split
    · rename_i hs
      have hs1 : d.stride = 1 := by simpa using hs
      split
      · rename_i hz
        have : d.size = 0 := by simpa using hz
        simp [InR, this]
      · rename_i hz
        have : d.size ≠ 0 := by simpa using hz
        simp only [InR, List.mem_singleton, exists_eq_left, hs1, Int.mul_one]
        constructor
        · rintro ⟨h1, h2⟩
          exact ⟨(x - base - d.offset).toNat, by omega, by omega⟩
        · rintro ⟨k, hk, rfl⟩
          omega
    · simp only [InR, List.mem_map]
      constructor
      · rintro ⟨r, ⟨k, hk, rfl⟩, h1, h2⟩
        exact ⟨k, List.mem_range.mp hk, by simp only at *; omega⟩
      · rintro ⟨k, hk, rfl⟩
        exact ⟨_, ⟨k, List.mem_range.mpr hk, rfl⟩, by simp only; omega, by simp only; omega⟩
  | base, d :: e :: ds => by
    simp only [dimRuns]
    rw [positionsFrom]
    simp only [List.mem_flatMap, List.mem_range]
    constructor
    · rintro ⟨r, hr, h⟩
      obtain ⟨k, hk, hrk⟩ := List.mem_flatMap.mp hr
      exact ⟨k, List.mem_range.mp hk, (inR_dimRuns _ (e :: ds)).mp ⟨r, hrk, h⟩⟩
    · rintro ⟨k, hk, hx⟩
      obtain ⟨r, hr, h⟩ := (inR_dimRuns _ (e :: ds)).mpr hx
      exact ⟨r, List.mem_flatMap.mpr ⟨k, List.mem_range.mpr hk, hr⟩, h⟩

/-- The ranges `shapeAccess` gives for a pattern are its positions. -/
theorem inR_joinRuns_dimRuns {x : Int} (base : Int) (ds : List Dim) :
    InR x (joinRuns (dimRuns base ds)) ↔ x ∈ positionsFrom base ds := by
  rw [inR_joinRuns (dimRuns_valid base ds), inR_dimRuns]

/-! ### The scans -/

section scan
variable (ord covers isEnd : Nat → Bool) (ends : Nat → Nat → Bool) (a : RAcc)

/-- What `scanMem` gives is an earlier access it conflicts with, ordered before it. -/
theorem scanMem_sub : ∀ (L : List (Nat × RAcc)) (rem : List (Int × Int)) (cov : List Nat) (w : Nat),
    w ∈ scanMem ord covers isEnd ends a L rem cov →
    ∃ b, (w, b) ∈ L ∧ conflictKinds a b = true ∧ rangesMeet a.ranges b.ranges = true ∧ ord w = true
  | [], _, _, _, h => by simp [scanMem] at h
  | (u, b) :: rest, rem, cov, w, h => by
    simp only [scanMem] at h
    split at h
    · simp at h
    · split at h
      · rename_i hc
        simp only [Bool.and_eq_true] at hc
        rcases List.mem_append.mp h with h | h
        · split at h
          · obtain rfl := List.mem_singleton.mp h
            exact ⟨b, List.mem_cons_self, hc.1.1, hc.1.2, hc.2⟩
          · simp at h
        · obtain ⟨c, hm, hrest⟩ := scanMem_sub rest _ _ w h
          exact ⟨c, List.mem_cons_of_mem _ hm, hrest⟩
      · obtain ⟨c, hm, hrest⟩ := scanMem_sub rest rem cov w h
        exact ⟨c, List.mem_cons_of_mem _ hm, hrest⟩

/-- A covering access for position `x`: by a covering event, a write, at `x`, and listed in `cov`
if a transfer. -/
def Covering (x : Int) (cov : List Nat) (p : Nat × RAcc) : Prop :=
  covers p.1 = true ∧ p.2.kind = .write ∧ InR x p.2.ranges ∧ (isEnd p.1 = true → p.1 ∈ cov)

/-- **`scanMem` misses nothing the rule orders**: an earlier access `(u, b)` it conflicts with at
`x`, ordered before it, is either given, or after a covering write that is given before it (newer)
and whose event is not `u`'s other end. `Q` carries covering accesses from before `L`. -/
theorem scanMem_complete (hends : ∀ u w, ends u w = true → isEnd w = true) (x : Int)
    (u : Nat) (b : RAcc) (hk : conflictKinds a b = true) (hab : rangesMeet a.ranges b.ranges = true)
    (hb : InR x b.ranges) (hu : ord u = true) :
    ∀ (Q : Nat × RAcc → Prop) (L : List (Nat × RAcc)) (rem : List (Int × Int)) (cov : List Nat),
    (u, b) ∈ L → (InR x rem ∨ ∃ p, Q p ∧ Covering covers isEnd x cov p) →
    u ∈ scanMem ord covers isEnd ends a L rem cov ∨
    ∃ p : Nat × RAcc, covers p.1 = true ∧ p.2.kind = .write ∧ InR x p.2.ranges ∧
      ends u p.1 = false ∧
      (Q p ∨ (p.1 ∈ scanMem ord covers isEnd ends a L rem cov ∧
        ∃ pre post, L = pre ++ (u, b) :: post ∧ p ∈ pre))
  | _, [], _, _, hm, _ => by simp at hm
  | Q, (u0, b0) :: rest, rem, cov, hm, hpre => by
    by_cases hbrk : (rem.isEmpty && cov.isEmpty) = true
    · -- Nothing is left to look at: what covers `x` is not a transfer, so not `u`'s other end.
      simp only [Bool.and_eq_true] at hbrk
      rcases hpre with hr | ⟨p, hq, hc, hw, hxp, hend⟩
      · exact absurd hbrk.1 (by rw [not_isEmpty_of_inR hr]; simp)
      · have hcov : cov = [] := List.isEmpty_iff.mp hbrk.2
        have hie : isEnd p.1 = false := by
          cases h : isEnd p.1
          · rfl
          · exact absurd (hend h) (by rw [hcov]; simp)
        have he : ends u p.1 = false := by
          cases h : ends u p.1
          · rfl
          · exact absurd (hends _ _ h) (by rw [hie]; simp)
        exact .inr ⟨p, hc, hw, hxp, he, .inl hq⟩
    have hbrk' : (rem.isEmpty && cov.isEmpty) = false := by simpa using hbrk
    rcases List.mem_cons.mp hm with heq | hrest
    · -- `(u, b)` itself: given if `x` is left, or if it is the other end of what covers `x`.
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
      have hB : (conflictKinds a b && rangesMeet a.ranges b.ranges && ord u) = true := by
        simp [hk, hab, hu]
      rcases hpre with hr | ⟨p, hq, hc, hw, hxp, hend⟩
      · left
        simp only [scanMem, hbrk', hB, ite_true, Bool.false_eq_true, ite_false]
        have : rangesMeet rem b.ranges = true := rangesMeet_of_inR hr hb
        simp [this]
      · cases he : ends u p.1
        · exact .inr ⟨p, hc, hw, hxp, he, .inl hq⟩
        · left
          have hany : cov.any (ends u) = true :=
            List.any_eq_true.mpr ⟨p.1, hend (hends _ _ he), he⟩
          simp only [scanMem, hbrk', hB, ite_true, Bool.false_eq_true, ite_false]
          simp [hany]
    · obtain ⟨pre, post, hsplit⟩ := List.mem_iff_append.mp hrest
      by_cases hB : (conflictKinds a b0 && rangesMeet a.ranges b0.ranges && ord u0) = true
      · -- `(u0, b0)` is looked at; it may cover `x` from here on.
        have hS : scanMem ord covers isEnd ends a ((u0, b0) :: rest) rem cov =
            (if (rangesMeet rem b0.ranges || cov.any (ends u0)) = true then [u0] else []) ++
              scanMem ord covers isEnd ends a rest
                (if (rangesMeet rem b0.ranges && b0.kind == .write && covers u0) = true
                 then rangesMinus rem b0.ranges else rem)
                (if (rangesMeet rem b0.ranges && b0.kind == .write && covers u0 && isEnd u0) = true
                 then u0 :: cov else cov) := by
          simp only [scanMem, hbrk', hB, ite_true, Bool.false_eq_true, ite_false]
        let Q' : Nat × RAcc → Prop := fun p =>
          Q p ∨ (p = (u0, b0) ∧ u0 ∈ (if (rangesMeet rem b0.ranges || cov.any (ends u0)) = true
                                       then [u0] else []))
        have hpre' : InR x (if (rangesMeet rem b0.ranges && b0.kind == .write && covers u0) = true
                             then rangesMinus rem b0.ranges else rem) ∨
            ∃ p, Q' p ∧ Covering covers isEnd x
              (if (rangesMeet rem b0.ranges && b0.kind == .write && covers u0 && isEnd u0) = true
               then u0 :: cov else cov) p := by
          rcases hpre with hr | ⟨p, hq, hc, hw, hxp, hend⟩
          · by_cases hcv : (rangesMeet rem b0.ranges && b0.kind == .write && covers u0) = true
            · by_cases hxb : InR x b0.ranges
              · -- `(u0, b0)` covers `x`.
                right
                simp only [Bool.and_eq_true, beq_iff_eq] at hcv
                refine ⟨(u0, b0), .inr ⟨rfl, by simp [hcv.1.1]⟩, hcv.2, hcv.1.2, hxb, ?_⟩
                intro hi
                simp [hcv.1.1, hcv.1.2, hcv.2, hi]
              · left
                simp only [hcv, ite_true]
                exact inR_rangesMinus hr hxb
            · left
              simp only [hcv, Bool.false_eq_true, ite_false] at *
              simpa [hcv] using hr
          · right
            refine ⟨p, .inl hq, hc, hw, hxp, fun hi => ?_⟩
            split
            · exact List.mem_cons_of_mem _ (hend hi)
            · exact hend hi
        rcases scanMem_complete hends x u b hk hab hb hu Q' rest _ _ hrest hpre' with h | ⟨p, hc, hw, hxp, he, hq⟩
        · left; rw [hS]; exact List.mem_append_right _ h
        · right
          refine ⟨p, hc, hw, hxp, he, ?_⟩
          rcases hq with (hq | ⟨rfl, hin⟩) | ⟨hin, pre', post', hsp, hp⟩
          · exact .inl hq
          · right
            refine ⟨by rw [hS]; exact List.mem_append_left _ hin, (u0, b0) :: pre, post, ?_, List.mem_cons_self⟩
            simp [hsplit]
          · right
            refine ⟨by rw [hS]; exact List.mem_append_right _ hin, (u0, b0) :: pre', post', ?_,
              List.mem_cons_of_mem _ hp⟩
            simp [hsp]
      · -- `(u0, b0)` is passed over.
        have hS : scanMem ord covers isEnd ends a ((u0, b0) :: rest) rem cov =
            scanMem ord covers isEnd ends a rest rem cov := by
          simp only [scanMem, hbrk', Bool.false_eq_true, ite_false]
          simp [hB]
        rcases scanMem_complete hends x u b hk hab hb hu Q rest rem cov hrest hpre with h | ⟨p, hc, hw, hxp, he, hq⟩
        · left; rw [hS]; exact h
        · right
          refine ⟨p, hc, hw, hxp, he, ?_⟩
          rcases hq with hq | ⟨hin, pre', post', hsp, hp⟩
          · exact .inl hq
          · right
            refine ⟨by rw [hS]; exact hin, (u0, b0) :: pre', post', ?_, List.mem_cons_of_mem _ hp⟩
            simp [hsp]

end scan

/-! ### The D33 chain -/

theorem scanSlot_sub (ord covers : Nat → Bool) : ∀ (L : List Nat) (w : Nat),
    w ∈ scanSlot ord covers L → w ∈ L ∧ ord w = true
  | [], _, h => by simp [scanSlot] at h
  | u :: rest, w, h => by
    simp only [scanSlot] at h
    split at h
    · rename_i hu
      rcases List.mem_cons.mp h with rfl | h
      · exact ⟨List.mem_cons_self, hu⟩
      · split at h
        · simp at h
        · exact (scanSlot_sub ord covers rest w h).imp (List.mem_cons_of_mem _) id
    · exact (scanSlot_sub ord covers rest w h).imp (List.mem_cons_of_mem _) id

/-- **`scanSlot` misses nothing**: an earlier transfer ordered before it is given, or after a covering
one given before it (newer). -/
theorem scanSlot_complete (ord covers : Nat → Bool) (u : Nat) (hu : ord u = true) :
    ∀ (L : List Nat), u ∈ L → u ∈ scanSlot ord covers L ∨
      ∃ w, w ∈ scanSlot ord covers L ∧ covers w = true ∧ ∃ pre post, L = pre ++ u :: post ∧ w ∈ pre
  | [], h => by simp at h
  | u0 :: rest, h => by
    rcases List.mem_cons.mp h with rfl | hrest
    · left; simp [scanSlot, hu]
    · obtain ⟨pre, post, hsplit⟩ := List.mem_iff_append.mp hrest
      by_cases h0 : ord u0 = true
      · by_cases hc : covers u0 = true
        · right
          exact ⟨u0, by simp [scanSlot, h0], hc, u0 :: pre, post, by simp [hsplit], List.mem_cons_self⟩
        · rcases scanSlot_complete ord covers u hu rest hrest with h | ⟨w, hw, hcw, pre', post', hsp, hwp⟩
          · left; simp [scanSlot, h0, hc, h]
          · right
            exact ⟨w, by simp [scanSlot, h0, hc, hw], hcw, u0 :: pre', post', by simp [hsp],
              List.mem_cons_of_mem _ hwp⟩
      · rcases scanSlot_complete ord covers u hu rest hrest with h | ⟨w, hw, hcw, pre', post', hsp, hwp⟩
        · left; simpa [scanSlot, h0] using h
        · right
          exact ⟨w, by simpa [scanSlot, h0] using hw, hcw, u0 :: pre', post', by simp [hsp],
            List.mem_cons_of_mem _ hwp⟩

/-! ### The index -/

theorem addAccs_getD (v k : Nat) : ∀ (m : Std.HashMap Nat (List (Nat × RAcc))) (as : List RAcc),
    (addAccs v m as).getD k [] = ((as.filter (·.buf == k)).reverse.map (v, ·)) ++ m.getD k []
  | m, [] => by simp [addAccs]
  | m, a :: as => by
    simp only [addAccs]
    rw [addAccs_getD v k _ as, Std.HashMap.getD_insert]
    by_cases h : a.buf = k
    · subst h; simp
    · have : (a.buf == k) = false := by simpa using h
      simp [this]

namespace DeriveInput

theorem index_byBuf (inp : DeriveInput) (v k : Nat) :
    (inp.index (v + 1)).byBuf.getD k [] =
      (((inp.accs v).filter (·.buf == k)).reverse.map (v, ·)) ++ (inp.index v).byBuf.getD k [] := by
  simp [index, DIndex.add, addAccs_getD]

theorem mem_index_byBuf (inp : DeriveInput) (k : Nat) : ∀ (v : Nat) (p : Nat × RAcc),
    p ∈ (inp.index v).byBuf.getD k [] ↔ p.1 < v ∧ p.2 ∈ inp.accs p.1 ∧ p.2.buf = k
  | 0, p => by simp [index]
  | v + 1, ⟨w, c⟩ => by
    rw [index_byBuf, List.mem_append, mem_index_byBuf inp k v]
    simp only [List.mem_map, List.mem_reverse, List.mem_filter, beq_iff_eq, Prod.mk.injEq]
    constructor
    · rintro (⟨c', ⟨hc, hb⟩, rfl, rfl⟩ | ⟨hw, hc, hb⟩)
      · exact ⟨by omega, hc, hb⟩
      · exact ⟨by omega, hc, hb⟩
    · rintro ⟨hw, hc, hb⟩
      by_cases h : w = v
      · subst h; exact .inl ⟨c, ⟨hc, hb⟩, rfl, rfl⟩
      · exact .inr ⟨by omega, hc, hb⟩

theorem pairwise_index_byBuf (inp : DeriveInput) (k : Nat) : ∀ v : Nat,
    ((inp.index v).byBuf.getD k []).Pairwise (fun p q => q.1 ≤ p.1)
  | 0 => by simp [index]
  | v + 1 => by
    rw [index_byBuf, List.pairwise_append]
    refine ⟨?_, pairwise_index_byBuf inp k v, ?_⟩
    · rw [List.pairwise_map]
      exact List.pairwise_of_forall (fun _ _ => Nat.le_refl v)
    · intro p hp q hq
      obtain ⟨c, -, rfl⟩ := List.mem_map.mp hp
      have := ((mem_index_byBuf inp k v q).mp hq).1
      simp only; omega

theorem index_bySlot (inp : DeriveInput) (v k : Nat) :
    (inp.index (v + 1)).bySlot.getD k [] =
      (if inp.slot v = some k then [v] else []) ++ (inp.index v).bySlot.getD k [] := by
  simp only [index, DIndex.add]
  split
  · rename_i k' hk
    rw [Std.HashMap.getD_insert]
    by_cases h : k' = k
    · subst h; simp [hk]
    · have : (k' == k) = false := by simpa using h
      simp [this, hk, h]
  · rename_i hk
    simp [hk]

theorem mem_index_bySlot (inp : DeriveInput) (k : Nat) : ∀ (v w : Nat),
    w ∈ (inp.index v).bySlot.getD k [] ↔ w < v ∧ inp.slot w = some k
  | 0, w => by simp [index]
  | v + 1, w => by
    rw [index_bySlot, List.mem_append, mem_index_bySlot inp k v]
    constructor
    · rintro (h | ⟨hw, hs⟩)
      · split at h
        · rename_i hs; obtain rfl := List.mem_singleton.mp h; exact ⟨by omega, hs⟩
        · simp at h
      · exact ⟨by omega, hs⟩
    · rintro ⟨hw, hs⟩
      by_cases h : w = v
      · subst h; left; simp [hs]
      · exact .inr ⟨by omega, hs⟩

theorem pairwise_index_bySlot (inp : DeriveInput) (k : Nat) : ∀ v : Nat,
    ((inp.index v).bySlot.getD k []).Pairwise (fun p q => q < p)
  | 0 => by simp [index]
  | v + 1 => by
    rw [index_bySlot, List.pairwise_append]
    refine ⟨by split <;> simp, pairwise_index_bySlot inp k v, ?_⟩
    intro p hp q hq
    have := ((mem_index_bySlot inp k v q).mp hq).1
    split at hp
    · obtain rfl := List.mem_singleton.mp hp; exact this
    · simp at hp

/-- `allEdges` gives each event the edges `edges` does. -/
theorem allEdges_fold (inp : DeriveInput) : ∀ n : Nat,
    (List.range n).foldl (fun (st : DIndex × Array (List Nat)) v =>
      (st.1.add inp v, st.2.push (inp.edgesWith st.1 v))) ({}, #[]) =
      (inp.index n, ((List.range n).map inp.edges).toArray)
  | 0 => by simp [index]
  | n + 1 => by
    rw [List.range_succ, List.foldl_append, allEdges_fold inp n]
    simp [index, edges]

theorem allEdges_getElem (inp : DeriveInput) {n v : Nat} (hv : v < n) :
    (inp.allEdges n)[v]! = inp.edges v := by
  simp [allEdges, allEdges_fold, hv]

end DeriveInput

/-! ### The order is the rule's -/

/-- `g` with edges `E v` added into each event `v`. -/
def DepGraph.addEdges (g : DepGraph) (E : Nat → List Nat) : DepGraph :=
  ⟨g.preds.mapIdx fun v ps => ps ++ E v⟩

theorem DepGraph.predsOf_addEdges (g : DepGraph) (E : Nat → List Nat) (v : Nat) :
    (g.addEdges E).predsOf v = if v < g.size then g.predsOf v ++ E v else [] := by
  simp only [DepGraph.predsOf, DepGraph.addEdges, Array.getElem?_mapIdx, DepGraph.size]
  by_cases h : v < g.preds.size
  · simp [h]
  · simp [h]

namespace DeriveInput

theorem mem_edges (inp : DeriveInput) (v u : Nat) :
    u ∈ inp.edges v ↔
      (u ∈ inp.vals v ∧ u < v ∧ inp.ord u v = true) ∨
      (∃ a ∈ inp.accs v, u ∈ scanMem (inp.ord · v) (inp.covers · v) inp.isEnd inp.ends a
          ((inp.index v).byBuf.getD a.buf []) a.ranges []) ∨
      (∃ k, inp.slot v = some k ∧
        u ∈ scanSlot (inp.ord · v) (inp.covers · v) ((inp.index v).bySlot.getD k [])) := by
  simp only [edges, edgesWith, List.mem_append, List.mem_filter, List.mem_flatMap,
    Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ((h | h) | h)
    · exact .inl ⟨h.1, h.2.1, h.2.2⟩
    · exact .inr (.inl h)
    · split at h
      · rename_i k hk; exact .inr (.inr ⟨k, hk, h⟩)
      · simp at h
  · rintro (h | h | ⟨k, hk, h⟩)
    · exact .inl (.inl ⟨h.1, h.2.1, h.2.2⟩)
    · exact .inl (.inr h)
    · right; rw [hk]; exact h

theorem fullEdge_iff (inp : DeriveInput) (u v : Nat) :
    inp.fullEdge u v = true ↔ u < v ∧ inp.ord u v = true ∧
      (u ∈ inp.vals v ∨
       (∃ a ∈ inp.accs v, ∃ b ∈ inp.accs u, a.buf = b.buf ∧ conflictKinds a b = true ∧
          rangesMeet a.ranges b.ranges = true) ∨
       (∃ k, inp.slot v = some k ∧ inp.slot u = some k)) := by
  simp only [fullEdge, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.contains_iff_mem,
    List.any_eq_true, beq_iff_eq, Option.isSome_iff_exists]
  constructor
  · rintro ⟨⟨h1, h2⟩, (h3 | ⟨a, ha, b, hb, ⟨hab, hk⟩, hm⟩) | ⟨⟨k, hk⟩, hs⟩⟩
    · exact ⟨h1, h2, .inl h3⟩
    · exact ⟨h1, h2, .inr (.inl ⟨a, ha, b, hb, hab, hk, hm⟩)⟩
    · exact ⟨h1, h2, .inr (.inr ⟨k, hk, hs.trans hk⟩)⟩
  · rintro ⟨h1, h2, h3 | ⟨a, ha, b, hb, hab, hk, hm⟩ | ⟨k, hk, hs⟩⟩
    · exact ⟨⟨h1, h2⟩, .inl (.inl h3)⟩
    · exact ⟨⟨h1, h2⟩, .inl (.inr ⟨a, ha, b, hb, ⟨hab, hk⟩, hm⟩)⟩
    · exact ⟨⟨h1, h2⟩, .inr ⟨⟨k, hk⟩, hs.trans hk.symm⟩⟩

/-- **Every edge the derivation gives is one of the rule's.** -/
theorem edges_sound (inp : DeriveInput) {u v : Nat} (h : u ∈ inp.edges v) :
    inp.fullEdge u v = true := by
  rw [fullEdge_iff]
  rcases (mem_edges inp v u).mp h with ⟨hv, hlt, ho⟩ | ⟨a, ha, hs⟩ | ⟨k, hk, hs⟩
  · exact ⟨hlt, ho, .inl hv⟩
  · obtain ⟨b, hm, hc, hr, ho⟩ := scanMem_sub _ _ _ _ a _ _ _ u hs
    obtain ⟨hlt, hb, hbuf⟩ := (mem_index_byBuf inp a.buf v (u, b)).mp hm
    exact ⟨hlt, ho, .inr (.inl ⟨a, ha, b, hb, hbuf.symm, hc, hr⟩)⟩
  · obtain ⟨hm, ho⟩ := scanSlot_sub _ _ _ u hs
    obtain ⟨hlt, hsu⟩ := (mem_index_bySlot inp k v u).mp hm
    exact ⟨hlt, ho, .inr (.inr ⟨k, hk, hsu⟩)⟩

/-- **Every edge of the rule is a path of the derivation's edges** (with `g`'s). -/
theorem edges_reach (inp : DeriveInput) (ok : inp.Ok) (g : DepGraph) :
    ∀ v, v < g.size → ∀ u, inp.fullEdge u v = true → DepGraph.Reach (g.addEdges inp.edges) u v := by
  intro v
  induction v using Nat.strongRecOn with
  | _ v ih =>
  intro hv u h
  have edge : ∀ w, w ∈ inp.edges v → DepGraph.Reach (g.addEdges inp.edges) w v := fun w hw =>
    .single (by simp only [DepGraph.predsOf_addEdges, hv, ↓reduceIte]; exact List.mem_append_right _ hw)
  obtain ⟨hlt, hu, h3 | ⟨a, ha, b, hb, hab, hk, hm⟩ | ⟨k, hk, hs⟩⟩ := (fullEdge_iff inp u v).mp h
  · exact edge u ((mem_edges inp v u).mpr (.inl ⟨h3, hlt, hu⟩))
  · -- A conflict: `u` is given, or a covering write `w` after it is, which `u` reaches.
    obtain ⟨x, hxa, hxb⟩ := inR_of_rangesMeet hm
    have hmem : (u, b) ∈ (inp.index v).byBuf.getD a.buf [] :=
      (mem_index_byBuf inp a.buf v (u, b)).mpr ⟨hlt, hb, hab.symm⟩
    rcases scanMem_complete (inp.ord · v) (inp.covers · v) inp.isEnd inp.ends a ok.endsEnd x u b hk
        hm hxb hu (fun _ => False) _ a.ranges [] hmem (.inl hxa) with
      hs | ⟨p, hc, hw, hxp, he, hq | ⟨hin, pre, post, hsp, hp⟩⟩
    · exact edge u ((mem_edges inp v u).mpr (.inr (.inl ⟨a, ha, hs⟩)))
    · exact hq.elim
    · have hpe : p.1 ∈ inp.edges v := (mem_edges inp v p.1).mpr (.inr (.inl ⟨a, ha, hin⟩))
      have hpm : p ∈ (inp.index v).byBuf.getD a.buf [] := by rw [hsp]; exact List.mem_append_left _ hp
      obtain ⟨hpv, hpa, hpbuf⟩ := (mem_index_byBuf inp a.buf v p).mp hpm
      have hle : u ≤ p.1 := by
        have hpw := pairwise_index_byBuf inp a.buf v
        rw [hsp, List.pairwise_append] at hpw
        exact hpw.2.2 p hp (u, b) List.mem_cons_self
      rcases Nat.lt_or_eq_of_le hle with hlt' | heq
      · have hfull : inp.fullEdge u p.1 = true := by
          rw [fullEdge_iff]
          refine ⟨hlt', ok.cover u p.1 v hc hu he, .inr (.inl ⟨p.2, hpa, b, hb, ?_, ?_, ?_⟩)⟩
          · rw [hpbuf, ← hab]
          · simp [conflictKinds, hw]
          · exact rangesMeet_of_inR hxp hxb
        exact (ih p.1 hpv (Nat.lt_trans hpv hv) u hfull).trans (edge p.1 hpe)
      · rw [heq]; exact edge p.1 hpe
  · -- One subchannel and direction: `u` is given, or a covering transfer `w` after it is.
    have hmem : u ∈ (inp.index v).bySlot.getD k [] := (mem_index_bySlot inp k v u).mpr ⟨hlt, hs⟩
    rcases scanSlot_complete (inp.ord · v) (inp.covers · v) u hu _ hmem with
      h' | ⟨w, hw, hc, pre, post, hsp, hwp⟩
    · exact edge u ((mem_edges inp v u).mpr (.inr (.inr ⟨k, hk, h'⟩)))
    · have hwe : w ∈ inp.edges v := (mem_edges inp v w).mpr (.inr (.inr ⟨k, hk, hw⟩))
      have hwm : w ∈ (inp.index v).bySlot.getD k [] := by rw [hsp]; exact List.mem_append_left _ hwp
      obtain ⟨hwv, hws⟩ := (mem_index_bySlot inp k v w).mp hwm
      have huw : u < w := by
        have hpw := pairwise_index_bySlot inp k v
        rw [hsp, List.pairwise_append] at hpw
        exact hpw.2.2 w hwp u List.mem_cons_self
      have hfull : inp.fullEdge u w = true := by
        rw [fullEdge_iff]
        exact ⟨huw, ok.cover u w v hc hu (ok.slotEnds u w k hs hws), .inr (.inr ⟨k, hws, hs⟩)⟩
      exact (ih w hwv (Nat.lt_trans hwv hv) u hfull).trans (edge w hwe)

/-- When no pair is ordered, the derivation gives no edge. -/
theorem edges_nil (inp : DeriveInput) (h : ∀ u v, inp.ord u v = false) (v : Nat) :
    inp.edges v = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro u hu
  rcases (mem_edges inp v u).mp hu with ⟨-, -, ho⟩ | ⟨a, -, hs⟩ | ⟨k, -, hs⟩
  · simp [h] at ho
  · obtain ⟨_, _, _, _, ho⟩ := scanMem_sub _ _ _ _ a _ _ _ u hs
    simp [h] at ho
  · obtain ⟨_, ho⟩ := scanSlot_sub _ _ _ u hs
    simp [h] at ho

/-- **The reduction keeps the rule's order**: added to any graph, the derivation's edges reach
exactly what the rule's every edge reaches. -/
theorem reach_edges_iff (inp : DeriveInput) (ok : inp.Ok) (g : DepGraph) (u v : Nat) :
    DepGraph.Reach (g.addEdges inp.edges) u v ↔ DepGraph.Reach (g.addEdges inp.fullEdges) u v := by
  constructor
  · intro r
    refine r.mono fun w x hw => ?_
    rw [DepGraph.predsOf_addEdges] at hw ⊢
    by_cases hx : x < g.size
    · simp only [hx, ↓reduceIte] at hw ⊢
      rcases List.mem_append.mp hw with hg | he
      · exact List.mem_append_left _ hg
      · have hf := edges_sound inp he
        refine List.mem_append_right _ (List.mem_filter.mpr ⟨?_, hf⟩)
        exact List.mem_range.mpr ((fullEdge_iff inp w x).mp hf).1
    · simp [hx] at hw
  · intro r
    induction r with
    | refl => exact .refl _
    | @step w x _ hp ih =>
      rw [DepGraph.predsOf_addEdges] at hp
      by_cases hx : x < g.size
      · simp only [hx, ↓reduceIte] at hp
        rcases List.mem_append.mp hp with hg | hf
        · exact .step ih (by simp only [DepGraph.predsOf_addEdges, hx, ↓reduceIte]; exact List.mem_append_left _ hg)
        · exact ih.trans (edges_reach inp ok g x hx w (List.mem_filter.mp hf).2)
      · simp [hx] at hp

end DeriveInput

/-! ### For a program -/

theorem endsOf_isSome {a b : Option EpShape} (h : endsOf a b = true) : b.isSome = true := by
  cases a <;> cases b <;> simp_all [endsOf]

theorem endsOf_same_dir {a b : EpShape} (h : a.isPut = b.isPut) : endsOf (some a) (some b) = false := by
  simp [endsOf, h]

/-- With nothing written without `async` and no hierarchy op without it, no event is either. -/
theorem IProgram.quiet (ctx : IRContext OpCode) (ip : IProgram)
    (h : (List.range (max ip.prog.events.size ip.ctxs.size)).any
      (fun v => ip.derivedEv v || !(ip.syncScopesOf ctx v).isEmpty) = false) (w : Nat) :
    ip.derivedEv w = false ∧ ip.syncScopesOf ctx w = [] := by
  by_cases hw : w < max ip.prog.events.size ip.ctxs.size
  · have := List.any_eq_false.mp h w (List.mem_range.mpr hw)
    simp only [Bool.or_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, not_or,
      Bool.not_eq_true] at this
    exact ⟨this.1, by simpa using this.2⟩
  · have he : ip.prog.events[w]? = none := Array.getElem?_eq_none (by omega)
    have hc : ip.ctxs[w]? = none := Array.getElem?_eq_none (by omega)
    simp [IProgram.derivedEv, IProgram.syncScopesOf, IProgram.threadOf, he, hc]

/-- The program meets what the reduction needs. -/
theorem IProgram.deriveInput_ok (ctx : IRContext OpCode) (ip : IProgram) :
    (ip.deriveInput ctx).Ok := by
  constructor
  · intro u w h
    exact endsOf_isSome h
  · intro u w v hc hu he
    simp only [IProgram.deriveInput, Bool.and_eq_true, Bool.not_eq_true',
      Bool.or_eq_true, beq_iff_eq] at hc hu he ⊢
    obtain ⟨⟨hd, hp⟩, hsw⟩ := hc
    obtain ⟨⟨_, htc⟩, hsu⟩ := hu
    refine ⟨⟨⟨.inl (.inr hd), he⟩, ?_⟩, hsu.trans hsw.symm⟩
    cases h : threadsConcurrent (ip.threadOf u) (ip.threadOf w)
    · rfl
    · exact absurd (threadsConcurrent_prefix (List.isPrefixOf_iff_prefix.mp hp) h) (by simp [htc])
  · intro u w k hu hw
    simp only [IProgram.deriveInput, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hu hw ⊢
    obtain ⟨a, ha, ka, -, rfl⟩ := hu
    obtain ⟨b, hb, kb, -, hk⟩ := hw
    rw [ha, hb]
    apply endsOf_same_dir
    cases hpa : a.isPut <;> cases hpb : b.isPut <;> simp [hpa, hpb] at hk ⊢ <;> omega
  · intro h u v
    have hu := IProgram.quiet ctx ip h u
    have hv := IProgram.quiet ctx ip h v
    simp only [IProgram.deriveInput, hu.1, hv.1, hu.2, hv.2]
    simp

/-- `deriveOrder`'s graph is the program's with `edges` added. -/
theorem IProgram.deriveOrder_graph (ctx : IRContext OpCode) (ip : IProgram) :
    (ip.deriveOrder ctx).prog.graph = ip.prog.graph.addEdges (ip.deriveInput ctx).edges := by
  by_cases hact : (ip.deriveInput ctx).active = true
  · simp only [IProgram.deriveOrder, hact, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      Program.graph, DepGraph.addEdges, DepGraph.mk.injEq]
    apply Array.ext
    · simp
    · intro i h1 h2
      simp only [Array.size_map, Array.size_mapIdx] at h1
      simp [DeriveInput.allEdges_getElem _ h1]
  · -- Nothing is derived, and the rule gives no edge either.
    have hf : (ip.deriveInput ctx).active = false := by simpa using hact
    have hnil := DeriveInput.edges_nil _ ((IProgram.deriveInput_ok ctx ip).inactive hf)
    simp only [IProgram.deriveOrder, hf, Bool.not_false, ↓reduceIte, Program.graph,
      DepGraph.addEdges, DepGraph.mk.injEq]
    apply Array.ext
    · simp
    · intro i h1 h2
      simp [hnil]

/-- **D77's order**: `deriveOrder` orders exactly what the program's own edges and every edge of
the rule (`DeriveInput.fullEdge`) order together. -/
theorem IProgram.deriveOrder_reach_iff (ctx : IRContext OpCode) (ip : IProgram) (u v : Nat) :
    DepGraph.Reach (ip.deriveOrder ctx).prog.graph u v ↔
      DepGraph.Reach (ip.prog.graph.addEdges (ip.deriveInput ctx).fullEdges) u v := by
  rw [IProgram.deriveOrder_graph]
  exact DeriveInput.reach_edges_iff _ (IProgram.deriveInput_ok ctx ip) _ u v

end

end AirFormal
