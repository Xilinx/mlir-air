module

public import AirFormal.ChanRange
public import AirFormal.ChanEventReach

namespace AirFormal

@[expose] public section

/-! # Scratch buffers a herd's cores each get a copy of (D72)

An L1 buffer allocated outside a herd is one buffer its cores share (D46), unless each core
writes every element it reads before reading it, and the cores do not wait for each other: then
each core gets a copy of its own (D72). The extraction gives each core a fresh buffer; here is why
its contents do not matter, and the check that each copy is written before it is read.

- `KillsBeforeUse`: every label that reads an element of the buffer comes, in every execution,
  after another label that writes that element.
- `Run.scratch_irrelevant`, `scratch_irrelevant`: then the initial contents of the buffer change
  nothing outside it, in any execution, complete or not.
- `killsOk`: the check, on one execution and orders a sound `reach` proves
  (`killsBeforeUse_of_killsOk`).
-/

namespace Chan

variable {V : Type} {p : Prog}

/-- Every label of `S` that reads an element of buffer `b` comes, in every execution, after
another label that writes that element. -/
def KillsBeforeUse (p : Prog) (fp : LFp) (S : Label → Prop) (b : Nat) : Prop :=
  ∀ y x, S y → x.1 = b → LReads fp y x → ∃ w, w ≠ y ∧ HB p w y ∧ LWrites fp w x

/-- **What a killed buffer holds at the start changes nothing outside it.** Two memories that
agree outside the buffers of `B` (and on what was written there already) still agree there after
the same labels fire. -/
theorem Run.scratch_irrelevant {fp : LFp} {eff : Label → Mem V → Mem V} (hfr : LFramed fp eff)
    {B : Nat → Prop} {F t G : List Label} (r : Run p F t G) (hi : Inv p F)
    (hk : ∀ b, B b → KillsBeforeUse p fp (· ∈ t) b) {m m' : Mem V}
    (hm : ∀ x, ¬ B x.1 ∨ (∃ w ∈ F, LWrites fp w x) → m x = m' x) :
    ∀ x, ¬ B x.1 ∨ (∃ w ∈ G, LWrites fp w x) → runL eff t m x = runL eff t m' x := by
  induction r generalizing m m' with
  | nil => exact hm
  | @cons F l t G he _ rest ih =>
    have hk' : ∀ b, B b → KillsBeforeUse p fp (· ∈ t) b := fun b hb y x hy =>
      hk b hb y x (List.mem_cons_of_mem _ hy)
    -- What `l` reads is the same in both: outside `B`, or written before `l`.
    have hin : ∀ z, LReads fp l z → m z = m' z := by
      intro z hz
      by_cases hb : B z.1
      · obtain ⟨w, hne, hhb, hw⟩ := hk z.1 hb l z (List.mem_cons_self ..) rfl hz
        exact hm z (Or.inr ⟨w, hhb.before hi hne he, hw⟩)
      · exact hm z (Or.inl hb)
    have step : ∀ x, ¬ B x.1 ∨ (∃ w ∈ l :: F, LWrites fp w x) → eff l m x = eff l m' x := by
      intro x hx
      by_cases hw : LWrites fp l x
      · exact hfr.inputs l m m' hin x hw
      · rw [hfr.outside l m x hw, hfr.outside l m' x hw]
        apply hm
        rcases hx with hx | ⟨w, hwF, hwx⟩
        · exact Or.inl hx
        · simp only [List.mem_cons] at hwF
          rcases hwF with rfl | hwF
          · exact absurd hwx hw
          · exact Or.inr ⟨w, hwF, hwx⟩
    exact ih (hi.cons he) hk' step

/-- **D72 for a whole execution**: memories that differ only in buffers of `B`, each killed
before use, end the same outside those buffers. -/
theorem scratch_irrelevant {fp : LFp} {eff : Label → Mem V → Mem V} (hfr : LFramed fp eff)
    {B : Nat → Prop} {t G : List Label} (r : Run p [] t G)
    (hk : ∀ b, B b → KillsBeforeUse p fp (· ∈ t) b) {m m' : Mem V}
    (hm : ∀ x, ¬ B x.1 → m x = m' x) :
    ∀ x, ¬ B x.1 → runL eff t m x = runL eff t m' x := fun x hx =>
  r.scratch_irrelevant hfr Inv.nil hk
    (fun y hy => hy.elim (hm y) fun ⟨_, hw, _⟩ => absurd hw (List.not_mem_nil)) x (Or.inl hx)

/-! ### The check -/

/-- On the execution `t`: every label reading an element of buffer `b` has another label writing
that element that `reach` puts before it. -/
def killsOk (reach : Nat → Nat → Bool) (rfp : RFp) (t : List Label) (b : Nat) : Bool :=
  let arr := t.toArray
  let wpos := (List.range arr.size).filter fun i => match arr[i]? with
    | some w => (rfp w).any fun a => a.buf == b && a.kind == .write
    | none => false
  (List.range arr.size).all fun j => match arr[j]? with
    | none => true
    | some y => (rfp y).all fun a => a.buf != b || a.kind == .write || a.elems.all fun q =>
        wpos.any fun i => match arr[i]? with
          | some w => w != y && reach i j && lwritesBR rfp w (b, q)
          | none => false

/-- **The check is sound**, for any `reach` whose answers are orders of every execution. -/
theorem killsBeforeUse_of_killsOk {reach : Nat → Nat → Bool} {rfp : RFp} {t : List Label} {b : Nat}
    (hr : ∀ i j, reach i j = true → PosHB p t i j) (h : killsOk reach rfp t b = true) :
    KillsBeforeUse p (toLFp rfp) (· ∈ t) b := by
  intro y x hy hxb hrd
  obtain ⟨j, hj, hjy⟩ := List.getElem_of_mem hy
  have hjy' : t.toArray[j]? = some y := by simp [hjy.symm, hj]
  simp only [killsOk, List.all_eq_true, List.mem_range, List.size_toArray] at h
  have hj' := h j hj
  rw [hjy'] at hj'
  obtain ⟨a', ha', hak, hab, hax⟩ := hrd
  simp only [toLFp, List.mem_map] at ha'
  obtain ⟨a, ha, rfl⟩ := ha'
  simp only [List.all_eq_true] at hj'
  have hc := hj' a ha
  simp only [RAcc.toAccess] at hak hab hax
  have hbb : (a.buf != b) = false := by simp [hab, hxb]
  have hkk : (a.kind == .write) = false := by simp [hak]
  rw [hbb, hkk, Bool.false_or, Bool.false_or, List.all_eq_true] at hc
  have hq := hc x.2 hax
  simp only [List.any_eq_true, List.mem_filter, List.mem_range] at hq
  obtain ⟨i, ⟨_, _⟩, hi⟩ := hq
  cases hai : t.toArray[i]? with
  | none => rw [hai] at hi; exact absurd hi (by simp)
  | some w =>
    rw [hai] at hi
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hi
    obtain ⟨⟨hne, hreach⟩, hw⟩ := hi
    have hti : t[i]? = some w := by simpa using hai
    obtain ⟨w', hw', hhb⟩ := hr i j hreach y (by simpa using hjy')
    rw [hti] at hw'
    cases hw'
    refine ⟨w, hne, hhb, ?_⟩
    have := lwritesB_iff.mp (lwritesB_of_R hw)
    rwa [show ((b, x.2) : Loc) = x from by rw [← hxb]] at this

/-! ### Every complete execution -/

/-- **D72 in every complete execution**: when one complete execution shows each buffer of `B`
killed before use, every complete execution ends the same outside those buffers, whatever they
hold at the start. Complete executions fire the same labels (as in `deterministic`). -/
theorem scratch_irrelevant_complete {fp : LFp} {eff : Label → Mem V → Mem V} (hw : WF p)
    (hfr : LFramed fp eff) {B : Nat → Prop} {t G t' G' : List Label}
    (h : Run p [] t G) (d : Done p G) (h' : Run p [] t' G') (d' : Done p G')
    (hk : ∀ b, B b → KillsBeforeUse p fp (· ∈ t) b) {m m' : Mem V}
    (hm : ∀ x, ¬ B x.1 → m x = m' x) :
    ∀ x, ¬ B x.1 → runL eff t' m x = runL eff t' m' x := by
  have i := h.inv Inv.nil
  have i' := h'.inv Inv.nil
  have sub : ∀ y, y ∈ t' → y ∈ t := fun y hy => by
    have hyG' : y ∈ G' := (h'.mem y).mpr (Or.inl hy)
    have hyG : y ∈ G := fired_of_needed hw i d (needed_of_en i' (i' y hyG'))
    simpa using (h.mem y).mp hyG
  exact scratch_irrelevant hfr h' (fun b hb y x hy => hk b hb y x (sub y hy)) hm

/-- **The check as `air-veir` runs it**: on an execution `checkH` shows complete, with orders from
the event graph (`labelReach`), `killsOk` for each buffer of `B` makes their contents at the start
irrelevant outside them in every complete execution. -/
theorem scratch_irrelevant_of_killsOk {rfp : RFp} {eff : Label → Mem V → Mem V}
    {idx : Array (List Nat)} {t : List Label} {B : Nat → Prop}
    (hw : wfB p = true) (hfr : LFramed (toLFp rfp) eff) (hc : checkH p idx t = some true)
    (hk : ∀ b, B b → killsOk (labelReach p idx localDepth (evGraph p idx) (evGraph p idx).reachRows
      t.toArray) rfp t b = true)
    {t' G' : List Label} (h' : Run p [] t' G') (d' : Done p G') {m m' : Mem V}
    (hm : ∀ x, ¬ B x.1 → m x = m' x) :
    ∀ x, ¬ B x.1 → runL eff t' m x = runL eff t' m' x := by
  obtain ⟨G, r, d⟩ := checkH_true hc
  exact scratch_irrelevant_complete (wf_of_wfB hw) hfr r d h' d'
    (fun b hb => killsBeforeUse_of_killsOk (fun _ _ hr => labelReach_sound rfl rfl hr) (hk b hb)) hm

end Chan

end

end AirFormal
