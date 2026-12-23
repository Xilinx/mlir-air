module

public import AirFormal.ChanGlue
public import AirFormal.GlueFacts

namespace AirFormal

open Veir

@[expose] public section

/-! # The effects of labels stay within their footprints

The proven checks assume each label's effect is framed by its footprint (`Chan.LFramed`):
what it writes depends only on what its footprint reads. Here that is proven of the
extraction's own code (`IProgram.fireLabel`), label by label, for the footprints
`IProgram.labelRFp` gives.

- `fireLabel_read`, `readElem_congr`: the read of a stream element (`Chan.Label.read`) writes only
  its slot, and gives the same value, or the same fault, on two states that agree wherever its
  footprint reads.
- `fireLabel_pull`, `fireLabel_xfer`, `dstPos_congr`, `dstPos_written`, `pull_reads`,
  `xfer_reads`: the write of a stream element at one slot or at all of them puts its slot's value
  where `dstPos` says and nowhere else; that place is one its footprint writes, and it depends only
  on what its footprint reads, as does the value.
- `LabelFramed`, `Chan.LFramed` for one label on the states the extraction runs, holds for
  `start`, `push`, `read`, `pull`, `xfer`, and the finish of a DMA split into streams, a put, a
  get and an issue. The finish of an `air.execute` or synchronous op body, and of a DMA kept
  whole, are in `GlueExec.lean`.
-/

/-- Two states agree at a location, as the footprints name the state: a slot of an element in
flight (`slotBuf`), an event's results and an issue's offset (`resultBuf`, by event), or memory. -/
def LState.AgreeAt (ip : IProgram) (s s' : LState) (x : Loc) : Prop :=
  if x.1 = ip.slotBuf then 0 ≤ x.2 → s.slots[x.2.toNat]? = s'.slots[x.2.toNat]?
  else if x.1 = ip.resultBuf then 0 ≤ x.2 →
    (∀ i : Nat, s.m.results[(x.2.toNat, i)]? = s'.m.results[(x.2.toNat, i)]?) ∧
      s.shifts[x.2.toNat]? = s'.shifts[x.2.toNat]?
  else s.m.mem[x]? = s'.m.mem[x]?

theorem resolve_congr {m m' : MState} {h : HVal}
    (hr : ∀ e i, h = .result e i → m.results[(e, i)]? = m'.results[(e, i)]?) :
    m.resolve h = m'.resolve h := by
  cases h with
  | tok => rfl
  | val => rfl
  | result e i => simpa [MState.resolve] using hr e i rfl

/-- A run-time offset reads only the event results it names. -/
theorem dynValue_congr {m m' : MState} {dyn : List (HVal × Int)}
    (hr : ∀ p ∈ dyn, ∀ e i, p.1 = .result e i → m.results[(e, i)]? = m'.results[(e, i)]?) :
    dynValue m dyn = dynValue m' dyn := by
  unfold dynValue
  generalize (0 : Int) = a
  induction dyn generalizing a with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨h, st⟩ := p
    simp only [List.foldlM_cons]
    rw [resolve_congr (fun e i he => hr (h, st) (List.mem_cons_self ..) e i he)]
    cases m'.resolve h >>= Val.toInt? with
    | none => rfl
    | some v =>
      simp only [Option.bind_eq_bind, Option.bind_some]
      exact ih (fun q hq => hr q (List.mem_cons_of_mem _ hq)) _

/-- A read footprint entry covers `x`. -/
theorem lreadsBR_of_mem {rfp : Chan.RFp} {l : Chan.Label} {a : RAcc} {x : Loc}
    (ha : a ∈ rfp l) (hk : a.kind = .read) (hb : a.buf = x.1)
    (hx : Chan.inRanges a.ranges x.2 = true) : Chan.lreadsBR rfp l x = true := by
  simp only [Chan.lreadsBR, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  exact ⟨a, ha, ⟨hk, hb⟩, hx⟩

theorem inRanges_one {q : Int} : Chan.inRanges [(q, q + 1)] q = true := by
  simp [Chan.inRanges]; omega

theorem inRanges_whole {p n : Int} (h0 : 0 ≤ p) (h1 : p < n) : Chan.inRanges [(0, n)] p = true := by
  simp [Chan.inRanges]; omega

/-- **The read of a stream element is framed by its footprint.** On two states that agree
wherever `labelRFp` says the read reads, with the same buffers deallocated, `readElem` gives the
same value or the same fault. -/
theorem readElem_congr (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (s s' : LState) (k : Nat)
    (hfr : s.m.freed = s'.m.freed)
    (hbuf : ∀ b q, cm.srcLocAt k = some (b, q) → b < ip.buffers.size)
    (ha : ∀ x, Chan.lreadsBR (ip.labelRFp ca cm r0) (.read k) x = true → LState.AgreeAt ip s s' x) :
    ip.readElem cm s k = ip.readElem cm s' k := by
  have hslot : ∀ b, b < ip.buffers.size → b ≠ ip.slotBuf := fun b hb h => by
    simp [IProgram.slotBuf] at h; omega
  have hres : ∀ b, b < ip.buffers.size → b ≠ ip.resultBuf := fun b hb h => by
    simp [IProgram.resultBuf] at h; omega
  have hrs : ip.resultBuf ≠ ip.slotBuf := by simp [IProgram.resultBuf, IProgram.slotBuf]
  -- A result the footprint reads agrees.
  have resAgree : ∀ e : Nat, Chan.lreadsBR (ip.labelRFp ca cm r0) (.read k) (ip.resultBuf, (e : Int)) = true →
      (∀ i : Nat, s.m.results[(e, i)]? = s'.m.results[(e, i)]?) ∧ s.shifts[e]? = s'.shifts[e]? := by
    intro e he
    have := ha _ he
    simpa [LState.AgreeAt, hrs] using this
  -- A memory location the footprint reads agrees.
  have memAgree : ∀ b p, b < ip.buffers.size →
      Chan.lreadsBR (ip.labelRFp ca cm r0) (.read k) (b, p) = true → s.m.mem[(b, p)]? = s'.m.mem[(b, p)]? := by
    intro b p hb he
    have := ha _ he
    simpa [LState.AgreeAt, hslot b hb, hres b hb] using this
  unfold IProgram.readElem
  simp only [hfr]
  split
  · rfl
  · cases hloc : cm.srcLocAt k with
    | none => rfl
    | some bq =>
      obtain ⟨b', q⟩ := bq
      have hb' := hbuf b' q hloc
      simp only
      obtain ⟨dyn, hdyn⟩ : ∃ d, cm.srcDynAt k = d := ⟨_, rfl⟩
      rw [hdyn]
      -- The footprint of this read, as `labelRFp` lists it.
      have hfp : ip.labelRFp ca cm r0 (.read k) =
          (match cm.srcShiftAt k with
            | some i => [⟨ip.slotBuf, .write, [(Int.ofNat k, Int.ofNat k + 1)]⟩,
                ⟨b', .read, [(0, (ip.buffers[b']!.type.numel : Int))]⟩,
                ⟨ip.resultBuf, .read, [(Int.ofNat i, Int.ofNat i + 1)]⟩] ++
                dyn.filterMap fun (h, _) => match h with
                  | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
                  | _ => none
            | none =>
              if dyn.isEmpty then [⟨ip.slotBuf, .write, [(Int.ofNat k, Int.ofNat k + 1)]⟩, ⟨b', .read, [(q, q + 1)]⟩]
              else [⟨ip.slotBuf, .write, [(Int.ofNat k, Int.ofNat k + 1)]⟩,
                ⟨b', .read, [(0, (ip.buffers[b']!.type.numel : Int))]⟩] ++
                dyn.filterMap fun (h, _) => match h with
                  | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
                  | _ => none) := by
        simp only [IProgram.labelRFp, hloc, hdyn]
        cases cm.srcShiftAt k <;> rfl
      -- Every result a run-time offset reads is in the footprint, when there is one.
      have dynIn : ∀ p ∈ dyn, ∀ e i, p.1 = .result e i →
          Chan.lreadsBR (ip.labelRFp ca cm r0) (.read k) (ip.resultBuf, (e : Int)) = true := by
        intro p hp e i he
        apply lreadsBR_of_mem (a := ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩) _ rfl rfl
          (by simp [Chan.inRanges]; omega)
        rw [hfp]
        have hm : (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc) ∈
            dyn.filterMap (fun (h, _) => match h with
              | .result e _ => some (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc)
              | _ => none) := by
          rw [List.mem_filterMap]
          exact ⟨p, hp, by obtain ⟨h, st⟩ := p; simp only at he; subst he; rfl⟩
        have hne : dyn.isEmpty = false := by
          cases hd : dyn with
          | nil => simp [hd] at hp
          | cons _ _ => rfl
        cases cm.srcShiftAt k with
        | some i => simp only [List.mem_append]; exact Or.inr hm
        | none => simp only [hne, Bool.false_eq_true, ↓reduceIte, List.mem_append]; exact Or.inr hm
      rw [dynValue_congr (fun p hp e i he => (resAgree e (dynIn p hp e i he)).1 i)]
      cases hdv : dynValue s'.m dyn with
      | none => rfl
      | some d =>
        simp only
        cases hs : cm.srcShiftAt k with
        | some i =>
          have hin : Chan.lreadsBR (ip.labelRFp ca cm r0) (.read k) (ip.resultBuf, (i : Int)) = true := by
            apply lreadsBR_of_mem (a := ⟨ip.resultBuf, .read, [(Int.ofNat i, Int.ofNat i + 1)]⟩) _ rfl rfl
              (by simp [Chan.inRanges]; omega)
            rw [hfp, hs]; simp
          have hgd : s.shifts.getD i 0 = s'.shifts.getD i 0 := by
            simp only [Std.HashMap.getD_eq_getD_getElem?, (resAgree i hin).2]
          simp only [hgd]
          split
          · rfl
          · next hp =>
            simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_le, Int.not_lt] at hp
            congr 2
            apply memAgree b' _ hb'
            apply lreadsBR_of_mem (a := ⟨b', .read, [(0, (ip.buffers[b']!.type.numel : Int))]⟩) _ rfl rfl
              (inRanges_whole (by omega) (by omega))
            rw [hfp, hs]; simp
        | none =>
          simp only
          split
          · rfl
          · next hp =>
            simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_le, Int.not_lt] at hp
            congr 2
            apply memAgree b' _ hb'
            cases hd : dyn.isEmpty with
            | true =>
              have h0 : dyn = [] := List.isEmpty_iff.mp hd
              subst h0
              have hd0 : d = 0 := by
                have : dynValue s'.m [] = some (0 : Int) := rfl
                rw [this] at hdv; exact (Option.some.inj hdv).symm
              subst hd0
              apply lreadsBR_of_mem (a := ⟨b', .read, [(q, q + 1)]⟩) _ rfl rfl (by simp [Chan.inRanges]; omega)
              rw [hfp, hs]; simp
            | false =>
              apply lreadsBR_of_mem (a := ⟨b', .read, [(0, (ip.buffers[b']!.type.numel : Int))]⟩) _ rfl rfl
                (inRanges_whole (by omega) (by omega))
              rw [hfp, hs]; simp [hd]

/-- **The read of a stream element writes only its slot**: the value `readElem` gives, or a
fault. -/
theorem fireLabel_read (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (k : Nat) (h : s.m.fault = none) :
    ip.fireLabel ctx ca cm s (.read k) =
      match ip.readElem cm s k with
      | .ok v => { s with slots := s.slots.insert k v }
      | .error e => { s with m := { s.m with fault := some e } } := by
  simp only [IProgram.fireLabel, h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
    LState.takeSlots]
  cases ip.readElem cm s k <;> rfl

/-! ### Writes of stream elements -/

/-- Something `dstAccessR` says the write of element `k` at slot `i` does to `x`. -/
def DstDoes (ip : IProgram) (cm : ChanModel) (k i : Nat) (kind : AccessKind) (x : Loc) : Prop :=
  ∃ a ∈ cm.dstAccessR ip k i, a.kind = kind ∧ a.buf = x.1 ∧ Chan.inRanges a.ranges x.2 = true

/-- **Where a stream element is written depends only on what its footprint reads.** -/
theorem dstPos_congr (ip : IProgram) (cm : ChanModel) (s s' : LState) (k i : Nat)
    (hfr : s.m.freed = s'.m.freed)
    (ha : ∀ x, DstDoes ip cm k i .read x → LState.AgreeAt ip s s' x) :
    ip.dstPos cm s k i = ip.dstPos cm s' k i := by
  have hrs : ip.resultBuf ≠ ip.slotBuf := by simp [IProgram.resultBuf, IProgram.slotBuf]
  have resAgree : ∀ e : Nat, DstDoes ip cm k i .read (ip.resultBuf, (e : Int)) →
      (∀ j : Nat, s.m.results[(e, j)]? = s'.m.results[(e, j)]?) ∧ s.shifts[e]? = s'.shifts[e]? := by
    intro e he
    simpa [LState.AgreeAt, hrs] using ha _ he
  unfold IProgram.dstPos
  cases hat : cm.dstAt k i with
  | none => rfl
  | some bq =>
    obtain ⟨b, q₀⟩ := bq
    simp only
    obtain ⟨dyn, hdyn⟩ : ∃ d, cm.dstDynAt k i = d := ⟨_, rfl⟩
    rw [hdyn]
    have hacc : cm.dstAccessR ip k i =
        (match cm.dstShiftAt k i with
          | some iss => [⟨b, .write, [(0, (ip.buffers[b]!.type.numel : Int))]⟩,
              ⟨b, .read, [(0, (ip.buffers[b]!.type.numel : Int))]⟩] ++
              [⟨ip.resultBuf, .read, [(Int.ofNat iss, Int.ofNat iss + 1)]⟩] ++
              dyn.filterMap fun (h, _) => match h with
                | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
                | _ => none
          | none =>
            if dyn.isEmpty then [⟨b, .write, [(q₀, q₀ + 1)]⟩]
            else [⟨b, .write, [(0, (ip.buffers[b]!.type.numel : Int))]⟩,
              ⟨b, .read, [(0, (ip.buffers[b]!.type.numel : Int))]⟩] ++
              dyn.filterMap fun (h, _) => match h with
                | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
                | _ => none) := by
      simp only [ChanModel.dstAccessR, hat, hdyn]
      cases cm.dstShiftAt k i <;> rfl
    have dynIn : ∀ p ∈ dyn, ∀ e j, p.1 = .result e j → DstDoes ip cm k i .read (ip.resultBuf, (e : Int)) := by
      intro p hp e j he
      refine ⟨⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩, ?_, rfl, rfl,
        by simp [Chan.inRanges]; omega⟩
      have hm : (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc) ∈
          dyn.filterMap (fun (h, _) => match h with
            | .result e _ => some (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc)
            | _ => none) := by
        rw [List.mem_filterMap]
        exact ⟨p, hp, by obtain ⟨h, st⟩ := p; simp only at he; subst he; rfl⟩
      have hne : dyn.isEmpty = false := by
        cases hd : dyn with
        | nil => simp [hd] at hp
        | cons _ _ => rfl
      rw [hacc]
      cases cm.dstShiftAt k i with
      | some iss => simp only [List.mem_append]; exact Or.inr hm
      | none => simp only [hne, Bool.false_eq_true, ↓reduceIte, List.mem_append]; exact Or.inr hm
    rw [dynValue_congr (fun p hp e j he => (resAgree e (dynIn p hp e j he)).1 j)]
    cases dynValue s'.m dyn with
    | none => rfl
    | some d =>
      simp only [hfr]
      cases hs : cm.dstShiftAt k i with
      | none => rfl
      | some iss =>
        have hin : DstDoes ip cm k i .read (ip.resultBuf, (iss : Int)) := by
          refine ⟨⟨ip.resultBuf, .read, [(Int.ofNat iss, Int.ofNat iss + 1)]⟩, ?_, rfl, rfl,
            by simp [Chan.inRanges]; omega⟩
          rw [hacc, hs]; simp
        simp only [Option.map_some, Option.getD_some, Std.HashMap.getD_eq_getD_getElem?,
          (resAgree iss hin).2]

/-- **A stream element is written where its footprint says it writes.** -/
theorem dstPos_written (ip : IProgram) (cm : ChanModel) (s : LState) (k i b : Nat) (q : Int)
    (h : ip.dstPos cm s k i = .ok (some (b, q))) : DstDoes ip cm k i .write (b, q) := by
  unfold IProgram.dstPos at h
  cases hat : cm.dstAt k i with
  | none => simp [hat] at h
  | some bq =>
    obtain ⟨b₀, q₀⟩ := bq
    simp only [hat] at h
    obtain ⟨dyn, hdyn⟩ : ∃ d, cm.dstDynAt k i = d := ⟨_, rfl⟩
    rw [hdyn] at h
    cases hdv : dynValue s.m dyn with
    | none => simp [hdv] at h
    | some d =>
      simp only [hdv] at h
      split at h
      · simp at h
      · split at h
        · simp at h
        · next hp =>
          simp only [Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_le, Int.not_lt] at hp
          unfold DstDoes ChanModel.dstAccessR
          simp only [hat, hdyn]
          cases hs : cm.dstShiftAt k i with
          | some iss =>
            exact ⟨⟨b₀, .write, [(0, (ip.buffers[b₀]!.type.numel : Int))]⟩, by simp, rfl, rfl,
              inRanges_whole (by simp only [hs] at hp; omega) (by simp only [hs] at hp; omega)⟩
          | none =>
            cases hd : dyn.isEmpty with
            | true =>
              have h0 : dyn = [] := List.isEmpty_iff.mp hd
              subst h0
              have hd0 : d = 0 := by
                have : dynValue s.m [] = some (0 : Int) := rfl
                rw [this] at hdv; exact (Option.some.inj hdv).symm
              subst hd0
              exact ⟨⟨b₀, .write, [(q₀, q₀ + 1)]⟩, by simp, rfl, rfl, by simp [Chan.inRanges]; omega⟩
            | false =>
              exact ⟨⟨b₀, .write, [(0, (ip.buffers[b₀]!.type.numel : Int))]⟩, by simp, rfl, rfl,
                inRanges_whole (by simp only [hs] at hp; omega) (by simp only [hs] at hp; omega)⟩

/-- **The write of a stream element at one slot** puts its slot's value where `dstPos` says, and
changes nothing else, or faults. -/
theorem fireLabel_pull (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (k i : Nat) (h : s.m.fault = none) :
    ip.fireLabel ctx ca cm s (.pull k i) =
      match ip.dstPos cm s k i with
      | .ok none => s
      | .ok (some bq) => { s with m := { s.m with mem := s.m.mem.insert bq (s.slots[k]?.getD .undef) } }
      | .error e => { s with m := { s.m with fault := some e } } := by
  simp only [IProgram.fireLabel, h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
    LState.takeMem, LState.putMem]
  rcases ip.dstPos cm s k i with e | (_ | bq) <;> rfl

/-- **The write of a stream element at every slot at once** (a broadcast) puts its slot's value
where `dstPos` says for each slot, and changes nothing else, or faults. -/
theorem fireLabel_xfer (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (k : Nat) (h : s.m.fault = none) :
    ip.fireLabel ctx ca cm s (.xfer k) =
      match (List.range (cm.nDsts k)).mapM (ip.dstPos cm s k) with
      | .ok ps => { s with m := { s.m with
          mem := (ps.filterMap id).foldl (fun m bq => m.insert bq (s.slots[k]?.getD .undef)) s.m.mem } }
      | .error e => { s with m := { s.m with fault := some e } } := by
  simp only [IProgram.fireLabel, h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
    LState.takeMem, LState.putMem]
  cases (List.range (cm.nDsts k)).mapM (ip.dstPos cm s k) <;> rfl

theorem slot_agree {ip : IProgram} {s s' : LState} {k : Nat}
    (h : LState.AgreeAt ip s s' (ip.slotBuf, (k : Int))) : s.slots[k]? = s'.slots[k]? := by
  simpa [LState.AgreeAt] using h

/-- What a write at one slot reads, by its footprint: the slot, and what `dstAccessR` reads. -/
theorem pull_reads {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {s s' : LState} {k i : Nat}
    (ha : ∀ x, Chan.lreadsBR (ip.labelRFp ca cm r0) (.pull k i) x = true → LState.AgreeAt ip s s' x) :
    s.slots[k]? = s'.slots[k]? ∧ ∀ x, DstDoes ip cm k i .read x → LState.AgreeAt ip s s' x := by
  constructor
  · exact slot_agree (ha _ (lreadsBR_of_mem (a := ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩)
      (by simp [IProgram.labelRFp]) rfl rfl (by simp [Chan.inRanges]; omega)))
  · rintro x ⟨a, ha', hk, hb, hx⟩
    exact ha _ (lreadsBR_of_mem (a := a) (by simp [IProgram.labelRFp, ha']) hk hb hx)

/-- What a broadcast write reads, by its footprint: the slot, and what `dstAccessR` reads at
every slot. -/
theorem xfer_reads {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {s s' : LState} {k : Nat}
    (ha : ∀ x, Chan.lreadsBR (ip.labelRFp ca cm r0) (.xfer k) x = true → LState.AgreeAt ip s s' x) :
    s.slots[k]? = s'.slots[k]? ∧
      ∀ i, i < cm.nDsts k →
        ∀ x, DstDoes ip cm k i .read x → LState.AgreeAt ip s s' x := by
  constructor
  · exact slot_agree (ha _ (lreadsBR_of_mem (a := ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩)
      (by simp [IProgram.labelRFp]) rfl rfl (by simp [Chan.inRanges]; omega)))
  · rintro i hi x ⟨a, ha', hk, hb, hx⟩
    refine ha _ (lreadsBR_of_mem (a := a) ?_ hk hb hx)
    simp only [IProgram.labelRFp, List.mem_cons, List.mem_flatMap, List.mem_range]
    exact Or.inr ⟨i, hi, ha'⟩

/-! ### Each label, framed -/

/-- `Chan.LFramed` for one label, on the states the extraction runs: what it changes is what its
footprint writes, and, from states agreeing where its footprint reads (with the same buffers
deallocated), it ends in states agreeing where its footprint writes, with the same fault and the
same buffers deallocated. -/
structure LabelFramed (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (l : Chan.Label) : Prop where
  outside : ∀ s : LState, s.m.fault = none → (ip.fireLabel ctx ca cm s l).m.fault = none →
    ∀ x, Chan.lwritesBR (ip.labelRFp ca cm r0) l x = false →
      LState.AgreeAt ip s (ip.fireLabel ctx ca cm s l) x
  inputs : ∀ s s' : LState, s.m.fault = none → s'.m.fault = none → s.m.freed = s'.m.freed →
    s.m.lenient = s'.m.lenient →
    (∀ x, Chan.lreadsBR (ip.labelRFp ca cm r0) l x = true → LState.AgreeAt ip s s' x) →
    (ip.fireLabel ctx ca cm s l).m.fault = (ip.fireLabel ctx ca cm s' l).m.fault ∧
    (ip.fireLabel ctx ca cm s l).m.freed = (ip.fireLabel ctx ca cm s' l).m.freed ∧
    ((ip.fireLabel ctx ca cm s l).m.fault = none →
      ∀ x, Chan.lwritesBR (ip.labelRFp ca cm r0) l x = true →
        LState.AgreeAt ip (ip.fireLabel ctx ca cm s l) (ip.fireLabel ctx ca cm s' l) x)

theorem LState.agreeAt_refl (ip : IProgram) (s : LState) (x : Loc) : LState.AgreeAt ip s s x := by
  unfold LState.AgreeAt; split
  · exact fun _ => rfl
  · split
    · exact fun _ => ⟨fun _ => rfl, rfl⟩
    · rfl

/-- A label that changes nothing is framed by any footprint that writes nothing. -/
theorem labelFramed_of_id {ctx : IRContext OpCode} {ip : IProgram} {ca : ChanAnalysis}
    {cm : ChanModel} {r0 : Array (List RAcc)} {l : Chan.Label}
    (hid : ∀ s, ip.fireLabel ctx ca cm s l = s)
    (hw : ∀ x, Chan.lwritesBR (ip.labelRFp ca cm r0) l x = false) :
    LabelFramed ctx ip ca cm r0 l where
  outside s _ _ x _ := by rw [hid]; exact LState.agreeAt_refl ip s x
  inputs s s' hf hf' hfr _ _ := by
    rw [hid, hid]
    exact ⟨by rw [hf, hf'], hfr, fun _ x hx => by simp [hw x] at hx⟩

theorem fireLabel_start (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (v : Nat) : ip.fireLabel ctx ca cm s (.start v) = s := by
  simp only [IProgram.fireLabel]; split <;> rfl

theorem fireLabel_push (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (k : Nat) : ip.fireLabel ctx ca cm s (.push k) = s := by
  simp only [IProgram.fireLabel]; split <;> rfl

/-- **The start of an event** changes nothing, and its footprint writes nothing. -/
theorem labelFramed_start (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) : LabelFramed ctx ip ca cm r0 (.start v) :=
  labelFramed_of_id (fireLabel_start ctx ip ca cm · v) fun x => by
    simp [Chan.lwritesBR, IProgram.labelRFp]

/-- **An element entering a stream's buffer** changes nothing, and its footprint is empty. -/
theorem labelFramed_push (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (k : Nat) : LabelFramed ctx ip ca cm r0 (.push k) :=
  labelFramed_of_id (fireLabel_push ctx ip ca cm · k) fun x => by
    simp [Chan.lwritesBR, IProgram.labelRFp]

theorem lwritesBR_iff {rfp : Chan.RFp} {l : Chan.Label} {x : Loc} :
    Chan.lwritesBR rfp l x = true ↔
      ∃ a ∈ rfp l, a.kind = .write ∧ a.buf = x.1 ∧ Chan.inRanges a.ranges x.2 = true := by
  simp only [Chan.lwritesBR, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨a, ha, ⟨hk, hb⟩, hx⟩; exact ⟨a, ha, hk, hb, hx⟩
  · rintro ⟨a, ha, hk, hb, hx⟩; exact ⟨a, ha, ⟨hk, hb⟩, hx⟩

/-- The run-time offsets' reads are reads. -/
theorem kind_of_mem_dynReads {ip : IProgram} {dyn : List (HVal × Int)} {a : RAcc}
    (h : a ∈ dyn.filterMap fun (h, _) => match h with
      | .result e _ => some (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc)
      | _ => none) : a.kind = .read := by
  rw [List.mem_filterMap] at h
  obtain ⟨⟨hv, _⟩, _, he⟩ := h
  cases hv <;> simp at he
  subst he; rfl

/-- The footprint of the read of element `k`: a write of its slot, then reads. -/
theorem read_fp_shape (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (k : Nat) :
    ∃ R : List RAcc, ip.labelRFp ca cm r0 (.read k) =
      ⟨ip.slotBuf, .write, [(Int.ofNat k, Int.ofNat k + 1)]⟩ :: R ∧ ∀ a ∈ R, a.kind = .read := by
  simp only [IProgram.labelRFp]
  cases cm.srcLocAt k with
  | none => exact ⟨[], rfl, by simp⟩
  | some bq =>
    obtain ⟨b, q⟩ := bq
    cases cm.srcShiftAt k with
    | some i =>
      refine ⟨_, rfl, fun a ha => ?_⟩
      simp only [List.append_eq, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with (rfl | rfl) | ha
      · rfl
      · rfl
      · exact kind_of_mem_dynReads ha
    | none =>
      simp only
      split
      · exact ⟨_, rfl, by simp⟩
      · refine ⟨_, rfl, fun a ha => ?_⟩
        simp only [List.append_eq, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | ha
        · rfl
        · exact kind_of_mem_dynReads ha

/-- The read of element `k` writes only its slot. -/
theorem read_writes {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {k : Nat} {x : Loc} (h : Chan.lwritesBR (ip.labelRFp ca cm r0) (.read k) x = true) :
    x = (ip.slotBuf, (k : Int)) := by
  obtain ⟨a, ha, hk, hb, hx⟩ := lwritesBR_iff.mp h
  obtain ⟨R, hR, hread⟩ := read_fp_shape ip ca cm r0 k
  rw [hR, List.mem_cons] at ha
  rcases ha with rfl | ha
  · obtain ⟨x1, x2⟩ := x
    simp only at hb hx
    simp [Chan.inRanges] at hx
    simp only [Prod.mk.injEq]
    exact ⟨hb.symm, by omega⟩
  · exact absurd (hread a ha) (by simp [hk])

theorem read_writes_slot (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (k : Nat) :
    Chan.lwritesBR (ip.labelRFp ca cm r0) (.read k) (ip.slotBuf, (k : Int)) = true := by
  obtain ⟨R, hR, _⟩ := read_fp_shape ip ca cm r0 k
  rw [lwritesBR_iff, hR]
  exact ⟨_, List.mem_cons_self .., rfl, rfl, by simp [Chan.inRanges]; omega⟩

/-- **The read of a stream element is framed by its footprint** (`LabelFramed`). -/
theorem labelFramed_read (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (k : Nat)
    (hbuf : ∀ b q, cm.srcLocAt k = some (b, q) → b < ip.buffers.size) :
    LabelFramed ctx ip ca cm r0 (.read k) where
  outside s hf hfire x hx := by
    rw [fireLabel_read ctx ip ca cm s k hf] at hfire ⊢
    cases hr : ip.readElem cm s k with
    | error e => simp [hr] at hfire
    | ok v =>
      simp only
      have hne : x ≠ (ip.slotBuf, (k : Int)) := by
        rintro rfl; simp [read_writes_slot] at hx
      obtain ⟨x1, x2⟩ := x
      unfold LState.AgreeAt
      split
      · next h1 =>
        intro h0
        simp only at h1 h0 ⊢
        rw [Std.HashMap.getElem?_insert]
        have : (k == x2.toNat) = false := by
          simp only [beq_eq_false_iff_ne, ne_eq]
          intro hk; apply hne; simp only [Prod.mk.injEq]; exact ⟨h1, by omega⟩
        simp [this]
      · split
        · exact fun _ => ⟨fun _ => rfl, rfl⟩
        · rfl
  inputs s s' hf hf' hfr _ ha := by
    rw [fireLabel_read ctx ip ca cm s k hf, fireLabel_read ctx ip ca cm s' k hf',
      readElem_congr ip ca cm r0 s s' k hfr hbuf ha]
    cases ip.readElem cm s' k with
    | error e => exact ⟨rfl, hfr, fun h => by simp at h⟩
    | ok v =>
      refine ⟨by simp [hf, hf'], hfr, fun _ x hx => ?_⟩
      rw [read_writes hx]
      unfold LState.AgreeAt
      simp

/-- A place the write of element `k` at slot `i` is said to write is the one it writes, or one
it is said to read as well (a place it may write). -/
theorem dst_write_cases {ip : IProgram} {cm : ChanModel} {s : LState} {k i b : Nat} {q : Int}
    {x : Loc} (hpos : ip.dstPos cm s k i = .ok (some (b, q))) (hx : DstDoes ip cm k i .write x) :
    x = (b, q) ∨ DstDoes ip cm k i .read x := by
  obtain ⟨a, ha, hk, hb, hr⟩ := hx
  unfold IProgram.dstPos at hpos
  cases hat : cm.dstAt k i with
  | none => simp [hat] at hpos
  | some bq =>
    obtain ⟨b₀, q₀⟩ := bq
    simp only [hat] at hpos
    obtain ⟨dyn, hdyn⟩ : ∃ d, cm.dstDynAt k i = d := ⟨_, rfl⟩
    rw [hdyn] at hpos
    unfold ChanModel.dstAccessR at ha
    simp only [hat, hdyn] at ha
    cases hs : cm.dstShiftAt k i with
    | some iss =>
      simp only [hs, List.append_eq, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with ((rfl | rfl) | rfl) | ha
      · refine Or.inr ⟨⟨b₀, .read, [(0, (ip.buffers[b₀]!.type.numel : Int))]⟩, ?_, rfl, hb, hr⟩
        unfold ChanModel.dstAccessR
        simp only [hat, hdyn, hs]; simp
      · simp at hk
      · simp at hk
      · exact absurd (kind_of_mem_dynReads ha) (by simp [hk])
    | none =>
      simp only [hs] at ha
      split at ha
      · next hd =>
        simp only [List.mem_singleton] at ha
        subst ha
        have h0 : dyn = [] := List.isEmpty_iff.mp hd
        subst h0
        have hv : dynValue s.m [] = some (0 : Int) := rfl
        simp only [hv, hs, Option.map_none, Option.getD_none] at hpos
        split at hpos
        · simp at hpos
        · split at hpos
          · simp at hpos
          · simp only [Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] at hpos
            obtain ⟨rfl, rfl⟩ := hpos
            left
            obtain ⟨x1, x2⟩ := x
            simp only at hb hr
            simp [Chan.inRanges] at hr
            simp only [Prod.mk.injEq]; exact ⟨hb.symm, by omega⟩
      · next hd =>
        simp only [List.append_eq, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with (rfl | rfl) | ha
        · refine Or.inr ⟨⟨b₀, .read, [(0, (ip.buffers[b₀]!.type.numel : Int))]⟩, ?_, rfl, hb, hr⟩
          unfold ChanModel.dstAccessR
          simp only [hat, hdyn, hs, hd, Bool.false_eq_true, ↓reduceIte]; simp
        · simp at hk
        · exact absurd (kind_of_mem_dynReads ha) (by simp [hk])

/-- Inserting into memory at `bq` leaves agreement elsewhere as it was. -/
theorem agreeAt_memInsert {ip : IProgram} {s s' : LState} {bq x : Loc} {v v' : Val} (hx : x ≠ bq) :
    LState.AgreeAt ip { s with m := { s.m with mem := s.m.mem.insert bq v } }
        { s' with m := { s'.m with mem := s'.m.mem.insert bq v' } } x ↔ LState.AgreeAt ip s s' x := by
  have hne : (bq == x) = false := by simp only [beq_eq_false_iff_ne]; exact Ne.symm hx
  unfold LState.AgreeAt
  split
  · exact Iff.rfl
  · split
    · exact Iff.rfl
    · simp only [Std.HashMap.getElem?_insert, hne, Bool.false_eq_true, ↓reduceIte]

theorem labelRFp_pull (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (k i : Nat) :
    ip.labelRFp ca cm r0 (.pull k i) =
      ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩ :: cm.dstAccessR ip k i := rfl

/-- What the write of element `k` at slot `i` writes, by its footprint, is what `dstAccessR`
writes. -/
theorem pull_writes_iff {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {k i : Nat} {x : Loc} :
    Chan.lwritesBR (ip.labelRFp ca cm r0) (.pull k i) x = true ↔ DstDoes ip cm k i .write x := by
  rw [lwritesBR_iff, labelRFp_pull]
  constructor
  · rintro ⟨a, ha, hk, hb, hx⟩
    rw [List.mem_cons] at ha
    rcases ha with rfl | ha
    · simp at hk
    · exact ⟨a, ha, hk, hb, hx⟩
  · rintro ⟨a, ha, hk, hb, hx⟩
    exact ⟨a, List.mem_cons_of_mem _ ha, hk, hb, hx⟩

/-- Where `dstPos` places nothing, `dstAccessR` declares nothing. -/
theorem dstAccessR_of_none {ip : IProgram} {cm : ChanModel} {s : LState} {k i : Nat}
    (h : ip.dstPos cm s k i = .ok none) : cm.dstAccessR ip k i = [] := by
  unfold IProgram.dstPos at h
  unfold ChanModel.dstAccessR
  cases hat : cm.dstAt k i with
  | none => rfl
  | some bq =>
    obtain ⟨b, q⟩ := bq
    simp only [hat] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · split at h <;> simp at h

/-- The buffer `dstPos` places an element in is the one `dstAt` names. -/
theorem dstPos_buf {ip : IProgram} {cm : ChanModel} {s : LState} {k i b : Nat} {q : Int}
    (h : ip.dstPos cm s k i = .ok (some (b, q))) : ∃ q₀, cm.dstAt k i = some (b, q₀) := by
  unfold IProgram.dstPos at h
  cases hat : cm.dstAt k i with
  | none => simp [hat] at h
  | some bq =>
    obtain ⟨b₀, q₀⟩ := bq
    simp only [hat] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · split at h
        · simp at h
        · simp only [Except.ok.injEq, Option.some.injEq, Prod.mk.injEq] at h
          exact ⟨q₀, by rw [h.1]⟩

/-- **The write of a stream element at one slot is framed by its footprint** (`LabelFramed`). -/
theorem labelFramed_pull (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (k i : Nat)
    (hbuf : ∀ b q, cm.dstAt k i = some (b, q) → b < ip.buffers.size) :
    LabelFramed ctx ip ca cm r0 (.pull k i) where
  outside s hf hfire x hx := by
    rw [fireLabel_pull ctx ip ca cm s k i hf] at hfire ⊢
    cases hp : ip.dstPos cm s k i with
    | error e => simp [hp] at hfire
    | ok o =>
      cases o with
      | none => exact LState.agreeAt_refl ip s x
      | some bq =>
        simp only
        obtain ⟨b, q⟩ := bq
        have hw := (pull_writes_iff (ca := ca) (r0 := r0)).mpr (dstPos_written ip cm s k i b q hp)
        have hne : x ≠ (b, q) := by rintro rfl; simp [hw] at hx
        have hne' : ((b, q) == x) = false := by simp only [beq_eq_false_iff_ne]; exact Ne.symm hne
        unfold LState.AgreeAt
        split
        · intro _; rfl
        · split
          · intro _; exact ⟨fun _ => rfl, rfl⟩
          · simp [Std.HashMap.getElem?_insert, hne']
  inputs s s' hf hf' hfr _ ha := by
    obtain ⟨hslot, hdst⟩ := pull_reads ha
    rw [fireLabel_pull ctx ip ca cm s k i hf, fireLabel_pull ctx ip ca cm s' k i hf',
      dstPos_congr ip cm s s' k i hfr hdst, hslot]
    cases hp : ip.dstPos cm s' k i with
    | error e => exact ⟨rfl, hfr, fun h => by simp at h⟩
    | ok o =>
      cases o with
      | none =>
        refine ⟨by simp [hf, hf'], hfr, fun _ x hx => ?_⟩
        obtain ⟨a, ha', _⟩ := pull_writes_iff.mp hx
        rw [dstAccessR_of_none hp] at ha'
        simp at ha'
      | some bq =>
        refine ⟨by simp [hf, hf'], hfr, fun _ x hx => ?_⟩
        obtain ⟨b, q⟩ := bq
        simp only
        by_cases hxe : x = (b, q)
        · subst hxe
          obtain ⟨q₀, hat⟩ := dstPos_buf hp
          have hb := hbuf b q₀ hat
          have h1 : b ≠ ip.slotBuf := by simp [IProgram.slotBuf]; omega
          have h2 : b ≠ ip.resultBuf := by simp [IProgram.resultBuf]; omega
          unfold LState.AgreeAt
          simp [h1, h2]
        · rw [agreeAt_memInsert hxe]
          rcases dst_write_cases hp (pull_writes_iff.mp hx) with h | h
          · exact absurd h hxe
          · exact hdst x h

/-! ### Broadcast writes -/

theorem mapM_congr_except {α β ε : Type} {l : List α} {f g : α → Except ε β}
    (h : ∀ a ∈ l, f a = g a) : l.mapM f = l.mapM g := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.mapM_cons, h a (List.mem_cons_self ..),
      ih (fun b hb => h b (List.mem_cons_of_mem _ hb))]

theorem mapM_ok_mem {α β ε : Type} {l : List α} {f : α → Except ε β} {ps : List β}
    (h : l.mapM f = .ok ps) : (∀ o ∈ ps, ∃ a ∈ l, f a = .ok o) ∧ (∀ a ∈ l, ∃ o ∈ ps, f a = .ok o) := by
  induction l generalizing ps with
  | nil =>
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h; simp
  | cons a l ih =>
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    cases ha : f a with
    | error e => simp [ha] at h
    | ok o =>
      simp only [ha] at h
      cases hl : l.mapM f with
      | error e => simp [hl] at h
      | ok qs =>
        simp only [hl, Except.ok.injEq] at h
        subst h
        obtain ⟨ih1, ih2⟩ := ih hl
        constructor
        · intro o' ho'
          rw [List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · exact ⟨a, List.mem_cons_self .., ha⟩
          · obtain ⟨a', ha', hf⟩ := ih1 o' ho'
            exact ⟨a', List.mem_cons_of_mem _ ha', hf⟩
        · intro a' ha'
          rw [List.mem_cons] at ha'
          rcases ha' with rfl | ha'
          · exact ⟨o, List.mem_cons_self .., ha⟩
          · obtain ⟨o', ho', hf⟩ := ih2 a' ha'
            exact ⟨o', List.mem_cons_of_mem _ ho', hf⟩

theorem foldl_insert_getElem? (l : List Loc) (v : Val) (m : Std.HashMap Loc Val) (x : Loc) :
    (l.foldl (fun m bq => m.insert bq v) m)[x]? = if x ∈ l then some v else m[x]? := by
  induction l generalizing m with
  | nil => simp
  | cons bq l ih =>
    simp only [List.foldl_cons, ih, Std.HashMap.getElem?_insert, List.mem_cons]
    by_cases h1 : x ∈ l
    · simp [h1]
    · by_cases h2 : x = bq
      · subst h2; simp
      · have : (bq == x) = false := by simp only [beq_eq_false_iff_ne]; exact Ne.symm h2
        simp [h1, h2, this]

/-- Folding inserts into memory leaves agreement at a place it does not insert at as it was. -/
theorem agreeAt_memFold {ip : IProgram} {s s' : LState} {l : List Loc} {x : Loc} {v v' : Val}
    (hx : x ∉ l) :
    LState.AgreeAt ip { s with m := { s.m with mem := l.foldl (fun m bq => m.insert bq v) s.m.mem } }
        { s' with m := { s'.m with mem := l.foldl (fun m bq => m.insert bq v') s'.m.mem } } x ↔
      LState.AgreeAt ip s s' x := by
  unfold LState.AgreeAt
  split
  · exact Iff.rfl
  · split
    · exact Iff.rfl
    · simp only [foldl_insert_getElem?, hx, ↓reduceIte]

theorem labelRFp_xfer (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (k : Nat) :
    ip.labelRFp ca cm r0 (.xfer k) =
      ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩ ::
        (List.range (cm.nDsts k)).flatMap fun i => cm.dstAccessR ip k i := rfl

/-- What a broadcast write writes, by its footprint, is what `dstAccessR` writes at some slot. -/
theorem xfer_writes_iff {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {k : Nat} {x : Loc} :
    Chan.lwritesBR (ip.labelRFp ca cm r0) (.xfer k) x = true ↔
      ∃ i, i < cm.nDsts k ∧ DstDoes ip cm k i .write x := by
  rw [lwritesBR_iff, labelRFp_xfer]
  constructor
  · rintro ⟨a, ha, hk, hb, hx⟩
    rw [List.mem_cons] at ha
    rcases ha with rfl | ha
    · simp at hk
    · rw [List.mem_flatMap] at ha
      obtain ⟨i, hi, ha⟩ := ha
      exact ⟨i, List.mem_range.mp hi, a, ha, hk, hb, hx⟩
  · rintro ⟨i, hi, a, ha, hk, hb, hx⟩
    exact ⟨a, List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ha⟩), hk, hb, hx⟩

/-- **A broadcast write of a stream element is framed by its footprint** (`LabelFramed`). -/
theorem labelFramed_xfer (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (k : Nat)
    (hbuf : ∀ i b q, cm.dstAt k i = some (b, q) → b < ip.buffers.size) :
    LabelFramed ctx ip ca cm r0 (.xfer k) where
  outside s hf hfire x hx := by
    rw [fireLabel_xfer ctx ip ca cm s k hf] at hfire ⊢
    cases hm : (List.range (cm.nDsts k)).mapM (ip.dstPos cm s k) with
    | error e => simp [hm] at hfire
    | ok ps =>
      simp only
      have hnot : x ∉ ps.filterMap id := by
        intro hin
        rw [List.mem_filterMap] at hin
        obtain ⟨o, ho, hox⟩ := hin
        cases o with
        | none => simp at hox
        | some bq =>
          simp only [id, Option.some.injEq] at hox
          subst hox
          obtain ⟨i, hi, hp⟩ := (mapM_ok_mem hm).1 _ ho
          obtain ⟨b, q⟩ := bq
          have := (xfer_writes_iff (ca := ca) (r0 := r0)).mpr
            ⟨i, List.mem_range.mp hi, dstPos_written ip cm s k i b q hp⟩
          simp [this] at hx
      unfold LState.AgreeAt
      split
      · intro _; rfl
      · split
        · intro _; exact ⟨fun _ => rfl, rfl⟩
        · rw [foldl_insert_getElem?]; simp [hnot]
  inputs s s' hf hf' hfr _ ha := by
    obtain ⟨hslot, hall⟩ := xfer_reads ha
    rw [fireLabel_xfer ctx ip ca cm s k hf, fireLabel_xfer ctx ip ca cm s' k hf',
      mapM_congr_except (fun i hi => dstPos_congr ip cm s s' k i hfr (hall i (List.mem_range.mp hi))),
      hslot]
    cases hm : (List.range (cm.nDsts k)).mapM (ip.dstPos cm s' k) with
    | error e => exact ⟨rfl, hfr, fun h => by simp at h⟩
    | ok ps =>
      refine ⟨by simp [hf, hf'], hfr, fun _ x hx => ?_⟩
      simp only
      by_cases hin : x ∈ ps.filterMap id
      · -- Both write the slot's value there.
        rw [List.mem_filterMap] at hin
        obtain ⟨o, ho, hox⟩ := hin
        cases o with
        | none => simp at hox
        | some bq =>
          simp only [id, Option.some.injEq] at hox
          subst hox
          obtain ⟨i, _, hp⟩ := (mapM_ok_mem hm).1 _ ho
          obtain ⟨b, q⟩ := bq
          obtain ⟨q₀, hat⟩ := dstPos_buf hp
          have hb := hbuf i b q₀ hat
          have h1 : b ≠ ip.slotBuf := by simp [IProgram.slotBuf]; omega
          have h2 : b ≠ ip.resultBuf := by simp [IProgram.resultBuf]; omega
          have hmem : (b, q) ∈ ps.filterMap id := List.mem_filterMap.mpr ⟨some (b, q), ho, rfl⟩
          unfold LState.AgreeAt
          simp [h1, h2, foldl_insert_getElem?, hmem]
      · rw [agreeAt_memFold hin]
        obtain ⟨i, hi, hd⟩ := (xfer_writes_iff (ca := ca) (r0 := r0)).mp hx
        obtain ⟨o, ho, hp⟩ := (mapM_ok_mem hm).2 i (List.mem_range.mpr hi)
        cases o with
        | none =>
          obtain ⟨a, ha', _⟩ := hd
          rw [dstAccessR_of_none hp] at ha'
          simp at ha'
        | some bq =>
          obtain ⟨b, q⟩ := bq
          rcases dst_write_cases hp hd with h | h
          · subst h
            exact absurd ((List.mem_filterMap (f := id)).mpr ⟨some (b, q), ho, rfl⟩) hin
          · exact hall i hi x h

/-! ### The finish of an event -/

/-- **The finish of an event**: nothing for a DMA split into streams; for an issue, its offset;
for a get, the zeros of its padding; otherwise the event's own effect (`IProgram.finish`). -/
theorem fireLabel_finish (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (v : Nat) (h : s.m.fault = none) :
    ip.fireLabel ctx ca cm s (.finish v) =
      if cm.dmaEvents.contains v then s else
      match ip.issues[v]? with
      | some ii =>
        match ii.offset with
        | some ov =>
          match ip.ctxs[v]!.env[ov]? >>= s.m.resolve >>= Val.toInt? with
          | some n => { s with shifts := s.shifts.insert v n }
          | none =>
            let msg := s!"event {v} (air.channel.issue): its offset is not known when it runs"
            { s with m := { s.m with fault := some msg } }
        | none => s
      | none =>
        match ca.endpoints[v]? with
        | some ep =>
          if ep.isPut then s
          else if s.m.freed.contains ep.buf then
            let msg := s!"event {v}: a buffer it uses was deallocated"
            { s with m := { s.m with fault := some msg } }
          else
            let pads := (ep.dst.filter (·.2)).map fun (q, _) => (ep.buf, q)
            let mem := pads.foldl (fun m bq => m.insert bq (zeroOf ip.buffers[ep.buf]!.type)) s.m.mem
            { s with m := { s.m with mem } }
        | none => { s with m := ip.finish ctx v s.m } := by
  simp only [IProgram.fireLabel, h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
    LState.takeMem, LState.putMem]
  split
  · rfl
  · cases ip.issues[v]? with
    | some ii =>
      simp only
      cases ho : ii.offset with
      | none => rfl
      | some ov => simp only; split <;> next heq => simp only [heq]; rfl
    | none =>
      cases ca.endpoints[v]? with
      | some ep => simp only; split <;> (try split) <;> rfl
      | none => rfl

/-- What the finish of `v` touches besides results. -/
def finishExtra (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (v : Nat) : List RAcc :=
  if cm.dmaEvents.contains v then [] else
  match ca.endpoints[v]? with
  | some ep => if ep.isPut then [] else [⟨ep.buf, .write, runsOf ((ep.dst.filter (·.2)).map (·.1))⟩]
  | none => r0[v]?.getD []

theorem labelRFp_finish (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (v : Nat) :
    ip.labelRFp ca cm r0 (.finish v) =
      ⟨ip.resultBuf, .write, [(Int.ofNat v, Int.ofNat v + 1)]⟩ ::
        ⟨ip.resultBuf, .read, [(Int.ofNat v, Int.ofNat v + 1)]⟩ ::
        ((ip.resultReads v).map fun u => ⟨ip.resultBuf, .read, [(Int.ofNat u, Int.ofNat u + 1)]⟩) ++
        finishExtra ip ca cm r0 v := rfl

/-- The finish of `v` writes its results, or what `finishExtra` writes. -/
theorem finish_writes {ip : IProgram} {ca : ChanAnalysis} {cm : ChanModel} {r0 : Array (List RAcc)}
    {v : Nat} {x : Loc} (h : Chan.lwritesBR (ip.labelRFp ca cm r0) (.finish v) x = true) :
    x = (ip.resultBuf, (v : Int)) ∨
      ∃ a ∈ finishExtra ip ca cm r0 v, a.kind = .write ∧ a.buf = x.1 ∧ Chan.inRanges a.ranges x.2 = true := by
  obtain ⟨a, ha, hk, hb, hx⟩ := lwritesBR_iff.mp h
  simp only [labelRFp_finish, List.mem_cons, List.mem_append, List.mem_map] at ha
  rcases ha with (rfl | rfl | ⟨u, _, rfl⟩) | ha
  · left
    obtain ⟨x1, x2⟩ := x
    simp only at hb hx
    simp [Chan.inRanges] at hx
    simp only [Prod.mk.injEq]; exact ⟨hb.symm, by omega⟩
  · simp at hk
  · simp at hk
  · exact Or.inr ⟨a, ha, hk, hb, hx⟩

theorem finish_reads_self (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (v : Nat) :
    Chan.lreadsBR (ip.labelRFp ca cm r0) (.finish v) (ip.resultBuf, (v : Int)) = true :=
  lreadsBR_of_mem (a := ⟨ip.resultBuf, .read, [(Int.ofNat v, Int.ofNat v + 1)]⟩)
    (by rw [labelRFp_finish]; simp) rfl rfl (by simp [Chan.inRanges]; omega)

theorem finish_reads_dep (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (v u : Nat) (hu : u ∈ ip.resultReads v) :
    Chan.lreadsBR (ip.labelRFp ca cm r0) (.finish v) (ip.resultBuf, (u : Int)) = true :=
  lreadsBR_of_mem (a := ⟨ip.resultBuf, .read, [(Int.ofNat u, Int.ofNat u + 1)]⟩)
    (by simp only [labelRFp_finish, List.mem_cons, List.mem_append, List.mem_map]
        exact Or.inl (Or.inr (Or.inr ⟨u, hu, rfl⟩)))
    rfl rfl (by simp [Chan.inRanges]; omega)

/-- A finish that changes nothing, with nothing written besides its results, is framed. -/
theorem labelFramed_finish_of_id {ctx : IRContext OpCode} {ip : IProgram} {ca : ChanAnalysis}
    {cm : ChanModel} {r0 : Array (List RAcc)} {v : Nat}
    (hid : ∀ s : LState, s.m.fault = none → ip.fireLabel ctx ca cm s (.finish v) = s)
    (hex : ∀ a ∈ finishExtra ip ca cm r0 v, a.kind ≠ .write) :
    LabelFramed ctx ip ca cm r0 (.finish v) where
  outside s hf _ x _ := by rw [hid s hf]; exact LState.agreeAt_refl ip s x
  inputs s s' hf hf' hfr _ ha := by
    rw [hid s hf, hid s' hf']
    refine ⟨by rw [hf, hf'], hfr, fun _ x hx => ?_⟩
    rcases finish_writes hx with rfl | ⟨a, ha', hk, _⟩
    · exact ha _ (finish_reads_self ip ca cm r0 v)
    · exact absurd hk (hex a ha')

/-- **The finish of a DMA split into streams** (its elements move by labels of their own). -/
theorem labelFramed_finish_dma (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (hd : cm.dmaEvents.contains v = true) :
    LabelFramed ctx ip ca cm r0 (.finish v) :=
  labelFramed_finish_of_id (fun s hf => by rw [fireLabel_finish ctx ip ca cm s v hf]; simp [hd])
    (fun a ha => by simp [finishExtra, hd] at ha)

/-- **The finish of a put** (its elements move by labels of their own). -/
theorem labelFramed_finish_put (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (ep : Endpoint)
    (hi : ip.issues[v]? = none) (he : ca.endpoints[v]? = some ep) (hp : ep.isPut = true) :
    LabelFramed ctx ip ca cm r0 (.finish v) :=
  labelFramed_finish_of_id (fun s hf => by
      rw [fireLabel_finish ctx ip ca cm s v hf]; split <;> simp [hi, he, hp])
    (fun a ha => by simp only [finishExtra, he, hp] at ha; split at ha <;> simp at ha)

theorem inRanges_iff_cov {rs : List (Int × Int)} {q : Int} : Chan.inRanges rs q = true ↔ Chan.Cov rs q := by
  simp only [Chan.inRanges, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq, Chan.Cov]

/-- **The finish of a get**: the zeros of its padding, where its footprint writes. -/
theorem labelFramed_finish_get (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (ep : Endpoint)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = none)
    (he : ca.endpoints[v]? = some ep) (hp : ep.isPut = false) (hb : ep.buf < ip.buffers.size) :
    LabelFramed ctx ip ca cm r0 (.finish v) := by
  have hextra : finishExtra ip ca cm r0 v =
      [⟨ep.buf, .write, runsOf ((ep.dst.filter (·.2)).map (·.1))⟩] := by
    simp [finishExtra, hd, he, hp]
  have h1 : ep.buf ≠ ip.slotBuf := by simp [IProgram.slotBuf]; omega
  have h2 : ep.buf ≠ ip.resultBuf := by simp [IProgram.resultBuf]; omega
  -- The padding, as places, is what the footprint writes in the get's buffer.
  have padIff : ∀ x : Loc, x ∈ (ep.dst.filter (·.2)).map (fun (q, _) => (ep.buf, q)) ↔
      x.1 = ep.buf ∧ x.2 ∈ (ep.dst.filter (·.2)).map (·.1) := by
    intro x
    obtain ⟨x1, x2⟩ := x
    simp only [List.mem_map, Prod.mk.injEq, Prod.exists]
    constructor
    · rintro ⟨q, b, hq, rfl, rfl⟩; exact ⟨rfl, q, b, hq, rfl⟩
    · rintro ⟨rfl, q, b, hq, rfl⟩; exact ⟨q, b, hq, rfl, rfl⟩
  have padWritten : ∀ x : Loc, x ∈ (ep.dst.filter (·.2)).map (fun (q, _) => (ep.buf, q)) →
      Chan.lwritesBR (ip.labelRFp ca cm r0) (.finish v) x = true := by
    intro x hx
    obtain ⟨hb', hq⟩ := (padIff x).mp hx
    rw [lwritesBR_iff, labelRFp_finish]
    refine ⟨⟨ep.buf, .write, runsOf ((ep.dst.filter (·.2)).map (·.1))⟩, ?_, rfl, hb'.symm, ?_⟩
    · simp [hextra]
    · rw [inRanges_iff_cov, cov_runsOf_iff]; exact hq
  have hfire : ∀ s : LState, s.m.fault = none → ip.fireLabel ctx ca cm s (.finish v) =
      if s.m.freed.contains ep.buf then
        let msg := s!"event {v}: a buffer it uses was deallocated"
        { s with m := { s.m with fault := some msg } }
      else
        let pads := (ep.dst.filter (·.2)).map fun (q, _) => (ep.buf, q)
        let mem := pads.foldl (fun m bq => m.insert bq (zeroOf ip.buffers[ep.buf]!.type)) s.m.mem
        { s with m := { s.m with mem } } := by
    intro s hf
    rw [fireLabel_finish ctx ip ca cm s v hf]
    simp [hd, hi, he, hp]
  exact {
    outside := fun s hf hfire' x hx => by
      rw [hfire s hf] at hfire' ⊢
      split at hfire'
      · simp at hfire'
      · next hfr =>
        simp only [hfr, Bool.false_eq_true, ↓reduceIte]
        have hnot : x ∉ (ep.dst.filter (·.2)).map (fun (q, _) => (ep.buf, q)) := fun hin => by
          simp [padWritten x hin] at hx
        unfold LState.AgreeAt
        split
        · intro _; rfl
        · split
          · intro _; exact ⟨fun _ => rfl, rfl⟩
          · rw [foldl_insert_getElem?]; simp [hnot]
    inputs := fun s s' hf hf' hfr _ ha => by
      rw [hfire s hf, hfire s' hf', hfr]
      split
      · exact ⟨rfl, by simpa using hfr, fun h => by simp at h⟩
      · refine ⟨by simp [hf, hf'], by simpa using hfr, fun _ x hx => ?_⟩
        by_cases hin : x ∈ (ep.dst.filter (·.2)).map (fun (q, _) => (ep.buf, q))
        · obtain ⟨hb', _⟩ := (padIff x).mp hin
          obtain ⟨x1, x2⟩ := x
          simp only at hb'
          subst hb'
          unfold LState.AgreeAt
          simp [h1, h2, foldl_insert_getElem?, hin]
        · rw [agreeAt_memFold hin]
          rcases finish_writes hx with rfl | ⟨a, ha', hk, hb', hr⟩
          · exact ha _ (finish_reads_self ip ca cm r0 v)
          · rw [hextra, List.mem_singleton] at ha'
            subst ha'
            exact absurd ((padIff x).mpr ⟨hb'.symm, by
              rw [inRanges_iff_cov, cov_runsOf_iff] at hr; exact hr⟩) hin }

theorem finish_writes_self (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (r0 : Array (List RAcc)) (v : Nat) :
    Chan.lwritesBR (ip.labelRFp ca cm r0) (.finish v) (ip.resultBuf, (v : Int)) = true := by
  rw [lwritesBR_iff, labelRFp_finish]
  exact ⟨_, List.mem_cons_self .., rfl, rfl, by simp [Chan.inRanges]; omega⟩

/-- **The finish of an issue**: the offset it gives, from the results its footprint reads. -/
theorem labelFramed_finish_issue (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (ii : IssueInfo)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = some ii)
    (he : ca.endpoints[v]? = none) (hr0 : ∀ a ∈ r0[v]?.getD [], a.kind ≠ .write)
    (hdep : ∀ ov e j, ii.offset = some ov → ip.ctxs[v]!.env[ov]? = some (.result e j) →
      e ∈ ip.resultReads v) :
    LabelFramed ctx ip ca cm r0 (.finish v) := by
  have hextra : finishExtra ip ca cm r0 v = r0[v]?.getD [] := by simp [finishExtra, hd, he]
  have hres : ip.resultBuf ≠ ip.slotBuf := by simp [IProgram.resultBuf, IProgram.slotBuf]
  cases ho : ii.offset with
  | none =>
    exact labelFramed_finish_of_id (fun s hf => by
        rw [fireLabel_finish ctx ip ca cm s v hf]; simp [hd, hi, ho])
      (fun a ha => hr0 a (by rwa [hextra] at ha))
  | some ov =>
    have hfire : ∀ s : LState, s.m.fault = none → ip.fireLabel ctx ca cm s (.finish v) =
        match ip.ctxs[v]!.env[ov]? >>= s.m.resolve >>= Val.toInt? with
        | some n => { s with shifts := s.shifts.insert v n }
        | none =>
          let msg := s!"event {v} (air.channel.issue): its offset is not known when it runs"
          { s with m := { s.m with fault := some msg } } := by
      intro s hf
      rw [fireLabel_finish ctx ip ca cm s v hf]
      simp [hd, hi, ho]
    exact {
      outside := fun s hf hfire' x hx => by
        rw [hfire s hf] at hfire' ⊢
        cases hn : ip.ctxs[v]!.env[ov]? >>= s.m.resolve >>= Val.toInt? with
        | none => simp only [hn] at hfire'; exact absurd hfire' (by simp)
        | some n =>
          simp only
          have hne : x ≠ (ip.resultBuf, (v : Int)) := by
            rintro rfl; simp [finish_writes_self] at hx
          obtain ⟨x1, x2⟩ := x
          unfold LState.AgreeAt
          split
          · intro _; rfl
          · split
            · next h1 h2 =>
              intro h0
              simp only at h2 h0
              refine ⟨fun _ => rfl, ?_⟩
              rw [Std.HashMap.getElem?_insert]
              have : (v == x2.toNat) = false := by
                simp only [beq_eq_false_iff_ne, ne_eq]
                intro hv; apply hne; simp only [Prod.mk.injEq]; exact ⟨h2, by omega⟩
              simp [this]
            · rfl
      inputs := fun s s' hf hf' hfr _ ha => by
        -- The offset is the same on both.
        have hval : ip.ctxs[v]!.env[ov]? >>= s.m.resolve >>= Val.toInt? =
            ip.ctxs[v]!.env[ov]? >>= s'.m.resolve >>= Val.toInt? := by
          cases henv : ip.ctxs[v]!.env[ov]? with
          | none => rfl
          | some h =>
            simp only [Option.bind_eq_bind, Option.bind_some]
            rw [resolve_congr (m := s.m) (m' := s'.m) (fun e j he' => by
              subst he'
              have := ha _ (finish_reads_dep ip ca cm r0 v e (hdep ov e j ho henv))
              unfold LState.AgreeAt at this
              simp only [hres, ↓reduceIte] at this
              exact (this (by omega)).1 j)]
        rw [hfire s hf, hfire s' hf', hval]
        cases ip.ctxs[v]!.env[ov]? >>= s'.m.resolve >>= Val.toInt? with
        | none => exact ⟨rfl, by simpa using hfr, fun h => by simp at h⟩
        | some n =>
          refine ⟨by simp [hf, hf'], by simpa using hfr, fun _ x hx => ?_⟩
          rcases finish_writes hx with rfl | ⟨a, ha', hk, _⟩
          · have := ha _ (finish_reads_self ip ca cm r0 v)
            unfold LState.AgreeAt at this ⊢
            simp only [hres, ↓reduceIte] at this ⊢
            intro h0
            exact ⟨(this h0).1, by simp⟩
          · exact absurd hk (hr0 a (by rwa [hextra] at ha')) }

end

end AirFormal
