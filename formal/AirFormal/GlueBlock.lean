module

public import AirFormal.ChanGlue

namespace AirFormal

open Veir

@[expose] public section

/-! # The chunked footprint and chunk condition, from the blocks from the blocks

With chunks built from the element program, a chunked label's footprint is computed by visiting its members (`Chan.chunkSummary`). Here
it is computed from the block's ends (`IProgram.blockRFp`): a member's position at an end is its
pattern's position at its index, so the block's positions there are its pattern's over the
block's interval of indices (`PosSrc.ranges`). `blockRFp_cov` proves it covers every member's
footprint (`IProgram.labelRFp`).
-/

/-- The reads of the values computed offsets come from (D23). -/
def IProgram.dynReads (ip : IProgram) (dyn : List (HVal × Int)) : List RAcc :=
  dyn.filterMap fun (h, _) => match h with
    | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
    | _ => none

/-- A whole buffer, as one range. -/
def IProgram.wholeR (ip : IProgram) (b : Nat) : List (Int × Int) := [(0, (ip.buffers[b]!.type.numel : Int))]

/-- What the members `[0, len)` of a block read at its source end. -/
def IProgram.blockSrc (ip : IProgram) (sd : SideInfo) (len : Nat) : List RAcc :=
  match sd.shift with
  | some i => [⟨sd.buf, .read, ip.wholeR sd.buf⟩, ⟨ip.resultBuf, .read, [(Int.ofNat i, Int.ofNat i + 1)]⟩] ++
      ip.dynReads sd.dyn
  | none =>
    if sd.dyn.isEmpty then [⟨sd.buf, .read, sd.pat.ranges sd.j0 (sd.j0 + len)⟩]
    else [⟨sd.buf, .read, ip.wholeR sd.buf⟩] ++ ip.dynReads sd.dyn

/-- What the members `[0, len)` of a block touch at one of its destination ends. -/
def IProgram.blockDst (ip : IProgram) (sd : SideInfo) (len : Nat) : List RAcc :=
  let whole : List RAcc := [⟨sd.buf, .write, ip.wholeR sd.buf⟩, ⟨sd.buf, .read, ip.wholeR sd.buf⟩]
  match sd.shift with
  | some iss => whole ++ [⟨ip.resultBuf, .read, [(Int.ofNat iss, Int.ofNat iss + 1)]⟩] ++ ip.dynReads sd.dyn
  | none =>
    if sd.dyn.isEmpty then [⟨sd.buf, .write, sd.pat.ranges sd.j0 (sd.j0 + len)⟩]
    else whole ++ ip.dynReads sd.dyn

/-- A block's chunked labels' footprints, from its ends (`blockRFp_cov`). -/
def IProgram.blockRFp (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (rfps0 : Array (List RAcc)) : Chan.RFp
  | .start v => ip.labelRFp ca cm rfps0 (.start v)
  | .finish v => ip.labelRFp ca cm rfps0 (.finish v)
  | .read c =>
    match cm.bmeta[c]?, cm.blocks[c]? with
    | some m, some b =>
      let lo : Int := cm.starts[c]!
      ⟨ip.slotBuf, .write, [(lo, lo + b.len)]⟩ :: ((m.src.map (ip.blockSrc · b.len)).getD [])
    | _, _ => []
  | .push _ => []
  | .pull c i =>
    match cm.bmeta[c]?, cm.blocks[c]? with
    | some m, some b =>
      let lo : Int := cm.starts[c]!
      ⟨ip.slotBuf, .read, [(lo, lo + b.len)]⟩ :: ((((m.dsts[i]?).join).map (ip.blockDst · b.len)).getD [])
    | _, _ => []
  | .xfer c =>
    match cm.bmeta[c]?, cm.blocks[c]? with
    | some m, some b =>
      let lo : Int := cm.starts[c]!
      ⟨ip.slotBuf, .read, [(lo, lo + b.len)]⟩ ::
        ((List.range m.dsts.length).flatMap fun i => (((m.dsts[i]?).join).map (ip.blockDst · b.len)).getD [])
    | _, _ => []

/-- The model's blocks are as `chanModel` builds them: each with its data, and each block's first
element recorded. Checked when the verdict uses the blocks. -/
def ChanModel.blocksSaneB (cm : ChanModel) : Bool :=
  cm.bmeta.size == cm.blocks.size && cm.starts == Chan.startsArr cm.blocks

theorem ChanModel.blockAt_member {cm : ChanModel} (h : cm.blocksSaneB = true) {c a : Nat}
    (hc : c < cm.blocks.size) (ha : a < Chan.blen cm.blocks c) :
    cm.blockAt (Chan.bstart cm.blocks c + a) = some (cm.bmeta[c]!, a) := by
  simp only [blocksSaneB, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hsz, hst⟩ := h
  simp only [blockAt, hst, Chan.blockOf_member hc ha, Option.bind_some]
  have hc' : c < cm.bmeta.size := by rw [hsz]; exact hc
  simp [hc']

theorem ChanModel.start_member {cm : ChanModel} (h : cm.blocksSaneB = true) {c : Nat}
    (hc : c < cm.blocks.size) : cm.starts[c]! = Chan.bstart cm.blocks c := by
  simp only [blocksSaneB, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨-, hst⟩ := h
  obtain ⟨_, hs⟩ := Chan.startsArr_spec (bs := cm.blocks)
  rw [hst, getElem!_def, hs c (by omega)]

theorem covers_of_cov {a b : RAcc} (hb : a.buf = b.buf) (hk : a.kind = .write → b.kind = .write)
    (hr : ∀ q, Chan.Cov a.ranges q → Chan.Cov b.ranges q) : Chan.Covers a.toAccess b.toAccess :=
  ⟨hb, hk, fun e he => Chan.elems_cov.mpr (hr e (Chan.elems_cov.mp he))⟩

theorem covers_self (a : RAcc) : Chan.Covers a.toAccess a.toAccess :=
  covers_of_cov rfl id fun _ h => h

/-- An access in `l` is covered by itself, in `l` too. -/
theorem covered_of_mem {a : RAcc} {l : List RAcc} (h : a ∈ l) :
    ∃ b ∈ l.map RAcc.toAccess, Chan.Covers a.toAccess b :=
  ⟨a.toAccess, List.mem_map_of_mem h, covers_self a⟩

/-- A member's slot access, inside its block's. -/
theorem covers_slot {buf : Nat} {kind : AccessKind} {lo : Int} {len a : Nat} (ha : a < len) :
    Chan.Covers (⟨buf, kind, [(lo + a, lo + a + 1)]⟩ : RAcc).toAccess (⟨buf, kind, [(lo, lo + len)]⟩ : RAcc).toAccess :=
  covers_of_cov rfl id fun q ⟨r, hr, h1, h2⟩ => by
    simp at hr; subst hr; exact ⟨(lo, lo + len), by simp, by simp at h1 ⊢; omega, by simp at h2 ⊢; omega⟩

theorem ChanModel.member_meta {cm : ChanModel} (h : cm.blocksSaneB = true) {c : Nat}
    (hc : c < cm.blocks.size) : cm.bmeta[c]? = some cm.bmeta[c]! := by
  simp only [blocksSaneB, Bool.and_eq_true, beq_iff_eq] at h
  have hc' : c < cm.bmeta.size := by rw [h.1]; exact hc
  simp [hc']

/-- A member's read is inside its block's. -/
theorem cov_read (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (h : cm.blocksSaneB = true) {c a : Nat} (hc : c < cm.blocks.size) (ha : a < Chan.blen cm.blocks c) :
    ∀ acc ∈ ip.labelRFp ca cm r0 (.read (Chan.bstart cm.blocks c + a)),
      ∃ b ∈ (ip.blockRFp ca cm r0 (.read c)).map RAcc.toAccess, Chan.Covers acc.toAccess b := by
  have hb := cm.blockAt_member h hc ha
  have hm := cm.member_meta h hc
  have hbl : cm.blocks[c]? = some cm.blocks[c]! := by simp [hc]
  have hlen : cm.blocks[c]!.len = Chan.blen cm.blocks c := rfl
  have hst := cm.start_member h hc
  generalize cm.bmeta[c]! = m at hb hm
  intro acc hacc
  simp only [IProgram.labelRFp, ChanModel.srcLocAt, ChanModel.srcShiftAt, ChanModel.srcDynAt, hb,
    Option.bind_some] at hacc
  simp only [IProgram.blockRFp, hm, hbl, hst, hlen, List.map_cons, List.mem_cons]
  -- The member's slot write, inside the block's.
  have slot : Chan.Covers
      (⟨ip.slotBuf, .write, [(Int.ofNat (Chan.bstart cm.blocks c + a),
        Int.ofNat (Chan.bstart cm.blocks c + a) + 1)]⟩ : RAcc).toAccess
      (⟨ip.slotBuf, .write, [((Chan.bstart cm.blocks c : Int),
        (Chan.bstart cm.blocks c : Int) + (Chan.blen cm.blocks c : Int))]⟩ : RAcc).toAccess := by
    have := covers_slot (buf := ip.slotBuf) (kind := .write) (lo := (Chan.bstart cm.blocks c : Int)) ha
    simpa using this
  cases hs : m.src with
  | none =>
    simp only [hs, Option.bind_none, List.mem_singleton] at hacc
    subst hacc; exact ⟨_, Or.inl rfl, slot⟩
  | some sd =>
    simp only [hs, Option.bind_some, Option.map_some, Option.getD_some] at hacc ⊢
    -- Anything at the source end is in the block's source part.
    have src (x : RAcc) (hx : x ∈ ip.blockSrc sd (Chan.blen cm.blocks c)) :
        ∃ b, (b = (⟨ip.slotBuf, .write, [((Chan.bstart cm.blocks c : Int),
            (Chan.bstart cm.blocks c : Int) + (Chan.blen cm.blocks c : Int))]⟩ : RAcc).toAccess ∨
          b ∈ List.map RAcc.toAccess (ip.blockSrc sd (Chan.blen cm.blocks c))) ∧
          Chan.Covers x.toAccess b :=
      ⟨x.toAccess, Or.inr (List.mem_map_of_mem hx), covers_self x⟩
    cases hl : sd.locAt a with
    | none =>
      simp only [hl, List.mem_singleton] at hacc
      subst hacc; exact ⟨_, Or.inl rfl, slot⟩
    | some bq =>
      obtain ⟨b, q⟩ := bq
      have hloc := hl
      simp only [SideInfo.locAt, Option.map_eq_some_iff, Prod.mk.injEq] at hloc
      obtain ⟨q', hq, hb', hq'⟩ := hloc
      subst hb' hq'
      cases hsh : sd.shift with
      | some i =>
        simp only [hl, hsh, List.cons_append, List.mem_cons] at hacc
        rcases hacc with rfl | rfl | rfl | hd
        · exact ⟨_, Or.inl rfl, slot⟩
        · exact src _ (by simp [IProgram.blockSrc, hsh, IProgram.wholeR])
        · exact src _ (by simp [IProgram.blockSrc, hsh])
        · refine src _ ?_
          simp only [List.nil_append] at hd
          obtain ⟨⟨hv, n⟩, hmem, heq⟩ := List.mem_filterMap.mp hd
          simp only [IProgram.blockSrc, hsh, IProgram.dynReads, List.mem_append, List.mem_filterMap]
          exact Or.inr ⟨(hv, n), hmem, by revert heq; cases hv <;> simp⟩
      | none =>
        by_cases hd : sd.dyn.isEmpty
        · simp only [hl, hsh, hd, ↓reduceIte, List.mem_cons, List.not_mem_nil,
            or_false] at hacc
          rcases hacc with rfl | rfl
          · exact ⟨_, Or.inl rfl, slot⟩
          · refine ⟨(⟨sd.buf, .read, sd.pat.ranges sd.j0 (sd.j0 + Chan.blen cm.blocks c)⟩ : RAcc).toAccess,
              Or.inr (by simp [IProgram.blockSrc, hsh, hd]), ?_⟩
            refine covers_of_cov rfl id fun x ⟨r, hr, h1, h2⟩ => ?_
            simp at hr; subst hr; simp at h1 h2
            have : x = q' := by omega
            subst this
            exact PosSrc.ranges_cov sd.pat (by omega) (by omega) hq
        · simp only [hl, hsh, hd, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.mem_cons] at hacc
          rcases hacc with rfl | rfl | hdr
          · exact ⟨_, Or.inl rfl, slot⟩
          · exact src _ (by simp [IProgram.blockSrc, hsh, hd, IProgram.wholeR])
          · refine src _ ?_
            simp only [List.nil_append] at hdr
            obtain ⟨⟨hv, n⟩, hmem, heq⟩ := List.mem_filterMap.mp hdr
            simp only [IProgram.blockSrc, hsh, hd, Bool.false_eq_true, ↓reduceIte, IProgram.dynReads,
              List.mem_append, List.mem_filterMap]
            exact Or.inr ⟨(hv, n), hmem, by revert heq; cases hv <;> simp⟩

/-- A member's access at a destination end is inside its block's. -/
theorem cov_dst (ip : IProgram) (cm : ChanModel) (h : cm.blocksSaneB = true) {c a : Nat}
    (hc : c < cm.blocks.size) (ha : a < Chan.blen cm.blocks c) (i : Nat) :
    ∀ acc ∈ cm.dstAccessR ip (Chan.bstart cm.blocks c + a) i,
      ∃ b ∈ ((((cm.bmeta[c]!.dsts[i]?).join).map (ip.blockDst · (Chan.blen cm.blocks c))).getD []).map
        RAcc.toAccess, Chan.Covers acc.toAccess b := by
  have hb := cm.blockAt_member h hc ha
  generalize cm.bmeta[c]! = m at hb ⊢
  intro acc hacc
  simp only [ChanModel.dstAccessR, ChanModel.dstAt, ChanModel.dstShiftAt, ChanModel.dstDynAt, hb,
    Option.bind_some] at hacc
  cases hs : (m.dsts[i]?).join with
  | none => simp [hs] at hacc
  | some sd =>
    simp only [hs, Option.bind_some, Option.map_some, Option.getD_some] at hacc ⊢
    have mem (x : RAcc) (hx : x ∈ ip.blockDst sd (Chan.blen cm.blocks c)) :
        ∃ b ∈ (ip.blockDst sd (Chan.blen cm.blocks c)).map RAcc.toAccess, Chan.Covers x.toAccess b :=
      covered_of_mem hx
    cases hl : sd.locAt a with
    | none => simp [hl] at hacc
    | some bq =>
      obtain ⟨b, q⟩ := bq
      have hloc := hl
      simp only [SideInfo.locAt, Option.map_eq_some_iff, Prod.mk.injEq] at hloc
      obtain ⟨q', hq, hb', hq'⟩ := hloc
      subst hb' hq'
      cases hsh : sd.shift with
      | some iss =>
        simp only [hl, hsh, List.mem_append] at hacc
        refine mem _ ?_
        simp only [IProgram.blockDst, hsh, List.mem_append]
        rcases hacc with (hw | hr) | hdr
        · exact Or.inl (Or.inl (by simpa [IProgram.wholeR] using hw))
        · exact Or.inl (Or.inr (by simpa using hr))
        · obtain ⟨⟨hv, n⟩, hmem, heq⟩ := List.mem_filterMap.mp hdr
          simp only [IProgram.dynReads, List.mem_filterMap]
          exact Or.inr ⟨(hv, n), hmem, by revert heq; cases hv <;> simp⟩
      | none =>
        by_cases hd : sd.dyn.isEmpty
        · simp only [hl, hsh, hd, ↓reduceIte, List.mem_singleton] at hacc
          subst hacc
          refine ⟨(⟨sd.buf, .write, sd.pat.ranges sd.j0 (sd.j0 + Chan.blen cm.blocks c)⟩ : RAcc).toAccess,
            by simp [IProgram.blockDst, hsh, hd], ?_⟩
          refine covers_of_cov rfl id fun x ⟨r, hr, h1, h2⟩ => ?_
          simp at hr; subst hr; simp at h1 h2
          have : x = q' := by omega
          subst this
          exact PosSrc.ranges_cov sd.pat (by omega) (by omega) hq
        · simp only [hl, hsh, hd, Bool.false_eq_true, ↓reduceIte, List.mem_append] at hacc
          refine mem _ ?_
          simp only [IProgram.blockDst, hsh, hd, Bool.false_eq_true, ↓reduceIte, List.mem_append]
          rcases hacc with hw | hdr
          · exact Or.inl (by simpa [IProgram.wholeR] using hw)
          · obtain ⟨⟨hv, n⟩, hmem, heq⟩ := List.mem_filterMap.mp hdr
            simp only [IProgram.dynReads, List.mem_filterMap]
            exact Or.inr ⟨(hv, n), hmem, by revert heq; cases hv <;> simp⟩

/-- The blocks' footprint covers every member's (`Chan.chunked_soundCov`'s `hcov`). -/
theorem blockRFp_cov (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (h : cm.blocksSaneB = true) :
    ∀ x, Chan.Kinded (Chan.expand cm.blocks cm.graph) x →
      ∀ a ∈ Chan.toLFp (ip.labelRFp ca cm r0) x,
        ∃ b ∈ Chan.toLFp (ip.blockRFp ca cm r0) (Chan.up (Chan.chunkingOf cm.blocks) x), Chan.Covers a b := by
  intro x hx a ha
  simp only [Chan.toLFp, List.mem_map] at ha
  obtain ⟨acc, hacc, rfl⟩ := ha
  -- An element label: its block and index.
  have member (k : Nat) (hk : k < (Chan.expand cm.blocks cm.graph).elems.size) :
      ∃ c, c < cm.blocks.size ∧ ∃ a, a < Chan.blen cm.blocks c ∧ k = Chan.bstart cm.blocks c + a := by
    rw [Chan.expand_size] at hk; exact Chan.exists_member hk
  have hm (c : Nat) (hc : c < cm.blocks.size) : cm.bmeta[c]? = some cm.bmeta[c]! := cm.member_meta h hc
  have hbl (c : Nat) (hc : c < cm.blocks.size) : cm.blocks[c]? = some cm.blocks[c]! := by simp [hc]
  cases x with
  | start v => exact covered_of_mem (by simpa [IProgram.blockRFp, Chan.up] using hacc)
  | finish v => exact covered_of_mem (by simpa [IProgram.blockRFp, Chan.up] using hacc)
  | read k =>
    obtain ⟨c, hc, i, hi, rfl⟩ := member k hx
    simp only [Chan.up, Chan.chunkingOf_chunk hc hi, Chan.toLFp]
    exact cov_read ip ca cm r0 h hc hi acc hacc
  | push k => simp [IProgram.labelRFp] at hacc
  | pull k j =>
    obtain ⟨c, hc, i, hi, rfl⟩ := member k hx.1
    simp only [Chan.up, Chan.chunkingOf_chunk hc hi, Chan.toLFp]
    simp only [IProgram.labelRFp, List.mem_cons] at hacc
    simp only [IProgram.blockRFp, hm c hc, hbl c hc, cm.start_member h hc, List.map_cons, List.mem_cons]
    rcases hacc with rfl | hd
    · exact ⟨_, Or.inl rfl, by
        have := covers_slot (buf := ip.slotBuf) (kind := .read) (lo := (Chan.bstart cm.blocks c : Int)) hi
        simpa [Chan.blen] using this⟩
    · obtain ⟨b, hb, hcov⟩ := cov_dst ip cm h hc hi j acc hd
      exact ⟨b, Or.inr (by simpa [Chan.blen] using hb), hcov⟩
  | xfer k =>
    obtain ⟨c, hc, i, hi, rfl⟩ := member k hx.1
    simp only [Chan.up, Chan.chunkingOf_chunk hc hi, Chan.toLFp]
    simp only [IProgram.labelRFp, List.mem_cons, List.mem_flatMap, List.mem_range] at hacc
    simp only [IProgram.blockRFp, hm c hc, hbl c hc, cm.start_member h hc, List.map_cons, List.mem_cons]
    rcases hacc with rfl | ⟨j, hj, hd⟩
    · exact ⟨_, Or.inl rfl, by
        have := covers_slot (buf := ip.slotBuf) (kind := .read) (lo := (Chan.bstart cm.blocks c : Int)) hi
        simpa [Chan.blen] using this⟩
    · obtain ⟨b, hb, hcov⟩ := cov_dst ip cm h hc hi j acc hd
      refine ⟨b, Or.inr ?_, hcov⟩
      have hn : cm.nDsts (Chan.bstart cm.blocks c + i) = cm.bmeta[c]!.dsts.length := by
        simp [ChanModel.nDsts, cm.blockAt_member h hc hi]
      rw [hn] at hj
      simp only [List.map_flatMap, List.mem_flatMap, List.mem_range]
      exact ⟨j, hj, by simpa [Chan.blen] using hb⟩

/-! ### The chunk condition, from the blocks -/

theorem mem_of_mem_dedupBK {l : List (Nat × Bool)} {x : Nat × Bool} (h : x ∈ Chan.dedupBK l) : x ∈ l := by
  suffices H : ∀ (l acc : List (Nat × Bool)), x ∈ l.foldl (fun acc x => if acc.contains x then acc else x :: acc) acc →
      x ∈ acc ∨ x ∈ l from (H l [] h).resolve_left (by simp)
  intro l
  induction l with
  | nil => intro acc h; exact Or.inl h
  | cons y ys ih =>
    intro acc h
    rcases ih _ h with h | h
    · dsimp only at h
      split at h
      · exact Or.inl h
      · rcases List.mem_cons.mp h with rfl | h
        · exact Or.inr List.mem_cons_self
        · exact Or.inl h
    · exact Or.inr (List.mem_cons_of_mem _ h)

/-- A chunked label's members, by block: one for an event's labels, a block's length else. -/
def bwidth (bs : Array Chan.Block) : Chan.Label → Nat
  | .start _ | .finish _ => 1
  | .read c | .push c | .pull c _ | .xfer c => Chan.blen bs c

theorem width_chunkingOf (bs : Array Chan.Block) (X : Chan.Label) :
    Chan.width (Chan.chunkingOf bs) X = bwidth bs X := by
  have hlen (c : Nat) : (Chan.chunkingOf bs).len c = Chan.blen bs c := by
    by_cases hc : c < bs.size
    · exact Chan.chunkingOf_len hc
    · simp [Chan.Chunking.len, Chan.chunkingOf, hc, Chan.blen]; rfl
  cases X <;> simp [Chan.width, bwidth, hlen]

/-- A member's footprint is inside its block's, for any member of a block (also one whose
label does not fire, as `Chan.condBR` asks of every member). -/
theorem cov_member (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (h : cm.blocksSaneB = true) (X : Chan.Label) {a : Nat} (ha : a < bwidth cm.blocks X) :
    ∀ acc ∈ ip.labelRFp ca cm r0 (Chan.memL (Chan.chunkingOf cm.blocks) X a),
      ∃ b ∈ (ip.blockRFp ca cm r0 X).map RAcc.toAccess, Chan.Covers acc.toAccess b := by
  intro acc hacc
  have hm (c : Nat) (hc : c < cm.blocks.size) : cm.bmeta[c]? = some cm.bmeta[c]! := cm.member_meta h hc
  have hbl (c : Nat) (hc : c < cm.blocks.size) : cm.blocks[c]? = some cm.blocks[c]! := by simp [hc]
  -- A block beyond the last has no members.
  have hcs (c : Nat) (hc : a < Chan.blen cm.blocks c) : c < cm.blocks.size := by
    by_cases hn : c < cm.blocks.size
    · exact hn
    · exfalso
      have : Chan.blen cm.blocks c = 0 := by simp [Chan.blen, hn]; rfl
      omega
  cases X with
  | start v => simp only [Chan.memL] at hacc; exact covered_of_mem (by simpa [IProgram.blockRFp] using hacc)
  | finish v => simp only [Chan.memL] at hacc; exact covered_of_mem (by simpa [IProgram.blockRFp] using hacc)
  | read c =>
    simp only [bwidth] at ha
    have hc := hcs c ha
    simp only [Chan.memL, Chan.chunkingOf_mem hc ha] at hacc
    exact cov_read ip ca cm r0 h hc ha acc hacc
  | push c => simp [Chan.memL, IProgram.labelRFp] at hacc
  | pull c j =>
    simp only [bwidth] at ha
    have hc := hcs c ha
    simp only [Chan.memL, Chan.chunkingOf_mem hc ha, IProgram.labelRFp, List.mem_cons] at hacc
    simp only [IProgram.blockRFp, hm c hc, hbl c hc, cm.start_member h hc, List.map_cons, List.mem_cons]
    rcases hacc with rfl | hd
    · exact ⟨_, Or.inl rfl, by
        have := covers_slot (buf := ip.slotBuf) (kind := .read) (lo := (Chan.bstart cm.blocks c : Int)) ha
        simpa [Chan.blen] using this⟩
    · obtain ⟨b, hb, hcov⟩ := cov_dst ip cm h hc ha j acc hd
      exact ⟨b, Or.inr (by simpa [Chan.blen] using hb), hcov⟩
  | xfer c =>
    simp only [bwidth] at ha
    have hc := hcs c ha
    simp only [Chan.memL, Chan.chunkingOf_mem hc ha, IProgram.labelRFp, List.mem_cons,
      List.mem_flatMap, List.mem_range] at hacc
    simp only [IProgram.blockRFp, hm c hc, hbl c hc, cm.start_member h hc, List.map_cons, List.mem_cons]
    rcases hacc with rfl | ⟨j, hj, hd⟩
    · exact ⟨_, Or.inl rfl, by
        have := covers_slot (buf := ip.slotBuf) (kind := .read) (lo := (Chan.bstart cm.blocks c : Int)) ha
        simpa [Chan.blen] using this⟩
    · obtain ⟨b, hb, hcov⟩ := cov_dst ip cm h hc ha j acc hd
      refine ⟨b, Or.inr ?_, hcov⟩
      have hn : cm.nDsts (Chan.bstart cm.blocks c + a) = cm.bmeta[c]!.dsts.length := by
        simp [ChanModel.nDsts, cm.blockAt_member h hc ha]
      rw [hn] at hj
      simp only [List.map_flatMap, List.mem_flatMap, List.mem_range]
      exact ⟨j, hj, by simpa [Chan.blen] using hb⟩

/-- Every block's ends name buffers of the program (not the slot or result buffers). -/
def ChanModel.sidesRealB (cm : ChanModel) (n : Nat) : Bool :=
  cm.bmeta.all fun m => m.src.all (·.buf < n) && m.dsts.all fun d => d.all (·.buf < n)

theorem ChanModel.blockAt_real {cm : ChanModel} {n k : Nat} (h : cm.sidesRealB n = true)
    {m : BlockMeta} {a : Nat} (hb : cm.blockAt k = some (m, a)) :
    m.src.all (·.buf < n) = true ∧ m.dsts.all (fun d => d.all (·.buf < n)) = true := by
  simp only [blockAt, Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.mk.injEq] at hb
  obtain ⟨⟨c, a'⟩, -, m', hm', rfl, -⟩ := hb
  simp only [sidesRealB, Array.all_eq_true] at h
  have hc : c < cm.bmeta.size := by
    by_cases hc : c < cm.bmeta.size
    · exact hc
    · simp [hc] at hm'
  have := h c hc
  simp only [Bool.and_eq_true] at this
  have hm'' : cm.bmeta[c] = m' := by simpa [hc] using hm'
  rw [hm''] at this
  exact this

theorem ChanModel.srcLoc_real {cm : ChanModel} {n k b : Nat} {q : Int} (h : cm.sidesRealB n = true)
    (hl : cm.srcLocAt k = some (b, q)) : b < n := by
  simp only [srcLocAt, Option.bind_eq_some_iff] at hl
  obtain ⟨⟨m, a⟩, hb, sd, hsd, hloc⟩ := hl
  have := (cm.blockAt_real h hb).1
  rw [hsd] at this
  simp only [SideInfo.locAt, Option.map_eq_some_iff, Prod.mk.injEq] at hloc
  obtain ⟨_, _, rfl, _⟩ := hloc
  simpa using this

theorem ChanModel.dstAt_real {cm : ChanModel} {n k i b : Nat} {q : Int} (h : cm.sidesRealB n = true)
    (hl : cm.dstAt k i = some (b, q)) : b < n := by
  simp only [dstAt, Option.bind_eq_some_iff] at hl
  obtain ⟨⟨m, a⟩, hb, sd, hsd, hloc⟩ := hl
  have := (cm.blockAt_real h hb).2
  simp only [List.all_eq_true] at this
  have hmem : (m.dsts[i]?) = some (some sd) := by
    cases hh : m.dsts[i]? with
    | none => simp [hh] at hsd
    | some o => simp [hh] at hsd; rw [hsd]
  have := this (some sd) (List.mem_of_getElem? hmem)
  simp only [SideInfo.locAt, Option.map_eq_some_iff, Prod.mk.injEq] at hloc
  obtain ⟨_, _, rfl, _⟩ := hloc
  simpa using this

theorem slotBuf_ne_resultBuf (ip : IProgram) : ip.resultBuf ≠ ip.slotBuf := by
  simp [IProgram.resultBuf, IProgram.slotBuf]

theorem dynReads_buf (ip : IProgram) {dyn : List (HVal × Int)} {acc : RAcc}
    (h : acc ∈ dyn.filterMap fun (h, _) => match h with
      | .result e _ => some (⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩ : RAcc)
      | _ => none) : acc.buf = ip.resultBuf := by
  obtain ⟨⟨hv, n⟩, -, heq⟩ := List.mem_filterMap.mp h
  revert heq; cases hv <;> simp <;> intro h <;> subst h <;> rfl

/-- At a destination end, nothing is in the slot buffer. -/
theorem dstAccess_not_slot (ip : IProgram) (cm : ChanModel) (hr : cm.sidesRealB ip.buffers.size = true)
    {k i : Nat} : ∀ acc ∈ cm.dstAccessR ip k i, acc.buf ≠ ip.slotBuf := by
  intro acc hacc
  simp only [ChanModel.dstAccessR] at hacc
  have hne := slotBuf_ne_resultBuf ip
  cases hd : cm.dstAt k i with
  | none => simp [hd] at hacc
  | some bq =>
    obtain ⟨b, q⟩ := bq
    have hb : b ≠ ip.slotBuf := by have := cm.dstAt_real hr hd; simp [IProgram.slotBuf]; omega
    cases hs : cm.dstShiftAt k i with
    | some iss =>
      simp only [hd, hs, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hacc
      rcases hacc with ((rfl | rfl) | rfl) | hdr
      · exact hb
      · exact hb
      · exact hne
      · rw [dynReads_buf ip hdr]; exact hne
    | none =>
      by_cases hdy : (cm.dstDynAt k i).isEmpty
      · simp only [hd, hs, hdy, ↓reduceIte, List.mem_singleton] at hacc; subst hacc; exact hb
      · simp only [hd, hs, hdy, Bool.false_eq_true, ↓reduceIte, List.mem_append, List.mem_cons,
          List.not_mem_nil, or_false] at hacc
        rcases hacc with (rfl | rfl) | hdr
        · exact hb
        · exact hb
        · rw [dynReads_buf ip hdr]; exact hne

/-- An element's label touches the slot buffer only at its own element. -/
theorem slot_only (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (hr : cm.sidesRealB ip.buffers.size = true) (x : Chan.Label) (hx : (Chan.elemOf x).isSome = true) :
    ∀ acc ∈ ip.labelRFp ca cm r0 x, acc.buf != ip.slotBuf ||
      acc.ranges.all fun r => r.1 == Chan.elemPos x && r.2 == r.1 + 1 := by
  intro acc hacc
  have hne := slotBuf_ne_resultBuf ip
  have own (k : Nat) (h : acc = ⟨ip.slotBuf, acc.kind, [(Int.ofNat k, Int.ofNat k + 1)]⟩)
      (hk : Chan.elemPos x = Int.ofNat k) :
      (acc.buf != ip.slotBuf || acc.ranges.all fun r => r.1 == Chan.elemPos x && r.2 == r.1 + 1) = true := by
    rw [h]; simp [hk]
  have other (h : acc.buf ≠ ip.slotBuf) :
      (acc.buf != ip.slotBuf || acc.ranges.all fun r => r.1 == Chan.elemPos x && r.2 == r.1 + 1) = true := by
    simp [h]
  cases x with
  | start v => simp [Chan.elemOf] at hx
  | finish v => simp [Chan.elemOf] at hx
  | push k => simp [IProgram.labelRFp] at hacc
  | read k =>
    simp only [IProgram.labelRFp] at hacc
    cases hl : cm.srcLocAt k with
    | none => simp only [hl, List.mem_singleton] at hacc; exact own k (by rw [hacc]) rfl
    | some bq =>
      obtain ⟨b, q⟩ := bq
      have hb : b ≠ ip.slotBuf := by have := cm.srcLoc_real hr hl; simp [IProgram.slotBuf]; omega
      cases hs : cm.srcShiftAt k with
      | some i =>
        simp only [hl, hs, List.cons_append, List.mem_cons] at hacc
        rcases hacc with rfl | rfl | rfl | hdr
        · exact own k rfl rfl
        · exact other hb
        · exact other hne
        · apply other
          obtain ⟨⟨hv, n⟩, -, heq⟩ := List.mem_filterMap.mp hdr
          revert heq; cases hv <;> simp <;> intro h <;> subst h <;> exact hne
      | none =>
        by_cases hd : (cm.srcDynAt k).isEmpty
        · simp only [hl, hs, hd, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hacc
          rcases hacc with rfl | rfl
          · exact own k rfl rfl
          · exact other hb
        · simp only [hl, hs, hd, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.mem_cons] at hacc
          rcases hacc with rfl | rfl | hdr
          · exact own k rfl rfl
          · exact other hb
          · apply other
            obtain ⟨⟨hv, n⟩, -, heq⟩ := List.mem_filterMap.mp hdr
            revert heq; cases hv <;> simp <;> intro h <;> subst h <;> exact hne
  | pull k i =>
    simp only [IProgram.labelRFp, List.mem_cons] at hacc
    rcases hacc with rfl | hd
    · exact own k rfl rfl
    · exact other (dstAccess_not_slot ip cm hr acc hd)
  | xfer k =>
    simp only [IProgram.labelRFp, List.mem_cons, List.mem_flatMap, List.mem_range] at hacc
    rcases hacc with rfl | ⟨j, -, hd⟩
    · exact own k rfl rfl
    · exact other (dstAccess_not_slot ip cm hr acc hd)

/-- What a chunked label touches beside the slot buffer, as (buffer, writes), from its block. -/
def IProgram.blockKinds (ip : IProgram) (bfp : Chan.RFp) (X : Chan.Label) : List (Nat × Bool) :=
  Chan.dedupBK ((bfp X).filterMap fun acc =>
    if acc.buf = ip.slotBuf then none else some (acc.buf, acc.kind == .write))

/-- The chunk condition, decided on the blocks (`condBR_of_blocks`): a label and its sources
touch no common buffer but to read it, beside the slot buffer. -/
def IProgram.blockCondB (ip : IProgram) (bs : Array Chan.Block) (bfp : Chan.RFp) (tc : List Chan.Label) :
    Bool :=
  tc.all fun T => (Chan.sources T).all fun X =>
    decide (bwidth bs T ≤ 1) ||
      let bt := ip.blockKinds bfp T
      (ip.blockKinds bfp X).all fun (b, w) => bt.all fun (b', w') => b != b' || (!w && !w')

/-- A member's (buffer, writes) beside the slot has its block's, writing if it does. -/
theorem kinds_dominated (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (h : cm.blocksSaneB = true) (X : Chan.Label) {b : Nat} {w : Bool}
    (hm : (b, w) ∈ Chan.bufKindsR (Chan.chunkingOf cm.blocks) (ip.labelRFp ca cm r0) ip.slotBuf X) :
    ∃ W, (b, W) ∈ ip.blockKinds (ip.blockRFp ca cm r0) X ∧ (w = true → W = true) := by
  have hm' := mem_of_mem_dedupBK hm
  simp only [List.mem_flatMap, List.mem_range, List.mem_filterMap] at hm'
  obtain ⟨a, ha, acc, hacc, hk⟩ := hm'
  split at hk
  · cases hk
  · rename_i hns
    simp only [Option.some.injEq, Prod.mk.injEq] at hk
    obtain ⟨rfl, rfl⟩ := hk
    rw [width_chunkingOf] at ha
    obtain ⟨B, hB, hcov⟩ := cov_member ip ca cm r0 h X ha acc hacc
    obtain ⟨Bacc, hBacc, rfl⟩ := List.mem_map.mp hB
    obtain ⟨hbuf, hkind, -⟩ := hcov
    simp only [RAcc.toAccess] at hbuf hkind
    refine ⟨Bacc.kind == .write, Chan.mem_dedupBK (List.mem_filterMap.mpr ⟨Bacc, hBacc, ?_⟩), ?_⟩
    · rw [← hbuf]; simp [hns]
    · intro hw; simp at hw; simp [hkind hw]

/-- The chunk condition, from the blocks. -/
theorem condBR_of_blocks (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (h : cm.blocksSaneB = true) (hr : cm.sidesRealB ip.buffers.size = true) {tc : List Chan.Label}
    (hc : ip.blockCondB cm.blocks (ip.blockRFp ca cm r0) tc = true) :
    Chan.condBR (Chan.chunkingOf cm.blocks) (ip.labelRFp ca cm r0) ip.slotBuf tc = true := by
  simp only [IProgram.blockCondB, List.all_eq_true] at hc
  simp only [Chan.condBR, List.all_eq_true]
  intro T hT X hX
  have hTX := hc T hT X hX
  rw [width_chunkingOf]
  simp only [Bool.or_eq_true, decide_eq_true_eq] at hTX ⊢
  rcases hTX with hw | hk
  · exact Or.inl hw
  · right
    -- The labels a source and its label stand for are elements' labels.
    have elemX : (Chan.elemOf X).isSome = true := by
      cases T <;> simp [Chan.sources] at hX <;> rcases hX with rfl | rfl <;> simp [Chan.elemOf]
    have elemT : (Chan.elemOf T).isSome = true := by
      cases T <;> simp [Chan.sources] at hX ⊢ <;> simp [Chan.elemOf]
    have own (Y : Chan.Label) (hY : (Chan.elemOf Y).isSome = true) :
        Chan.slotOwnBR (Chan.chunkingOf cm.blocks) (ip.labelRFp ca cm r0) ip.slotBuf Y = true := by
      simp only [Chan.slotOwnBR, List.all_eq_true, List.mem_range]
      intro a _ acc hacc
      have hm : (Chan.elemOf (Chan.memL (Chan.chunkingOf cm.blocks) Y a)).isSome = true := by
        cases Y <;> simp [Chan.elemOf, Chan.memL] at hY ⊢
      have := slot_only ip ca cm r0 hr _ hm acc hacc
      simpa using this
    rw [own X elemX, own T elemT, Bool.true_and, Bool.true_and]
    simp only [List.all_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq, Bool.and_eq_true,
      Bool.not_eq_true'] at hk ⊢
    intro p1 hp1 p2 hp2
    obtain ⟨b, w⟩ := p1
    obtain ⟨b', w'⟩ := p2
    obtain ⟨W, hW, hwW⟩ := kinds_dominated ip ca cm r0 h X hp1
    obtain ⟨W', hW', hwW'⟩ := kinds_dominated ip ca cm r0 h T hp2
    rcases hk (b, W) hW (b', W') hW' with hne | ⟨h1, h2⟩
    · exact Or.inl hne
    · right
      constructor
      · cases w <;> simp_all
      · cases w' <;> simp_all

/-! ### The verdicts, through the blocks -/

/-- A chunked label's members' labels, from the blocks' first elements (`expandL_chunkingOf`). -/
def bexpandL (bs : Array Chan.Block) (st : Array Nat) (X : Chan.Label) : List Chan.Label :=
  match X with
  | .start v => [.start v]
  | .finish v => [.finish v]
  | .read c => (List.range (Chan.blen bs c)).map fun a => .read (st[c]?.getD 0 + a)
  | .push c => (List.range (Chan.blen bs c)).map fun a => .push (st[c]?.getD 0 + a)
  | .pull c i => (List.range (Chan.blen bs c)).map fun a => .pull (st[c]?.getD 0 + a) i
  | .xfer c => (List.range (Chan.blen bs c)).map fun a => .xfer (st[c]?.getD 0 + a)

theorem expandL_chunkingOf (bs : Array Chan.Block) (X : Chan.Label) :
    Chan.expandL (Chan.chunkingOf bs) X = bexpandL bs (Chan.startsArr bs) X := by
  have hst := (Chan.startsArr_spec (bs := bs)).2
  have hmem (c a : Nat) (ha : a < Chan.blen bs c) :
      (Chan.chunkingOf bs).mem c a = (Chan.startsArr bs)[c]?.getD 0 + a := by
    have hc : c < bs.size := by
      by_cases hc : c < bs.size
      · exact hc
      · exfalso; have : Chan.blen bs c = 0 := by simp [Chan.blen, hc]; rfl
        omega
    rw [Chan.chunkingOf_mem hc ha, hst c (by omega)]; rfl
  simp only [Chan.expandL, width_chunkingOf]
  cases X <;> simp only [bwidth, bexpandL, List.range_one, List.map_cons, List.map_nil, Chan.memL] <;>
    first
    | rfl
    | exact List.map_congr_left fun a ha => by simp only [Chan.memL]; rw [hmem _ a (List.mem_range.mp ha)]

/-- The verdicts on the blocks' chunked program are the element program's. Completes and
race-free when the chunked program completes and its footprints do not race. -/
theorem blocks_sound (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    {idx : Array (List Nat)} {tc : List Chan.Label}
    (hok : Chan.blocksOkB cm.blocks = true) (h : cm.blocksSaneB = true)
    (hr : cm.sidesRealB ip.buffers.size = true)
    (hcond : ip.blockCondB cm.blocks (ip.blockRFp ca cm r0) tc = true)
    (hc : Chan.checkH (Chan.chunkProg cm.graph cm.blocks) idx tc = some true)
    (hrace : Chan.racesOkRangeE (Chan.chunkProg cm.graph cm.blocks) idx (ip.blockRFp ca cm r0) tc = true) :
    (∃ t G, Chan.Run (Chan.expand cm.blocks cm.graph) [] t G ∧ Chan.Done (Chan.expand cm.blocks cm.graph) G) ∧
      Chan.RaceFree (Chan.expand cm.blocks cm.graph) (Chan.toLFp (ip.labelRFp ca cm r0))
        fun x => Chan.Kinded (Chan.expand cm.blocks cm.graph) x ∧ Chan.up (Chan.chunkingOf cm.blocks) x ∈ tc := by
  rw [← Chan.chunked_expand cm.graph hok] at hc hrace
  exact Chan.chunked_soundCov (Chan.valid_expand cm.graph hok) (condBR_of_blocks ip ca cm r0 h hr hcond)
    (blockRFp_cov ip ca cm r0 h) hc hrace

/-- Deadlock, on the blocks. -/
theorem blocks_deadlock (cm : ChanModel) {idx : Array (List Nat)} {tc : List Chan.Label}
    (hok : Chan.blocksOkB cm.blocks = true)
    (hc : Chan.checkH (Chan.chunkProg cm.graph cm.blocks) idx tc = some false) :
    ¬ ∃ t G, Chan.Run (Chan.expand cm.blocks cm.graph) [] t G ∧ Chan.Done (Chan.expand cm.blocks cm.graph) G := by
  rw [← Chan.chunked_expand cm.graph hok] at hc
  exact Chan.chunked_deadlockV (Chan.valid_expand cm.graph hok) hc

/-- One outcome, on the blocks: every complete execution of the element program ends as the
blocks' execution, expanded by `bexpandL`, does. -/
theorem blocks_outcome {V : Type} (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    {eff : Chan.Label → Mem V → Mem V} {idx : Array (List Nat)} {tc : List Chan.Label}
    (hok : Chan.blocksOkB cm.blocks = true) (hwf : Chan.blocksWfB cm.graph cm.blocks = true)
    (h : cm.blocksSaneB = true) (hr : cm.sidesRealB ip.buffers.size = true)
    (hfr : Chan.LFramed (Chan.toLFp (ip.labelRFp ca cm r0)) eff)
    (hcond : ip.blockCondB cm.blocks (ip.blockRFp ca cm r0) tc = true)
    (hc : Chan.checkH (Chan.chunkProg cm.graph cm.blocks) idx tc = some true)
    (hrace : Chan.racesOkRangeE (Chan.chunkProg cm.graph cm.blocks) idx (ip.blockRFp ca cm r0) tc = true)
    {t' G' : List Chan.Label} (hrun : Chan.Run (Chan.expand cm.blocks cm.graph) [] t' G')
    (d : Chan.Done (Chan.expand cm.blocks cm.graph) G') (m : Mem V) :
    Chan.runL eff t' m = Chan.runL eff (tc.flatMap (bexpandL cm.blocks (Chan.startsArr cm.blocks))) m := by
  rw [← Chan.chunked_expand cm.graph hok] at hc hrace
  have := Chan.outcome_uniqueCov (Chan.wfB_expand cm.graph hwf) hfr (Chan.valid_expand cm.graph hok)
    (condBR_of_blocks ip ca cm r0 h hr hcond) (blockRFp_cov ip ca cm r0 h) hc hrace hrun d m
  rw [this]
  have hf : Chan.expandL (Chan.chunkingOf cm.blocks) = bexpandL cm.blocks (Chan.startsArr cm.blocks) :=
    funext (expandL_chunkingOf cm.blocks)
  rw [hf]

/-! ### Using the blocks -/

/-- How many elements the blocks have. -/
def ChanModel.nElems (cm : ChanModel) : Nat := cm.starts.back?.getD 0

/-- The checks `blocks_sound`, `blocks_deadlock` and `blocks_outcome` take of the model, and
whether chunks are fewer than elements. -/
def ChanModel.blockRouteB (cm : ChanModel) (ip : IProgram) : Bool :=
  cm.blocks.size < cm.nElems && Chan.blocksOkB cm.blocks && Chan.blocksWfB cm.graph cm.blocks &&
    cm.blocksSaneB && cm.sidesRealB ip.buffers.size

/-- The verdicts on the blocks (`blocks_sound`, `blocks_deadlock`); the element model
(`ChanModel.verdict`) when the blocks do not decide and it is not too large. -/
def IProgram.blockVerdict (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (r0 : Array (List RAcc))
    (checkRaces := true) : ChanVerdict :=
  let fp := ip.labelRFp ca cm r0
  let n := cm.nElems
  let tooLarge : ChanVerdict :=
    { trace := Thunk.pure [], completes := none, raceFree := false, witnesses := [],
      refused := some s!"more than {maxElems} elements in transfers, and the chunked model does not decide; too large for the element model" }
  let elems : ChanVerdict := if n ≤ maxElems then cm.verdict fp checkRaces else tooLarge
  if !cm.blockRouteB ip then elems else
  let pc := Chan.chunkProg cm.graph cm.blocks
  let idx := Chan.buildIndex pc
  let tc := Chan.genTrace pc idx
  let c := Chan.checkH pc idx tc
  let st := cm.starts
  let bs := cm.blocks
  let t : Thunk (List Chan.Label) := Thunk.mk fun _ => tc.flatMap (bexpandL bs st)
  let chunks := some (cm.blocks.size, n)
  if c == some true && checkRaces then
    let bfp := ip.blockRFp ca cm r0
    if ip.blockCondB cm.blocks bfp tc && Chan.racesOkRangeE pc idx bfp tc then
      { trace := t, completes := c, raceFree := true, witnesses := [], chunks, ctrace := some tc }
    -- Races to name, or a condition the blocks cannot show: element by element.
    else elems
  else if c == some true || c == some false then
    { trace := t, completes := c, raceFree := true, witnesses := [], chunks, ctrace := some tc }
  else elems

/-- The elements of the blocks not in `fired`, chunked labels: their count, and the first. -/
def ChanModel.waitingBlocks (cm : ChanModel) (fired : Std.HashSet Chan.Label) : Nat × Option Nat := Id.run do
  let mut n := 0
  let mut first : Option Nat := none
  for c in [0:cm.blocks.size] do
    let b := cm.blocks[c]!
    let got := (List.range b.dsts.length).all fun i => b.dsts[i]?.join.isNone ||
      fired.contains (.pull c i) || fired.contains (.xfer c)
    let sent := b.src.isNone || fired.contains (.push c) || fired.contains (.xfer c)
    if !(got && sent) then
      n := n + b.len
      if first.isNone then first := some (cm.starts[c]?.getD 0)
  return (n, first)

/-- How many elements of the blocks satisfy `f`, a property of their block. -/
def ChanModel.countBlocks (cm : ChanModel) (f : Chan.Block → Bool) : Nat :=
  cm.blocks.foldl (fun n b => if f b then n + b.len else n) 0

end

end AirFormal
