module

public import AirFormal.GlueFrame

namespace AirFormal

open Veir

@[expose] public section

/-! # The finish of an `air.execute` body, framed

`IProgram.finishExecute` runs a body op by op (`execOp`); `footprintsR` declares what each op
reads and writes (`opFootprint`). Both dispatch on the same `opKind`.

- `execOp_step`: one op reads only what its footprint says it reads and writes exactly what it
  says it writes, given that what is known before running holds (`Sound`).
- `execOp_inv`, `bodyInv_init`: that holds when a body starts, in any state, and each op keeps
  it. The buffers a body touches are those the footprint can name (`bufAt`, `resolveIn`), so
  this does not depend on the state.
- `body_step`: so does the whole body.
- `labelFramed_finish_execute`: the finish of an `air.execute` or synchronous op is
  `LabelFramed`.
- `labelFramed_finish_wholeDma`: so is the finish of a DMA kept whole (`finishDma`), against
  `dmaFootprint`: what it does when it runs (`dmaPlan_ok`) is what its footprint says
  (`dmaFootprint_facts`).

It starts with the arithmetic of places: a position `linearPos` computes is the sum the
footprint computes, and lies in the buffer.
-/

/-! ### Row-major places -/

/-- The row-major strides of a shape, as a recursion. -/
def rowMajor : List Nat → List Int
  | [] => []
  | _ :: ds => ((ds.foldl (· * ·) 1 : Nat) : Int) :: rowMajor ds

theorem foldl_mul_eq (ds : List Nat) (a : Nat) : ds.foldl (· * ·) a = a * ds.foldl (· * ·) 1 := by
  induction ds generalizing a with
  | nil => simp
  | cons d ds ih => simp only [List.foldl_cons, Nat.one_mul]; rw [ih (a * d), ih d, Nat.mul_assoc]

theorem strides_foldr (ds : List Nat) :
    ds.foldr (fun (d : Nat) (acc : List Int × Int) => (acc.2 :: acc.1, acc.2 * (d : Int))) ([], 1) =
      (rowMajor ds, ((ds.foldl (· * ·) 1 : Nat) : Int)) := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    simp only [List.foldr_cons, ih, rowMajor, Prod.mk.injEq, true_and]
    rw [List.foldl_cons, Nat.one_mul, foldl_mul_eq ds d, Int.natCast_mul, Int.mul_comm]

theorem MemRefType.strides_eq (t : MemRefType) : t.strides = rowMajor t.shape := by
  simp [MemRefType.strides, strides_foldr]

/-- The linear position of integer indices: `Σ nₖ · strideₖ`, as the footprint computes it. -/
def sumFrom (a : Int) (ns : List Int) (strides : List Int) : Int :=
  (ns.zip strides).foldl (fun q (n, stv) => q + n * stv) a

theorem sumFrom_cons (a n : Int) (ns : List Int) (stv : Int) (sts : List Int) :
    sumFrom a (n :: ns) (stv :: sts) = sumFrom (a + n * stv) ns sts := rfl

theorem sumFrom_add (a : Int) (ns sts : List Int) : sumFrom a ns sts = a + sumFrom 0 ns sts := by
  induction ns generalizing a sts with
  | nil => simp [sumFrom]
  | cons n ns ih =>
    cases sts with
    | nil => simp [sumFrom]
    | cons stv sts =>
      rw [sumFrom_cons, sumFrom_cons, ih, ih (0 + n * stv)]; omega

/-- **What `linearPos` computes**: each index an integer within its dimension, and the sum. -/
theorem linearPos_spec {α : Type} {toInt : α → Option Int} :
    ∀ (shape : List Nat) (strides : List Int) (idx : List α) (a q : Int),
      idx.length = shape.length → strides.length = shape.length →
      (idx.zip (shape.zip strides)).foldlM (fun q (i, d, stv) =>
        match toInt i with
        | none => .error "an index is not a known integer"
        | some n =>
          if n < 0 || n ≥ (d : Int) then .error s!"index {n} is outside a dimension of size {d}"
          else .ok (q + n * stv)) a = (.ok q : Except String Int) →
      ∃ ns, idx.mapM toInt = some ns ∧ (∀ p ∈ ns.zip shape, 0 ≤ p.1 ∧ p.1 < p.2) ∧
        q = sumFrom a ns strides
  | [], [], [], a, q, _, _, h => by
    simp only [List.zip_nil_left, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    exact ⟨[], rfl, by simp, by simp [sumFrom, h]⟩
  | d :: shape, stv :: strides, i :: idx, a, q, hl, hs, h => by
    simp only [List.zip_cons_cons, List.foldlM_cons] at h
    cases hi : toInt i with
    | none => simp [hi, bind, Except.bind] at h
    | some n =>
      simp only [hi] at h
      split at h
      · simp [bind, Except.bind] at h
      · next hr =>
        simp only [bind, Except.bind] at h
        simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Int.not_lt, Int.not_le] at hr
        obtain ⟨ns, hns, hin, hq⟩ := linearPos_spec shape strides idx (a + n * stv) q
          (by simpa using hl) (by simpa using hs) h
        refine ⟨n :: ns, by simp [List.mapM_cons, hi, hns], ?_, by rw [sumFrom_cons]; exact hq⟩
        intro p hp
        simp only [List.zip_cons_cons, List.mem_cons] at hp
        rcases hp with rfl | hp
        · exact ⟨hr.1, hr.2⟩
        · exact hin p hp
  | [], _ :: _, _, _, _, _, hs, _ => by simp at hs
  | _ :: _, [], _, _, _, _, hs, _ => by simp at hs
  | [], _, _ :: _, _, _, hl, _, _ => by simp at hl
  | _ :: _, _, [], _, _, hl, _, _ => by simp at hl

theorem rowMajor_length (shape : List Nat) : (rowMajor shape).length = shape.length := by
  induction shape with
  | nil => rfl
  | cons d ds ih => simp [rowMajor, ih]

/-- **A place within every dimension lies in the buffer**: with row-major strides, the sum is in
`[0, Π shape)`. -/
theorem rowMajor_bound : ∀ (shape : List Nat) (ns : List Int),
    ns.length = shape.length → (∀ p ∈ ns.zip shape, 0 ≤ p.1 ∧ p.1 < p.2) →
    0 ≤ sumFrom 0 ns (rowMajor shape) ∧ sumFrom 0 ns (rowMajor shape) < (shape.foldl (· * ·) 1 : Nat)
  | [], [], _, _ => by simp [sumFrom]
  | d :: ds, n :: ns, hl, hin => by
    have hn := hin (n, d) (by simp)
    have ih := rowMajor_bound ds ns (by simpa using hl) (fun p hp => hin p (by simp [hp]))
    rw [rowMajor, sumFrom_cons, sumFrom_add, List.foldl_cons]
    simp only [Int.zero_add, Nat.one_mul]
    rw [foldl_mul_eq ds d]
    push_cast
    have hP : 0 ≤ ((ds.foldl (· * ·) 1 : Nat) : Int) := Int.natCast_nonneg _
    generalize ((ds.foldl (· * ·) 1 : Nat) : Int) = P at ih hP ⊢
    generalize sumFrom 0 ns (rowMajor ds) = r at ih ⊢
    simp only at hn
    have a : 0 ≤ n * P := Int.mul_nonneg hn.1 hP
    have b : (n + 1) * P ≤ (d : Int) * P := Int.mul_le_mul_of_nonneg_right (by omega) hP
    rw [Int.add_mul, Int.one_mul] at b
    constructor
    · omega
    · omega
  | [], _ :: _, hl, _ => by simp at hl
  | _ :: _, [], hl, _ => by simp at hl

/-! ### One op -/

/-- How one op ran on two states (`st`, `st'`): with the same fault; or with the same values and
deallocations, memory unchanged where `W` (what its footprint writes) does not hold, and the same
where it does. -/
def StepOk (W : Loc → Prop) (st st' : ExecSt) : Except String ExecSt → Except String ExecSt → Prop
  | .error e, .error e' => e = e'
  | .ok t, .ok t' => t.vals = t'.vals ∧ t.freed = t'.freed ∧
      (∀ x, ¬ W x → t.mem[x]? = st.mem[x]? ∧ t'.mem[x]? = st'.mem[x]?) ∧
      (∀ x, W x → t.mem[x]? = t'.mem[x]?)
  | _, _ => False

/-- The place of a `memref.load` / `memref.store` depends on the inputs and deallocations only. -/
theorem execPlace_congr (ip : IProgram) (what unknown : String) {st st' : ExecSt} (ins : Array Val)
    (bufAt first : Nat) (hfr : st.freed = st'.freed) :
    ip.execPlace what unknown st ins bufAt first = ip.execPlace what unknown st' ins bufAt first := by
  simp [IProgram.execPlace, hfr]

/-- **A `memref.load`** writes no memory, and reads only the place it addresses. -/
theorem execLoad_step (ip : IProgram) {st st' : ExecSt} (inner : OperationPtr) (ins : Array Val)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (R : Loc → Prop)
    (hplace : ∀ bq, ip.execPlace "memref.load" "memref.load of an unknown buffer" st ins 0 1 = .ok bq → R bq)
    (hm : ∀ x, R x → st.mem[x]? = st'.mem[x]?) :
    StepOk (fun _ => False) st st' (ip.execLoad st inner ins) (ip.execLoad st' inner ins) := by
  unfold IProgram.execLoad
  rw [← execPlace_congr ip _ _ ins 0 1 hfr]
  cases hp : ip.execPlace "memref.load" "memref.load of an unknown buffer" st ins 0 1 with
  | error e => simp [StepOk, bind, Except.bind]
  | ok bq =>
    obtain ⟨b, q⟩ := bq
    simp only [bind, Except.bind, pure, Except.pure, StepOk]
    refine ⟨by rw [hv, hm _ (hplace _ hp)], hfr, fun _ _ => by simp, fun _ h => h.elim⟩

/-! ### Operands -/

/-- The operand values of an op without tokens are its operands, each looked up. -/
theorem execIns_ok {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {vals : Std.HashMap ValuePtr Val} {inner : OperationPtr} {ins : Array Val}
    (hnt : ∀ o ∈ (inner.getOperands! ctx).toList, Air.isAsyncToken (o.getType! ctx).val = false)
    (h : ip.execIns ctx v s vals inner = .ok ins) :
    (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s vals) = some ins.toList := by
  unfold IProgram.execIns at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  have hf : ((inner.getOperands! ctx).toList.filter fun o => !Air.isAsyncToken (o.getType! ctx).val) =
      (inner.getOperands! ctx).toList := List.filter_eq_self.mpr fun o ho => by simp [hnt o ho]
  rw [hf] at h
  generalize (inner.getOperands! ctx).toList = ops at h ⊢
  split at h
  · simp at h
  · next l hl =>
    simp only [Except.ok.injEq] at h
    subst h
    simp only [List.toList_toArray]
    induction ops generalizing l with
    | nil => simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hl; subst hl; rfl
    | cons o os ih =>
      simp only [List.mapM_cons, bind, Except.bind] at hl
      split at hl
      · simp at hl
      · next x hx =>
        split at hl
        · simp at hl
        · next xs hxs =>
          simp only [pure, Except.pure, Except.ok.injEq] at hl
          subst hl
          have hlook : ip.lookupVal v s vals o = some x := by
            unfold IProgram.lookupVal
            unfold IProgram.readIn at hx
            split at hx
            · next y hy => simp only [Except.ok.injEq] at hx; subst hx; simp [hy]
            · next hy =>
              split at hx
              · next h' hh' =>
                split at hx
                · next y hy' => simp only [Except.ok.injEq] at hx; subst hx; simp [hy, hh', hy']
                · simp at hx
              · simp at hx
          simp [List.mapM_cons, hlook, ih xs hxs]

/-- Values known before running are the values at run time, so are the integers read from them. -/
theorem mapM_static {f g : ValuePtr → Option Val} (hfg : ∀ o x, f o = some x → g o = some x) :
    ∀ (l : List ValuePtr) (ns : List Int), l.mapM (fun o => f o >>= Val.toInt?) = some ns →
      ∃ xs, l.mapM g = some xs ∧ xs.mapM Val.toInt? = some ns
  | [], ns, h => by
    simp only [List.mapM_nil, pure, Option.some.injEq] at h; subst h; exact ⟨[], rfl, rfl⟩
  | o :: l, ns, h => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨n, ⟨x, hx, hn⟩, ns₁, hl, rfl⟩ := h
    obtain ⟨xs, hxs, hns⟩ := mapM_static hfg l ns₁ hl
    refine ⟨x :: xs, ?_, ?_⟩
    · simp [List.mapM_cons, hfg o x hx, hxs]
    · simp [List.mapM_cons, hn, hns]

theorem mapM_static_eq {f g : ValuePtr → Option Val} (hfg : ∀ o x, f o = some x → g o = some x)
    (l : List ValuePtr) (ns' : List Int) (xs : List Val) (ns : List Int)
    (h1 : l.mapM (fun o => f o >>= Val.toInt?) = some ns') (h2 : l.mapM g = some xs)
    (h3 : xs.mapM Val.toInt? = some ns) : ns' = ns := by
  obtain ⟨xs', hxs', hns'⟩ := mapM_static hfg l ns' h1
  rw [h2, Option.some.injEq] at hxs'
  subst hxs'
  rw [h3, Option.some.injEq] at hns'
  exact hns'.symm

theorem mapM_option_length {α β : Type} {f : α → Option β} :
    ∀ {l : List α} {ys : List β}, l.mapM f = some ys → ys.length = l.length
  | [], ys, h => by simp only [List.mapM_nil, pure, Option.some.injEq] at h; subst h; rfl
  | a :: l, ys, h => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨y, _, ys', hl, rfl⟩ := h
    simp [mapM_option_length hl]

/-- What a place `fpIndex` gives is made of. -/
theorem fpIndex_some {ip : IProgram} {v : Nat} {fs : FpSt} {b : Nat} {idx : List ValuePtr} {q : Int}
    (h : ip.fpIndex v fs b idx = some q) :
    ∃ ns, idx.mapM (fun i => ip.fpValOf v fs i >>= Val.toInt?) = some ns ∧
      q = sumFrom 0 ns ip.buffers[b]!.type.strides := by
  unfold IProgram.fpIndex at h
  simp only at h
  split at h
  · simp at h
  · split at h
    · next ns hm =>
      simp only [Option.some.injEq] at h
      exact ⟨ns, hm, h.symm⟩
    · simp at h

/-- What a place `execPlace` gives is made of. -/
theorem execPlace_ok {ip : IProgram} {what unknown : String} {st : ExecSt} {ins : Array Val}
    {bufAt first b : Nat} {q : Int}
    (h : ip.execPlace what unknown st ins bufAt first = .ok (b, q)) :
    (ins[bufAt]? >>= bufOfVal) = some b ∧
      (ins.extract first ins.size).toList.length = ip.buffers[b]!.type.shape.length ∧
      linearPos Val.toInt? ip.buffers[b]!.type.shape ip.buffers[b]!.type.strides
        (ins.extract first ins.size).toList = .ok q := by
  unfold IProgram.execPlace at h
  split at h
  · simp at h
  · next b' hb =>
    split at h
    · simp at h
    · simp only at h
      split at h
      · simp at h
      · next hl =>
        split at h
        · simp at h
        · next q' hq =>
          simp only [Except.ok.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hl
          exact ⟨hb, hl, hq⟩

/-- **The place a `memref.load` reads is one its footprint reads**: the place known before
running, or anywhere in the buffer, which contains it. -/
theorem load_place_declared {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {st : ExecSt}
    {inner : OperationPtr} {ins : Array Val} {b : Nat} {q : Int}
    (hk : opKind ctx bpos inner = .load)
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execPlace "memref.load" "memref.load of an unknown buffer" st ins 0 1 = .ok (b, q)) :
    ∃ a ∈ (ip.opFootprint ctx v bpos fs inner).2,
      a.kind = .read ∧ a.buf = b ∧ Chan.inRanges a.ranges q = true := by
  obtain ⟨hb, hlen, hq⟩ := execPlace_ok hp
  -- The operands: the buffer, then the indices.
  generalize hO : (inner.getOperands! ctx) = operands at hops ⊢
  obtain ⟨x0, hx0⟩ : ∃ x0, ins[0]? = some x0 := by
    cases h0 : ins[0]? with
    | none => simp [h0] at hb
    | some x0 => exact ⟨x0, rfl⟩
  have hbx : x0 = .buf b := by
    rw [hx0] at hb
    cases x0 <;> simp [bind, Option.bind, bufOfVal] at hb
    subst hb; rfl
  have hinsL : ins.toList = x0 :: ins.toList.drop 1 := by
    cases hl : ins.toList with
    | nil =>
      have : ins[0]? = none := by rw [← Array.getElem?_toList, hl]; rfl
      rw [hx0] at this; simp at this
    | cons y ys =>
      have : ins[0]? = some y := by rw [← Array.getElem?_toList, hl]; rfl
      rw [hx0] at this; simp only [Option.some.injEq] at this; subst this; rfl
  cases hol : operands.toList with
  | nil => rw [hol, hinsL] at hops; simp at hops
  | cons o0 rest =>
    rw [hol, hinsL] at hops
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq, List.cons.injEq] at hops
    obtain ⟨y0, hy0, ys, hrest, rfl, hys⟩ := hops
    rw [hbx] at hy0
    have hfb := hbufC o0 b hy0
    have hop0 : operands[0]? = some o0 := by simp [← Array.getElem?_toList, hol]
    have dropE : ∀ {α : Type} (a : Array α), (a.extract 1 a.size).toList = a.toList.drop 1 := by
      intro α a
      rw [Array.toList_extract, List.extract_eq_drop_take, List.take_of_length_le (by simp)]
    have hrestE : (operands.extract 1 operands.size).toList = rest := by rw [dropE, hol]; rfl
    have hinsE : (ins.extract 1 ins.size).toList = ys := by rw [dropE]; exact hys.symm
    -- The footprint of this load.
    have hfp : (ip.opFootprint ctx v bpos fs inner).2 =
        ip.fpRead b (ip.fpIndex v fs b rest) := by
      simp only [IProgram.opFootprint, hk, hO, hop0, bind, Option.bind_some, hfb, hrestE]
    rw [hfp]
    rw [hinsE] at hlen hq
    obtain ⟨ns, hns, hin, hqs⟩ := linearPos_spec _ _ ys 0 q hlen
      (by rw [MemRefType.strides_eq, rowMajor_length]) hq
    cases hix : ip.fpIndex v fs b rest with
    | some q' =>
      -- Known before running: the same place.
      have hq' : q' = q := by
        obtain ⟨ns', hm, hq'⟩ := fpIndex_some hix
        rw [hq', hqs, mapM_static_eq hval rest ns' ys ns hm hrest hns]
      subst hq'
      exact ⟨⟨b, .read, [(q', q' + 1)]⟩, by simp [IProgram.fpRead], rfl, rfl,
        by simp [Chan.inRanges]; omega⟩
    | none =>
      -- Not known: anywhere in the buffer.
      have hbound := rowMajor_bound ip.buffers[b]!.type.shape ns
        (by rw [← hlen]; exact mapM_option_length hns) hin
      rw [← MemRefType.strides_eq] at hbound
      rw [← hqs] at hbound
      refine ⟨⟨b, .read, ip.wholeOf b⟩, by simp [IProgram.fpRead], rfl, rfl, ?_⟩
      simp only [IProgram.wholeOf, MemRefType.numel, Chan.inRanges, List.any_cons, List.any_nil,
        Bool.or_false, Bool.and_eq_true, decide_eq_true_eq]
      exact hbound

theorem mapM_option_drop {α β : Type} {f : α → Option β} :
    ∀ (k : Nat) {l : List α} {ys : List β}, l.mapM f = some ys → (l.drop k).mapM f = some (ys.drop k)
  | 0, _, _, h => h
  | _ + 1, [], ys, h => by simp only [List.mapM_nil, pure, Option.some.injEq] at h; subst h; rfl
  | k + 1, a :: l, ys, h => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨y, _, ys', hl, rfl⟩ := h
    exact mapM_option_drop k hl

theorem mapM_option_getElem? {α β : Type} {f : α → Option β} :
    ∀ (k : Nat) {l : List α} {ys : List β} {y : β}, l.mapM f = some ys → ys[k]? = some y →
      ∃ a, l[k]? = some a ∧ f a = some y
  | _, [], ys, y, h, hy => by
    simp only [List.mapM_nil, pure, Option.some.injEq] at h; subst h; simp at hy
  | k, a :: l, ys, y, h, hy => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨y0, hy0, ys', hl, rfl⟩ := h
    cases k with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hy; subst hy; exact ⟨a, rfl, hy0⟩
    | succ k => simpa using mapM_option_getElem? k hl (by simpa using hy)

theorem extract_toList {α : Type} (a : Array α) (k : Nat) :
    (a.extract k a.size).toList = a.toList.drop k := by
  rw [Array.toList_extract, List.extract_eq_drop_take, List.take_of_length_le (by simp)]

/-- **A place `execPlace` gives is known before running as far as it can be**: its buffer as the
operand's, its position as `fpIndex` gives it if that is known, and in the buffer anyway. -/
theorem place_static {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState} {fs : FpSt}
    {st : ExecSt} {inner : OperationPtr} {ins : Array Val} {what unknown : String}
    {bufAt first b : Nat} {q : Int}
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execPlace what unknown st ins bufAt first = .ok (b, q)) :
    (∃ o, (inner.getOperands! ctx)[bufAt]? = some o ∧ ip.fpBufOf v fs o = some b) ∧
      (∀ q', ip.fpIndex v fs b ((inner.getOperands! ctx).extract first (inner.getOperands! ctx).size).toList
        = some q' → q' = q) ∧
      0 ≤ q ∧ q < (ip.buffers[b]!.type.numel : Int) := by
  obtain ⟨hb, hlen, hq⟩ := execPlace_ok hp
  obtain ⟨x0, hx0⟩ : ∃ x0, ins[bufAt]? = some x0 := by
    cases h0 : ins[bufAt]? with
    | none => simp [h0] at hb
    | some x0 => exact ⟨x0, rfl⟩
  have hbx : x0 = .buf b := by
    rw [hx0] at hb
    cases x0 <;> simp [bind, Option.bind, bufOfVal] at hb
    subst hb; rfl
  rw [extract_toList] at hlen hq
  have hrest := mapM_option_drop first hops
  obtain ⟨ns, hns, hin, hqs⟩ := linearPos_spec _ _ _ 0 q hlen
    (by rw [MemRefType.strides_eq, rowMajor_length]) hq
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨o, ho, hlo⟩ := mapM_option_getElem? bufAt hops (by rw [Array.getElem?_toList, hx0])
    rw [hbx] at hlo
    exact ⟨o, by rw [← Array.getElem?_toList]; exact ho, hbufC o b hlo⟩
  · intro q' hix
    obtain ⟨ns', hm, hq'⟩ := fpIndex_some hix
    rw [extract_toList] at hm
    rw [hq', hqs, mapM_static_eq hval _ ns' _ ns hm hrest hns]
  · have hbound := rowMajor_bound ip.buffers[b]!.type.shape ns
      (by rw [← hlen]; exact mapM_option_length hns) hin
    rw [← MemRefType.strides_eq, ← hqs] at hbound
    simpa [MemRefType.numel] using hbound

/-- A footprint list says it touches `x` this way. -/
def FDoes (acc : List RAcc) (k : AccessKind) (x : Loc) : Prop :=
  ∃ a ∈ acc, a.kind = k ∧ a.buf = x.1 ∧ Chan.inRanges a.ranges x.2 = true

theorem fdoes_whole {ip : IProgram} {b : Nat} {q : Int} {acc : List RAcc} {k : AccessKind}
    (hm : (⟨b, k, ip.wholeOf b⟩ : RAcc) ∈ acc) (h0 : 0 ≤ q) (h1 : q < (ip.buffers[b]!.type.numel : Int)) :
    FDoes acc k (b, q) :=
  ⟨_, hm, rfl, rfl, by simp [IProgram.wholeOf, Chan.inRanges]; omega⟩

/-- **What a `memref.store` is said to write**: the place it writes, and, where that place is
not known before running, the whole buffer, which it is said to read as well. -/
theorem store_declared {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {st : ExecSt}
    {inner : OperationPtr} {ins : Array Val} {b : Nat} {q : Int}
    (hk : opKind ctx bpos inner = .store)
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execPlace "memref.store" "memref.store to an unknown buffer" st ins 1 2 = .ok (b, q)) :
    FDoes (ip.opFootprint ctx v bpos fs inner).2 .write (b, q) ∧
      ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .write x →
        x = (b, q) ∨ FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x := by
  obtain ⟨⟨o, ho, hfb⟩, hidx, h0, h1⟩ := place_static hops hval hbufC hp
  have hfp : (ip.opFootprint ctx v bpos fs inner).2 = ip.fpWrite b
      (ip.fpIndex v fs b ((inner.getOperands! ctx).extract 2 (inner.getOperands! ctx).size).toList) := by
    simp only [IProgram.opFootprint, hk, ho, bind, Option.bind_some, hfb]
  rw [hfp]
  cases hix : ip.fpIndex v fs b ((inner.getOperands! ctx).extract 2 (inner.getOperands! ctx).size).toList with
  | some q' =>
    have := hidx q' hix
    subst this
    refine ⟨⟨⟨b, .write, [(q', q' + 1)]⟩, by simp [IProgram.fpWrite], rfl, rfl,
      by simp [Chan.inRanges]; omega⟩, ?_⟩
    rintro ⟨x1, x2⟩ ⟨a, ha, hk', hb', hr⟩
    simp only [IProgram.fpWrite, List.mem_singleton] at ha
    subst ha
    simp only at hb' hr
    simp [Chan.inRanges] at hr
    left; simp only [Prod.mk.injEq]; exact ⟨hb'.symm, by omega⟩
  | none =>
    refine ⟨fdoes_whole (k := .write) (by simp [IProgram.fpWrite]) h0 h1, ?_⟩
    rintro ⟨x1, x2⟩ ⟨a, ha, hk', hb', hr⟩
    simp only [IProgram.fpWrite, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · right; exact ⟨⟨b, .read, ip.wholeOf b⟩, by simp [IProgram.fpWrite], rfl, hb', hr⟩
    · simp at hk'

/-- **A `memref.store`** writes its value at its place, and nothing else. -/
theorem execStore_step (ip : IProgram) {st st' : ExecSt} (ins : Array Val)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W R : Loc → Prop)
    (hdecl : ∀ bq, ip.execPlace "memref.store" "memref.store to an unknown buffer" st ins 1 2 = .ok bq →
      W bq ∧ ∀ x, W x → x = bq ∨ R x)
    (hm : ∀ x, R x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (ip.execStore st ins) (ip.execStore st' ins) := by
  unfold IProgram.execStore
  rw [← execPlace_congr ip _ _ ins 1 2 hfr]
  cases hp : ip.execPlace "memref.store" "memref.store to an unknown buffer" st ins 1 2 with
  | error e => simp [StepOk, bind, Except.bind]
  | ok bq =>
    obtain ⟨hw, hwr⟩ := hdecl bq hp
    simp only [bind, Except.bind, pure, Except.pure, StepOk]
    refine ⟨hv, hfr, fun x hx => ?_, fun x hx => ?_⟩
    · have hne : (bq == x) = false := by
        simp only [beq_eq_false_iff_ne]; rintro rfl; exact hx hw
      simp [Std.HashMap.getElem?_insert, hne]
    · by_cases hxe : x = bq
      · subst hxe; simp
      · have hne : (bq == x) = false := by simp only [beq_eq_false_iff_ne]; exact Ne.symm hxe
        rcases hwr x hx with h | h
        · exact absurd h hxe
        · simp [Std.HashMap.getElem?_insert, hne, hm x h]

/-! ### `affine.load`, `affine.store` -/

theorem mapM_some_self {α : Type} : ∀ (l : List α), l.mapM (some : α → Option α) = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons, mapM_some_self l]

theorem execAffinePlace_ok {ctx : IRContext OpCode} {ip : IProgram} {what : String} {st : ExecSt}
    {inner : OperationPtr} {ins : Array Val} {bufAt first b : Nat} {q : Int}
    (h : ip.execAffinePlace ctx what st inner ins bufAt first = .ok (b, q)) :
    (ins[bufAt]? >>= bufOfVal) = some b ∧
      ∃ ns idx, (ins.extract first ins.size).toList.mapM Val.toInt? = some ns ∧
        affineIndices ctx inner ns = .ok idx ∧ idx.length = ip.buffers[b]!.type.shape.length ∧
        linearPos some ip.buffers[b]!.type.shape ip.buffers[b]!.type.strides idx = .ok q := by
  unfold IProgram.execAffinePlace at h
  split at h
  · simp at h
  · next b' hb =>
    split at h
    · simp at h
    · split at h
      · simp at h
      · next ns hns =>
        split at h
        · simp at h
        · next idx hidx =>
          simp only at h
          split at h
          · simp at h
          · next hl =>
            split at h
            · simp at h
            · next q' hq =>
              simp only [Except.ok.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, rfl⟩ := h
              simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hl
              exact ⟨hb, ns, idx, hns, hidx, hl, hq⟩

theorem affine_place_static {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {fs : FpSt} {st : ExecSt} {inner : OperationPtr} {ins : Array Val} {what : String}
    {bufAt first b : Nat} {q : Int}
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execAffinePlace ctx what st inner ins bufAt first = .ok (b, q)) :
    (∃ o, (inner.getOperands! ctx)[bufAt]? = some o ∧ ip.fpBufOf v fs o = some b) ∧
      (∀ q', ip.fpAffineIndex ctx v fs inner b first = some q' → q' = q) ∧
      0 ≤ q ∧ q < (ip.buffers[b]!.type.numel : Int) := by
  obtain ⟨hb, ns, idx, hns, hidx, hlen, hq⟩ := execAffinePlace_ok hp
  obtain ⟨x0, hx0⟩ : ∃ x0, ins[bufAt]? = some x0 := by
    cases h0 : ins[bufAt]? with
    | none => simp [h0] at hb
    | some x0 => exact ⟨x0, rfl⟩
  have hbx : x0 = .buf b := by
    rw [hx0] at hb
    cases x0 <;> simp [bind, Option.bind, bufOfVal] at hb
    subst hb; rfl
  rw [extract_toList] at hns
  have hrest := mapM_option_drop first hops
  obtain ⟨ns₂, hns₂, hin, hqs⟩ := linearPos_spec (toInt := some) ip.buffers[b]!.type.shape
    ip.buffers[b]!.type.strides idx 0 q hlen
    (by rw [MemRefType.strides_eq, rowMajor_length]) (by unfold linearPos at hq; exact hq)
  rw [mapM_some_self, Option.some.injEq] at hns₂
  subst hns₂
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨o, ho, hlo⟩ := mapM_option_getElem? bufAt hops (by rw [Array.getElem?_toList, hx0])
    rw [hbx] at hlo
    exact ⟨o, by rw [← Array.getElem?_toList]; exact ho, hbufC o b hlo⟩
  · intro q' hix
    unfold IProgram.fpAffineIndex at hix
    simp only at hix
    split at hix
    · simp at hix
    · next ns' hm =>
      rw [extract_toList] at hm
      have := mapM_static_eq hval _ ns' _ ns hm hrest hns
      subst this
      rw [hidx] at hix
      simp only at hix
      split at hix
      · simp at hix
      · simp only [Option.some.injEq] at hix
        rw [← hix, hqs]; rfl
  · have hbound := rowMajor_bound ip.buffers[b]!.type.shape idx hlen hin
    rw [← MemRefType.strides_eq, ← hqs] at hbound
    simpa [MemRefType.numel] using hbound

theorem execAffinePlace_congr (ctx : IRContext OpCode) (ip : IProgram) (what : String)
    {st st' : ExecSt} (inner : OperationPtr) (ins : Array Val) (bufAt first : Nat)
    (hfr : st.freed = st'.freed) :
    ip.execAffinePlace ctx what st inner ins bufAt first =
      ip.execAffinePlace ctx what st' inner ins bufAt first := by
  simp [IProgram.execAffinePlace, hfr]

theorem execAffineLoad_step (ctx : IRContext OpCode) (ip : IProgram) {st st' : ExecSt}
    (inner : OperationPtr) (ins : Array Val) (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (R : Loc → Prop)
    (hplace : ∀ bq, ip.execAffinePlace ctx "affine.load" st inner ins 0 1 = .ok bq → R bq)
    (hm : ∀ x, R x → st.mem[x]? = st'.mem[x]?) :
    StepOk (fun _ => False) st st' (ip.execAffineLoad ctx st inner ins)
      (ip.execAffineLoad ctx st' inner ins) := by
  unfold IProgram.execAffineLoad
  rw [← execAffinePlace_congr ctx ip _ inner ins 0 1 hfr]
  cases hp : ip.execAffinePlace ctx "affine.load" st inner ins 0 1 with
  | error e => simp [StepOk, bind, Except.bind]
  | ok bq =>
    simp only [bind, Except.bind, pure, Except.pure, StepOk]
    refine ⟨by rw [hv, hm _ (hplace _ hp)], hfr, fun _ _ => by simp, fun _ h => h.elim⟩

theorem execAffineStore_step (ctx : IRContext OpCode) (ip : IProgram) {st st' : ExecSt}
    (inner : OperationPtr) (ins : Array Val) (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (W R : Loc → Prop)
    (hdecl : ∀ bq, ip.execAffinePlace ctx "affine.store" st inner ins 1 2 = .ok bq →
      W bq ∧ ∀ x, W x → x = bq ∨ R x)
    (hm : ∀ x, R x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (ip.execAffineStore ctx st inner ins) (ip.execAffineStore ctx st' inner ins) := by
  unfold IProgram.execAffineStore
  rw [← execAffinePlace_congr ctx ip _ inner ins 1 2 hfr]
  cases hp : ip.execAffinePlace ctx "affine.store" st inner ins 1 2 with
  | error e => simp [StepOk, bind, Except.bind]
  | ok bq =>
    obtain ⟨hw, hwr⟩ := hdecl bq hp
    simp only [bind, Except.bind, pure, Except.pure, StepOk]
    refine ⟨hv, hfr, fun x hx => ?_, fun x hx => ?_⟩
    · have hne : (bq == x) = false := by
        simp only [beq_eq_false_iff_ne]; rintro rfl; exact hx hw
      simp [Std.HashMap.getElem?_insert, hne]
    · by_cases hxe : x = bq
      · subst hxe; simp
      · have hne : (bq == x) = false := by simp only [beq_eq_false_iff_ne]; exact Ne.symm hxe
        rcases hwr x hx with h | h
        · exact absurd h hxe
        · simp [Std.HashMap.getElem?_insert, hne, hm x h]

theorem affine_load_declared {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {st : ExecSt}
    {inner : OperationPtr} {ins : Array Val} {b : Nat} {q : Int}
    (hk : opKind ctx bpos inner = .affineLoad)
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execAffinePlace ctx "affine.load" st inner ins 0 1 = .ok (b, q)) :
    FDoes (ip.opFootprint ctx v bpos fs inner).2 .read (b, q) := by
  obtain ⟨⟨o, ho, hfb⟩, hidx, h0, h1⟩ := affine_place_static hops hval hbufC hp
  have hfp : (ip.opFootprint ctx v bpos fs inner).2 = ip.fpRead b (ip.fpAffineIndex ctx v fs inner b 1) := by
    simp only [IProgram.opFootprint, hk, ho, bind, Option.bind_some, hfb]
  rw [hfp]
  cases hix : ip.fpAffineIndex ctx v fs inner b 1 with
  | some q' =>
    have := hidx q' hix
    subst this
    exact ⟨⟨b, .read, [(q', q' + 1)]⟩, by simp [IProgram.fpRead], rfl, rfl, by simp [Chan.inRanges]; omega⟩
  | none => exact fdoes_whole (by simp [IProgram.fpRead]) h0 h1

theorem affine_store_declared {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s : MState}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {st : ExecSt}
    {inner : OperationPtr} {ins : Array Val} {b : Nat} {q : Int}
    (hk : opKind ctx bpos inner = .affineStore)
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b)
    (hp : ip.execAffinePlace ctx "affine.store" st inner ins 1 2 = .ok (b, q)) :
    FDoes (ip.opFootprint ctx v bpos fs inner).2 .write (b, q) ∧
      ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .write x →
        x = (b, q) ∨ FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x := by
  obtain ⟨⟨o, ho, hfb⟩, hidx, h0, h1⟩ := affine_place_static hops hval hbufC hp
  have hfp : (ip.opFootprint ctx v bpos fs inner).2 = ip.fpWrite b (ip.fpAffineIndex ctx v fs inner b 2) := by
    simp only [IProgram.opFootprint, hk, ho, bind, Option.bind_some, hfb]
  rw [hfp]
  cases hix : ip.fpAffineIndex ctx v fs inner b 2 with
  | some q' =>
    have := hidx q' hix
    subst this
    refine ⟨⟨⟨b, .write, [(q', q' + 1)]⟩, by simp [IProgram.fpWrite], rfl, rfl,
      by simp [Chan.inRanges]; omega⟩, ?_⟩
    rintro ⟨x1, x2⟩ ⟨a, ha, hk', hb', hr⟩
    simp only [IProgram.fpWrite, List.mem_singleton] at ha
    subst ha
    simp only at hb' hr
    simp [Chan.inRanges] at hr
    left; simp only [Prod.mk.injEq]; exact ⟨hb'.symm, by omega⟩
  | none =>
    refine ⟨fdoes_whole (k := .write) (by simp [IProgram.fpWrite]) h0 h1, ?_⟩
    rintro ⟨x1, x2⟩ ⟨a, ha, hk', hb', hr⟩
    simp only [IProgram.fpWrite, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · right; exact ⟨⟨b, .read, ip.wholeOf b⟩, by simp [IProgram.fpWrite], rfl, hb', hr⟩
    · simp at hk'

/-! ### Ops that write no memory -/

theorem alloc_step (ip : IProgram) (v : Nat) {st st' : ExecSt} (inner : OperationPtr)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W : Loc → Prop)
    (hW : ∀ x, W x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (.ok (ip.execAlloc v st inner)) (.ok (ip.execAlloc v st' inner)) := by
  unfold IProgram.execAlloc
  split <;> exact ⟨by simp [hv], by simp [hfr], fun _ _ => ⟨rfl, rfl⟩, hW⟩

theorem view_step {st st' : ExecSt} (inner : OperationPtr) (ins : Array Val)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W : Loc → Prop)
    (hW : ∀ x, W x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (.ok (execView st inner ins)) (.ok (execView st' inner ins)) := by
  unfold execView
  split <;> exact ⟨by simp [hv], by simp [hfr], fun _ _ => ⟨rfl, rfl⟩, hW⟩

theorem dealloc_step (ip : IProgram) {s s' : MState} (hlen : s.lenient = s'.lenient) {st st' : ExecSt}
    (ins : Array Val) (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W : Loc → Prop)
    (hW : ∀ x, W x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (ip.execDealloc s st ins) (ip.execDealloc s' st' ins) := by
  unfold IProgram.execDealloc
  simp only [hfr, hlen]
  split
  · simp [StepOk]
  · split
    · simp [StepOk]
    · exact ⟨hv, rfl, fun _ _ => ⟨rfl, rfl⟩, hW⟩

theorem arith_step (ctx : IRContext OpCode) {st st' : ExecSt} (inner : OperationPtr) (ins : Array Val)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W : Loc → Prop)
    (hW : ∀ x, W x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (execArith ctx st inner ins) (execArith ctx st' inner ins) := by
  unfold execArith
  simp only [hv]
  split
  · split
    · exact ⟨rfl, hfr, fun _ _ => ⟨rfl, rfl⟩, hW⟩
    · split
      · simp [StepOk]
      · exact ⟨rfl, hfr, fun _ _ => ⟨rfl, rfl⟩, hW⟩
  · exact ⟨rfl, hfr, fun _ _ => ⟨rfl, rfl⟩, hW⟩

theorem affineApply_step (ctx : IRContext OpCode) {st st' : ExecSt} (inner : OperationPtr)
    (ins : Array Val) (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed) (W : Loc → Prop)
    (hW : ∀ x, W x → st.mem[x]? = st'.mem[x]?) :
    StepOk W st st' (execAffineApply ctx st inner ins) (execAffineApply ctx st' inner ins) := by
  unfold execAffineApply
  simp only [hv]
  split
  · simp [StepOk]
  · split
    · split
      · exact ⟨rfl, hfr, fun _ _ => ⟨rfl, rfl⟩, hW⟩
      · simp [StepOk]
      · simp [StepOk]
    · exact ⟨rfl, hfr, fun _ _ => ⟨rfl, rfl⟩, hW⟩

/-! ### Writes of lists of places -/

theorem insertPairs_off (l : List ((Nat × Int) × Val)) (m : Std.HashMap (Nat × Int) Val) (y : Loc)
    (h : ∀ e ∈ l, e.1 ≠ y) : (insertPairs m l)[y]? = m[y]? := by
  unfold insertPairs
  induction l generalizing m with
  | nil => rfl
  | cons e l ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun e' he' => h e' (List.mem_cons_of_mem _ he'))]
    have : (e.1 == y) = false := by
      simp only [beq_eq_false_iff_ne]; exact h e (List.mem_cons_self ..)
    simp [Std.HashMap.getElem?_insert, this]

theorem insertPairs_on (l : List ((Nat × Int) × Val)) (m m' : Std.HashMap (Nat × Int) Val) (y : Loc)
    (h : ∃ e ∈ l, e.1 = y) : (insertPairs m l)[y]? = (insertPairs m' l)[y]? := by
  unfold insertPairs
  induction l generalizing m m' with
  | nil => obtain ⟨e, he, _⟩ := h; simp at he
  | cons e l ih =>
    simp only [List.foldl_cons]
    by_cases ht : ∃ e' ∈ l, e'.1 = y
    · exact ih _ _ ht
    · have hoff : ∀ e' ∈ l, e'.1 ≠ y := fun e' he' hy => ht ⟨e', he', hy⟩
      have h1 := insertPairs_off l (m.insert e.1 e.2) y hoff
      have h2 := insertPairs_off l (m'.insert e.1 e.2) y hoff
      unfold insertPairs at h1 h2
      rw [h1, h2]
      obtain ⟨e', he', hy⟩ := h
      rw [List.mem_cons] at he'
      rcases he' with rfl | he'
      · subst hy; simp
      · exact absurd ⟨e', he', hy⟩ ht

theorem mem_zip_left {α β : Type} {l₁ : List α} {l₂ : List β} {a : α} (ha : a ∈ l₁)
    (hl : l₁.length ≤ l₂.length) : ∃ b, (a, b) ∈ l₁.zip l₂ := by
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ha
  exact ⟨l₂[i], by rw [List.mem_iff_getElem]; exact ⟨i, by simp; omega, by simp⟩⟩

theorem fdoes_runsOf {acc : List RAcc} {k : AccessKind} {b : Nat} {ps : List Int} {x : Loc}
    (hm : (⟨b, k, runsOf ps⟩ : RAcc) ∈ acc) (hx : x.1 = b) (hq : x.2 ∈ ps) : FDoes acc k x :=
  ⟨_, hm, rfl, hx.symm, by rw [inRanges_iff_cov, cov_runsOf_iff]; exact hq⟩

/-! ### Element-by-element copies -/

/-- **A copy between places the footprint knows** writes exactly the places it is said to write,
from the places it is said to read. -/
theorem copyLike_step (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (fs : FpSt) {st st' : ExecSt} (inner : OperationPtr)
    (hk : opKind ctx bpos inner = .copyLike)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (hm : ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x → st.mem[x]? = st'.mem[x]?) :
    StepOk (FDoes (ip.opFootprint ctx v bpos fs inner).2 .write) st st'
      (execCopyLike ctx bpos st inner) (execCopyLike ctx bpos st' inner) := by
  unfold execCopyLike
  cases hc : copyLike ctx inner with
  | none => simp [StepOk]
  | some svdv =>
    obtain ⟨sv, dv⟩ := svdv
    have hacc : (ip.opFootprint ctx v bpos fs inner).2 =
        [⟨bpos[sv]!.1, .read, runsOf bpos[sv]!.2.toList⟩, ⟨bpos[dv]!.1, .write, runsOf bpos[dv]!.2.toList⟩] := by
      simp only [IProgram.opFootprint, hk, hc]
    rw [hacc] at hm ⊢
    simp only [hfr]
    split
    · simp [StepOk]
    · split
      · simp [StepOk]
      · next hsz =>
        simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hsz
        -- The source reads the same on both.
        have hsrc : (bpos[sv]!.2.map fun q => st.mem[(bpos[sv]!.1, q)]?.getD .undef) =
            (bpos[sv]!.2.map fun q => st'.mem[(bpos[sv]!.1, q)]?.getD .undef) := by
          apply Array.map_congr_left
          intro q hq
          rw [hm _ (fdoes_runsOf (List.mem_cons_self ..) rfl (by simpa using hq))]
        rw [← hsrc]
        refine ⟨by simp [hv], rfl, fun x hx => ?_, fun x hx => ?_⟩
        · -- Off the places written: unchanged.
          have hoff : ∀ e ∈ copyPairs bpos[dv]!.1 bpos[dv]!.2
              (bpos[sv]!.2.map fun q => st.mem[(bpos[sv]!.1, q)]?.getD .undef), e.1 ≠ x := by
            intro e he hex
            apply hx
            simp only [copyPairs, List.mem_map, Prod.exists] at he
            obtain ⟨q, y, hqy, rfl⟩ := he
            subst hex
            exact fdoes_runsOf (by simp) rfl (List.of_mem_zip hqy).1
          exact ⟨insertPairs_off _ _ _ hoff, insertPairs_off _ _ _ hoff⟩
        · -- The places written: the same values on both.
          obtain ⟨a, ha, hk', hb', hr⟩ := hx
          simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
          rcases ha with rfl | rfl
          · simp at hk'
          · rw [inRanges_iff_cov, cov_runsOf_iff] at hr
            apply insertPairs_on
            obtain ⟨y, hy⟩ := mem_zip_left (l₂ := (bpos[sv]!.2.map fun q =>
              st.mem[(bpos[sv]!.1, q)]?.getD .undef).toList) hr (by simp [hsz])
            refine ⟨((bpos[dv]!.1, x.2), y), ?_, ?_⟩
            · simp only [copyPairs, List.mem_map, Prod.exists]; exact ⟨x.2, y, hy, rfl⟩
            · obtain ⟨x1, x2⟩ := x; simp only at hb' ⊢; rw [hb']

/-! ### Linalg ops and copies on known places (D22b) -/

theorem kindOf_elementwise {iname : String} {c e : Bool} (h : kindOf iname c e = .elementwise) :
    e = true := by
  unfold kindOf at h
  repeat' (split at h)
  all_goals first | assumption | cases h

theorem opKind_elementwise {ctx : IRContext OpCode} {bpos : Std.HashMap ValuePtr (Nat × Array Int)}
    {inner : OperationPtr} (hk : opKind ctx bpos inner = .elementwise) :
    ((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx))).all bpos.contains = true := by
  have := kindOf_elementwise hk
  simp only [Bool.and_eq_true] at this
  exact this.2

theorem flatMap_congr' {α β : Type} {f g : α → List β} :
    ∀ {l : List α}, (∀ a ∈ l, f a = g a) → l.flatMap f = l.flatMap g
  | [], _ => rfl
  | a :: l, h => by
    simp only [List.flatMap_cons]
    rw [h a (List.mem_cons_self ..), flatMap_congr' fun b hb => h b (List.mem_cons_of_mem _ hb)]

theorem insertAll_off (m : Std.HashMap (Nat × Int) Val) (ps : List (Nat × Int)) (f : Nat × Int → Val)
    (y : Loc) (h : y ∉ ps) : (insertAll m ps f)[y]? = m[y]? :=
  insertPairs_off _ m y (by
    intro e he hey
    simp only [List.mem_map] at he
    obtain ⟨bq, hbq, rfl⟩ := he
    exact h (hey ▸ hbq))

theorem insertAll_on (m m' : Std.HashMap (Nat × Int) Val) (ps : List (Nat × Int)) (f : Nat × Int → Val)
    (y : Loc) (h : y ∈ ps) : (insertAll m ps f)[y]? = (insertAll m' ps f)[y]? :=
  insertPairs_on _ m m' y ⟨(y, f y), by simp only [List.mem_map]; exact ⟨y, h, rfl⟩, rfl⟩

/-- **A linalg op on places the footprint knows** reads only what it is said to read and writes
exactly what it is said to write. -/
theorem elementwise_step (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (fs : FpSt) {st st' : ExecSt} (inner : OperationPtr)
    (ins : Array Val) (hk : opKind ctx bpos inner = .elementwise)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (hm : ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x → st.mem[x]? = st'.mem[x]?) :
    StepOk (FDoes (ip.opFootprint ctx v bpos fs inner).2 .write) st st'
      (ip.execElementwise ctx bpos st inner ins) (ip.execElementwise ctx bpos st' inner ins) := by
  have hacc : (ip.opFootprint ctx v bpos fs inner).2 =
      (((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx) &&
          !(unreadOutputs ctx inner).contains o)).toList.map
        fun o => (⟨bpos[o]!.1, .read, runsOf bpos[o]!.2.toList⟩ : RAcc)) ++
      (writtenOperands ctx inner).toList.filterMap fun o =>
        (bpos[o]?).map fun bp => (⟨bp.1, .write, runsOf bp.2.toList⟩ : RAcc) := by
    simp only [IProgram.opFootprint, hk]
  rw [hacc] at hm ⊢
  unfold IProgram.execElementwise
  simp only [hfr]
  split
  · simp [StepOk]
  · -- The values read are the same on both.
    have hrd : ∀ o ∈ ((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx))).filter
          (!(unreadOutputs ctx inner).contains ·), ∀ q ∈ bpos[o]!.2.toList,
        st.mem[(bpos[o]!.1, q)]? = st'.mem[(bpos[o]!.1, q)]? := by
      intro o ho q hq
      apply hm
      simp only [Array.mem_filter] at ho
      refine fdoes_runsOf (List.mem_append_left _ ?_) rfl hq
      simp only [List.mem_map, Array.mem_toList_iff, Array.mem_filter, Bool.and_eq_true]
      exact ⟨o, ⟨ho.1.1, ho.1.2, ho.2⟩, rfl⟩
    have hrv : ((((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx))).filter
          (!(unreadOutputs ctx inner).contains ·)).toList.flatMap fun o =>
            bpos[o]!.2.toList.map fun q => st.mem[(bpos[o]!.1, q)]?.getD .undef) =
        ((((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx))).filter
          (!(unreadOutputs ctx inner).contains ·)).toList.flatMap fun o =>
            bpos[o]!.2.toList.map fun q => st'.mem[(bpos[o]!.1, q)]?.getD .undef) := by
      apply flatMap_congr'
      intro o ho
      apply List.map_congr_left
      intro q hq
      rw [hrd o (Array.mem_toList_iff.mp ho) q hq]
    simp only [hrv, hv]
    -- The places written: those of the footprint's writes.
    have hw : ∀ x : Loc, x ∈ (((writtenOperands ctx inner).toList.filterMap (bpos[·]?)).flatMap
          fun bp => bp.2.toList.map (bp.1, ·)) ↔
        FDoes ((((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx) &&
          !(unreadOutputs ctx inner).contains o)).toList.map
        fun o => (⟨bpos[o]!.1, .read, runsOf bpos[o]!.2.toList⟩ : RAcc)) ++
      (writtenOperands ctx inner).toList.filterMap fun o =>
        (bpos[o]?).map fun bp => (⟨bp.1, .write, runsOf bp.2.toList⟩ : RAcc)) .write x := by
      intro x
      constructor
      · intro hx
        simp only [List.mem_flatMap, List.mem_filterMap, List.mem_map] at hx
        obtain ⟨bp, ⟨o, ho, hbp⟩, q, hq, rfl⟩ := hx
        refine fdoes_runsOf (List.mem_append_right _ ?_) rfl hq
        simp only [List.mem_filterMap, Option.map_eq_some_iff]
        exact ⟨o, ho, bp, hbp, rfl⟩
      · rintro ⟨a, ha, hka, hba, hr⟩
        simp only [List.mem_append, List.mem_map, List.mem_filterMap, Option.map_eq_some_iff] at ha
        rcases ha with ⟨o, _, rfl⟩ | ⟨o, ho, bp, hbp, rfl⟩
        · simp at hka
        · rw [inRanges_iff_cov, cov_runsOf_iff] at hr
          simp only [List.mem_flatMap, List.mem_filterMap, List.mem_map]
          refine ⟨bp, ⟨o, ho, hbp⟩, x.2, hr, ?_⟩
          obtain ⟨x1, x2⟩ := x; simp only at hba ⊢; rw [hba]
    refine ⟨rfl, rfl, fun x hx => ?_, fun x hx => ?_⟩
    · have hn := fun h => hx ((hw x).1 h)
      exact ⟨insertAll_off _ _ _ _ hn, insertAll_off _ _ _ _ hn⟩
    · exact insertAll_on _ _ _ _ _ ((hw x).2 hx)

/-! ### Other ops: whole buffers (D22) -/

/-- The buffer a value the body reads names is the one `bufAt` gives. -/
theorem bufAt_of_lookup {ip : IProgram} {v : Nat} {s : MState} {vals : Std.HashMap ValuePtr Val}
    {o : ValuePtr} {x : Val} (h : ip.lookupVal v s vals o = some x) : bufOfVal x = ip.bufAt v vals o := by
  unfold IProgram.lookupVal at h
  unfold IProgram.bufAt
  cases hv : vals[o]? with
  | some y => rw [hv] at h; simp at h; rw [h]
  | none =>
    rw [hv] at h
    replace h : (ip.ctxs[v]!.env[o]? >>= ip.resolveIn s) = some x := by simpa using h
    unfold IProgram.envBuf
    cases he : ip.ctxs[v]!.env[o]? with
    | none => rw [he] at h; simp at h
    | some hh =>
      rw [he] at h
      simp only [Option.bind_eq_bind, Option.bind_some] at h ⊢
      cases hh with
      | tok _ => simp [IProgram.resolveIn, MState.resolve] at h
      | val y =>
        simp only [IProgram.resolveIn, MState.resolve, Option.some.injEq] at h
        subst h; cases y <;> rfl
      | result e i =>
        simp only [IProgram.resolveIn, Option.map_eq_some_iff] at h
        obtain ⟨r, _, rfl⟩ := h
        split
        · next b hb => simp [hb, bufOfVal]
        · next hb => simp only [hb]; cases r <;> rfl

theorem pushNew_mem_left {out vs : Array ValuePtr} {v : ValuePtr} (h : v ∈ out) : v ∈ pushNew out vs := by
  unfold pushNew
  rw [← Array.foldl_toList]
  generalize vs.toList = l
  induction l generalizing out with
  | nil => exact h
  | cons w l ih =>
    simp only [List.foldl_cons]
    apply ih
    split
    · exact h
    · exact Array.mem_push_of_mem _ h

/-- An op's own memref operands are among those it touches. -/
theorem mem_memrefOperands {ctx : IRContext OpCode} {inner : OperationPtr} {o : ValuePtr}
    (ho : o ∈ inner.getOperands! ctx) (ht : isMemRefType (o.getType! ctx) = true) :
    o ∈ memrefOperands ctx inner :=
  pushNew_mem_left (Array.mem_filter.mpr ⟨ho, ht⟩)

theorem unreadOutputs_copy {ctx : IRContext OpCode} {inner : OperationPtr}
    (h : opName ctx inner = "memref.copy") : unreadOutputs ctx inner = #[] := by
  unfold unreadOutputs
  simp [h]

theorem placesOf_iff {ip : IProgram} {b : Nat} {q : Int} :
    q ∈ ip.placesOf b ↔ 0 ≤ q ∧ q < (ip.buffers[b]!.type.numel : Int) := by
  simp only [IProgram.placesOf, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨n, hn, rfl⟩; omega
  · rintro ⟨h0, h1⟩; exact ⟨q.toNat, by omega, by omega⟩

/-- A copy element by element changes only the places it writes. -/
theorem copyFold_off (a b : Nat) (x : Loc) :
    ∀ (l : List (Int × Int)) (m : Std.HashMap (Nat × Int) Val), (∀ p ∈ l, (b, p.2) ≠ x) →
      (l.foldl (fun m (qa, qb) => m.insert (b, qb) (m[(a, qa)]?.getD .undef)) m)[x]? = m[x]?
  | [], _, _ => rfl
  | p :: l, m, h => by
    simp only [List.foldl_cons]
    rw [copyFold_off a b x l _ (fun p' hp' => h p' (List.mem_cons_of_mem _ hp'))]
    have : ((b, p.2) == x) = false := by
      simp only [beq_eq_false_iff_ne]; exact h p (List.mem_cons_self ..)
    simp [Std.HashMap.getElem?_insert, this]

/-- A copy element by element from memories that agree on a set of places holding everything
it reads and writes leaves them agreeing there. -/
theorem copyFold_agree (a b : Nat) (S : Loc → Prop) :
    ∀ (l : List (Int × Int)) (m m' : Std.HashMap (Nat × Int) Val),
      (∀ p ∈ l, S (a, p.1) ∧ S (b, p.2)) → (∀ y, S y → m[y]? = m'[y]?) →
      ∀ y, S y → (l.foldl (fun m (qa, qb) => m.insert (b, qb) (m[(a, qa)]?.getD .undef)) m)[y]? =
        (l.foldl (fun m (qa, qb) => m.insert (b, qb) (m[(a, qa)]?.getD .undef)) m')[y]?
  | [], _, _, _, hm => hm
  | p :: l, m, m', hS, hm => by
    simp only [List.foldl_cons]
    apply copyFold_agree a b S l _ _ (fun p' hp' => hS p' (List.mem_cons_of_mem _ hp'))
    intro y hy
    have hp := hS p (List.mem_cons_self ..)
    simp only [Std.HashMap.getElem?_insert]
    split
    · rw [hm _ hp.1]
    · exact hm y hy

/-- **An op not interpreted**, or a `memref.copy` between whole buffers, reads only what it is said
to read and writes exactly what it is said to write, given that the buffers its operands are known
to be before running are those they are. -/
theorem other_step (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (fs : FpSt) {st st' : ExecSt} (inner : OperationPtr)
    (ins : Array Val) (hk : opKind ctx bpos inner = .other)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (hops : (inner.getOperands! ctx).toList.mapM (ip.lookupVal v s st.vals) = some ins.toList)
    (hbuf : ∀ o, ip.bufAt v st.vals o = ip.fpBufOf v fs o)
    (hm : ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x → st.mem[x]? = st'.mem[x]?) :
    StepOk (FDoes (ip.opFootprint ctx v bpos fs inner).2 .write) st st'
      (ip.execOther ctx v st inner ins) (ip.execOther ctx v st' inner ins) := by
  have hbf : ip.bufAt v st.vals = ip.fpBufOf v fs := funext hbuf
  have hacc : (ip.opFootprint ctx v bpos fs inner).2 =
      ((((memrefOperands ctx inner).filter (!(unreadOutputs ctx inner).contains ·)).filterMap
          (ip.fpBufOf v fs)).toList.map fun b => (⟨b, .read, ip.wholeOf b⟩ : RAcc)) ++
      (writtenBuffers ctx inner (ip.fpBufOf v fs)).toList.map
          fun b => (⟨b, .write, ip.wholeOf b⟩ : RAcc) := by
    simp only [IProgram.opFootprint, hk]
  rw [hacc] at hm ⊢
  -- What it is said to read: the whole of each buffer read.
  have hread : ∀ m ∈ memrefOperands ctx inner, m ∉ unreadOutputs ctx inner → ∀ b,
      ip.fpBufOf v fs m = some b → ∀ q ∈ ip.placesOf b,
        st.mem[(b, q)]? = st'.mem[(b, q)]? := by
    intro m hmo hmu b hb q hq
    rw [placesOf_iff] at hq
    apply hm
    refine fdoes_whole (List.mem_append_left _ ?_) hq.1 hq.2
    simp only [List.mem_map, Array.mem_toList_iff, Array.mem_filterMap, Array.mem_filter]
    exact ⟨b, ⟨m, ⟨hmo, by simpa using hmu⟩, hb⟩, rfl⟩
  -- What it is said to write: the whole of each buffer written.
  have hw : ∀ x : Loc, x ∈ (writtenBuffers ctx inner (ip.fpBufOf v fs)).toList.flatMap
        (fun b => (ip.placesOf b).map (b, ·)) ↔
      FDoes (((((memrefOperands ctx inner).filter (!(unreadOutputs ctx inner).contains ·)).filterMap
          (ip.fpBufOf v fs)).toList.map fun b => (⟨b, .read, ip.wholeOf b⟩ : RAcc)) ++
        (writtenBuffers ctx inner (ip.fpBufOf v fs)).toList.map
          fun b => (⟨b, .write, ip.wholeOf b⟩ : RAcc)) .write x := by
    intro x
    constructor
    · intro hx
      simp only [List.mem_flatMap, List.mem_map] at hx
      obtain ⟨b, hb, q, hq, rfl⟩ := hx
      rw [placesOf_iff] at hq
      exact fdoes_whole (List.mem_append_right _ (List.mem_map.mpr ⟨b, hb, rfl⟩)) hq.1 hq.2
    · rintro ⟨a, ha, hka, hba, hr⟩
      simp only [List.mem_append, List.mem_map] at ha
      rcases ha with ⟨b, _, rfl⟩ | ⟨b, hb, rfl⟩
      · simp at hka
      · simp only [IProgram.wholeOf, Chan.inRanges, List.any_cons, List.any_nil, Bool.or_false,
          Bool.and_eq_true, decide_eq_true_eq] at hr
        simp only [List.mem_flatMap, List.mem_map]
        refine ⟨b, hb, x.2, placesOf_iff.mpr ⟨by omega, by omega⟩, ?_⟩
        obtain ⟨x1, x2⟩ := x; simp only at hba ⊢; rw [hba]
  unfold IProgram.execOther
  simp only [← hv, hfr, hbf]
  split
  · next hc =>
    unfold IProgram.wholeCopy at hc
    simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hc
    obtain ⟨⟨⟨⟨hname, hsz⟩, _⟩, _⟩, hall⟩ := hc
    have hlen := mapM_option_length hops
    simp only [Array.length_toList] at hlen
    obtain ⟨o0, ho0, hl0⟩ := mapM_option_getElem? 0 hops (y := ins[0]!) (by
      rw [Array.getElem?_toList, Array.getElem?_eq_getElem (by omega), getElem!_pos ins 0 (by omega)])
    obtain ⟨o1, ho1, hl1⟩ := mapM_option_getElem? 1 hops (y := ins[1]!) (by
      rw [Array.getElem?_toList, Array.getElem?_eq_getElem (by omega), getElem!_pos ins 1 (by omega)])
    have hops2 : inner.getOperands! ctx = #[o0, o1] := by
      apply Array.toList_inj.mp
      match hl : (inner.getOperands! ctx).toList, ho0, ho1 with
      | [x0, x1], h0, h1 => simp at h0 h1; simp [h0, h1]
      | [], h0, _ => simp at h0
      | [_], _, h1 => simp at h1
      | _ :: _ :: _ :: _, _, _ =>
        have := congrArg List.length hl; rw [Array.length_toList] at this
        simp only [List.length_cons] at this; omega
    have hmem0 : o0 ∈ inner.getOperands! ctx := by rw [hops2]; simp
    have hmem1 : o1 ∈ inner.getOperands! ctx := by rw [hops2]; simp
    have ht0 := (hall o0 (Array.mem_toList_iff.mpr hmem0)).1.1
    have ht1 := (hall o1 (Array.mem_toList_iff.mpr hmem1)).1.1
    have hun := unreadOutputs_copy hname
    split
    · simp [StepOk]
    · simp [StepOk]
    · next a b ha hb =>
      have hfa : ip.fpBufOf v fs o0 = some a := by rw [← hbuf, ← bufAt_of_lookup hl0]; exact ha
      have hfb : ip.fpBufOf v fs o1 = some b := by rw [← hbuf, ← bufAt_of_lookup hl1]; exact hb
      split
      · simp [StepOk]
      · split
        · simp [StepOk]
        · next hn =>
          simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hn
          have hpl : ip.placesOf a = ip.placesOf b := by simp only [IProgram.placesOf, hn]
          -- Both buffers are said to be read whole.
          have hrd : ∀ o c, o ∈ inner.getOperands! ctx → isMemRefType (o.getType! ctx) = true →
              ip.fpBufOf v fs o = some c → ∀ q ∈ ip.placesOf c,
              FDoes (((((memrefOperands ctx inner).filter (!(unreadOutputs ctx inner).contains ·)).filterMap
                (ip.fpBufOf v fs)).toList.map fun b => (⟨b, .read, ip.wholeOf b⟩ : RAcc)) ++
                (writtenBuffers ctx inner (ip.fpBufOf v fs)).toList.map
                  fun b => (⟨b, .write, ip.wholeOf b⟩ : RAcc)) .read (c, q) := by
            intro o c ho ht hc q hq
            rw [placesOf_iff] at hq
            refine fdoes_whole (List.mem_append_left _ ?_) hq.1 hq.2
            simp only [List.mem_map, Array.mem_toList_iff, Array.mem_filterMap, Array.mem_filter, hun]
            exact ⟨c, ⟨o, ⟨mem_memrefOperands ho ht, by simp⟩, hc⟩, rfl⟩
          have hwb : writtenBuffers ctx inner (ip.fpBufOf v fs) = #[b] := by
            unfold writtenBuffers
            simp [hname, hops2, hfb]
          have hW : ∀ x : Loc, FDoes (((((memrefOperands ctx inner).filter
                (!(unreadOutputs ctx inner).contains ·)).filterMap (ip.fpBufOf v fs)).toList.map
                fun b => (⟨b, .read, ip.wholeOf b⟩ : RAcc)) ++
                (writtenBuffers ctx inner (ip.fpBufOf v fs)).toList.map
                  fun b => (⟨b, .write, ip.wholeOf b⟩ : RAcc)) .write x ↔ x.1 = b ∧ x.2 ∈ ip.placesOf b := by
            intro x
            rw [← hw x, hwb]
            obtain ⟨x1, x2⟩ := x
            simp only [List.mem_flatMap, List.mem_map, Prod.mk.injEq]
            constructor
            · rintro ⟨c, hc, q, hq, rfl, rfl⟩; simp at hc; subst hc; exact ⟨rfl, hq⟩
            · rintro ⟨rfl, hq⟩; exact ⟨x1, by simp, x2, hq, rfl, rfl⟩
          refine ⟨by simp [hv], by simp [hfr], fun x hx => ?_, fun x hx => ?_⟩
          · have hoff : ∀ p ∈ (ip.placesOf a).zip (ip.placesOf a), (b, p.2) ≠ x := by
              intro p hp hpx
              apply hx
              rw [hW, ← hpx]
              exact ⟨rfl, hpl ▸ (List.of_mem_zip hp).2⟩
            exact ⟨copyFold_off a b x _ _ hoff, copyFold_off a b x _ _ hoff⟩
          · rw [hW] at hx
            apply copyFold_agree a b _ _ _ _ (fun p hp => ⟨hrd o0 a hmem0 ht0 hfa _ (List.of_mem_zip hp).1,
              hrd o1 b hmem1 ht1 hfb _ (hpl ▸ (List.of_mem_zip hp).2)⟩) (fun y hy => hm y hy)
            obtain ⟨x1, x2⟩ := x
            simp only at hx
            obtain ⟨rfl, hq⟩ := hx
            exact hrd o1 x1 hmem1 ht1 hfb x2 hq
  · split
    · simp [StepOk]
    · have hrv : ((((memrefOperands ctx inner).filterMap (ip.fpBufOf v fs)).filter
            (!((unreadOutputs ctx inner).filterMap (ip.fpBufOf v fs)).contains ·)).toList.flatMap
              fun b => (ip.placesOf b).map fun q => st.mem[(b, q)]?.getD .undef) =
          ((((memrefOperands ctx inner).filterMap (ip.fpBufOf v fs)).filter
            (!((unreadOutputs ctx inner).filterMap (ip.fpBufOf v fs)).contains ·)).toList.flatMap
              fun b => (ip.placesOf b).map fun q => st'.mem[(b, q)]?.getD .undef) := by
        apply flatMap_congr'
        intro b hb
        apply List.map_congr_left
        intro q hq
        simp only [Array.mem_toList_iff, Array.mem_filter, Array.mem_filterMap] at hb
        obtain ⟨⟨m, hmo, hmb⟩, hnu⟩ := hb
        have hmu : m ∉ unreadOutputs ctx inner := by
          intro hmu
          simp at hnu
          exact hnu m hmu hmb
        rw [hread m hmo hmu b hmb q hq]
      simp only [hrv]
      refine ⟨rfl, rfl, fun x hx => ?_, fun x hx => ?_⟩
      · have hn := fun h => hx ((hw x).1 h)
        exact ⟨insertAll_off _ _ _ _ hn, insertAll_off _ _ _ _ hn⟩
      · exact insertAll_on _ _ _ _ _ ((hw x).2 hx)

/-! ### One op of a body -/

theorem readIn_congr {ip : IProgram} {v : Nat} {s s' : MState}
    (hres : ∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h → ip.resolveIn s h = ip.resolveIn s' h)
    (vals : Std.HashMap ValuePtr Val) (iname : String) :
    ip.readIn v s vals iname = ip.readIn v s' vals iname := by
  funext o
  unfold IProgram.readIn
  split
  · rfl
  · cases he : ip.ctxs[v]!.env[o]? with
    | none => rfl
    | some h => simp only [hres o h he]

/-- Operands read from states whose results the body reads agree are the same. -/
theorem execIns_congr {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {s s' : MState}
    (hres : ∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h → ip.resolveIn s h = ip.resolveIn s' h)
    (vals : Std.HashMap ValuePtr Val) (inner : OperationPtr) :
    ip.execIns ctx v s vals inner = ip.execIns ctx v s' vals inner := by
  unfold IProgram.execIns
  rw [readIn_congr hres]

/-- Shrinking what an op is said to write to what it writes, where the rest agreed already. -/
theorem stepOk_mono {W W' : Loc → Prop} {st st' : ExecSt} {r r' : Except String ExecSt}
    (h : StepOk W st st' r r') (hsub : ∀ x, W x → W' x)
    (hext : ∀ x, W' x → W x ∨ st.mem[x]? = st'.mem[x]?) : StepOk W' st st' r r' := by
  cases r <;> cases r' <;> simp only [StepOk] at h ⊢
  · exact h
  · obtain ⟨h1, h2, h3, h4⟩ := h
    refine ⟨h1, h2, fun x hx => h3 x (fun hw => hx (hsub x hw)), fun x hx => ?_⟩
    by_cases hw : W x
    · exact h4 x hw
    · rcases hext x hx with h' | h'
      · exact absurd h' hw
      · rw [(h3 x hw).1, (h3 x hw).2, h']

theorem fdoes_write_none {acc : List RAcc} (h : ∀ a ∈ acc, a.kind = .read) (x : Loc) :
    ¬ FDoes acc .write x := by
  rintro ⟨a, ha, hk, _⟩
  rw [h a ha] at hk
  cases hk

/-- What reads only is said to: the kinds that write no memory. -/
theorem readOnly_kind {ctx : IRContext OpCode} {ip : IProgram} {v : Nat}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {inner : OperationPtr}
    (hk : opKind ctx bpos inner = .alloc ∨ opKind ctx bpos inner = .view ∨
      opKind ctx bpos inner = .load ∨ opKind ctx bpos inner = .affineLoad ∨
      opKind ctx bpos inner = .arith ∨ opKind ctx bpos inner = .affineApply) :
    ∀ a ∈ (ip.opFootprint ctx v bpos fs inner).2, a.kind = .read := by
  intro a ha
  rcases hk with hk | hk | hk | hk | hk | hk <;> simp only [IProgram.opFootprint, hk] at ha
  · split at ha <;> simp at ha
  · split at ha
    · split at ha
      · simp only [List.mem_singleton] at ha; subst ha; rfl
      · simp at ha
    · simp at ha
  · split at ha
    · unfold IProgram.fpRead at ha
      split at ha <;> (simp only [List.mem_singleton] at ha; subst ha; rfl)
    · simp at ha
  · split at ha
    · unfold IProgram.fpRead at ha
      split at ha <;> (simp only [List.mem_singleton] at ha; subst ha; rfl)
    · simp at ha
  · simp at ha
  · simp at ha

/-- A `memref.dealloc` is said to read whatever it is said to write. -/
theorem dealloc_reads {ctx : IRContext OpCode} {ip : IProgram} {v : Nat}
    {bpos : Std.HashMap ValuePtr (Nat × Array Int)} {fs : FpSt} {inner : OperationPtr}
    (hk : opKind ctx bpos inner = .dealloc) (x : Loc)
    (hx : FDoes (ip.opFootprint ctx v bpos fs inner).2 .write x) :
    FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x := by
  obtain ⟨a, ha, hka, hb, hr⟩ := hx
  have hfp := ha
  simp only [IProgram.opFootprint, hk] at ha hfp ⊢
  split at ha
  · next b _ =>
    simp only [IProgram.fpWrite, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · exact ⟨⟨b, .read, ip.wholeOf b⟩, by simp [IProgram.fpWrite], rfl, hb, hr⟩
    · cases hka
  · simp at ha

/-- **One op of a body**, whatever it is, reads only what its footprint says it reads and writes
exactly what it says it writes: from memories agreeing on what it reads, it ends in the same way
(the same fault, or the same values and deallocations, the memories agreeing on what it writes and
each unchanged elsewhere). Given that the values and buffers known before running are those the
body has (`hval`, `hbuf`) and that its operands are not async tokens. -/
theorem execOp_step (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) {s s' : MState}
    (hres : ∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h → ip.resolveIn s h = ip.resolveIn s' h)
    (hlen : s.lenient = s'.lenient)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (fs : FpSt) {st st' : ExecSt} (inner : OperationPtr)
    (hnt : ∀ o ∈ (inner.getOperands! ctx).toList, Air.isAsyncToken (o.getType! ctx).val = false)
    (hv : st.vals = st'.vals) (hfr : st.freed = st'.freed)
    (hval : ∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x)
    (hbuf : ∀ o, ip.bufAt v st.vals o = ip.fpBufOf v fs o)
    (hm : ∀ x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .read x → st.mem[x]? = st'.mem[x]?) :
    StepOk (FDoes (ip.opFootprint ctx v bpos fs inner).2 .write) st st'
      (ip.execOp ctx v s bpos st inner) (ip.execOp ctx v s' bpos st' inner) := by
  have hbufC : ∀ o b, ip.lookupVal v s st.vals o = some (.buf b) → ip.fpBufOf v fs o = some b := by
    intro o b h; rw [← hbuf, ← bufAt_of_lookup h]; rfl
  have hnw : ∀ (_ : opKind ctx bpos inner = .alloc ∨ opKind ctx bpos inner = .view ∨
      opKind ctx bpos inner = .load ∨ opKind ctx bpos inner = .affineLoad ∨
      opKind ctx bpos inner = .arith ∨ opKind ctx bpos inner = .affineApply) x,
      ¬ FDoes (ip.opFootprint ctx v bpos fs inner).2 .write x :=
    fun h x => fdoes_write_none (readOnly_kind h) x
  have hW : ∀ (_ : opKind ctx bpos inner = .alloc ∨ opKind ctx bpos inner = .view ∨
      opKind ctx bpos inner = .load ∨ opKind ctx bpos inner = .affineLoad ∨
      opKind ctx bpos inner = .arith ∨ opKind ctx bpos inner = .affineApply) x, FDoes (ip.opFootprint ctx v bpos fs inner).2 .write x →
      st.mem[x]? = st'.mem[x]? := fun h x hx => absurd hx (hnw h x)
  unfold IProgram.execOp
  rw [← hv, ← execIns_congr hres]
  cases hi : ip.execIns ctx v s st.vals inner with
  | error e => simp [bind, Except.bind, StepOk]
  | ok ins =>
    have hops := execIns_ok hnt hi
    simp only [bind, Except.bind]
    cases hk : opKind ctx bpos inner
    · exact alloc_step ip v inner hv hfr _ (hW (.inl hk))
    · exact view_step inner ins hv hfr _ (hW (.inr (.inl hk)))
    · exact dealloc_step ip hlen ins hv hfr _ (fun x hx => hm x (dealloc_reads hk x hx))
    · refine stepOk_mono (execLoad_step ip inner ins hv hfr _ (fun bq hp => ?_) hm) (fun _ h => h.elim)
        (fun x hx => absurd hx (hnw (.inr (.inr (.inl hk))) x))
      obtain ⟨b, q⟩ := bq
      exact load_place_declared hk hops hval hbufC hp
    · exact execStore_step ip ins hv hfr _ _ (fun bq hp => by
        obtain ⟨b, q⟩ := bq; exact store_declared hk hops hval hbufC hp) hm
    · refine stepOk_mono (execAffineLoad_step ctx ip inner ins hv hfr _ (fun bq hp => ?_) hm)
        (fun _ h => h.elim) (fun x hx => absurd hx (hnw (.inr (.inr (.inr (.inl hk)))) x))
      obtain ⟨b, q⟩ := bq
      exact affine_load_declared hk hops hval hbufC hp
    · exact execAffineStore_step ctx ip inner ins hv hfr _ _ (fun bq hp => by
        obtain ⟨b, q⟩ := bq; exact affine_store_declared hk hops hval hbufC hp) hm
    · exact arith_step ctx inner ins hv hfr _ (hW (.inr (.inr (.inr (.inr (.inl hk))))))
    · exact affineApply_step ctx inner ins hv hfr _ (hW (.inr (.inr (.inr (.inr (.inr hk))))))
    · exact copyLike_step ctx ip v bpos fs inner hk hv hfr hm
    · exact elementwise_step ctx ip v bpos fs inner ins hk hv hfr hm
    · exact other_step ctx ip v s bpos fs inner ins hk hv hfr hops hbuf hm

/-! ### A body -/

/-- What a body's ops are said to touch, as `footprintsR` collects it, from state `fs`. -/
def IProgram.bodyFp (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (ops : List OperationPtr) (fs : FpSt)
    (acc : List RAcc) : FpSt × List RAcc :=
  ops.foldl (fun (st, acc) inner =>
    let (st, a) := ip.opFootprint ctx v bpos st inner
    (st, acc ++ a)) (fs, acc)

theorem bodyFp_acc (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) :
    ∀ (ops : List OperationPtr) (fs : FpSt) (acc : List RAcc),
      (ip.bodyFp ctx v bpos ops fs acc).2 = acc ++ (ip.bodyFp ctx v bpos ops fs []).2
  | [], _, _ => by simp [IProgram.bodyFp]
  | op :: ops, fs, acc => by
    simp only [IProgram.bodyFp, List.foldl_cons, List.nil_append]
    have h1 := bodyFp_acc ctx ip v bpos ops (ip.opFootprint ctx v bpos fs op).1
      (acc ++ (ip.opFootprint ctx v bpos fs op).2)
    have h2 := bodyFp_acc ctx ip v bpos ops (ip.opFootprint ctx v bpos fs op).1
      (ip.opFootprint ctx v bpos fs op).2
    simp only [IProgram.bodyFp] at h1 h2
    rw [h1, h2, List.append_assoc]

theorem fdoes_append {a b : List RAcc} {k : AccessKind} {x : Loc} :
    FDoes (a ++ b) k x ↔ FDoes a k x ∨ FDoes b k x := by
  simp only [FDoes, List.mem_append]
  constructor
  · rintro ⟨r, hr | hr, h⟩
    · exact .inl ⟨r, hr, h⟩
    · exact .inr ⟨r, hr, h⟩
  · rintro (⟨r, hr, h⟩ | ⟨r, hr, h⟩)
    · exact ⟨r, .inl hr, h⟩
    · exact ⟨r, .inr hr, h⟩

/-- One step, then the rest. -/
theorem stepOk_bind {W1 W2 : Loc → Prop} {st st' : ExecSt} {r r' : Except String ExecSt}
    {f f' : ExecSt → Except String ExecSt} (h1 : StepOk W1 st st' r r')
    (h2 : ∀ t t', r = .ok t → r' = .ok t' → StepOk W2 t t' (f t) (f' t')) :
    StepOk (fun x => W1 x ∨ W2 x) st st' (r >>= f) (r' >>= f') := by
  cases r with
  | error e =>
    cases r' with
    | error e' => simpa [StepOk, bind, Except.bind] using h1
    | ok _ => simp [StepOk] at h1
  | ok t =>
    cases r' with
    | error _ => simp [StepOk] at h1
    | ok t' =>
      obtain ⟨_, _, h3, h4⟩ := h1
      have h := h2 t t' rfl rfl
      simp only [bind, Except.bind]
      revert h
      cases f t <;> cases f' t' <;> simp only [StepOk] <;> intro h
      all_goals first
        | exact h
        | obtain ⟨g1, g2, g3, g4⟩ := h
          refine ⟨g1, g2, fun x hx => ?_, fun x hx => ?_⟩
          · have hn1 : ¬ W1 x := fun h => hx (.inl h)
            have hn2 : ¬ W2 x := fun h => hx (.inr h)
            rw [(g3 x hn2).1, (g3 x hn2).2]
            exact h3 x hn1
          · by_cases hw2 : W2 x
            · exact g4 x hw2
            · rw [(g3 x hw2).1, (g3 x hw2).2]
              rcases hx with hw1 | hw1
              · exact h4 x hw1
              · exact absurd hw1 hw2

/-- What is known before running holds of the body as it runs: each value known is the value,
and the buffer each value is known to be is the buffer it is. -/
def Sound (ip : IProgram) (v : Nat) (s : MState) (fs : FpSt) (st : ExecSt) : Prop :=
  (∀ o x, ip.fpValOf v fs o = some x → ip.lookupVal v s st.vals o = some x) ∧
    (∀ o, ip.bufAt v st.vals o = ip.fpBufOf v fs o)

/-- **A body** reads only what its footprint says it reads and writes exactly what it says it
writes, given an invariant `Inv` (on the ops still to run) that keeps what is known before
running sound. -/
theorem body_step (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) {s s' : MState}
    (hres : ∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h → ip.resolveIn s h = ip.resolveIn s' h)
    (hlen : s.lenient = s'.lenient)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (Inv : List OperationPtr → FpSt → ExecSt → Prop)
    (hsound : ∀ ops fs st, Inv ops fs st → Sound ip v s fs st)
    (hpres : ∀ op ops fs st t, Inv (op :: ops) fs st → ip.execOp ctx v s bpos st op = .ok t →
      Inv ops (ip.opFootprint ctx v bpos fs op).1 t)
    (ops : List OperationPtr)
    (hnt : ∀ op ∈ ops, ∀ o ∈ (op.getOperands! ctx).toList, Air.isAsyncToken (o.getType! ctx).val = false) :
    ∀ (fs : FpSt) (st st' : ExecSt), Inv ops fs st → st.vals = st'.vals → st.freed = st'.freed →
      (∀ x, FDoes (ip.bodyFp ctx v bpos ops fs []).2 .read x → st.mem[x]? = st'.mem[x]?) →
      StepOk (FDoes (ip.bodyFp ctx v bpos ops fs []).2 .write) st st'
        (ops.foldlM (ip.execOp ctx v s bpos) st) (ops.foldlM (ip.execOp ctx v s' bpos) st') := by
  induction ops with
  | nil =>
    intro fs st st' _ hv hfr _
    simp only [List.foldlM_nil, pure, Except.pure, StepOk]
    exact ⟨hv, hfr, fun _ _ => by simp, fun x hx => by simp [IProgram.bodyFp, FDoes] at hx⟩
  | cons op ops ih =>
    intro fs st st' hs hv hfr hm
    have hacc : (ip.bodyFp ctx v bpos (op :: ops) fs []).2 = (ip.opFootprint ctx v bpos fs op).2 ++
        (ip.bodyFp ctx v bpos ops (ip.opFootprint ctx v bpos fs op).1 []).2 := by
      have := bodyFp_acc ctx ip v bpos ops (ip.opFootprint ctx v bpos fs op).1
        (ip.opFootprint ctx v bpos fs op).2
      simp only [IProgram.bodyFp, List.foldl_cons, List.nil_append] at this ⊢
      exact this
    rw [hacc] at hm ⊢
    simp only [List.foldlM_cons]
    have h1 := execOp_step ctx ip v hres hlen bpos fs op (hnt op (List.mem_cons_self ..)) hv hfr
      (hsound _ _ _ hs).1 (hsound _ _ _ hs).2
      (fun x hx => hm x (fdoes_append.mpr (.inl hx)))
    have h := stepOk_bind (f := fun t => ops.foldlM (ip.execOp ctx v s bpos) t)
      (f' := fun t => ops.foldlM (ip.execOp ctx v s' bpos) t) h1 (fun t t' ht ht' => by
      rw [ht, ht'] at h1
      obtain ⟨g1, g2, g3, g4⟩ := h1
      apply ih (fun op' hop' => hnt op' (List.mem_cons_of_mem _ hop')) _ t t'
        (hpres op ops fs st t hs ht) g1 g2
      intro x hx
      by_cases hw : FDoes (ip.opFootprint ctx v bpos fs op).2 .write x
      · exact g4 x hw
      · rw [(g3 x hw).1, (g3 x hw).2]
        exact hm x (fdoes_append.mpr (.inr hx)))
    exact stepOk_mono h (fun x hx => fdoes_append.mpr hx) (fun x hx => .inl (fdoes_append.mp hx))

/-! ### What is known before running stays sound -/

/-- `o` is a result of `op`. -/
def ResOf (op : OperationPtr) (o : ValuePtr) : Prop := ∃ i, o = .opResult ⟨op, i⟩

/-- What holds of a body before each op: what is known is sound, the ops still to run have not
defined their results, and each op is there once and its results are not values from outside. -/
structure BodyInv (ip : IProgram) (v : Nat) (s : MState) (ops : List OperationPtr) (fs : FpSt)
    (st : ExecSt) : Prop where
  sound : Sound ip v s fs st
  fresh : ∀ op ∈ ops, ∀ i, fs.vals[ValuePtr.opResult ⟨op, i⟩]? = none ∧
    fs.localBuf[ValuePtr.opResult ⟨op, i⟩]? = none ∧ st.vals[ValuePtr.opResult ⟨op, i⟩]? = none
  nodup : ops.Nodup
  env : ∀ op ∈ ops, ∀ i, ip.ctxs[v]!.env[ValuePtr.opResult ⟨op, i⟩]? = none

theorem lookupVal_congr {ip : IProgram} {v : Nat} {s : MState} {vals vals' : Std.HashMap ValuePtr Val}
    {o : ValuePtr} (h : vals[o]? = vals'[o]?) : ip.lookupVal v s vals o = ip.lookupVal v s vals' o := by
  simp only [IProgram.lookupVal, h]

theorem bufAt_congr {ip : IProgram} {v : Nat} {vals vals' : Std.HashMap ValuePtr Val}
    {o : ValuePtr} (h : vals[o]? = vals'[o]?) : ip.bufAt v vals o = ip.bufAt v vals' o := by
  simp only [IProgram.bufAt, h]

theorem bufOfVal_noBuf (x : Val) : bufOfVal (noBuf x) = none := by cases x <;> rfl

theorem fpValOf_congr {ip : IProgram} {v : Nat} {fs fs' : FpSt} {o : ValuePtr}
    (h : fs.vals[o]? = fs'.vals[o]?) : ip.fpValOf v fs o = ip.fpValOf v fs' o := by
  simp only [IProgram.fpValOf, h]

theorem fpBufOf_congr {ip : IProgram} {v : Nat} {fs fs' : FpSt} {o : ValuePtr}
    (h : fs.localBuf[o]? = fs'.localBuf[o]?) : ip.fpBufOf v fs o = ip.fpBufOf v fs' o := by
  simp only [IProgram.fpBufOf, h]

/-- **The common part of each op's step**: an op that changes values only at its results, and at
its results has known values that are the values and known
buffers that are the buffers, keeps the invariant. -/
theorem inv_of_shape {ip : IProgram} {v : Nat} {s : MState} {op : OperationPtr}
    {ops : List OperationPtr} {fs fs' : FpSt} {st t : ExecSt} (hinv : BodyInv ip v s (op :: ops) fs st)
    (hsv : ∀ o, ¬ ResOf op o → fs'.vals[o]? = fs.vals[o]?)
    (hsl : ∀ o, ¬ ResOf op o → fs'.localBuf[o]? = fs.localBuf[o]?)
    (htv : ∀ o, ¬ ResOf op o → t.vals[o]? = st.vals[o]?)
    (hrv : ∀ o x, ResOf op o → fs'.vals[o]? = some x → t.vals[o]? = some x)
    (hrb : ∀ o, ResOf op o → (t.vals[o]? >>= bufOfVal) = fs'.localBuf[o]?) :
    BodyInv ip v s ops fs' t := by
  have henv : ∀ o, ResOf op o → ip.ctxs[v]!.env[o]? = none := by
    rintro o ⟨i, rfl⟩; exact hinv.env op (List.mem_cons_self ..) i
  refine ⟨⟨fun o x hx => ?_, fun o => ?_⟩, fun op' hop' i => ?_, (List.nodup_cons.mp hinv.nodup).2,
    fun op' hop' i => hinv.env op' (List.mem_cons_of_mem _ hop') i⟩
  · by_cases hr : ResOf op o
    · simp [IProgram.fpValOf, henv o hr] at hx
      simp [IProgram.lookupVal, hrv o x hr hx]
    · rw [← fpValOf_congr (hsv o hr).symm] at hx
      rw [lookupVal_congr (htv o hr)]
      exact hinv.sound.1 o x hx
  · by_cases hr : ResOf op o
    · have he : ip.envBuf v o = none := by simp [IProgram.envBuf, henv o hr]
      have := hrb o hr
      unfold IProgram.bufAt IProgram.fpBufOf
      rw [he]
      cases ht : t.vals[o]? <;> rw [ht] at this <;> simpa using this
    · rw [bufAt_congr (htv o hr), fpBufOf_congr (hsl o hr)]
      exact hinv.sound.2 o
  · have hne : ¬ ResOf op (.opResult ⟨op', i⟩) := by
      rintro ⟨j, hj⟩
      simp only [ValuePtr.opResult.injEq, OpResultPtr.mk.injEq] at hj
      exact (List.nodup_cons.mp hinv.nodup).1 (hj.1 ▸ hop')
    obtain ⟨h1, h2, h3⟩ := hinv.fresh op' (List.mem_cons_of_mem _ hop') i
    exact ⟨(hsv _ hne).trans h1, (hsl _ hne).trans h2, (htv _ hne).trans h3⟩

theorem insert_res_off {α : Type} (m : Std.HashMap ValuePtr α) {op : OperationPtr} {i : Nat} {x : α}
    {o : ValuePtr} (h : ¬ ResOf op o) : (m.insert (.opResult ⟨op, i⟩) x)[o]? = m[o]? := by
  have : (ValuePtr.opResult ⟨op, i⟩ == o) = false := by
    simp only [beq_eq_false_iff_ne]; rintro rfl; exact h ⟨i, rfl⟩
  simp [Std.HashMap.getElem?_insert, this]

theorem insertResults_off (vals : Std.HashMap ValuePtr Val) (inner : OperationPtr) (n : Nat)
    (f : Nat → Option Val) {o : ValuePtr} (h : ¬ ResOf inner o) :
    (insertResults vals inner n f)[o]? = vals[o]? := by
  unfold insertResults
  generalize List.range n = l
  induction l generalizing vals with
  | nil => rfl
  | cons i l ih =>
    simp only [List.foldl_cons]
    rw [ih]
    split
    · exact insert_res_off _ h
    · rfl

theorem insertResults_congr (vals1 vals2 : Std.HashMap ValuePtr Val) (inner : OperationPtr) (n : Nat)
    (f : Nat → Option Val) {o : ValuePtr} (h : vals1[o]? = vals2[o]?) :
    (insertResults vals1 inner n f)[o]? = (insertResults vals2 inner n f)[o]? := by
  unfold insertResults
  generalize List.range n = l
  induction l generalizing vals1 vals2 with
  | nil => exact h
  | cons i l ih =>
    simp only [List.foldl_cons]
    apply ih
    split
    · simp only [Std.HashMap.getElem?_insert]; split
      · rfl
      · exact h
    · exact h

theorem insertResults_nobuf (vals : Std.HashMap ValuePtr Val) (inner : OperationPtr) (n : Nat)
    (f : Nat → Option Val) {o : ValuePtr} (hf : ∀ i x, f i = some x → bufOfVal x = none)
    (h : (vals[o]? >>= bufOfVal) = none) : ((insertResults vals inner n f)[o]? >>= bufOfVal) = none := by
  unfold insertResults
  generalize List.range n = l
  induction l generalizing vals with
  | nil => exact h
  | cons i l ih =>
    simp only [List.foldl_cons]
    apply ih
    split
    · next x hx =>
      simp only [Std.HashMap.getElem?_insert]; split
      · simpa using hf i x hx
      · exact h
    · exact h

/-- The step of an op that leaves what is known before running as it was. -/
theorem inv_simple {ip : IProgram} {v : Nat} {s : MState} {op : OperationPtr}
    {ops : List OperationPtr} {fs : FpSt} {st t : ExecSt} (hinv : BodyInv ip v s (op :: ops) fs st)
    (htv : ∀ o, ¬ ResOf op o → t.vals[o]? = st.vals[o]?)
    (hres : ∀ o, ResOf op o → (t.vals[o]? >>= bufOfVal) = none) :
    BodyInv ip v s ops fs t := by
  refine inv_of_shape hinv (fun _ _ => rfl) (fun _ _ => rfl) htv ?_ ?_
  · rintro o x ⟨i, rfl⟩ hx
    rw [(hinv.fresh op (List.mem_cons_self ..) i).1] at hx
    cases hx
  · rintro o ⟨i, rfl⟩
    rw [(hinv.fresh op (List.mem_cons_self ..) i).2.1]
    exact hres _ ⟨i, rfl⟩

theorem fresh_res {ip : IProgram} {v : Nat} {s : MState} {op : OperationPtr}
    {ops : List OperationPtr} {fs : FpSt} {st : ExecSt} (hinv : BodyInv ip v s (op :: ops) fs st)
    {o : ValuePtr} (h : ResOf op o) : fs.vals[o]? = none ∧ fs.localBuf[o]? = none ∧ st.vals[o]? = none := by
  obtain ⟨i, rfl⟩ := h
  exact hinv.fresh op (List.mem_cons_self ..) i

theorem mapM_option_getElem?_eq {α β : Type} {f : α → Option β} :
    ∀ (k : Nat) {l : List α} {ys : List β}, l.mapM f = some ys → ys[k]? = l[k]? >>= f
  | _, [], ys, h => by simp only [List.mapM_nil, pure, Option.some.injEq] at h; subst h; simp
  | k, a :: l, ys, h => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨y0, hy0, ys', hl, rfl⟩ := h
    cases k with
    | zero => simp [hy0]
    | succ k => simpa using mapM_option_getElem?_eq k hl

theorem mapM_option_isSome {α β : Type} {f : α → Option β} :
    ∀ {l : List α} {ys : List β}, l.mapM f = some ys → ∀ a ∈ l, (f a).isSome
  | [], _, _, a, ha => by simp at ha
  | b :: l, ys, h, a, ha => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h
    obtain ⟨y0, hy0, ys', hl, rfl⟩ := h
    rcases List.mem_cons.mp ha with rfl | ha
    · simp [hy0]
    · exact mapM_option_isSome hl a ha

theorem mapM_option_map {α β : Type} {f : α → Option β} {g : α → β} :
    ∀ {l : List α}, (∀ a ∈ l, f a = some (g a)) → l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    simp only [List.mapM_cons, h a (List.mem_cons_self ..),
      mapM_option_map (fun b hb => h b (List.mem_cons_of_mem _ hb)), List.map_cons]
    rfl

theorem res_ne {op : OperationPtr} {i j : Nat} (h : i ≠ j) :
    (ValuePtr.opResult ⟨op, i⟩ == ValuePtr.opResult ⟨op, j⟩) = false := by
  simp [h]

/-- **Each op keeps the invariant**: what is known before running stays sound. -/
theorem execOp_inv (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) {op : OperationPtr} {ops : List OperationPtr}
    {fs : FpSt} {st t : ExecSt} (hinv : BodyInv ip v s (op :: ops) fs st)
    (hnt : ∀ o ∈ (op.getOperands! ctx).toList, Air.isAsyncToken (o.getType! ctx).val = false)
    (h : ip.execOp ctx v s bpos st op = .ok t) :
    BodyInv ip v s ops (ip.opFootprint ctx v bpos fs op).1 t := by
  unfold IProgram.execOp at h
  cases hi : ip.execIns ctx v s st.vals op with
  | error e => rw [hi] at h; cases h
  | ok ins =>
    have hops := execIns_ok hnt hi
    rw [hi] at h
    simp only [bind, Except.bind] at h
    have hnone : ∀ o, ResOf op o → (st.vals[o]? >>= bufOfVal) = none := fun o hr => by
      rw [(fresh_res hinv hr).2.2]; rfl
    cases hk : opKind ctx bpos op <;> simp only [hk, pure, Except.pure, Except.ok.injEq] at h
    · -- alloc
      subst h
      unfold IProgram.execAlloc
      simp only [IProgram.opFootprint, hk]
      cases hb : ip.ctxs[v]!.allocBufs[op]? with
      | none => exact inv_simple hinv (fun _ _ => rfl) hnone
      | some b =>
        refine inv_of_shape hinv (fun _ _ => rfl) (fun o h => insert_res_off _ h)
          (fun o h => insert_res_off _ h) (fun o x hr hx => ?_) ?_
        · rw [(fresh_res hinv hr).1] at hx; cases hx
        · rintro o ⟨i, rfl⟩
          by_cases hi0 : i = 0
          · subst hi0; simp [Std.HashMap.getElem?_insert, bufOfVal]
          · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true,
              ↓reduceIte]
            rw [(fresh_res hinv ⟨i, rfl⟩).2.1, (fresh_res hinv ⟨i, rfl⟩).2.2]; rfl
    · -- view
      subst h
      have hkey : (ins[0]? >>= bufOfVal) = ((op.getOperands! ctx)[0]? >>= ip.fpBufOf v fs) := by
        have := mapM_option_getElem?_eq 0 hops
        rw [Array.getElem?_toList, Array.getElem?_toList] at this
        rw [this]
        cases h0 : (op.getOperands! ctx)[0]? with
        | none => rfl
        | some o =>
          have hmo : o ∈ (op.getOperands! ctx).toList := by
            rw [← Array.getElem?_toList] at h0; exact List.mem_of_getElem? h0
          have hs := mapM_option_isSome hops o hmo
          cases hl : ip.lookupVal v s st.vals o with
          | none => rw [hl] at hs; cases hs
          | some x =>
            simp only [Option.bind_eq_bind, Option.bind_some]
            rw [hl]; simp only [Option.bind_some]
            rw [bufAt_of_lookup hl]; exact hinv.sound.2 o
      have htv0 : (execView st op ins).vals[ValuePtr.opResult ⟨op, 0⟩]? = ins[0]? := by
        unfold execView
        split
        · next x hx => simp [hx]
        · next hx => rw [hx]; exact (fresh_res hinv ⟨0, rfl⟩).2.2
      have htv : ∀ o, ¬ ResOf op o → (execView st op ins).vals[o]? = st.vals[o]? := by
        intro o ho; unfold execView; split
        · exact insert_res_off _ ho
        · rfl
      have hres : ∀ i, i ≠ 0 → ((execView st op ins).vals[ValuePtr.opResult ⟨op, i⟩]? >>= bufOfVal) = none := by
        intro i hi0
        unfold execView; split
        · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true, ↓reduceIte]
          exact hnone _ ⟨i, rfl⟩
        · exact hnone _ ⟨i, rfl⟩
      simp only [IProgram.opFootprint, hk]
      cases hfb : (op.getOperands! ctx)[0]? >>= ip.fpBufOf v fs with
      | none =>
        rw [hfb] at hkey
        refine inv_of_shape hinv (fun _ _ => rfl) (fun _ _ => rfl) htv
          (fun o x hr hx => ?_) ?_
        · rw [(fresh_res hinv hr).1] at hx; cases hx
        · rintro o ⟨i, rfl⟩
          rw [(fresh_res hinv ⟨i, rfl⟩).2.1]
          by_cases hi0 : i = 0
          · subst hi0; rw [htv0, hkey]
          · exact hres i hi0
      | some b =>
        rw [hfb] at hkey
        refine inv_of_shape hinv (fun _ _ => rfl) (fun o ho => insert_res_off _ ho) htv
          (fun o x hr hx => ?_) ?_
        · rw [(fresh_res hinv hr).1] at hx; cases hx
        · rintro o ⟨i, rfl⟩
          by_cases hi0 : i = 0
          · subst hi0; rw [htv0, hkey]; simp
          · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true, ↓reduceIte]
            rw [(fresh_res hinv ⟨i, rfl⟩).2.1]
            exact hres i hi0
    · -- dealloc
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]; split <;> rfl
      rw [hfs]
      unfold IProgram.execDealloc at h
      split at h
      · cases h
      · split at h
        · cases h
        · simp only [Except.ok.injEq] at h
          subst h
          exact inv_simple hinv (fun _ _ => rfl) hnone
    · -- load
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]; split <;> rfl
      rw [hfs]
      unfold IProgram.execLoad at h
      simp only [bind, Except.bind] at h
      split at h
      · cases h
      · next bq _ =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        refine inv_simple hinv (fun o ho => insert_res_off _ ho) ?_
        rintro o ⟨i, rfl⟩
        by_cases hi0 : i = 0
        · subst hi0; simp only [Std.HashMap.getElem?_insert, beq_self_eq_true, ↓reduceIte]
          exact bufOfVal_noBuf _
        · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true, ↓reduceIte]
          exact hnone _ ⟨i, rfl⟩
    · -- store
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]; split <;> rfl
      rw [hfs]
      unfold IProgram.execStore at h
      simp only [bind, Except.bind] at h
      split at h
      · cases h
      · simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        exact inv_simple hinv (fun _ _ => rfl) hnone
    · -- affine.load
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]; split <;> rfl
      rw [hfs]
      unfold IProgram.execAffineLoad at h
      simp only [bind, Except.bind] at h
      split at h
      · cases h
      · next bq _ =>
        simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        refine inv_simple hinv (fun o ho => insert_res_off _ ho) ?_
        rintro o ⟨i, rfl⟩
        by_cases hi0 : i = 0
        · subst hi0; simp only [Std.HashMap.getElem?_insert, beq_self_eq_true, ↓reduceIte]
          exact bufOfVal_noBuf _
        · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true, ↓reduceIte]
          exact hnone _ ⟨i, rfl⟩
    · -- affine.store
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]; split <;> rfl
      rw [hfs]
      unfold IProgram.execAffineStore at h
      simp only [bind, Except.bind] at h
      split at h
      · cases h
      · simp only [pure, Except.pure, Except.ok.injEq] at h
        subst h
        exact inv_simple hinv (fun _ _ => rfl) hnone
    · -- arith
      have hrt : ∃ n f, t = { st with vals := insertResults st.vals op n f } ∧
          ∀ i x, f i = some x → bufOfVal x = none := by
        have h' := h
        unfold execArith at h'; dsimp only at h'
        split at h'
        · split at h'
          · simp only [Except.ok.injEq] at h'; subst h'
            refine ⟨_, _, rfl, fun i x hx => ?_⟩
            simp only [Option.map_eq_some_iff] at hx
            obtain ⟨r, _, rfl⟩ := hx; rfl
          · split at h'
            · cases h'
            · simp only [Except.ok.injEq] at h'; subst h'
              exact ⟨_, _, rfl, fun i x hx => by cases hx; rfl⟩
        · simp only [Except.ok.injEq] at h'; subst h'
          exact ⟨_, _, rfl, fun i x hx => by cases hx; split <;> rfl⟩
      have hsimple : BodyInv ip v s ops fs t := by
        obtain ⟨n, f, rfl, hf⟩ := hrt
        exact inv_simple hinv (fun o ho => insertResults_off _ _ _ _ ho)
          (fun o hr => insertResults_nobuf _ _ _ _ hf (hnone o hr))
      simp only [IProgram.opFootprint, hk]
      unfold IProgram.fpArith
      dsimp only
      split
      · next rs hrs =>
        split
        · next results hres =>
          have hall : ∀ o ∈ (op.getOperands! ctx).toList,
              ip.lookupVal v s st.vals o = some ((ip.fpValOf v fs o).getD .undef) := by
            intro o ho
            have := mapM_option_isSome hrs _ (List.mem_map_of_mem ho)
            cases hfv : ip.fpValOf v fs o with
            | none => simp [hfv, toRuntime?] at this
            | some x => exact hinv.sound.1 o x hfv
          have hins : ins.toList = (op.getOperands! ctx).toList.map
              fun o => (ip.fpValOf v fs o).getD .undef := by
            have := mapM_option_map hall
            rw [hops] at this; exact Option.some.inj this
          unfold execArith at h
          dsimp only at h
          rw [hins, hrs] at h
          simp only [hres, Except.ok.injEq] at h
          subst h
          refine inv_of_shape hinv (fun o ho => insertResults_off _ _ _ _ ho) (fun _ _ => rfl)
            (fun o ho => insertResults_off _ _ _ _ ho) (fun o x hr hx => ?_) (fun o hr => ?_)
          · rw [insertResults_congr st.vals fs.vals _ _ _
              (by rw [(fresh_res hinv hr).1, (fresh_res hinv hr).2.2])]
            exact hx
          · rw [(fresh_res hinv hr).2.1]
            refine insertResults_nobuf _ _ _ _ (fun i x hx => ?_) (hnone o hr)
            simp only [Option.map_eq_some_iff] at hx
            obtain ⟨r, _, rfl⟩ := hx; rfl
        · exact hsimple
      · exact hsimple
    · -- affine.apply
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]
      rw [hfs]
      unfold execAffineApply at h
      dsimp only at h
      have hres : ∀ x, bufOfVal x = none → ∀ o, ResOf op o →
          ((st.vals.insert (.opResult ⟨op, 0⟩) x)[o]? >>= bufOfVal) = none := by
        rintro x hx o ⟨i, rfl⟩
        by_cases hi0 : i = 0
        · subst hi0; simpa using hx
        · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true, ↓reduceIte]
          exact hnone _ ⟨i, rfl⟩
      split at h
      · cases h
      · split at h
        · split at h
          · simp only [Except.ok.injEq] at h
            subst h
            exact inv_simple hinv (fun o ho => insert_res_off _ ho)
              (hres _ (by simp [intVal, bufOfVal]))
          · cases h
          · cases h
        · simp only [Except.ok.injEq] at h
          subst h
          exact inv_simple hinv (fun o ho => insert_res_off _ ho) (hres _ rfl)
    · -- copyLike
      unfold execCopyLike at h
      dsimp only at h
      split at h
      · cases h
      · next sv dv hc =>
        split at h
        · cases h
        · split at h
          · cases h
          · simp only [Except.ok.injEq] at h
            subst h
            simp only [IProgram.opFootprint, hk, hc]
            by_cases htt : (opName ctx op == "bufferization.to_tensor") = true
            · simp only [htt, ↓reduceIte]
              refine inv_of_shape hinv (fun _ _ => rfl) (fun o ho => insert_res_off _ ho)
                (fun o ho => insert_res_off _ ho) (fun o x hr hx => ?_) ?_
              · rw [(fresh_res hinv hr).1] at hx; cases hx
              · rintro o ⟨i, rfl⟩
                by_cases hi0 : i = 0
                · subst hi0; simp [bufOfVal]
                · simp only [Std.HashMap.getElem?_insert, res_ne (Ne.symm hi0), Bool.false_eq_true,
                    ↓reduceIte]
                  rw [(fresh_res hinv ⟨i, rfl⟩).2.1, (fresh_res hinv ⟨i, rfl⟩).2.2]; rfl
            · simp only [htt, Bool.false_eq_true, ↓reduceIte]
              exact inv_simple hinv (fun _ _ => rfl) hnone
    · -- elementwise
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]
      rw [hfs]
      unfold IProgram.execElementwise at h
      dsimp only at h
      split at h
      · cases h
      · simp only [Except.ok.injEq] at h
        subst h
        exact inv_simple hinv (fun o ho => insertResults_off _ _ _ _ ho)
          (fun o hr => insertResults_nobuf _ _ _ _ (fun i x hx => by
            split at hx
            · cases hx; rfl
            · cases hx) (hnone o hr))
    · -- other
      have hfs : (ip.opFootprint ctx v bpos fs op).1 = fs := by
        simp only [IProgram.opFootprint, hk]
      rw [hfs]
      unfold IProgram.execOther at h
      dsimp only at h
      split at h
      · split at h
        · cases h
        · cases h
        · split at h
          · cases h
          · split at h
            · cases h
            · simp only [Except.ok.injEq] at h
              subst h
              exact inv_simple hinv (fun _ _ => rfl) hnone
      · split at h
        · cases h
        · simp only [Except.ok.injEq] at h
          subst h
          exact inv_simple hinv (fun o ho => insertResults_off _ _ _ _ ho)
            (fun o hr => insertResults_nobuf _ _ _ _ (fun i x hx => by
              split at hx
              · cases hx; rfl
              · cases hx) (hnone o hr))

/-! ### The finish of an `air.execute` or synchronous op -/

theorem insertYields_off (r : Std.HashMap (Nat × Nat) Val) (v : Nat) (xs : List Val) {k : Nat × Nat}
    (hk : k.1 ≠ v) : (insertYields r v xs)[k]? = r[k]? := by
  unfold insertYields
  generalize xs.zipIdx = l
  induction l generalizing r with
  | nil => rfl
  | cons p l ih =>
    simp only [List.foldl_cons]
    rw [ih]
    have : ((v, p.2 + 1) == k) = false := by
      simp only [beq_eq_false_iff_ne]; rintro rfl; exact hk rfl
    simp [Std.HashMap.getElem?_insert, this]

theorem insertYields_congr (r r' : Std.HashMap (Nat × Nat) Val) (v : Nat) (xs : List Val) {k : Nat × Nat}
    (h : r[k]? = r'[k]?) : (insertYields r v xs)[k]? = (insertYields r' v xs)[k]? := by
  unfold insertYields
  generalize xs.zipIdx = l
  induction l generalizing r r' with
  | nil => exact h
  | cons p l ih =>
    simp only [List.foldl_cons]
    apply ih
    simp only [Std.HashMap.getElem?_insert]
    split
    · rfl
    · exact h

/-- At a place of a real buffer, states agree on its memory. -/
theorem agreeAt_mem {ip : IProgram} {s s' : LState} {x : Loc} (hx : x.1 < ip.buffers.size) :
    LState.AgreeAt ip s s' x ↔ s.m.mem[x]? = s'.m.mem[x]? := by
  unfold LState.AgreeAt
  have h1 : x.1 ≠ ip.slotBuf := by simp only [IProgram.slotBuf]; omega
  have h2 : x.1 ≠ ip.resultBuf := by simp only [IProgram.resultBuf]; omega
  simp only [h1, h2, ↓reduceIte]

/-- At an event's results, states agree on all of them and on its offset. -/
theorem agreeAt_result {ip : IProgram} {s s' : LState} {u : Nat} :
    LState.AgreeAt ip s s' (ip.resultBuf, (u : Int)) ↔
      (∀ i : Nat, s.m.results[(u, i)]? = s'.m.results[(u, i)]?) ∧ s.shifts[u]? = s'.shifts[u]? := by
  unfold LState.AgreeAt
  have h1 : ip.resultBuf ≠ ip.slotBuf := by simp only [IProgram.resultBuf, IProgram.slotBuf]; omega
  simp only [h1, ↓reduceIte, Int.toNat_natCast]
  exact ⟨fun h => h (by omega), fun h _ => h⟩

/-- What is known before running holds when a body starts, whatever the state. -/
theorem bodyInv_init (ip : IProgram) (v : Nat) (s : MState) (ops : List OperationPtr)
    (hnodup : ops.Nodup)
    (henv : ∀ op ∈ ops, ∀ i, ip.ctxs[v]!.env[ValuePtr.opResult ⟨op, i⟩]? = none) (mem : _) (freed : _) :
    BodyInv ip v s ops {} { mem := mem, freed := freed } := by
  refine ⟨⟨fun o x hx => ?_, fun o => ?_⟩, fun _ _ _ => ⟨by simp, by simp, by simp⟩, hnodup, henv⟩
  · simp only [IProgram.fpValOf, Std.HashMap.getElem?_empty, Option.none_or] at hx
    simp only [IProgram.lookupVal, Std.HashMap.getElem?_empty, Option.none_or]
    cases he : ip.ctxs[v]!.env[o]? with
    | none => rw [he] at hx; cases hx
    | some h =>
      rw [he] at hx
      cases h with
      | val y => simp at hx; subst hx; simp [IProgram.resolveIn, MState.resolve]
      | tok _ => simp at hx
      | result _ _ => simp at hx
  · simp [IProgram.bufAt, IProgram.fpBufOf]

/-- What the finish of a body runs on: the body's ops, from the state's memory and deallocations. -/
def IProgram.bodyRun (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState)
    (ops : List OperationPtr) : Except String ExecSt :=
  ops.foldlM (ip.execOp ctx v s (ip.bodyPositions ctx v)) { mem := s.mem, freed := s.freed }

theorem finishExecute_eq (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState) {e : Event}
    (hev : ip.prog.events[v]? = some e) :
    ip.finishExecute ctx v s =
      match ip.bodyRun ctx v s e.body.toList with
      | .error m => { s with fault := some s!"event {v}{pathStr ip.ctxs[v]!.path}: {m}" }
      | .ok st =>
        match ip.yieldVals v s st e.yields with
        | none => { s with fault := some s!"event {v}{pathStr ip.ctxs[v]!.path}: {"it yields a value that was not available"}" }
        | some xs => { s with results := insertYields s.results v xs, mem := st.mem, freed := st.freed } := by
  have he : ip.prog.events[v]! = e := by
    rw [Array.getElem!_eq_getD, Array.getD_eq_getD_getElem?, hev]; rfl
  unfold IProgram.finishExecute IProgram.bodyRun
  rw [he, Array.foldlM_toList]
  rfl

/-- **The finish of an `air.execute` or synchronous op is framed by its footprint**
(`LabelFramed`): the body's ops and the results it yields. Given that the buffers its footprint
names are real buffers, that the results its body reads are of events it depends on, and that
its ops are each there once, define results not from outside, and take no async tokens. -/
theorem labelFramed_finish_execute (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (e : Event)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = none)
    (hep : ca.endpoints[v]? = none) (hev : ip.prog.events[v]? = some e)
    (hkind : e.kind = .execute ∨ e.kind = .syncOp)
    (hr0 : r0[v]?.getD [] = (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2)
    (hreal : ∀ a ∈ (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2,
      a.buf < ip.buffers.size)
    (hnt : ∀ op ∈ e.body.toList, ∀ o ∈ (op.getOperands! ctx).toList,
      Air.isAsyncToken (o.getType! ctx).val = false)
    (hnodup : e.body.toList.Nodup)
    (henv : ∀ op ∈ e.body.toList, ∀ i, ip.ctxs[v]!.env[ValuePtr.opResult ⟨op, i⟩]? = none)
    (hdep : ∀ (o : ValuePtr) (u j : Nat), ip.ctxs[v]!.env[o]? = some (HVal.result u j) →
      u ∈ ip.resultReads v) :
    LabelFramed ctx ip ca cm r0 (.finish v) := by
  -- The footprint: the event's results, and the body's.
  have hfx : finishExtra ip ca cm r0 v =
      (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 := by
    simp [finishExtra, hd, hep, hr0]
  have hwr : ∀ x, FDoes (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 .write x →
      Chan.lwritesBR (ip.labelRFp ca cm r0) (.finish v) x = true := by
    rintro x ⟨a, ha, hk, hb, hr⟩
    rw [lwritesBR_iff, labelRFp_finish]
    exact ⟨a, List.mem_append.mpr (.inr (by rw [hfx]; exact ha)), hk, hb, hr⟩
  have hrd : ∀ x, FDoes (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 .read x →
      Chan.lreadsBR (ip.labelRFp ca cm r0) (.finish v) x = true := by
    rintro x ⟨a, ha, hk, hb, hr⟩
    exact lreadsBR_of_mem (by rw [labelRFp_finish]; exact List.mem_append.mpr (.inr (by rw [hfx]; exact ha)))
      hk hb hr
  have hfire : ∀ s : LState, s.m.fault = none →
      ip.fireLabel ctx ca cm s (.finish v) = { s with m := ip.finishExecute ctx v s.m } := by
    intro s hf
    rw [fireLabel_finish ctx ip ca cm s v hf]
    simp only [hd, hi, hep, Bool.false_eq_true, ↓reduceIte]
    unfold IProgram.finish
    rcases hkind with hk | hk <;> simp [hf, hev, hk]
  -- The invariant along the body, with the ops still to run taking no async tokens.
  let Inv (m : MState) (ops : List OperationPtr) (fs : FpSt) (st : ExecSt) : Prop :=
    BodyInv ip v m ops fs st ∧ ∀ op ∈ ops, ∀ o ∈ (op.getOperands! ctx).toList,
      Air.isAsyncToken (o.getType! ctx).val = false
  have hstep : ∀ m m' : MState,
      (∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h → ip.resolveIn m h = ip.resolveIn m' h) →
      m.lenient = m'.lenient → m.freed = m'.freed →
      (∀ x, FDoes (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 .read x →
        m.mem[x]? = m'.mem[x]?) →
      StepOk (FDoes (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 .write)
        { mem := m.mem, freed := m.freed } { mem := m'.mem, freed := m'.freed }
        (ip.bodyRun ctx v m e.body.toList) (ip.bodyRun ctx v m' e.body.toList) := by
    intro m m' hres hlen hfr hm
    exact body_step ctx ip v hres hlen (ip.bodyPositions ctx v) (Inv m) (fun _ _ _ h => h.1.sound)
      (fun op ops fs st t h hex => ⟨execOp_inv ctx ip v m _ h.1 (h.2 op (List.mem_cons_self ..)) hex,
        fun op' hop' => h.2 op' (List.mem_cons_of_mem _ hop')⟩)
      e.body.toList hnt {} _ _ ⟨bodyInv_init ip v m _ hnodup henv _ _, hnt⟩ rfl hfr hm
  refine ⟨fun s hf hf1 x hx => ?_, fun s s' hf hf' hfr hlen ha => ?_⟩
  · -- What it does not say it writes stays.
    rw [hfire s hf] at hf1 ⊢
    have hsame := hstep s.m s.m (fun _ _ _ => rfl) rfl rfl (fun _ _ => rfl)
    simp only at hf1 ⊢
    rw [finishExecute_eq ctx ip v s.m hev] at hf1 ⊢
    cases hr : ip.bodyRun ctx v s.m e.body.toList with
    | error m => rw [hr] at hf1; simp at hf1
    | ok st =>
      rw [hr] at hf1 hsame
      simp only at hf1 ⊢
      cases hy : ip.yieldVals v s.m st e.yields with
      | none => rw [hy] at hf1; simp at hf1
      | some xs =>
        simp only [StepOk] at hsame
        obtain ⟨_, _, hoff, _⟩ := hsame
        dsimp only
        unfold LState.AgreeAt
        split
        · exact fun _ => rfl
        · split
          · next h1 h2 =>
            intro h0
            have hne : x.2.toNat ≠ v := by
              intro hxv
              apply absurd (finish_writes_self ip ca cm r0 v)
              have : x = (ip.resultBuf, (v : Int)) := by
                obtain ⟨x1, x2⟩ := x; simp only at h2 hxv ⊢; rw [h2]; congr 1; omega
              rw [← this, hx]; simp
            exact ⟨fun i => (insertYields_off _ _ _ hne).symm, rfl⟩
          · next h1 h2 =>
            exact ((hoff x fun hw => by rw [hwr x hw] at hx; cases hx).1).symm
  · -- From states agreeing where it says it reads, it ends agreeing where it says it writes.
    have hresults : ∀ u, u ∈ ip.resultReads v → ∀ i, s.m.results[(u, i)]? = s'.m.results[(u, i)]? :=
      fun u hu => (agreeAt_result.mp (ha _ (finish_reads_dep ip ca cm r0 v u hu))).1
    have hres : ∀ (o : ValuePtr) (h : HVal), ip.ctxs[v]!.env[o]? = some h →
        ip.resolveIn s.m h = ip.resolveIn s'.m h := by
      intro o h ho
      cases h with
      | result u j => simp only [IProgram.resolveIn, hresults u (hdep o u j ho) j]
      | val _ => rfl
      | tok _ => rfl
    have hm : ∀ x, FDoes (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 .read x →
        s.m.mem[x]? = s'.m.mem[x]? := by
      intro x hx
      obtain ⟨a, ha', _, hb, _⟩ := hx
      exact (agreeAt_mem (hb ▸ hreal a ha')).mp (ha x (hrd x ⟨a, ha', by assumption, hb, by assumption⟩))
    have hst := hstep s.m s'.m hres hlen hfr hm
    rw [hfire s hf, hfire s' hf']
    simp only
    rw [finishExecute_eq ctx ip v s.m hev, finishExecute_eq ctx ip v s'.m hev]
    have hyv : ∀ st : ExecSt, ip.yieldVals v s.m st e.yields = ip.yieldVals v s'.m st e.yields := by
      intro st
      unfold IProgram.yieldVals
      congr 1; funext y
      cases hy : ip.ctxs[v]!.env[y]? with
      | none => rfl
      | some h =>
        cases h with
        | result u j =>
          simp only [Option.bind_eq_bind, Option.bind_some, MState.resolve,
            hresults u (hdep y u j hy) j]
        | val _ => rfl
        | tok _ => rfl
    revert hst
    cases ip.bodyRun ctx v s.m e.body.toList <;> cases ip.bodyRun ctx v s'.m e.body.toList <;>
      simp only [StepOk] <;> intro hst
    all_goals try exact False.elim hst
    · subst hst; exact ⟨rfl, hfr, fun h => by simp at h⟩
    · next t t' =>
      obtain ⟨hv, hfr', _, hon⟩ := hst
      rw [hyv t]
      have hyv' : ip.yieldVals v s'.m t e.yields = ip.yieldVals v s'.m t' e.yields := by
        unfold IProgram.yieldVals; rw [hv]
      rw [hyv']
      cases ip.yieldVals v s'.m t' e.yields with
      | none => exact ⟨rfl, hfr, fun h => by simp at h⟩
      | some xs =>
        refine ⟨by simp only [hf, hf'], hfr', fun _ x hx => ?_⟩
        rcases finish_writes hx with rfl | ⟨a, ha', hk, hb, hr⟩
        · obtain ⟨hr1, hs1⟩ := agreeAt_result.mp (ha _ (finish_reads_self ip ca cm r0 v))
          exact agreeAt_result.mpr ⟨fun i => insertYields_congr _ _ _ _ (hr1 i), hs1⟩
        · rw [hfx] at ha'
          exact (agreeAt_mem (hb ▸ hreal a ha')).mpr (hon x ⟨a, ha', hk, hb, hr⟩)

/-! ### The finish of a DMA kept whole -/

theorem checkBounds_ok {t : MemRefType} {name : String} {ps : List Int}
    (h : checkBounds t name ps = .ok ()) : ∀ p ∈ ps, 0 ≤ p := by
  unfold checkBounds at h
  split at h
  · cases h
  · next hf =>
    intro p hp
    have h2 : t.inBounds p = true := by simpa using List.find?_eq_none.mp hf p hp
    simp only [MemRefType.inBounds, Bool.and_eq_true, decide_eq_true_eq] at h2
    exact h2.1

theorem checkExtent_ok {t : MemRefType} {name : String} {ps : List Int}
    (h : checkExtent t name ps = .ok ()) : ∀ p ∈ ps, p < (t.numel : Int) := by
  unfold checkExtent at h
  split at h
  · cases h
  · next hf =>
    intro p hp
    have := List.find?_eq_none.mp hf p hp
    simp only [decide_eq_true_eq] at this
    omega

theorem mapM_option_mono {α β : Type} {f g : α → Option β} (hfg : ∀ a b, f a = some b → g a = some b) :
    ∀ {l : List α} {ys : List β}, l.mapM f = some ys → l.mapM g = some ys
  | [], ys, h => h
  | a :: l, ys, h => by
    simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
      Option.some.injEq] at h ⊢
    obtain ⟨y, hy, ys', hl, rfl⟩ := h
    exact ⟨y, hfg a y hy, ys', mapM_option_mono hfg hl, rfl⟩

/-- Offsets, sizes and strides known before running are those at run time. -/
theorem dmaEntries_mono {f g : ValuePtr → Option Val} (hfg : ∀ vp x, f vp = some x → g vp = some x)
    {xs : Array (Int ⊕ ValuePtr)} {a : Array Int} (h : dmaEntries f xs = some a) :
    dmaEntries g xs = some a := by
  simp only [dmaEntries, Array.mapM_eq_mapM_toList] at h ⊢
  simp only [Functor.map, Option.map_eq_some_iff] at h ⊢
  obtain ⟨ys, hys, rfl⟩ := h
  refine ⟨ys, mapM_option_mono (fun y n hy => ?_) hys, rfl⟩
  cases y with
  | inl m => exact hy
  | inr vp =>
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hy ⊢
    obtain ⟨x, hx, hn⟩ := hy
    exact ⟨x, hfg vp x hx, hn⟩

/-- **What a DMA kept whole does when it runs**: its buffers as its operands name them, its
pattern from offsets, sizes and strides, every position it reads or writes in its buffer. -/
theorem dmaPlan_ok {ip : IProgram} {info : DmaInfo} {res : ValuePtr → Option Val}
    {freed : Std.HashSet Nat} {sb db : Nat} {stream : List (Option Int)} {dpos : List Int}
    (h : ip.dmaPlan info res freed = .ok (sb, stream, db, dpos)) :
    (res info.src.memref >>= bufOfVal) = some sb ∧ (res info.dst.memref >>= bufOfVal) = some db ∧
    (∃ so sz ss dO dz ds, dmaEntries res info.src.offsets = some so ∧
      dmaEntries res info.src.sizes = some sz ∧ dmaEntries res info.src.strides = some ss ∧
      dmaEntries res info.dst.offsets = some dO ∧ dmaEntries res info.dst.sizes = some dz ∧
      dmaEntries res info.dst.strides = some ds ∧
      dmaPattern info ip.buffers[sb]!.type ip.buffers[db]!.type (so, sz, ss, dO, dz, ds) =
        .ok (stream, dpos)) ∧
    (∀ p ∈ stream.filterMap id, 0 ≤ p ∧ p < (ip.buffers[sb]!.type.numel : Int)) ∧
    (∀ p ∈ dpos, 0 ≤ p ∧ p < (ip.buffers[db]!.type.numel : Int)) ∧
    stream.length = dpos.length := by
  unfold IProgram.dmaPlan at h
  cases hs : res info.src.memref >>= bufOfVal with
  | none => simp [hs] at h
  | some sb' =>
  cases hd : res info.dst.memref >>= bufOfVal with
  | none => simp [hs, hd] at h
  | some db' =>
  simp only [hs, hd] at h
  by_cases hf : (freed.contains sb' || freed.contains db') = true
  · simp [hf, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
  simp only [hf, Bool.false_eq_true, ↓reduceIte] at h
  cases e1 : dmaEntries res info.src.offsets with
  | none => simp [e1] at h
  | some so =>
  cases e2 : dmaEntries res info.src.sizes with
  | none => simp [e1, e2] at h
  | some sz =>
  cases e3 : dmaEntries res info.src.strides with
  | none => simp [e1, e2, e3] at h
  | some ss =>
  cases e4 : dmaEntries res info.dst.offsets with
  | none => simp [e1, e2, e3, e4] at h
  | some dO =>
  cases e5 : dmaEntries res info.dst.sizes with
  | none => simp [e1, e2, e3, e4, e5] at h
  | some dz =>
  cases e6 : dmaEntries res info.dst.strides with
  | none => simp [e1, e2, e3, e4, e5, e6] at h
  | some ds =>
  simp only [e1, e2, e3, e4, e5, e6] at h
  cases hp : dmaPattern info ip.buffers[sb']!.type ip.buffers[db']!.type (so, sz, ss, dO, dz, ds) with
  | error m => simp [hp, bind, Except.bind] at h
  | ok sd =>
  obtain ⟨stream', dpos'⟩ := sd
  simp only [hp, bind, Except.bind] at h
  split at h
  · have ht : ∀ m : String, (throw m : Except String Unit) = .error m := fun _ => rfl
    rw [ht] at h
    cases h
  rename_i hl
  cases b1 : checkBounds ip.buffers[sb']!.type ip.buffers[sb']!.name (stream'.filterMap id) with
  | error m => simp [b1] at h
  | ok u1 =>
  cases b2 : checkBounds ip.buffers[db']!.type ip.buffers[db']!.name dpos' with
  | error m => simp [b1, b2] at h
  | ok u2 =>
  cases x1 : checkExtent ip.buffers[sb']!.type ip.buffers[sb']!.name (stream'.filterMap id) with
  | error m => simp [b1, b2, x1] at h
  | ok u3 =>
  cases x2 : checkExtent ip.buffers[db']!.type ip.buffers[db']!.name dpos' with
  | error m => simp [b1, b2, x1, x2] at h
  | ok u4 =>
  simp only [b1, b2, x1, x2, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl, rfl⟩ := h
  refine ⟨rfl, rfl, ⟨so, sz, ss, dO, dz, ds, rfl, rfl, rfl, rfl, rfl, rfl, hp⟩, fun p hp' => ?_,
    fun p hp' => ?_, by simpa using hl⟩
  · exact ⟨checkBounds_ok b1 p hp', checkExtent_ok x1 p hp'⟩
  · exact ⟨checkBounds_ok b2 p hp', checkExtent_ok x2 p hp'⟩

/-- The buffer a DMA operand names when it runs is the one known before running. -/
theorem envBuf_of_res {ip : IProgram} {v : Nat} {s : MState} {vp : ValuePtr} {b : Nat}
    (h : (ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s) >>= bufOfVal = some b) : ip.envBuf v vp = some b := by
  unfold IProgram.envBuf
  cases he : ip.ctxs[v]!.env[vp]? with
  | none => rw [he] at h; simp at h
  | some hh =>
    rw [he] at h
    simp only [Option.bind_eq_bind, Option.bind_some] at h ⊢
    cases hh with
    | tok _ => simp [IProgram.resolveIn, MState.resolve] at h
    | val y =>
      simp only [IProgram.resolveIn, MState.resolve, Option.bind_some] at h
      cases y <;> simp_all [bufOfVal]
    | result e i =>
      simp only [IProgram.resolveIn, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨x, ⟨r, _, rfl⟩, hx⟩ := h
      split at hx
      · next b' hb => simp only [bufOfVal, Option.some.injEq] at hx; subst hx; simp [hb]
      · rw [bufOfVal_noBuf] at hx; cases hx

theorem res_of_envVal {ip : IProgram} {v : Nat} (s : MState) {vp : ValuePtr} {x : Val}
    (h : ip.envVal v vp = some x) : ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s = some x := by
  unfold IProgram.envVal at h
  cases he : ip.ctxs[v]!.env[vp]? with
  | none => rw [he] at h; cases h
  | some hh =>
    rw [he] at h
    cases hh with
    | val y => simpa [IProgram.resolveIn, MState.resolve] using h
    | tok _ => simp at h
    | result _ _ => simp at h

theorem dmaKnown_mono {f g : ValuePtr → Option Val} (hfg : ∀ vp x, f vp = some x → g vp = some x)
    {info : DmaInfo} {E : Array Int × Array Int × Array Int × Array Int × Array Int × Array Int}
    (h : dmaKnown f info = some E) : dmaKnown g info = some E := by
  simp only [dmaKnown, bind, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h ⊢
  obtain ⟨a1, h1, a2, h2, a3, h3, a4, h4, a5, h5, a6, h6, hE⟩ := h
  exact ⟨a1, dmaEntries_mono hfg h1, a2, dmaEntries_mono hfg h2, a3, dmaEntries_mono hfg h3,
    a4, dmaEntries_mono hfg h4, a5, dmaEntries_mono hfg h5, a6, dmaEntries_mono hfg h6, hE⟩

/-- **What a DMA kept whole is said to touch**, against what it does: the elements of its stream,
read; the positions it writes, written; and what it is said to write but may not, read. -/
theorem dmaFootprint_facts {ip : IProgram} {v : Nat} {s : MState} {info : DmaInfo}
    {freed : Std.HashSet Nat} {sb db : Nat} {stream : List (Option Int)} {dpos : List Int}
    (hstat : ip.staticDma v = none) (hinfo : ip.dmas[v]? = some info)
    (hplan : ip.dmaPlan info (fun vp => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s) freed =
      .ok (sb, stream, db, dpos)) :
    (∀ p ∈ stream.filterMap id, FDoes (ip.dmaFootprint v).1 .read (sb, p)) ∧
    (∀ p ∈ dpos, FDoes (ip.dmaFootprint v).1 .write (db, p)) ∧
    (∀ x, FDoes (ip.dmaFootprint v).1 .write x → (x.1 = db ∧ x.2 ∈ dpos) ∨
      FDoes (ip.dmaFootprint v).1 .read x) := by
  obtain ⟨hsb, hdb, ⟨so, sz, ss, dO, dz, ds, e1, e2, e3, e4, e5, e6, hpat⟩, hbs, hbd, -⟩ := dmaPlan_ok hplan
  have hi : ip.dmas[v]! = info := by
    rw [Std.HashMap.getElem!_eq_get!_getElem?, hinfo]; rfl
  have hk : dmaKnown (fun vp => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s) info =
      some (so, sz, ss, dO, dz, ds) := by
    unfold dmaKnown; rw [e1, e2, e3, e4, e5, e6]; rfl
  unfold IProgram.dmaFootprint
  simp only [IProgram.staticDmaPat_none hstat, hi, envBuf_of_res hsb, envBuf_of_res hdb]
  cases hks : dmaKnown (ip.envVal v) info with
  | none =>
    refine ⟨fun p hp => fdoes_whole (by simp [IProgram.wholeOf]) (hbs p hp).1 (hbs p hp).2,
      fun p hp => fdoes_whole (by simp [IProgram.wholeOf]) (hbd p hp).1 (hbd p hp).2, fun x hx => .inr ?_⟩
    obtain ⟨a, ha, hka, hba, hr⟩ := hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl
    · cases hka
    · exact ⟨⟨db, .read, [(0, (ip.buffers[db]!.type.numel : Int))]⟩, by simp, rfl, hba, hr⟩
    · cases hka
  | some E =>
    have := dmaKnown_mono (fun vp x h => res_of_envVal s h) hks
    rw [hk] at this
    cases this
    simp only [hpat]
    refine ⟨fun p hp => fdoes_runsOf (by simp) rfl hp, fun p hp => fdoes_runsOf (by simp) rfl hp,
      fun x hx => .inl ?_⟩
    obtain ⟨a, ha, hka, hba, hr⟩ := hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · cases hka
    · rw [inRanges_iff_cov, cov_runsOf_iff] at hr
      exact ⟨hba.symm, hr⟩

/-- **The finish of a DMA kept whole is framed by its footprint** (`LabelFramed`), given that
the buffers its footprint names are real buffers and that the results it reads are of events its
`dataDeps` list. -/
theorem labelFramed_finish_wholeDma (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (r0 : Array (List RAcc)) (v : Nat) (e : Event)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = none)
    (hep : ca.endpoints[v]? = none) (hev : ip.prog.events[v]? = some e)
    (hkind : e.kind = .dma ∨ e.kind = .dmaBlocking) (hstat : ip.staticDma v = none)
    (hr0 : r0[v]?.getD [] = (ip.dmaFootprint v).1)
    (hreal : ∀ a ∈ (ip.dmaFootprint v).1, a.buf < ip.buffers.size)
    (hdep : ∀ (o : ValuePtr) (u j : Nat), ip.ctxs[v]!.env[o]? = some (HVal.result u j) →
      u ∈ ip.resultReads v) :
    LabelFramed ctx ip ca cm r0 (.finish v) := by
  have hfx : finishExtra ip ca cm r0 v = (ip.dmaFootprint v).1 := by
    simp [finishExtra, hd, hep, hr0]
  have hwr : ∀ x, FDoes (ip.dmaFootprint v).1 .write x →
      Chan.lwritesBR (ip.labelRFp ca cm r0) (.finish v) x = true := by
    rintro x ⟨a, ha, hk, hb, hr⟩
    rw [lwritesBR_iff, labelRFp_finish]
    exact ⟨a, List.mem_append.mpr (.inr (by rw [hfx]; exact ha)), hk, hb, hr⟩
  have hrd : ∀ x, FDoes (ip.dmaFootprint v).1 .read x →
      Chan.lreadsBR (ip.labelRFp ca cm r0) (.finish v) x = true := by
    rintro x ⟨a, ha, hk, hb, hr⟩
    exact lreadsBR_of_mem (by rw [labelRFp_finish]; exact List.mem_append.mpr (.inr (by rw [hfx]; exact ha)))
      hk hb hr
  have hreal' : ∀ k x, FDoes (ip.dmaFootprint v).1 k x → x.1 < ip.buffers.size := by
    rintro k x ⟨a, ha, _, hb, _⟩; exact hb ▸ hreal a ha
  have hfire : ∀ s : LState, s.m.fault = none →
      ip.fireLabel ctx ca cm s (.finish v) = { s with m := ip.finishDma v s.m } := by
    intro s hf
    rw [fireLabel_finish ctx ip ca cm s v hf]
    simp only [hd, hi, hep, Bool.false_eq_true, ↓reduceIte]
    unfold IProgram.finish
    rcases hkind with hk | hk <;> simp [hf, hev, hk]
  -- The places it writes: those of its destination pattern.
  have hkeys : ∀ (db : Nat) (dpos : List Int) (vals : List Val) (y : Loc),
      y ∈ ((dpos.zip vals).map fun (p, x) => ((db, p), x)).map (·.1) → y.1 = db ∧ y.2 ∈ dpos := by
    intro db dpos vals y hy
    simp only [List.map_map, List.mem_map, Function.comp] at hy
    obtain ⟨⟨p, x⟩, hpx, rfl⟩ := hy
    exact ⟨rfl, (List.of_mem_zip hpx).1⟩
  refine ⟨fun s hf hf1 x hx => ?_, fun s s' hf hf' hfr hlen ha => ?_⟩
  · rw [hfire s hf] at hf1 ⊢
    simp only at hf1 ⊢
    unfold IProgram.finishDma at hf1 ⊢
    dsimp only at hf1 ⊢
    cases hinfo : ip.dmas[v]? with
    | none => rw [hinfo] at hf1; simp at hf1
    | some info =>
      rw [hinfo] at hf1
      simp only at hf1 ⊢
      cases hplan : ip.dmaPlan info (fun vp => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s.m) s.m.freed with
      | error m => rw [hplan] at hf1; simp at hf1
      | ok r =>
        obtain ⟨sb, stream, db, dpos⟩ := r
        have hfacts := dmaFootprint_facts hstat hinfo hplan
        simp only
        unfold LState.AgreeAt
        split
        · exact fun _ => rfl
        · split
          · exact fun _ => ⟨fun _ => rfl, rfl⟩
          · symm
            apply insertPairs_off
            rintro ⟨⟨y1, y2⟩, y⟩ hel hex
            obtain ⟨h1, h2⟩ := hkeys db dpos _ _ (List.mem_map_of_mem hel)
            simp only at h1 h2 hex
            subst h1 hex
            rw [hwr _ (hfacts.2.1 y2 h2)] at hx; cases hx
  · have hresults : ∀ u, u ∈ ip.resultReads v → ∀ i, s.m.results[(u, i)]? = s'.m.results[(u, i)]? :=
      fun u hu => (agreeAt_result.mp (ha _ (finish_reads_dep ip ca cm r0 v u hu))).1
    have hresF : (fun (vp : ValuePtr) => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s.m) =
        (fun (vp : ValuePtr) => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s'.m) := by
      funext vp
      cases ho : ip.ctxs[v]!.env[vp]? with
      | none => rfl
      | some h =>
        cases h with
        | result u j =>
          simp only [Option.bind_eq_bind, Option.bind_some, IProgram.resolveIn,
            hresults u (hdep vp u j ho) j]
        | val _ => rfl
        | tok _ => rfl
    rw [hfire s hf, hfire s' hf']
    simp only
    unfold IProgram.finishDma
    dsimp only
    rw [← hresF, ← hfr]
    cases hinfo : ip.dmas[v]? with
    | none => exact ⟨rfl, rfl, fun h => by simp at h⟩
    | some info =>
      simp only
      cases hplan : ip.dmaPlan info (fun vp => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s.m) s.m.freed with
      | error m => exact ⟨rfl, rfl, fun h => by simp at h⟩
      | ok r =>
        obtain ⟨sb, stream, db, dpos⟩ := r
        have hfacts := dmaFootprint_facts hstat hinfo hplan
        have hmem : ∀ x, FDoes (ip.dmaFootprint v).1 .read x → s.m.mem[x]? = s'.m.mem[x]? :=
          fun x hx => (agreeAt_mem (hreal' _ x hx)).mp (ha x (hrd x hx))
        have hvals : ip.streamVals s.m.mem sb stream = ip.streamVals s'.m.mem sb stream := by
          unfold IProgram.streamVals
          apply List.map_congr_left
          intro o ho
          cases o with
          | none => rfl
          | some p =>
            simp only
            rw [hmem _ (hfacts.1 p (List.mem_filterMap.mpr ⟨some p, ho, rfl⟩))]
        simp only
        rw [hvals]
        refine ⟨by simp only [hf, hf'], trivial, fun _ x hx => ?_⟩
        rcases finish_writes hx with rfl | ⟨a, ha', hk, hb, hr⟩
        · obtain ⟨hr1, hs1⟩ := agreeAt_result.mp (ha _ (finish_reads_self ip ca cm r0 v))
          exact agreeAt_result.mpr ⟨hr1, hs1⟩
        · rw [hfx] at ha'
          have hxw : FDoes (ip.dmaFootprint v).1 .write x := ⟨a, ha', hk, hb, hr⟩
          refine (agreeAt_mem (hreal' _ x hxw)).mpr ?_
          by_cases hkey : ∃ el ∈ ((dpos.zip (ip.streamVals s'.m.mem sb stream)).map fun (p, y) => ((db, p), y)), el.1 = x
          · exact insertPairs_on _ _ _ _ hkey
          · have hoff : ∀ el ∈ ((dpos.zip (ip.streamVals s'.m.mem sb stream)).map fun (p, y) => ((db, p), y)), el.1 ≠ x :=
              fun el hel hex => hkey ⟨el, hel, hex⟩
            rw [insertPairs_off _ _ _ hoff, insertPairs_off _ _ _ hoff]
            rcases hfacts.2.2 x hxw with ⟨h1, h2⟩ | hrx
            · -- A destination position: the copy writes it.
              exfalso
              have hlen := (dmaPlan_ok hplan).2.2.2.2.2
              obtain ⟨y, hy⟩ := mem_zip_left (l₂ := ip.streamVals s'.m.mem sb stream) h2
                (by simp [IProgram.streamVals, hlen])
              apply hkey
              refine ⟨((db, x.2), y), List.mem_map.mpr ⟨(x.2, y), hy, rfl⟩, ?_⟩
              obtain ⟨x1, x2⟩ := x; simp only at h1 ⊢; rw [h1]
            · exact hmem x hrx

/-! ### The footprints `footprintsR` gives -/

theorem footprintsR_get (ctx : IRContext OpCode) (ip : IProgram) {v : Nat} {e : Event}
    (hev : ip.prog.events[v]? = some e) :
    (ip.footprintsR ctx).1[v]?.getD [] = (ip.eventFootprint ctx v e).1 := by
  have hv : v < ip.prog.events.size := by
    rcases Array.getElem?_eq_some_iff.mp hev with ⟨h, _⟩; exact h
  have he : ip.prog.events[v] = e := by
    rw [Array.getElem?_eq_getElem hv] at hev; exact Option.some.inj hev
  simp [IProgram.footprintsR, hv, he]

/-- The footprint of an `air.execute` or synchronous op is its body's (`bodyFp`). -/
theorem footprintsR_execute (ctx : IRContext OpCode) (ip : IProgram) {v : Nat} {e : Event}
    (hev : ip.prog.events[v]? = some e) (hkind : e.kind = .execute ∨ e.kind = .syncOp) :
    (ip.footprintsR ctx).1[v]?.getD [] =
      (ip.bodyFp ctx v (ip.bodyPositions ctx v) e.body.toList {} []).2 := by
  rw [footprintsR_get ctx ip hev]
  unfold IProgram.eventFootprint IProgram.bodyFp
  rw [Array.foldl_toList]
  rcases hkind with hk | hk <;> simp only [hk] <;> rfl

/-- The footprint of a DMA is `dmaFootprint`'s. -/
theorem footprintsR_dma (ctx : IRContext OpCode) (ip : IProgram) {v : Nat} {e : Event}
    (hev : ip.prog.events[v]? = some e) (hkind : e.kind = .dma ∨ e.kind = .dmaBlocking) :
    (ip.footprintsR ctx).1[v]?.getD [] = (ip.dmaFootprint v).1 := by
  rw [footprintsR_get ctx ip hev]
  unfold IProgram.eventFootprint
  rcases hkind with hk | hk <;> simp only [hk]

/-! ### Checks of what the theorems assume

What the finish theorems assume of the extraction is static and decidable; each check below
implies it. -/

/-- The results event `v` reads from outside are of events `resultReads` lists. -/
def IProgram.depsOk (ip : IProgram) (v : Nat) : Bool :=
  ip.ctxs[v]!.env.toList.all fun (_, h) => match h with
    | .result u _ => (ip.resultReads v).contains u
    | _ => true

theorem depsOk_sound {ip : IProgram} {v : Nat} (h : ip.depsOk v = true) :
    ∀ (o : ValuePtr) (u j : Nat), ip.ctxs[v]!.env[o]? = some (HVal.result u j) → u ∈ ip.resultReads v := by
  intro o u j ho
  have hm := Std.HashMap.mem_toList_iff_getElem?_eq_some.mpr ho
  have := List.all_eq_true.mp h _ hm
  simpa using this

/-- A body's ops: each there once, defining no value from outside, taking no async token. -/
def IProgram.bodyOk (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (e : Event) : Bool :=
  decide e.body.toList.Nodup &&
  (ip.ctxs[v]!.env.toList.all fun (o, _) => match o with
    | .opResult r => !e.body.contains r.op
    | _ => true) &&
  e.body.toList.all fun op => (op.getOperands! ctx).toList.all fun o =>
    !Air.isAsyncToken (o.getType! ctx).val

theorem bodyOk_sound {ctx : IRContext OpCode} {ip : IProgram} {v : Nat} {e : Event}
    (h : ip.bodyOk ctx v e = true) :
    e.body.toList.Nodup ∧
    (∀ op ∈ e.body.toList, ∀ i, ip.ctxs[v]!.env[ValuePtr.opResult ⟨op, i⟩]? = none) ∧
    (∀ op ∈ e.body.toList, ∀ o ∈ (op.getOperands! ctx).toList,
      Air.isAsyncToken (o.getType! ctx).val = false) := by
  simp only [IProgram.bodyOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨hn, he⟩, ht⟩ := h
  refine ⟨hn, fun op hop i => ?_, fun op hop o ho => by simpa using ht op hop o ho⟩
  cases hx : ip.ctxs[v]!.env[ValuePtr.opResult ⟨op, i⟩]? with
  | none => rfl
  | some x =>
    have := he _ (Std.HashMap.mem_toList_iff_getElem?_eq_some.mpr hx)
    simp only [Bool.not_eq_true'] at this
    have hc : e.body.contains op = true := by simpa using hop
    rw [hc] at this; cases this

/-- The buffers a footprint names are real buffers. -/
def realBufs (ip : IProgram) (fp : List RAcc) : Bool := fp.all (·.buf < ip.buffers.size)

theorem realBufs_sound {ip : IProgram} {fp : List RAcc} (h : realBufs ip fp = true) :
    ∀ a ∈ fp, a.buf < ip.buffers.size := by
  intro a ha; simpa using List.all_eq_true.mp h a ha

/-- **The finish of an `air.execute` or synchronous op is framed by the footprint `footprintsR`
gives**, when the checks of what that assumes hold. -/
theorem labelFramed_finish_execute' (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (v : Nat) (e : Event)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = none)
    (hep : ca.endpoints[v]? = none) (hev : ip.prog.events[v]? = some e)
    (hkind : e.kind = .execute ∨ e.kind = .syncOp)
    (hok : (ip.depsOk v && ip.bodyOk ctx v e &&
      realBufs ip ((ip.footprintsR ctx).1[v]?.getD [])) = true) :
    LabelFramed ctx ip ca cm (ip.footprintsR ctx).1 (.finish v) := by
  simp only [Bool.and_eq_true] at hok
  obtain ⟨⟨hdeps, hbody⟩, hreal⟩ := hok
  obtain ⟨hn, henv, hnt⟩ := bodyOk_sound hbody
  have hfp := footprintsR_execute ctx ip hev hkind
  rw [hfp] at hreal
  exact labelFramed_finish_execute ctx ip ca cm _ v e hd hi hep hev hkind hfp
    (realBufs_sound hreal) hnt hn henv (depsOk_sound hdeps)

/-- **The finish of a DMA kept whole is framed by the footprint `footprintsR` gives**, when the
checks of what that assumes hold. -/
theorem labelFramed_finish_wholeDma' (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (v : Nat) (e : Event)
    (hd : cm.dmaEvents.contains v = false) (hi : ip.issues[v]? = none)
    (hep : ca.endpoints[v]? = none) (hev : ip.prog.events[v]? = some e)
    (hkind : e.kind = .dma ∨ e.kind = .dmaBlocking) (hstat : ip.staticDma v = none)
    (hok : (ip.depsOk v && realBufs ip ((ip.footprintsR ctx).1[v]?.getD [])) = true) :
    LabelFramed ctx ip ca cm (ip.footprintsR ctx).1 (.finish v) := by
  simp only [Bool.and_eq_true] at hok
  obtain ⟨hdeps, hreal⟩ := hok
  have hfp := footprintsR_dma ctx ip hev hkind
  rw [hfp] at hreal
  exact labelFramed_finish_wholeDma ctx ip ca cm _ v e hd hi hep hev hkind hstat hfp
    (realBufs_sound hreal) (depsOk_sound hdeps)

end

end AirFormal
