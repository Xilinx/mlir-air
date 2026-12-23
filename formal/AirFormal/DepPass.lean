module

public import AirFormal.DepRules

namespace AirFormal.DepPass

@[expose] public section

/-! # Parts of `air-dependency` that do not change its result

A model of the steps of `mlir/lib/Transform/AIRDependency.cpp` that collect dependency edges
(the second traversal) and of the first traversal's choice of what to wrap in an `air.execute`.
For each of the steps below there is a theorem that removing it leaves the result unchanged.

The model is over an abstract view of the IR (`IRView`): which op defines a value, which ops are
`air.execute`, the graph vertex of each op, and so on. What MLIR guarantees about these (an
`air.herd`'s induction variables are block arguments, for example) enters each theorem as a named
hypothesis. That the model follows the C++ is checked by reading it, not proven.

The graph is `DirectedAdjacencyMap`, whose edges are a `std::set` per vertex: adding an edge twice
adds it once, and the order edges are added in does not matter. Graphs here are lists of edges,
and the theorems are about which edges a list contains.
-/

abbrev Edges := List (Nat × Nat)

/-- What the second traversal reads of the IR. Values and ops are numbers. -/
structure IRView where
  /-- The op a value is a result of; `none` for a block argument. -/
  defOp : Nat → Option Nat
  isExecute : Nat → Bool
  /-- The graph vertex of an async op. -/
  vertex : Nat → Nat
  /-- The tokens an op already waits for in the IR. They do not change during the traversal. -/
  irDeps : Nat → List Nat
  /-- An op's async token. -/
  token : Nat → Nat
  /-- `DominanceInfo::properlyDominates`. -/
  dominates : Nat → Nat → Bool
  /-- The hierarchy op whose body region holds a value's definition, if any. -/
  hierOf : Nat → Option Nat
  /-- A hierarchy op's induction variables (`getIds()`). -/
  hierIds : Nat → List Nat

/-! ## Adding one dependency -/

/-- The edge `addAsyncDepToGraphIfNew(dep, op)` adds, if any. -/
def depEdge (ir : IRView) (dep op : Nat) : Option (Nat × Nat) :=
  if dep ∈ ir.irDeps op then none else (ir.defOp dep).map fun s => (ir.vertex s, ir.vertex op)

/-- `addAsyncDepToGraphIfNew(dep, op)`: if `op` already waits for `dep` in the IR, nothing;
otherwise an edge from the vertex of `dep`'s defining op, and nothing for a block argument. -/
def addDep (ir : IRView) (g : Edges) (dep op : Nat) : Edges :=
  if dep ∈ ir.irDeps op then g
  else match ir.defOp dep with
    | none => g
    | some s => (ir.vertex s, ir.vertex op) :: g

theorem mem_addDep {ir : IRView} {g : Edges} {dep op : Nat} {e : Nat × Nat} :
    e ∈ addDep ir g dep op ↔ e ∈ g ∨ depEdge ir dep op = some e := by
  unfold addDep depEdge
  by_cases h : dep ∈ ir.irDeps op
  · simp [h]
  · cases hd : ir.defOp dep <;> simp [h] <;> constructor <;> rintro (h | h) <;> simp_all

/-! ## Item: the induction-variable branch of `pushTileIndexAsDep` -/

/-- The C++ `else if` branch: a value whose definition is in a hierarchy op's body, compared with
each of the hierarchy's induction variables. -/
def hierBranch (ir : IRView) (g : Edges) (v op : Nat) : Edges :=
  match ir.hierOf v with
  | some h => (ir.hierIds h).foldl (fun g id => if id = v then addDep ir g v op else g) g
  | none => g

/-- `pushTileIndexAsDep(v, op)` as written. -/
def pushTileIndex (ir : IRView) (g : Edges) (v op : Nat) : Edges :=
  match ir.defOp v with
  | some d =>
    if ir.isExecute d then (if ir.dominates d op then addDep ir g (ir.token d) op else g)
    else hierBranch ir g v op
  | none => hierBranch ir g v op

/-- `pushTileIndexAsDep(v, op)` without the induction-variable branch. -/
def pushTileIndex' (ir : IRView) (g : Edges) (v op : Nat) : Edges :=
  match ir.defOp v with
  | some d => if ir.isExecute d && ir.dominates d op then addDep ir g (ir.token d) op else g
  | none => g

/-- In MLIR a hierarchy op's induction variables are block arguments of its body. -/
def IdsAreBlockArgs (ir : IRView) : Prop := ∀ h id, id ∈ ir.hierIds h → ir.defOp id = none

theorem hierBranch_eq (ir : IRView) (hids : IdsAreBlockArgs ir) (g : Edges) (v op : Nat) :
    hierBranch ir g v op = g := by
  unfold hierBranch
  cases hh : ir.hierOf v with
  | none => rfl
  | some h =>
    simp only
    -- Every step of the fold is the identity: an id equal to `v` is a block argument, and
    -- `addDep` adds nothing for a block argument.
    have step : ∀ (l : List Nat), (∀ id ∈ l, ir.defOp id = none) → ∀ g : Edges,
        l.foldl (fun g id => if id = v then addDep ir g v op else g) g = g := by
      intro l
      induction l with
      | nil => intro _ g; rfl
      | cons id rest ih =>
        intro hl g
        simp only [List.foldl_cons]
        have hrest := ih (fun x hx => hl x (List.mem_cons_of_mem _ hx))
        by_cases hid : id = v
        · subst hid
          have hnone : ir.defOp id = none := hl id (List.mem_cons_self ..)
          have : addDep ir g id op = g := by
            unfold addDep; split <;> simp [hnone]
          simp [this, hrest]
        · simp [hid, hrest]
    exact step _ (fun id hid => hids h id hid) g

/-- **The induction-variable branch of `pushTileIndexAsDep` does nothing.** -/
theorem pushTileIndex_eq (ir : IRView) (hids : IdsAreBlockArgs ir) (g : Edges) (v op : Nat) :
    pushTileIndex ir g v op = pushTileIndex' ir g v op := by
  unfold pushTileIndex pushTileIndex'
  cases hd : ir.defOp v with
  | none => simp [hierBranch_eq ir hids]
  | some d =>
    simp only
    by_cases he : ir.isExecute d <;> by_cases hdom : ir.dominates d op <;>
      simp [he, hdom, hierBranch_eq ir hids]

/-! ## Pushing a list of values -/

/-- The edge `pushTileIndex' v op` adds, if any. -/
def tileEdge (ir : IRView) (v op : Nat) : Option (Nat × Nat) :=
  match ir.defOp v with
  | some d => if ir.isExecute d && ir.dominates d op then depEdge ir (ir.token d) op else none
  | none => none

theorem mem_pushTileIndex' {ir : IRView} {g : Edges} {v op : Nat} {e : Nat × Nat} :
    e ∈ pushTileIndex' ir g v op ↔ e ∈ g ∨ tileEdge ir v op = some e := by
  unfold pushTileIndex' tileEdge
  cases ir.defOp v with
  | none => simp
  | some d =>
    simp only
    split
    · exact mem_addDep
    · simp

/-- Push each value of a list, in order. -/
def pushAll (ir : IRView) (g : Edges) (vs : List Nat) (op : Nat) : Edges :=
  vs.foldl (fun g v => pushTileIndex' ir g v op) g

theorem mem_pushAll {ir : IRView} {vs : List Nat} {op : Nat} :
    ∀ {g : Edges} {e : Nat × Nat},
      e ∈ pushAll ir g vs op ↔ e ∈ g ∨ ∃ v ∈ vs, tileEdge ir v op = some e := by
  induction vs with
  | nil => intro g e; simp [pushAll]
  | cons v rest ih =>
    intro g e
    simp only [pushAll, List.foldl_cons] at ih ⊢
    rw [ih, mem_pushTileIndex']
    constructor
    · rintro ((h | h) | ⟨w, hw, h⟩)
      · exact .inl h
      · exact .inr ⟨v, List.mem_cons_self .., h⟩
      · exact .inr ⟨w, List.mem_cons_of_mem _ hw, h⟩
    · rintro (h | ⟨w, hw, h⟩)
      · exact .inl (.inl h)
      · rcases List.mem_cons.mp hw with rfl | hw
        · exact .inl (.inr h)
        · exact .inr ⟨w, hw, h⟩

/-! ## Item: the second scalar loop of `traceTileIndices` -/

/-- The four loops of `traceTileIndices`, before its worklist: the dynamic offsets, sizes and
strides of what the op reads, of what it writes, and its scalar operands twice, as "ins" and as
"outs". -/
def tileLoops (ir : IRView) (g : Edges) (reads writes ins outs : List Nat) (op : Nat) : Edges :=
  pushAll ir (pushAll ir (pushAll ir (pushAll ir g reads op) writes op) ins op) outs op

/-- **The "outs" loop adds nothing.** `getPartialMemrefFromOp` fills the scalar "ins" and "outs"
from the same call (`getAllAccessedScalarOperandsFromOp`, `Dependency.cpp`), so they are equal,
and pushing a list again adds no edge. -/
theorem tileLoops_outs_redundant (ir : IRView) (g : Edges) (reads writes scalars : List Nat)
    (op : Nat) (e : Nat × Nat) :
    e ∈ tileLoops ir g reads writes scalars scalars op ↔
      e ∈ pushAll ir (pushAll ir (pushAll ir g reads op) writes op) scalars op := by
  unfold tileLoops
  rw [mem_pushAll (vs := scalars)]
  constructor
  · rintro (h | ⟨v, hv, h⟩)
    · exact h
    · exact mem_pushAll.mpr (.inr ⟨v, hv, h⟩)
  · exact .inl

/-! ## Item: the four loops of `traceTileIndices` before its worklist -/

/-- What the worklist of `traceTileIndices` reads of the IR. -/
structure WorkIR extends IRView where
  operands : Nat → List Nat
  isAsync : Nat → Bool
  hasRegions : Nat → Bool
  isToken : Nat → Bool

/-- The values the worklist reaches from `start`: tokens are skipped; through an op that is not
async and has no regions, its operands are reached. -/
inductive Reached (ir : WorkIR) (start : List Nat) : Nat → Prop
  | start {v : Nat} : v ∈ start → ir.isToken v = false → Reached ir start v
  | step {v d w : Nat} : Reached ir start v → ir.defOp v = some d → ir.isExecute d = false →
      ir.isAsync d = false → ir.hasRegions d = false → w ∈ ir.operands d →
      ir.isToken w = false → Reached ir start w

/-- The edges the worklist adds: `pushTileIndexAsDep` of every reached value an `air.execute`
defines. -/
def WorkEdge (ir : WorkIR) (start : List Nat) (op : Nat) (e : Nat × Nat) : Prop :=
  ∃ v d, Reached ir start v ∧ ir.defOp v = some d ∧ ir.isExecute d = true ∧
    tileEdge ir.toIRView v op = some e

/-- **The loops add no edge the worklist does not.** The worklist starts from the op's operands,
or for an `air.execute` from the values its body uses that are defined above it
(`getUsedValuesDefinedAbove`). The hypotheses say what MLIR gives:
* `hstart`: a value the loops push whose `air.execute` properly dominates `op` is in the start
  set: it is an operand of `op`, or, for an `air.execute`, used in its body and, since its
  definition dominates the execute, defined above it;
* `hnotok`: the values the loops push are offsets, sizes, strides or scalars, not tokens. -/
theorem loops_sub_worklist (ir : WorkIR) (start loops : List Nat) (op : Nat)
    (hstart : ∀ v ∈ loops, ∀ d, ir.defOp v = some d → ir.isExecute d = true →
      ir.dominates d op = true → v ∈ start)
    (hnotok : ∀ v ∈ loops, ir.isToken v = false)
    {e : Nat × Nat} (h : ∃ v ∈ loops, tileEdge ir.toIRView v op = some e) :
    WorkEdge ir start op e := by
  obtain ⟨v, hv, he⟩ := h
  unfold tileEdge at he
  cases hd : ir.defOp v with
  | none => simp [hd] at he
  | some d =>
    simp only [hd] at he
    by_cases hc : ir.isExecute d && ir.dominates d op
    · simp only [Bool.and_eq_true] at hc
      refine ⟨v, d, .start (hstart v hv d hd hc.1 hc.2) (hnotok v hv), hd, hc.1, ?_⟩
      simp [tileEdge, hd, hc.1, hc.2] at he ⊢
      exact he
    · simp [hc] at he

/-- So with the worklist after them, the loops can go: the graph has the same edges. -/
theorem tileLoops_redundant (ir : WorkIR) (start : List Nat) (g : Edges) (loops : List Nat)
    (op : Nat)
    (hstart : ∀ v ∈ loops, ∀ d, ir.defOp v = some d → ir.isExecute d = true →
      ir.dominates d op = true → v ∈ start)
    (hnotok : ∀ v ∈ loops, ir.isToken v = false) (e : Nat × Nat) :
    (e ∈ pushAll ir.toIRView g loops op ∨ WorkEdge ir start op e) ↔
      (e ∈ g ∨ WorkEdge ir start op e) := by
  rw [mem_pushAll]
  constructor
  · rintro ((h | h) | h)
    · exact .inl h
    · exact .inr (loops_sub_worklist ir start loops op hstart hnotok h)
    · exact .inr h
  · rintro (h | h)
    · exact .inl (.inl h)
    · exact .inr h

/-! ## Item: the `memref.dealloc` and `memref.copy` cases of the first traversal -/

/-- The ops the first traversal tells apart. -/
inductive OpKind where
  | dma | channel | linalg | call | dealloc | copy | hierarchy | alloc | other
deriving DecidableEq, Repr

/-- What the first traversal reads of a (not yet async) op. -/
structure OpDesc where
  kind : OpKind
  numResults : Nat
  hasMemrefOperand : Bool
  keepSync : Bool := false
  allocForReshape : Bool := false
  storeToReshapeAlloc : Bool := false
  isReshapeLike : Bool := false
  isLoopLike : Bool := false
  isOffsetSizeStride : Bool := false
  isMetadataOrAssume : Bool := false
  isTerminator : Bool := false

/-- What it makes of the op. -/
inductive Action where
  | asyncDma | asyncChannel | hierarchy | none
  | execute (withResult : Bool)
deriving DecidableEq, Repr

/-- `createAsyncExecute(op, type)` when the op has results, `createAsyncExecute(op)` otherwise. -/
def executeFor (o : OpDesc) : Action := .execute (o.numResults != 0)

/-- The last `else` of the chain: an op with a memref operand that is none of the excluded kinds. -/
def fallback (o : OpDesc) : Action :=
  if o.hasMemrefOperand && !o.storeToReshapeAlloc && !o.isReshapeLike && !o.isLoopLike &&
      !o.isOffsetSizeStride && !o.isMetadataOrAssume && !o.isTerminator
  then executeFor o else .none

/-- The first traversal's chain of cases, as written. -/
def firstTraversal (o : OpDesc) : Action :=
  match o.kind with
  | .dma => .asyncDma
  | .channel => if o.keepSync then .none else .asyncChannel
  | .linalg | .call | .dealloc => executeFor o
  | .copy => .execute false
  | .hierarchy => .hierarchy
  | .alloc => if o.allocForReshape then .none else executeFor o
  | .other => fallback o

/-- The chain without the `memref.dealloc` and `memref.copy` cases: both go to the last `else`. -/
def firstTraversal' (o : OpDesc) : Action :=
  match o.kind with
  | .dma => .asyncDma
  | .channel => if o.keepSync then .none else .asyncChannel
  | .linalg | .call => executeFor o
  | .hierarchy => .hierarchy
  | .alloc => if o.allocForReshape then .none else executeFor o
  | .dealloc | .copy | .other => fallback o

/-- What MLIR's `memref.dealloc` and `memref.copy` are: no results, a memref operand, and none of
the kinds the last `else` excludes (not a store, view, reshape, loop, metadata op or terminator). -/
def DeallocOrCopyFacts (o : OpDesc) : Prop :=
  (o.kind = .dealloc ∨ o.kind = .copy) → o.numResults = 0 ∧ o.hasMemrefOperand = true ∧
    o.storeToReshapeAlloc = false ∧ o.isReshapeLike = false ∧ o.isLoopLike = false ∧
    o.isOffsetSizeStride = false ∧ o.isMetadataOrAssume = false ∧ o.isTerminator = false

/-- **The `memref.dealloc` and `memref.copy` cases do what the last `else` does.** -/
theorem firstTraversal_eq (o : OpDesc) (hf : DeallocOrCopyFacts o) :
    firstTraversal o = firstTraversal' o := by
  unfold firstTraversal firstTraversal'
  cases hk : o.kind <;> simp only
  · obtain ⟨h0, hm, h1, h2, h3, h4, h5, h6⟩ := hf (.inl hk)
    simp [fallback, executeFor, h0, hm, h1, h2, h3, h4, h5, h6]
  · obtain ⟨h0, hm, h1, h2, h3, h4, h5, h6⟩ := hf (.inr hk)
    simp [fallback, executeFor, h0, hm, h1, h2, h3, h4, h5, h6]

/-! ## Item: `traceDeps`'s climb to the enclosing hierarchy op

When an op inside a hierarchy op `H` accesses one of `H`'s kernel arguments, `traceDeps` traces
`H`'s matching operand as if `H` accessed it (`traceDeps<air::HierarchyInterface>(…, hier,
dep_type)`), adding edges into `H`. `H` is a sink of the second traversal itself, and traces each
kernel operand by `getHierarchyArgAccess`: as read when the argument is accessed at all, and as
written when it is written. Both use the same trace of `H`'s operand, so the climb adds an edge `H`
does not only if the climb's mode is not one `H` traces with. -/

inductive Mode where
  | raw | wawWar
deriving DecidableEq, Repr

inductive ArgAccess where
  | none | read | write
deriving DecidableEq, Repr

/-- `getHierarchyArgAccess`: a write if some op in the body writes the argument (through views),
otherwise a read if some op reads it. -/
def argAccess (reads writes : Bool) : ArgAccess :=
  if writes then .write else if reads then .read else .none

/-- The modes `H` traces kernel operand `i` with, given its access. -/
def hierModes : ArgAccess → List Mode
  | .none => []
  | .read => [.raw]
  | .write => [.raw, .wawWar]

/-- The edges into `H`: `trace i m` is the trace of `H`'s operand `i` in mode `m` (whole operand,
and `traceDeps`'s own recursion through subviews and outer hierarchies). -/
def hierEdges (trace : Nat → Mode → Edges) (access : Nat → ArgAccess) (n : Nat) (e : Nat × Nat) :
    Prop :=
  ∃ i < n, ∃ m ∈ hierModes (access i), e ∈ trace i m

/-- **The climb adds no edge `H` does not.** An inner op reads argument `i` (the climb's mode is
`raw`) only if some op in the body reads it, and writes it (`wawWar`) only if some op writes it.
`getHierarchyArgAccess` sees those ops through the same read/write helpers
(`getAll{Read,Write}AccessedMemrefOperandsFromOp`) and views, so it reports at least a read, or a
write (`haccess`; it may report a write in more cases, which only adds modes). -/
theorem climb_sub_hier (trace : Nat → Mode → Edges) (access : Nat → ArgAccess)
    (bodyReads bodyWrites : Nat → Bool) (n : Nat)
    (haccess : ∀ i, (bodyReads i = true → access i ≠ .none) ∧
      (bodyWrites i = true → access i = .write))
    {i : Nat} (hi : i < n) {m : Mode}
    (hmode : (m = .raw → bodyReads i = true) ∧ (m = .wawWar → bodyWrites i = true))
    {e : Nat × Nat} (he : e ∈ trace i m) : hierEdges trace access n e := by
  refine ⟨i, hi, m, ?_, he⟩
  cases m with
  | raw =>
    have hne := (haccess i).1 (hmode.1 rfl)
    cases h : access i <;> simp_all [hierModes]
  | wawWar =>
    have hw := (haccess i).2 (hmode.2 rfl)
    simp [hw, hierModes]

/-- `getHierarchyArgAccess` as modelled by `argAccess` meets `climb_sub_hier`'s hypothesis. -/
theorem argAccess_spec (r w : Bool) :
    (r = true → argAccess r w ≠ .none) ∧ (w = true → argAccess r w = .write) := by
  constructor <;> intro h <;> cases r <;> cases w <;> simp_all [argAccess]

/-! ## Item: the graph updates after the third traversal

The graph is read in two places: `fillAIRDepListUsingGraphTR`, in the third traversal, writes each
op's dependency list from its predecessors; and `insertVertexBetweenTwoOps` reads `hasEdge` to
decide its own next change to the graph. Everything after the third traversal (loop-carried
dependencies, `addBranchDeps`, `enforceChannelFifoOrder`, the waits before bare ops) changes the
IR from the IR alone. So the IR the pass ends with does not depend on those graph updates. -/

/-- One step after the third traversal: how it changes the IR (from the IR alone), and how it
changes the graph (from the IR and the graph). -/
structure LateStep (IR G : Type) where
  ir : IR → IR
  graph : IR → G → G

/-- Run the steps with the graph updates. -/
def runLate {IR G : Type} : List (LateStep IR G) → IR × G → IR × G
  | [], s => s
  | st :: rest, (ir, g) => runLate rest (st.ir ir, st.graph ir g)

/-- Run the steps without them. -/
def runLateIR {IR G : Type} : List (LateStep IR G) → IR → IR
  | [], ir => ir
  | st :: rest, ir => runLateIR rest (st.ir ir)

/-- **The graph updates after the third traversal do not change the IR the pass ends with.** -/
theorem runLate_ir {IR G : Type} (steps : List (LateStep IR G)) (ir : IR) (g : G) :
    (runLate steps (ir, g)).1 = runLateIR steps ir := by
  induction steps generalizing ir g with
  | nil => rfl
  | cons st rest ih => exact ih (st.ir ir) (st.graph ir g)

/-! ## Item: filling the dependencies of a `wait_all` the input already had

`fillAIRDepListUsingGraphTR<air::WaitAllOp>` looks the op's vertex up in `wa_to_g`, which only the
fourth traversal fills. For a `wait_all` of the input the lookup default-inserts and returns vertex
`0`, so the op gets the predecessors of vertex `0`. -/

/-- The dependencies the fill gives such a `wait_all`. -/
def waitAllFill (g : DepGraph) : List Nat := g.predsOf 0

/-- **On a forward graph the fill adds nothing**: vertex `0` has no predecessor. The graph is
forward when every dependency points to an op the first traversal numbered earlier; the only
backward edges the second traversal makes are from an `air.execute` to an `air.execute` nested in
it, and the pass's output is then not valid IR in any case. -/
theorem waitAllFill_eq_nil {g : DepGraph} (hf : g.Forward) : waitAllFill g = [] := by
  unfold waitAllFill
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro u hu
  exact Nat.not_lt_zero _ (hf 0 u hu)

end

end AirFormal.DepPass
