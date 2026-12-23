module

public import AirFormal.Race

namespace AirFormal

@[expose] public section

/-! # The memory rule of `air-dependency`

`air-dependency`'s second traversal (`mlir/lib/Transform/AIRDependency.cpp`) makes each async
event wait for the earlier events that touch what it touches: RAW, WAR and WAW (D6). Stated over
the events of a program, numbered in program order, that is one rule: an event waits for every
earlier event it conflicts with. `conflictGraph` is that rule.

The rule is the least one that works. A forward graph is race-free exactly when it orders every
pair the rule orders (`raceFree_iff_reaches_conflictGraph`), so the order the rule builds is
contained in that of every race-free graph (`Reach.of_conflictGraph`). An edge a pass adds is
needed for race freedom only if removing it loses one of the rule's pairs
(`raceFree_eraseEdge_iff`); `edgeRedundantB` decides that.

This covers memory conflicts only. Channel order (D33) and an operation reading an execute's
result are separate rules.
-/

/-- The rule: event `v` waits for every earlier event it conflicts with. -/
def conflictGraph (n : Nat) (fp : Footprint) : DepGraph :=
  ⟨(Array.range n).map fun v => (List.range v).filter fun u => eventsConflictB fp u v⟩

namespace conflictGraph

@[simp] theorem size_eq (n : Nat) (fp : Footprint) : (conflictGraph n fp).size = n := by
  simp [conflictGraph, DepGraph.size]

theorem mem_predsOf {n : Nat} {fp : Footprint} {u v : Nat} :
    u ∈ (conflictGraph n fp).predsOf v ↔ v < n ∧ u < v ∧ EventsConflict fp u v := by
  simp only [DepGraph.predsOf, conflictGraph, Array.getElem?_map, Array.getElem?_range]
  by_cases hv : v < n
  · simp [hv, List.mem_filter, eventsConflictB_iff]
  · simp [hv]

theorem forward (n : Nat) (fp : Footprint) : (conflictGraph n fp).Forward :=
  fun _ _ h => (mem_predsOf.mp h).2.1

end conflictGraph

/-- **The rule is enough**: the graph it builds is race-free. -/
theorem raceFree_conflictGraph (n : Nat) (fp : Footprint) : RaceFree (conflictGraph n fp) fp := by
  intro u v hu hv hne hc
  simp only [conflictGraph.size_eq] at hu hv
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · exact .inl (.single (conflictGraph.mem_predsOf.mpr ⟨hv, hlt, hc⟩))
  · exact .inr (.single (conflictGraph.mem_predsOf.mpr ⟨hu, hlt, hc.symm⟩))

/-- **The rule is exact**: a forward graph is race-free if and only if every pair the rule orders
is ordered by one of its token paths. -/
theorem raceFree_iff_reaches_conflictGraph {g : DepGraph} {fp : Footprint} (hf : g.Forward) :
    RaceFree g fp ↔
      ∀ u v, u ∈ (conflictGraph g.size fp).predsOf v → DepGraph.Reach g u v := by
  constructor
  · intro h u v he
    obtain ⟨hv, hlt, hc⟩ := conflictGraph.mem_predsOf.mp he
    rcases h u v (Nat.lt_trans hlt hv) hv (Nat.ne_of_lt hlt) hc with r | r
    · exact r
    · exact absurd (r.le hf) (Nat.not_le_of_lt hlt)
  · intro h u v hu hv hne hc
    rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
    · exact .inl (h u v (conflictGraph.mem_predsOf.mpr ⟨hv, hlt, hc⟩))
    · exact .inr (h v u (conflictGraph.mem_predsOf.mpr ⟨hu, hlt, hc.symm⟩))

/-- **The rule is least**: every order the rule builds is an order of each race-free forward graph
over the same events. A pair a race-free graph orders beyond this is not needed against races. -/
theorem DepGraph.Reach.of_conflictGraph {g : DepGraph} {fp : Footprint} (hf : g.Forward)
    (hr : RaceFree g fp) {u v : Nat} (p : DepGraph.Reach (conflictGraph g.size fp) u v) :
    DepGraph.Reach g u v := by
  have edges := (raceFree_iff_reaches_conflictGraph hf).mp hr
  induction p with
  | refl => exact .refl _
  | step _ he ih => exact ih.trans (edges _ _ he)

/-! ### Deciding whether one edge is needed -/

namespace DepGraph

/-- `g` without the edge `u → v`. -/
def eraseEdge (g : DepGraph) (u v : Nat) : DepGraph :=
  ⟨g.preds.mapIdx fun w ps => if w = v then ps.filter (· ≠ u) else ps⟩

@[simp] theorem size_eraseEdge (g : DepGraph) (u v : Nat) : (g.eraseEdge u v).size = g.size := by
  simp [eraseEdge, size]

theorem predsOf_eraseEdge (g : DepGraph) (u v w : Nat) :
    (g.eraseEdge u v).predsOf w = if w = v then (g.predsOf w).filter (· ≠ u) else g.predsOf w := by
  simp only [predsOf, eraseEdge, Array.getElem?_mapIdx]
  cases g.preds[w]? <;> by_cases h : w = v <;> simp [h]

theorem eraseEdge_sub (g : DepGraph) {u v x w : Nat} (h : x ∈ (g.eraseEdge u v).predsOf w) :
    x ∈ g.predsOf w := by
  rw [predsOf_eraseEdge] at h
  split at h
  · exact (List.mem_filter.mp h).1
  · exact h

theorem Forward.eraseEdge {g : DepGraph} (hf : g.Forward) (u v : Nat) :
    (g.eraseEdge u v).Forward :=
  fun _ _ h => hf _ _ (eraseEdge_sub g h)

end DepGraph

/-- **When an edge can go**: without `u → v` the graph stays race-free exactly when every pair the
rule orders is still ordered. -/
theorem raceFree_eraseEdge_iff {g : DepGraph} {fp : Footprint} (hf : g.Forward) (u v : Nat) :
    RaceFree (g.eraseEdge u v) fp ↔
      ∀ a b, a ∈ (conflictGraph g.size fp).predsOf b → DepGraph.Reach (g.eraseEdge u v) a b := by
  have := raceFree_iff_reaches_conflictGraph (fp := fp) (hf.eraseEdge u v)
  simpa using this

/-- Decides `raceFree_eraseEdge_iff`'s right-hand side. -/
def edgeRedundantB (g : DepGraph) (fp : Footprint) (u v : Nat) : Bool :=
  let h := g.eraseEdge u v
  (List.range g.size).all fun b =>
    (List.range b).all fun a => !eventsConflictB fp a b || h.reachB a b

theorem raceFree_of_edgeRedundantB {g : DepGraph} {fp : Footprint} (hf : g.Forward) {u v : Nat}
    (h : edgeRedundantB g fp u v = true) : RaceFree (g.eraseEdge u v) fp := by
  rw [raceFree_eraseEdge_iff hf]
  intro a b he
  obtain ⟨hb, hab, hc⟩ := conflictGraph.mem_predsOf.mp he
  simp only [edgeRedundantB, List.all_eq_true, List.mem_range, Bool.or_eq_true,
    Bool.not_eq_true'] at h
  rcases h b hb a hab with hn | hr
  · exact absurd (eventsConflictB_iff.mpr hc) (by simp [hn])
  · exact DepGraph.reach_of_reachB hr

theorem edgeRedundantB_of_raceFree {g : DepGraph} {fp : Footprint} (hf : g.Forward) {u v : Nat}
    (h : RaceFree (g.eraseEdge u v) fp) : edgeRedundantB g fp u v = true := by
  have hall := (raceFree_eraseEdge_iff hf u v).mp h
  simp only [edgeRedundantB, List.all_eq_true, List.mem_range, Bool.or_eq_true,
    Bool.not_eq_true']
  intro b hb a hab
  cases hc : eventsConflictB fp a b
  · exact .inl rfl
  · exact .inr (DepGraph.reachB_of_reach (hf.eraseEdge u v)
      (hall a b (conflictGraph.mem_predsOf.mpr ⟨hb, hab, eventsConflictB_iff.mp hc⟩)))

/-- **The edge decision is exact**: `edgeRedundantB` is true if and only if the graph without the
edge is race-free. -/
theorem edgeRedundantB_iff {g : DepGraph} {fp : Footprint} (hf : g.Forward) (u v : Nat) :
    edgeRedundantB g fp u v = true ↔ RaceFree (g.eraseEdge u v) fp :=
  ⟨raceFree_of_edgeRedundantB hf, edgeRedundantB_of_raceFree hf⟩

end

end AirFormal
