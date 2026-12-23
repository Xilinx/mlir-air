module

public import AirFormal.ChanFast
public import AirFormal.ChanDecide
public import AirFormal.ChanChunk

namespace AirFormal

@[expose] public section

/-! # D80: the iterations of a parallel loop may run in any order

`scf.parallel`, `scf.forall` and `affine.parallel` mean what upstream says (SEMANTICS.md D80): the
iterations may run in any order, one at a time or overlapping. An implementation that runs them one
at a time in some order makes each later iteration wait for the blocking ops of the earlier ones.
That is the program `serialize p s`: the same streams, and the graph with edges from every blocking
event of an iteration to every event of each iteration placed after it. A program is deadlock-free
under D80 when every such program completes.

This file proves:

- `complete_of_potential`: a program with the same streams as one that completes, waiting for no
  label outside the completed execution, completes when a potential strictly increases along what
  each label waits for (`hbPreds`);
- `potential_of_acyclic`: on a finite set, a relation without cycles has such a potential;
- `serialize_completes`: when `p` completes and the iteration graph `Gss` has no cycle, every order
  of the iterations completes.
-/

namespace Chan

/-! ### Enabledness carries over to a program that waits for more -/

theorem sentLabel_sent {p : Prog} {F : List Label} {k : Nat} (h : sentLabel p k ∈ F) : Sent F k := by
  unfold sentLabel at h
  split at h
  · split at h
    · exact Or.inl h
    · exact Or.inr h
  · exact Or.inl h

theorem gotLabel_got {p : Prog} {F : List Label} {k i : Nat} (h : gotLabel p k i ∈ F) : Got F k i := by
  unfold gotLabel at h
  split at h
  · split at h
    · exact Or.inl h
    · exact Or.inr h
  · exact Or.inl h

theorem mem_hbPreds_read_src {p : Prog} {k s : Nat} {e : Elem} (hk : p.elems[k]? = some e)
    (hs : e.src = some s) : Label.start s ∈ hbPreds p (.read k) := by
  simp [hbPreds, hk, hs, optL]

theorem mem_hbPreds_read_prev {p : Prog} {k j : Nat} {e : Elem} (hk : p.elems[k]? = some e)
    (hj : e.prev = some j) : Label.read j ∈ hbPreds p (.read k) := by
  simp [hbPreds, hk, hj, optL]

/-- **What a label waits for, fired, enables it** when it is enabled in some state. -/
theorem en_of_hbPreds_fired {p : Prog} {F F' : List Label} {l : Label} (he : En p F' l)
    (hpre : ∀ z ∈ hbPreds p l, z ∈ F) : En p F l := by
  cases l with
  | start v =>
    refine ⟨he.1, fun u hu => hpre _ ?_⟩
    simp only [hbPreds, List.mem_map]
    exact ⟨u, hu, rfl⟩
  | finish v =>
    obtain ⟨hlt, _, hel⟩ := he
    refine ⟨hlt, hpre _ (by simp [hbPreds]), fun k e hk => ⟨fun hs => ?_, fun i hd => ?_⟩⟩
    · exact sentLabel_sent (hpre _ (mem_hbPreds_finish_sent hk hs))
    · exact gotLabel_got (hpre _ (mem_hbPreds_finish_got hk hd))
  | read k =>
    obtain ⟨e, hk, ⟨s, hs, _⟩, _⟩ := he
    refine ⟨e, hk, ⟨s, hs, hpre _ (mem_hbPreds_read_src hk hs)⟩, fun j hj =>
      hpre _ (mem_hbPreds_read_prev hk hj)⟩
  | push k =>
    obtain ⟨e, hk, hb, _, _⟩ := he
    refine ⟨e, hk, hb, hpre _ (by simp [hbPreds, hk]), fun j hj => sentLabel_sent (p := p) (hpre _ ?_)⟩
    simp [hbPreds, hk, hj, optL]
  | pull k i =>
    obtain ⟨e, hk, hb, ⟨d, hd, _⟩, _, _⟩ := he
    refine ⟨e, hk, hb, ⟨d, hd, hpre _ (by simp [hbPreds, hk, hd])⟩,
      hpre _ (by simp [hbPreds, hk]), fun j hj => gotLabel_got (p := p) (hpre _ ?_)⟩
    simp [hbPreds, hk, hj, optL]
  | xfer k =>
    obtain ⟨e, hk, hb, _, ⟨hne, hall⟩, _⟩ := he
    refine ⟨e, hk, hb, hpre _ (by simp [hbPreds, hk]), ⟨hne, fun o ho => ?_⟩, fun j hj i hi =>
      gotLabel_got (p := p) (hpre _ ?_)⟩
    · obtain ⟨d, rfl, _⟩ := hall o ho
      refine ⟨d, rfl, hpre _ ?_⟩
      simp only [hbPreds, hk]
      exact List.mem_cons_of_mem _ (List.mem_append_left _
        (List.mem_map.mpr ⟨d, List.mem_filterMap.mpr ⟨some d, ho, rfl⟩, rfl⟩))
    · simp only [hbPreds, hk, hj]
      exact List.mem_cons_of_mem _ (List.mem_append_right _
        (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩))

/-- Two programs with the same streams and events, where `q` may wait for more. -/
structure SameStreams (p q : Prog) : Prop where
  elems : q.elems = p.elems
  size : q.graph.size = p.graph.size

theorem SameStreams.sentLabel {p q : Prog} (h : SameStreams p q) (k : Nat) :
    sentLabel q k = sentLabel p k := by
  simp [Chan.sentLabel, h.elems]

theorem SameStreams.gotLabel {p q : Prog} (h : SameStreams p q) (k i : Nat) :
    gotLabel q k i = gotLabel p k i := by
  simp [Chan.gotLabel, h.elems]

theorem SameStreams.sentLabelF {p q : Prog} (h : SameStreams p q) :
    Chan.sentLabel q = Chan.sentLabel p := funext h.sentLabel

theorem SameStreams.gotLabelF {p q : Prog} (h : SameStreams p q) :
    Chan.gotLabel q = Chan.gotLabel p := funext fun k => funext (h.gotLabel k)

/-- Only an event's start waits for other events; the rest waits for the same labels. -/
theorem SameStreams.hbPreds {p q : Prog} (h : SameStreams p q) {l : Label}
    (hl : ∀ v, l ≠ .start v) : Chan.hbPreds q l = Chan.hbPreds p l := by
  cases l with
  | start v => exact absurd rfl (hl v)
  | finish v =>
    simp only [Chan.hbPreds, h.elems, h.sentLabelF, h.gotLabelF]
  | read k => simp only [Chan.hbPreds, h.elems]
  | push k => simp only [Chan.hbPreds, h.elems, h.sentLabelF]
  | pull k i => simp only [Chan.hbPreds, h.elems, h.gotLabelF]
  | xfer k => simp only [Chan.hbPreds, h.elems, h.gotLabelF]

theorem SameStreams.en {p q : Prog} (h : SameStreams p q) {F : List Label} {l : Label}
    (hl : ∀ v, l ≠ .start v) (he : En p F l) : En q F l := by
  cases l with
  | start v => exact absurd rfl (hl v)
  | finish v =>
    obtain ⟨hlt, hs, hel⟩ := he
    exact ⟨h.size ▸ hlt, hs, fun k e hk => hel k e (h.elems ▸ hk)⟩
  | read k => obtain ⟨e, hk, rest⟩ := he; exact ⟨e, h.elems ▸ hk, rest⟩
  | push k => obtain ⟨e, hk, rest⟩ := he; exact ⟨e, h.elems ▸ hk, rest⟩
  | pull k i => obtain ⟨e, hk, rest⟩ := he; exact ⟨e, h.elems ▸ hk, rest⟩
  | xfer k => obtain ⟨e, hk, rest⟩ := he; exact ⟨e, h.elems ▸ hk, rest⟩

/-- **Enabledness carries over**: a label enabled in `p` in some state is enabled in `q` once what
it waits for in `q` has fired. -/
theorem en_transfer {p q : Prog} (h : SameStreams p q) {F F' : List Label} {l : Label}
    (he : En p F' l) (hpre : ∀ z ∈ Chan.hbPreds q l, z ∈ F) : En q F l := by
  by_cases hs : ∃ v, l = .start v
  · obtain ⟨v, rfl⟩ := hs
    refine ⟨h.size ▸ he.1, fun u hu => hpre _ ?_⟩
    simp only [Chan.hbPreds, List.mem_map]
    exact ⟨u, hu, rfl⟩
  · have hl : ∀ v, l ≠ .start v := fun v e => hs ⟨v, e⟩
    rw [h.hbPreds hl] at hpre
    exact h.en hl (en_of_hbPreds_fired he hpre)

/-! ### A completed execution, reordered by a potential -/

theorem Run.nodup_of_nil {p : Prog} {t G : List Label} (r : Run p [] t G) : t.Nodup := r.nodup

/-- Fire `u` in order, from the labels `pre` fired before it. -/
theorem run_of_sorted {p q : Prog} (h : SameStreams p q) {G : List Label} (hi : Inv p G)
    (μ : Label → Nat) :
    ∀ (u pre : List Label), (pre ++ u).Nodup → (∀ l ∈ u, l ∈ G) →
      (u.Pairwise fun a b => μ a ≤ μ b) →
      (∀ l ∈ u, ∀ z ∈ Chan.hbPreds q l, μ z < μ l ∧ (z ∈ pre ∨ z ∈ u)) →
      Run q pre u (u.reverse ++ pre) := by
  intro u
  induction u with
  | nil => intro pre _ _ _ _; simpa using Run.nil pre
  | cons l u ih =>
    intro pre hnd hG hsort hcl
    have hl : l ∉ pre := by
      intro hm
      have := List.nodup_append.mp hnd
      exact this.2.2 l hm l (List.mem_cons_self ..) rfl
    have hen : En q pre l := by
      apply en_transfer h (hi l (hG l (List.mem_cons_self ..)))
      intro z hz
      obtain ⟨hlt, hz'⟩ := hcl l (List.mem_cons_self ..) z hz
      rcases hz' with hz' | hz'
      · exact hz'
      · exfalso
        rcases List.mem_cons.mp hz' with rfl | hz'
        · exact Nat.lt_irrefl _ hlt
        · have := (List.pairwise_cons.mp hsort).1 z hz'
          omega
    have rest := ih (l :: pre) (List.perm_middle.nodup_iff.mp hnd)
      (fun x hx => hG x (List.mem_cons_of_mem _ hx)) (List.pairwise_cons.mp hsort).2
      (fun x hx z hz => by
        obtain ⟨hlt, hz'⟩ := hcl x (List.mem_cons_of_mem _ hx) z hz
        refine ⟨hlt, ?_⟩
        rcases hz' with hz' | hz'
        · exact Or.inl (List.mem_cons_of_mem _ hz')
        · rcases List.mem_cons.mp hz' with rfl | hz'
          · exact Or.inl (List.mem_cons_self ..)
          · exact Or.inr hz')
    have : u.reverse ++ l :: pre = (l :: u).reverse ++ pre := by simp
    rw [← this]
    exact .cons hen hl rest

/-- **A potential gives an execution**: when `p` completes with `t`, `q` has the same streams,
everything `q` makes a label of `t` wait for is in `t`, and a potential strictly increases along it,
then `q` completes. -/
theorem complete_of_potential {p q : Prog} (h : SameStreams p q) {t G : List Label}
    (r : Run p [] t G) (hd : Done p G) (μ : Label → Nat)
    (hcl : ∀ l ∈ t, ∀ z ∈ Chan.hbPreds q l, z ∈ t ∧ μ z < μ l) :
    ∃ t' G', Run q [] t' G' ∧ Done q G' := by
  let le : Label → Label → Bool := fun a b => decide (μ a ≤ μ b)
  let s := t.mergeSort le
  have hperm : s.Perm t := List.mergeSort_perm t le
  have hsort : s.Pairwise fun a b => le a b = true :=
    List.pairwise_mergeSort (fun a b c hab hbc => by simp [le] at *; omega)
      (fun a b => by simp [le]; omega) t
  have hsort' : s.Pairwise fun a b => μ a ≤ μ b := hsort.imp (fun h => by simpa [le] using h)
  have hmemG : ∀ x, x ∈ G ↔ x ∈ t := fun x => by simpa using r.mem x
  have hi : Inv p G := r.inv Inv.nil
  have rq := run_of_sorted h hi μ s [] (by simpa using hperm.nodup_iff.mpr r.nodup)
    (fun l hl => (hmemG l).mpr (hperm.mem_iff.mp hl)) hsort'
    (fun l hl z hz => by
      obtain ⟨hzt, hlt⟩ := hcl l (hperm.mem_iff.mp hl) z hz
      exact ⟨hlt, Or.inr (hperm.mem_iff.mpr hzt)⟩)
  refine ⟨s, s.reverse ++ [], rq, fun v hv => ?_⟩
  have hf : Label.finish v ∈ t := (hmemG _).mp (hd v (h.size ▸ hv))
  simpa using hperm.mem_iff.mpr hf

/-! ### A potential from the absence of cycles -/

theorem countP_lt {α : Type} (P Q : α → Prop) [DecidablePred P] [DecidablePred Q] :
    ∀ (l : List α), (∀ x ∈ l, P x → Q x) → (∃ x ∈ l, Q x ∧ ¬ P x) →
      l.countP (fun x => decide (P x)) < l.countP (fun x => decide (Q x)) := by
  intro l
  induction l with
  | nil => intro _ ⟨x, hx, _⟩; cases hx
  | cons a l ih =>
    intro hsub ⟨x, hx, hq, hp⟩
    have hle : l.countP (fun x => decide (P x)) ≤ l.countP (fun x => decide (Q x)) :=
      List.countP_mono_left (fun y hy h => by simpa using hsub y (List.mem_cons_of_mem _ hy) (by simpa using h))
    simp only [List.countP_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · have : ¬ P x := hp
      simp [hq, this]
      omega
    · have := ih (fun y hy h => hsub y (List.mem_cons_of_mem _ hy) h) ⟨x, hx, hq, hp⟩
      by_cases hpa : P a
      · simp [hpa, hsub a (List.mem_cons_self ..) hpa]; omega
      · by_cases hqa : Q a <;> simp [hpa, hqa] <;> omega

open Classical in
/-- **No cycle, a potential**: the number of elements of `S` that reach a label. -/
theorem potential_of_acyclic (S : List Label) (E : Label → Label → Prop)
    (hac : ∀ x ∈ S, ¬ Relation.TransGen E x x)
    (hclosed : ∀ z l, E z l → l ∈ S → z ∈ S) :
    ∃ μ : Label → Nat, ∀ z l, l ∈ S → E z l → μ z < μ l := by
  refine ⟨fun l => S.countP (fun x => decide (Relation.TransGen E x l)), fun z l hl hzl => ?_⟩
  apply countP_lt
  · intro x _ hx
    exact .tail hx hzl
  · exact ⟨z, hclosed z l hzl hl, .single hzl, hac z (hclosed z l hzl hl)⟩

/-! ### Closures -/

/-- The reflexive and transitive closure. -/
inductive RT {α : Type} (r : α → α → Prop) : α → α → Prop
  | refl (a : α) : RT r a a
  | head {a b c : α} : r a b → RT r b c → RT r a c

theorem RT.tail {α : Type} {r : α → α → Prop} {a b c : α} (h : RT r a b) (hbc : r b c) : RT r a c := by
  induction h with
  | refl => exact .head hbc (.refl _)
  | head hab _ ih => exact .head hab (ih hbc)

theorem RT.trans {α : Type} {r : α → α → Prop} {a b c : α} (h₁ : RT r a b) (h₂ : RT r b c) : RT r a c := by
  induction h₁ with
  | refl => exact h₂
  | head hab _ ih => exact .head hab (ih h₂)

theorem RT.of_tg {α : Type} {r : α → α → Prop} {a b : α} (h : Relation.TransGen r a b) : RT r a b := by
  induction h with
  | single h => exact .head h (.refl _)
  | tail _ h ih => exact ih.tail h

theorem tg_head {α : Type} {r : α → α → Prop} {a b c : α} (h : r a b) (h₂ : Relation.TransGen r b c) :
    Relation.TransGen r a c := by
  induction h₂ with
  | single h' => exact .tail (.single h) h'
  | tail _ h' ih => exact .tail ih h'

theorem tg_of_rtg_tg {α : Type} {r : α → α → Prop} {a b c : α} (h₁ : RT r a b)
    (h₂ : Relation.TransGen r b c) : Relation.TransGen r a c := by
  induction h₁ with
  | refl => exact h₂
  | head hab _ ih => exact tg_head hab (ih h₂)

/-! ### Running the iterations of parallel loops one at a time -/

/-- An iteration: the number of a parallel loop instance and the iteration's point. -/
abbrev Node := Nat × List Int

/-- The iterations of a program's parallel loops: which events are blocking (an iteration's later
iterations wait for them), and the iterations each event is in. -/
structure Iters where
  blk : Nat → Bool
  it : Nat → List Node

/-- Under the order `pos` of each loop's iterations: event `e` waits for the blocking event `b`
of an iteration placed before one of `e`'s iterations of the same loop. -/
def Iters.edge (I : Iters) (pos : Node → Nat) (b e : Nat) : Bool :=
  I.blk b && (I.it b).any fun A => (I.it e).any fun B =>
    A.1 == B.1 && A != B && decide (pos A < pos B)

/-- The program that runs each parallel loop's iterations one at a time, in the order `pos`. -/
def serialize (p : Prog) (I : Iters) (pos : Node → Nat) : Prog :=
  { p with graph := ⟨(List.range p.graph.size).toArray.map fun e =>
      p.graph.predsOf e ++ (List.range p.graph.size).filter fun b => I.edge pos b e⟩ }

theorem sameStreams_serialize (p : Prog) (I : Iters) (pos : Node → Nat) :
    SameStreams p (serialize p I pos) :=
  ⟨rfl, by simp [serialize, DepGraph.size]⟩

theorem predsOf_serialize_eq (p : Prog) (I : Iters) (pos : Node → Nat) (e : Nat) :
    (serialize p I pos).graph.predsOf e =
      if e < p.graph.size then p.graph.predsOf e ++ (List.range p.graph.size).filter fun b => I.edge pos b e
      else [] := by
  unfold serialize DepGraph.predsOf
  simp only [Array.getElem?_map, List.getElem?_toArray]
  split <;> simp_all

theorem predsOf_serialize {p : Prog} {I : Iters} {pos : Node → Nat} {e u : Nat}
    (h : u ∈ (serialize p I pos).graph.predsOf e) :
    u ∈ p.graph.predsOf e ∨ (u < p.graph.size ∧ I.edge pos u e = true) := by
  rw [predsOf_serialize_eq] at h
  split at h
  · simp only [List.mem_append, List.mem_filter, List.mem_range] at h
    rcases h with h | ⟨hu, hb⟩
    · exact Or.inl h
    · exact Or.inr ⟨hu, hb⟩
  · simp at h

/-- What a label of the serialized program waits for: what it waits for in `p`, or, for an
event's start, a blocking event of an earlier iteration. -/
theorem hbPreds_serialize {p : Prog} {I : Iters} {pos : Node → Nat} {l z : Label}
    (h : z ∈ hbPreds (serialize p I pos) l) :
    z ∈ hbPreds p l ∨ ∃ b e, z = .finish b ∧ l = .start e ∧ b < p.graph.size ∧ I.edge pos b e = true := by
  by_cases hs : ∃ v, l = .start v
  · obtain ⟨v, rfl⟩ := hs
    simp only [hbPreds, List.mem_map] at h
    obtain ⟨u, hu, rfl⟩ := h
    rcases predsOf_serialize hu with hu | ⟨hlt, hb⟩
    · exact Or.inl (by simp only [hbPreds, List.mem_map]; exact ⟨u, hu, rfl⟩)
    · exact Or.inr ⟨u, v, rfl, rfl, hlt, hb⟩
  · have hl : ∀ v, l ≠ .start v := fun v e => hs ⟨v, e⟩
    rw [(sameStreams_serialize p I pos).hbPreds hl] at h
    exact Or.inl h

/-! ### The iteration graph -/

/-- Some event of iteration `B` is needed, in every execution of `p`, by the blocking event of
iteration `A'`. -/
def Rp (p : Prog) (I : Iters) (B A' : Node) : Prop :=
  ∃ e b, B ∈ I.it e ∧ A' ∈ I.it b ∧ I.blk b = true ∧ HB p (.start e) (.finish b)

/-- Iteration `A` has a blocking event. -/
def Blk (I : Iters) (A : Node) : Prop := ∃ b, A ∈ I.it b ∧ I.blk b = true

/-- **The iteration graph**: `A → A'` when `A` has a blocking event and another iteration `B` of
its loop, not `A'`, is needed by a blocking event of `A'`. A cycle-free graph means no order of the
iterations deadlocks (`serialize_completes`). -/
def Gss (p : Prog) (I : Iters) (A A' : Node) : Prop :=
  Blk I A ∧ ∃ B : Node, B.1 = A.1 ∧ B ≠ A ∧ B ≠ A' ∧ Rp p I B A'

/-- One step of a cycle of the serialized program, between iterations: `X` placed before `B` of
its loop, and `B` needed by a blocking event of `Y`. -/
def IterStep (p : Prog) (I : Iters) (pos : Node → Nat) (X Y : Node) : Prop :=
  Blk I X ∧ ∃ B : Node, B.1 = X.1 ∧ X ≠ B ∧ pos X < pos B ∧ Rp p I B Y

inductive ChainS (p : Prog) (I : Iters) (pos : Node → Nat) : Node → Node → Prop
  | base {B A' : Node} : Rp p I B A' → ChainS p I pos B A'
  | step {B X B₂ A' : Node} : Rp p I B X → Blk I X → X.1 = B₂.1 → X ≠ B₂ → pos X < pos B₂ →
      ChainS p I pos B₂ A' → ChainS p I pos B A'

/-- The waits of the serialized program, on the labels of `t`. -/
def SerE (p : Prog) (I : Iters) (pos : Node → Nat) (t : List Label) (z l : Label) : Prop :=
  l ∈ t ∧ z ∈ hbPreds (serialize p I pos) l

theorem edge_spec {I : Iters} {pos : Node → Nat} {b e : Nat} (h : I.edge pos b e = true) :
    I.blk b = true ∧ ∃ A ∈ I.it b, ∃ B ∈ I.it e, A.1 = B.1 ∧ A ≠ B ∧ pos A < pos B := by
  simp only [Iters.edge, Bool.and_eq_true, List.any_eq_true, beq_iff_eq, bne_iff_ne, ne_eq,
    decide_eq_true_eq] at h
  obtain ⟨hb, A, hA, B, hB, ⟨h1, h2⟩, h3⟩ := h
  exact ⟨hb, A, hA, B, hB, h1, h2, h3⟩

/-- A path of the serialized program to a blocking event of `A'`, from a label that needs an event
of `B`, is a chain of iterations from `B` to `A'`. -/
theorem chain_of_path {p : Prog} {I : Iters} {pos : Node → Nat} {t : List Label} {b : Nat}
    {A' : Node} (hb : I.blk b = true) (hA : A' ∈ I.it b) {x y : Label}
    (h : RT (SerE p I pos t) x y) (hy : y = .finish b) :
    ∀ e₀ B, B ∈ I.it e₀ → HB p (.start e₀) x → ChainS p I pos B A' := by
  induction h with
  | refl a =>
    intro e₀ B hB hhb; subst hy; exact .base ⟨e₀, b, hB, hA, hb, hhb⟩
  | head hxz _ ih =>
    intro e₀ B hB hhb
    obtain ⟨_, hz⟩ := hxz
    rcases hbPreds_serialize hz with hold | ⟨b₁, e₁, rfl, rfl, _, hedge⟩
    · exact ih hy e₀ B hB (.step hhb hold)
    · obtain ⟨hb₁, X, hX, B₁, hB₁, hl, hne, hlt⟩ := edge_spec hedge
      exact .step ⟨e₀, b₁, hB, hX, hb₁, hhb⟩ ⟨b₁, hX, hb₁⟩ hl hne hlt (ih hy e₁ B₁ hB₁ (.refl _))

theorem step_of_chain {p : Prog} {I : Iters} {pos : Node → Nat} {B Y : Node}
    (h : ChainS p I pos B Y) :
    ∀ X, Blk I X → X.1 = B.1 → X ≠ B → pos X < pos B → Relation.TransGen (IterStep p I pos) X Y := by
  induction h with
  | base hr => intro X hX hl hne hlt; exact .single ⟨hX, _, hl.symm, hne, hlt, hr⟩
  | step hr hX2 hl2 hne2 hlt2 _ ih =>
    intro X hX hl hne hlt
    exact tg_head ⟨hX, _, hl.symm, hne, hlt, hr⟩ (ih _ hX2 hl2 hne2 hlt2)

theorem blk_of_rp {p : Prog} {I : Iters} {B A : Node} (h : Rp p I B A) : Blk I A := by
  obtain ⟨_, b, _, hA, hb, _⟩ := h
  exact ⟨b, hA, hb⟩

theorem blk_of_tg {p : Prog} {I : Iters} {pos : Node → Nat} {X Y : Node}
    (h : Relation.TransGen (IterStep p I pos) X Y) : Blk I Y := by
  cases h with
  | single hs => obtain ⟨_, _, _, _, _, hr⟩ := hs; exact blk_of_rp hr
  | tail _ hs => obtain ⟨_, _, _, _, _, hr⟩ := hs; exact blk_of_rp hr

/-- What a path of steps from `X` to `Y` gives: `X` before `Y` in their loop, or a path of the
iteration graph from `X` to a step `Y'` at or before `Y` in `Y`'s loop. -/
def StepInv (p : Prog) (I : Iters) (pos : Node → Nat) (X Y : Node) : Prop :=
  (X.1 = Y.1 ∧ pos X < pos Y ∧ Blk I X) ∨
  ∃ Y', Relation.TransGen (Gss p I) X Y' ∧ Relation.TransGen (IterStep p I pos) X Y' ∧
    RT (IterStep p I pos) Y' Y ∧ (Y' = Y ∨ (Y'.1 = Y.1 ∧ pos Y' < pos Y))

theorem stepInv {p : Prog} {I : Iters} {pos : Node → Nat} {X Y : Node}
    (h : Relation.TransGen (IterStep p I pos) X Y) : StepInv p I pos X Y := by
  induction h with
  | single hs =>
    obtain ⟨hX, B, hl, hne, hlt, hr⟩ := hs
    rename_i Z
    by_cases hBZ : B = Z
    · subst hBZ; exact Or.inl ⟨hl.symm, hlt, hX⟩
    · exact Or.inr ⟨Z, .single ⟨hX, B, hl, fun e => hne e.symm, hBZ, hr⟩, .single ⟨hX, B, hl, hne, hlt, hr⟩,
        .refl _, Or.inl rfl⟩
  | tail hxy hs ih =>
    rename_i Y Z
    obtain ⟨hY, B, hl, hne, hlt, hr⟩ := hs
    have hxz : Relation.TransGen (IterStep p I pos) X Z := .tail hxy ⟨hY, B, hl, hne, hlt, hr⟩
    rcases ih with ⟨hl1, hlt1, hX⟩ | ⟨Y', hg, hst, hrt, hY'⟩
    · by_cases hBZ : B = Z
      · subst hBZ; exact Or.inl ⟨by rw [hl1, hl], by omega, hX⟩
      · have hne' : B ≠ X := fun e => by subst e; omega
        exact Or.inr ⟨Z, .single ⟨hX, B, by rw [hl, hl1], hne', hBZ, hr⟩, hxz, .refl _, Or.inl rfl⟩
    · have hY'B : Y'.1 = B.1 ∧ pos Y' < pos B ∧ B ≠ Y' := by
        rcases hY' with rfl | ⟨h1, h2⟩
        · exact ⟨hl.symm, hlt, fun e => hne e.symm⟩
        · exact ⟨by rw [h1, hl], by omega, fun e => by subst e; omega⟩
      obtain ⟨hl', hlt', hne'⟩ := hY'B
      by_cases hBZ : B = Z
      · subst hBZ
        exact Or.inr ⟨Y', hg, hst, hrt.tail ⟨hY, B, hl, hne, hlt, hr⟩, Or.inr ⟨hl', hlt'⟩⟩
      · exact Or.inr ⟨Z, .tail hg ⟨blk_of_tg hst, B, hl'.symm, hne', hBZ, hr⟩, hxz, .refl _, Or.inl rfl⟩

/-- **A cycle of steps is a cycle of the iteration graph.** -/
theorem gss_cycle {p : Prog} {I : Iters} {pos : Node → Nat} :
    ∀ n X, pos X = n → Relation.TransGen (IterStep p I pos) X X → ∃ W, Relation.TransGen (Gss p I) W W := by
  intro n
  induction n using Nat.strongRecOn with
  | _ n ih =>
    intro X hn hc
    rcases stepInv hc with ⟨_, hlt, _⟩ | ⟨Y', hg, hst, hrt, hY'⟩
    · omega
    · rcases hY' with rfl | ⟨_, hlt⟩
      · exact ⟨Y', hg⟩
      · exact ih (pos Y') (by omega) Y' rfl (tg_of_rtg_tg hrt hst)

/-! ### No order of the iterations deadlocks -/

theorem idx_lt_of_hbPreds {p : Prog} {t G : List Label} (r : Run p [] t G) {l z : Label}
    (hl : l ∈ t) (hz : z ∈ hbPreds p l) : z ∈ t ∧ t.idxOf z < t.idxOf l := by
  obtain ⟨t₁, t₂, rfl⟩ := List.append_of_mem hl
  obtain ⟨H, r₁, r₂⟩ := r.split
  cases r₂ with
  | cons he hn _ =>
    have hi : Inv p H := r₁.inv Inv.nil
    have hzH : z ∈ H := hb_sound hi he z hz
    have hz₁ : z ∈ t₁ := by simpa using (r₁.mem z).mp hzH
    have hl₁ : l ∉ t₁ := fun h => hn ((r₁.mem l).mpr (Or.inl h))
    refine ⟨List.mem_append_left _ hz₁, ?_⟩
    rw [List.idxOf_append, ite_eq_left_iff.mpr (fun h => absurd hz₁ h), List.idxOf_append,
      ite_eq_right_iff.mpr (fun h => absurd h hl₁), List.idxOf_cons_self]
    simpa using List.idxOf_lt_length_of_mem hz₁

/-- **Every order of the iterations completes** when `p` completes and the iteration graph has no
cycle. -/
theorem serialize_completes {p : Prog} {t G : List Label} (r : Run p [] t G) (hd : Done p G)
    (I : Iters) (hac : ∀ W, ¬ Relation.TransGen (Gss p I) W W) (pos : Node → Nat) :
    ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  have hmem : ∀ x, x ∈ G ↔ x ∈ t := fun x => by simpa using r.mem x
  have hclosed : ∀ z l, SerE p I pos t z l → l ∈ t → z ∈ t := by
    intro z l ⟨hl, hz⟩ _
    rcases hbPreds_serialize hz with hold | ⟨b, e, rfl, rfl, hb, _⟩
    · exact (idx_lt_of_hbPreds r hl hold).1
    · exact (hmem _).mp (hd b hb)
  -- An old wait goes forward in `t`; a cycle needs a new one, which closes a cycle of steps.
  have hold_lt : ∀ x y, Relation.TransGen (fun z l => l ∈ t ∧ z ∈ hbPreds p l) x y →
      t.idxOf x < t.idxOf y := by
    intro x y h
    induction h with
    | single h => exact (idx_lt_of_hbPreds r h.1 h.2).2
    | tail _ h ih => exact Nat.lt_trans ih (idx_lt_of_hbPreds r h.1 h.2).2
  have hsplit : ∀ x y, Relation.TransGen (SerE p I pos t) x y →
      Relation.TransGen (fun z l => l ∈ t ∧ z ∈ hbPreds p l) x y ∨
      ∃ b e, RT (SerE p I pos t) x (.finish b) ∧ I.edge pos b e = true ∧
        RT (SerE p I pos t) (.start e) y := by
    intro x y h
    induction h with
    | single h =>
      rcases hbPreds_serialize h.2 with hold | ⟨b, e, rfl, rfl, _, hedge⟩
      · exact Or.inl (.single ⟨h.1, hold⟩)
      · exact Or.inr ⟨b, e, .refl _, hedge, .refl _⟩
    | tail hxy h ih =>
      rcases ih with hold | ⟨b, e, h₁, hedge, h₂⟩
      · rcases hbPreds_serialize h.2 with hold' | ⟨b, e, rfl, rfl, _, hedge⟩
        · exact Or.inl (.tail hold ⟨h.1, hold'⟩)
        · exact Or.inr ⟨b, e, RT.of_tg hxy, hedge, .refl _⟩
      · exact Or.inr ⟨b, e, h₁, hedge, h₂.tail h⟩
  have hacE : ∀ x ∈ t, ¬ Relation.TransGen (SerE p I pos t) x x := by
    intro x _ hc
    rcases hsplit x x hc with hold | ⟨b, e, h₁, hedge, h₂⟩
    · exact Nat.lt_irrefl _ (hold_lt x x hold)
    · obtain ⟨hb, X, hX, B, hB, hl, hne, hlt⟩ := edge_spec hedge
      have hpath : RT (SerE p I pos t) (.start e) (.finish b) := h₂.trans h₁
      have hch := chain_of_path hb hX hpath rfl e B hB (.refl _)
      have hcyc := step_of_chain hch X ⟨b, hX, hb⟩ hl hne hlt
      obtain ⟨W, hW⟩ := gss_cycle (pos X) X rfl hcyc
      exact hac W hW
  obtain ⟨μ, hμ⟩ := potential_of_acyclic t (SerE p I pos t) hacE (fun z l h hl => hclosed z l h hl)
  exact complete_of_potential (sameStreams_serialize p I pos) r hd μ
    (fun l hl z hz => ⟨hclosed z l ⟨hl, hz⟩ hl, hμ z l hl ⟨hl, hz⟩⟩)

/-! ### Deciding it: a certificate -/

/-- Each label of `t` lists, as bits, events whose start it needs: its own start, and what each
label it waits for lists. Computed by anything; checked here. -/
def ancOkB (p : Prog) (t : List Label) (track : Nat → Bool) (anc : Label → Nat) : Bool :=
  t.all fun l => (match l with | .start v => !track v || (anc l).testBit v | _ => true) &&
    (hbPreds p l).all fun z => (anc z ||| anc l) == anc l

theorem anc_of_hb {p : Prog} {t G : List Label} {track : Nat → Bool} {anc : Label → Nat}
    (r : Run p [] t G) (hok : ancOkB p t track anc = true) {v : Nat} (hv : track v = true) {y : Label}
    (h : HB p (.start v) y) (hy : y ∈ t) : (anc y).testBit v = true := by
  have hall := List.all_eq_true.mp hok
  induction h with
  | refl =>
    have := hall _ hy
    simp only [Bool.and_eq_true] at this
    have h1 := this.1
    rw [hv] at h1
    simpa using h1
  | step hz hp ih =>
    rename_i z y'
    have hzt := (idx_lt_of_hbPreds r hy hp).1
    have hsub := hall _ hy
    simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hsub
    have heq := hsub.2 z hp
    have := ih hzt
    rw [← heq, Nat.testBit_or, this, Bool.true_or]

/-- **The check**: `anc` is closed along `hbPreds` on `t`, and every edge of the iteration graph,
read from `anc`, goes up in `ρ`. -/
def gssOkB (p : Prog) (I : Iters) (t : List Label) (anc : Label → Nat) (ρ : Node → Nat) : Bool :=
  let n := p.graph.size
  let ev := (List.range n).filter fun e => !(I.it e).isEmpty
  let nodes := ev.flatMap I.it
  ancOkB p t (fun e => !(I.it e).isEmpty) anc &&
  (List.range n).all fun b => !I.blk b || (I.it b).all fun A' =>
    ev.all fun e => !(anc (.finish b)).testBit e || (I.it e).all fun B =>
      nodes.all fun A => !(A.1 == B.1 && A != B && B != A') || decide (ρ A < ρ A')

/-- Events outside the program are in no iteration and block nothing. -/
structure Iters.InRange (I : Iters) (n : Nat) : Prop where
  blk : ∀ v, I.blk v = true → v < n
  it : ∀ v, I.it v ≠ [] → v < n

/-- Iterations read from arrays over the events. -/
def Iters.ofArrays (b : Array Bool) (it : Array (List Node)) : Iters :=
  ⟨fun v => b.getD v false, fun v => it.getD v []⟩

theorem Iters.inRange_ofArrays {b : Array Bool} {it : Array (List Node)} {n : Nat}
    (hb : b.size ≤ n) (hi : it.size ≤ n) : (Iters.ofArrays b it).InRange n := by
  constructor
  · intro v hv
    simp only [Iters.ofArrays, Array.getD_eq_getD_getElem?] at hv
    by_cases h : v < b.size
    · omega
    · simp [h] at hv
  · intro v hv
    simp only [Iters.ofArrays, Array.getD_eq_getD_getElem?] at hv
    by_cases h : v < it.size
    · omega
    · simp [h] at hv

theorem gss_lt_of_okB {p : Prog} {t G : List Label} {I : Iters} {anc : Label → Nat}
    {ρ : Node → Nat} (r : Run p [] t G) (hd : Done p G) (hin : I.InRange p.graph.size)
    (hok : gssOkB p I t anc ρ = true) {A A' : Node} (hg : Gss p I A A') : ρ A < ρ A' := by
  obtain ⟨⟨b₀, hA, hb₀⟩, B, hBl, hBA, hBA', ⟨e, b, hBe, hA'b, hbb, hhb⟩⟩ := hg
  simp only [gssOkB, Bool.and_eq_true] at hok
  obtain ⟨hanc, hchk⟩ := hok
  have hbn : b < p.graph.size := hin.blk b hbb
  have hft : Label.finish b ∈ t := by simpa using (r.mem _).mp (hd b hbn)
  have hne : I.it e ≠ [] := fun h => by rw [h] at hBe; cases hBe
  have hen : e < p.graph.size := hin.it e hne
  have hne₀ : I.it b₀ ≠ [] := fun h => by rw [h] at hA; cases hA
  have hb₀n : b₀ < p.graph.size := hin.it b₀ hne₀
  have nonempty : ∀ x, I.it x ≠ [] → (!(I.it x).isEmpty) = true := by
    intro x hx
    cases hx' : I.it x with
    | nil => exact absurd hx' hx
    | cons _ _ => rfl
  have hbit := anc_of_hb r hanc (nonempty e hne) hhb hft
  have h1 := List.all_eq_true.mp hchk b (List.mem_range.mpr hbn)
  rw [hbb] at h1
  simp only [Bool.not_true, Bool.false_or] at h1
  have h2 := List.all_eq_true.mp h1 A' hA'b
  have h3 := List.all_eq_true.mp h2 e (List.mem_filter.mpr ⟨List.mem_range.mpr hen, nonempty e hne⟩)
  rw [hbit] at h3
  simp only [Bool.not_true, Bool.false_or] at h3
  have h4 := List.all_eq_true.mp h3 B hBe
  have h5 := List.all_eq_true.mp h4 A
    (List.mem_flatMap.mpr ⟨b₀, List.mem_filter.mpr ⟨List.mem_range.mpr hb₀n, nonempty b₀ hne₀⟩, hA⟩)
  have hcond : (A.1 == B.1 && A != B && B != A') = true := by
    simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq]
    exact ⟨⟨hBl.symm, fun e => hBA e.symm⟩, hBA'⟩
  rw [hcond] at h5
  simpa using h5

theorem gss_acyclic_of_okB {p : Prog} {t G : List Label} {I : Iters} {anc : Label → Nat}
    {ρ : Node → Nat} (r : Run p [] t G) (hd : Done p G) (hin : I.InRange p.graph.size)
    (hok : gssOkB p I t anc ρ = true) : ∀ W, ¬ Relation.TransGen (Gss p I) W W := by
  have hlt : ∀ X Y, Relation.TransGen (Gss p I) X Y → ρ X < ρ Y := by
    intro X Y h
    induction h with
    | single h => exact gss_lt_of_okB r hd hin hok h
    | tail _ h ih => exact Nat.lt_trans ih (gss_lt_of_okB r hd hin hok h)
  exact fun W h => Nat.lt_irrefl _ (hlt W W h)

/-! ### D80 verdicts -/

/-- **D80, no deadlock**: when `t` is checked to complete `p` and the certificate checks, every
order of the parallel loops' iterations completes. -/
theorem d80_free {p : Prog} {idx : Array (List Nat)} {t : List Label} {I : Iters}
    {anc : Label → Nat} {ρ : Node → Nat} (hc : checkH p idx t = some true)
    (hin : I.InRange p.graph.size) (hok : gssOkB p I t anc ρ = true) (pos : Node → Nat) :
    ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  obtain ⟨G, r, hd⟩ := checkH_true hc
  exact serialize_completes r hd I (gss_acyclic_of_okB r hd hin hok) pos

theorem chunked_serialize (p : Prog) (ch : Chunking) (I : Iters) (pos : Node → Nat) :
    chunked (serialize p I pos) ch = serialize (chunked p ch) I pos := rfl

theorem valid_serialize {p : Prog} {ch : Chunking} (hv : Valid p ch) (I : Iters) (pos : Node → Nat) :
    Valid (serialize p I pos) ch :=
  ⟨hv.cover, hv.mem, hv.nonempty, hv.prev, hv.same, hv.first, hv.notSelf, hv.xferDsts⟩

theorem validB_serialize (p : Prog) (ch : Chunking) (I : Iters) (pos : Node → Nat) :
    validB (serialize p I pos) ch = validB p ch := rfl

/-- `d80_free_chunked`, for a chunking known valid (`Valid`, not checked by `validB`). -/
theorem d80_free_chunkedV {p : Prog} {ch : Chunking} {idx : Array (List Nat)} {tc : List Label}
    {I : Iters} {anc : Label → Nat} {ρ : Node → Nat} (hv : Valid p ch)
    (hc : checkH (chunked p ch) idx tc = some true) (hin : I.InRange p.graph.size)
    (hok : gssOkB (chunked p ch) I tc anc ρ = true) (pos : Node → Nat) :
    ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  have h := d80_free hc hin hok pos
  rw [← chunked_serialize] at h
  exact (completes_iff (valid_serialize hv I pos)).mp h

/-- **D80, no deadlock, on chunked transfers**: the same, checked on the chunked program. -/
theorem d80_free_chunked {p : Prog} {ch : Chunking} {idx : Array (List Nat)} {tc : List Label}
    {I : Iters} {anc : Label → Nat} {ρ : Node → Nat} (hv : validB p ch = true)
    (hc : checkH (chunked p ch) idx tc = some true) (hin : I.InRange p.graph.size)
    (hok : gssOkB (chunked p ch) I tc anc ρ = true) (pos : Node → Nat) :
    ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  have h := d80_free hc hin hok pos
  rw [← chunked_serialize] at h
  exact (completes_iff (valid_serialize (valid_of_validB hv) I pos)).mp h

/-- **D80, a deadlock**: one order of the iterations whose program a checked execution leaves
stuck. -/
theorem d80_deadlock {p : Prog} {idx : Array (List Nat)} {t : List Label} {I : Iters}
    {pos : Node → Nat} (hc : checkH (serialize p I pos) idx t = some false) :
    ¬ ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' :=
  checkH_false hc

/-- `d80_deadlock_chunked`, for a chunking known valid (`Valid`, not checked by `validB`). -/
theorem d80_deadlock_chunkedV {p : Prog} {ch : Chunking} {idx : Array (List Nat)} {tc : List Label}
    {I : Iters} {pos : Node → Nat} (hv : Valid p ch)
    (hc : checkH (serialize (chunked p ch) I pos) idx tc = some false) :
    ¬ ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  rw [← chunked_serialize] at hc
  exact fun h => checkH_false hc ((completes_iff (valid_serialize hv I pos)).mpr h)

theorem d80_deadlock_chunked {p : Prog} {ch : Chunking} {idx : Array (List Nat)} {tc : List Label}
    {I : Iters} {pos : Node → Nat} (hv : validB p ch = true)
    (hc : checkH (serialize (chunked p ch) I pos) idx tc = some false) :
    ¬ ∃ t' G', Run (serialize p I pos) [] t' G' ∧ Done (serialize p I pos) G' := by
  rw [← chunked_serialize] at hc
  exact chunked_deadlock (by rw [validB_serialize]; exact hv) hc

end Chan

end

end AirFormal
