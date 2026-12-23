module

public import AirFormal.DepGraph

namespace AirFormal.TokPrune

@[expose] public section

/-! # Dropping a dependency another one implies, with branches and loops (D86)

`air-dependency-canonicalize` drops a dependency of an async op when another dependency of the op
already waits for it. Which tokens a token waits for depends on the execution: a branch op's
token is the token its taken region yields, and an `scf.for` iteration argument is the initial
token in the first iteration and the previous iteration's yield after that (D26). A pass decides
statically, so it may only use what a token waits for in *every* execution. Before D86 the pass
reduced one graph holding every region of every branch and a loop that waits for its initial
token in every iteration; a path through one region is not a path when another region runs
(mlir-air #2700).

## The model

A program is a list of statements over tokens (SSA names, numbered in program order):

* `ev x deps`: an async op (`air.execute`, `air.wait_all`, a DMA or channel op, a hierarchy op):
  an event that waits for the events of `deps`; `x` is its token.
* `br x regions yields`: a branch op (`scf.if`, `scf.index_switch`, `affine.if`); an execution
  runs one region, and `x` is the event of that region's yield.
* `loop x arg init body yield`: an `scf.for` carrying one token; any number of iterations, `arg`
  is `init`'s event in the first and the previous iteration's `yield` after (D26); `x` is the
  last carried event (`init`'s when there is no iteration).
* `par x init body yield`: an `scf.parallel`; any number of iterations, none waiting for another;
  `x` is a new event that waits for `init` and every iteration's `yield` (its `scf.reduce` joins
  them with `air.wait_all`).

A region's tokens are not visible after it (`Exec` drops them), and a token is defined once, after
every token visible at that point (`Fresh`), as SSA numbering gives. A token the model has no rule
for (a block argument, an op the pass does not know) is an `ev` with no dependencies: nothing is
assumed about what it waits for.

`Exec M` runs a program and builds two graphs at once: `g` with every dependency, and `h` with the
dependencies `keep M` leaves, where `M t` are tokens claimed to be waited for by `t`. `OK M` are the
local conditions on `M` (one per statement kind, D86). `prune_sameReach`: when `M` satisfies them,
in every execution `g` and `h` have the same reachability. `loopAt` and `parAt` are the states of
a loop that has started; programs do not contain them (`OK` has no rule for them).
-/

/-- A statement. -/
inductive Stmt where
  | ev (x : Nat) (deps : List Nat)
  | br (x : Nat) (regions : List (List Stmt)) (yields : List Nat)
  | loop (x arg init : Nat) (body : List Stmt) (yield : Nat)
  /-- A running `loop` whose carried event is `c`. -/
  | loopAt (x arg c : Nat) (body : List Stmt) (yield : Nat)
  | par (x init : Nat) (body : List Stmt) (yield : Nat)
  /-- A running `par` whose finished iterations yielded events `ys`. -/
  | parAt (x init : Nat) (ys : List Nat) (body : List Stmt) (yield : Nat)

/-- The event each visible token stands for. -/
abbrev Env := Nat → Option Nat

def upd (env : Env) (x : Nat) (v : Option Nat) : Env := fun t => if t = x then v else env t

/-- Every visible token is numbered before `x`. -/
def Fresh (env : Env) (x : Nat) : Prop := ∀ t, (env t).isSome → t < x

/-- The graph with every dependency (`g`) and the pruned one (`h`), built together. -/
structure St where
  g : Array (List Nat)
  h : Array (List Nat)

def St.push (s : St) (pg ph : List Nat) : St := ⟨s.g.push pg, s.h.push ph⟩

/-- A dependency is kept unless another one is claimed to wait for it. -/
def keep (M : Nat → List Nat) (deps : List Nat) (d : Nat) : Bool :=
  !(deps.any fun t => (M t).contains d)

/-- The executions of a program. -/
inductive Exec (M : Nat → List Nat) : Env → St → List Stmt → Env → St → Prop
  | nil {env : Env} {st : St} : Exec M env st [] env st
  | ev {env : Env} {st : St} {x : Nat} {deps : List Nat} {rest : List Stmt} {env' : Env} {st' : St} :
      Fresh env x → (∀ d ∈ deps, (env d).isSome) →
      Exec M (upd env x (some st.g.size))
        (st.push (deps.filterMap env) ((deps.filter (keep M deps)).filterMap env)) rest env' st' →
      Exec M env st (.ev x deps :: rest) env' st'
  | br {env : Env} {st : St} {regions : List (List Stmt)} {k : Nat} {r : List Stmt}
      {yields : List Nat} {y x : Nat} {env1 : Env} {st1 : St} {e : Nat} {rest : List Stmt}
      {env' : Env} {st' : St} :
      regions[k]? = some r → yields[k]? = some y → Fresh env x →
      Exec M env st r env1 st1 → env1 y = some e →
      Exec M (upd env x (some e)) st1 rest env' st' →
      Exec M env st (.br x regions yields :: rest) env' st'
  | loop {env : Env} {init c : Nat} {st : St} {x arg : Nat} {body : List Stmt} {yield : Nat}
      {rest : List Stmt} {env' : Env} {st' : St} :
      env init = some c →
      Exec M env st (.loopAt x arg c body yield :: rest) env' st' →
      Exec M env st (.loop x arg init body yield :: rest) env' st'
  | loopStep {env : Env} {arg c : Nat} {st : St} {body : List Stmt} {env1 : Env} {st1 : St}
      {yield c' x : Nat} {rest : List Stmt} {env' : Env} {st' : St} :
      Fresh env arg → Exec M (upd env arg (some c)) st body env1 st1 →
      env1 yield = some c' →
      Exec M env st1 (.loopAt x arg c' body yield :: rest) env' st' →
      Exec M env st (.loopAt x arg c body yield :: rest) env' st'
  | loopDone {env : Env} {x c : Nat} {st : St} {rest : List Stmt} {env' : Env} {st' : St}
      {arg : Nat} {body : List Stmt} {yield : Nat} :
      Fresh env x → Exec M (upd env x (some c)) st rest env' st' →
      Exec M env st (.loopAt x arg c body yield :: rest) env' st'
  | par {env : Env} {init : Nat} {st : St} {x : Nat} {body : List Stmt} {yield : Nat}
      {rest : List Stmt} {env' : Env} {st' : St} :
      (env init).isSome →
      Exec M env st (.parAt x init [] body yield :: rest) env' st' →
      Exec M env st (.par x init body yield :: rest) env' st'
  | parStep {env : Env} {st : St} {body : List Stmt} {env1 : Env} {st1 : St} {yield y x init : Nat}
      {ys : List Nat} {rest : List Stmt} {env' : Env} {st' : St} :
      Exec M env st body env1 st1 → env1 yield = some y →
      Exec M env st1 (.parAt x init (y :: ys) body yield :: rest) env' st' →
      Exec M env st (.parAt x init ys body yield :: rest) env' st'
  | parDone {env : Env} {x init c : Nat} {st : St} {ys : List Nat} {rest : List Stmt} {env' : Env}
      {st' : St} {body : List Stmt} {yield : Nat} :
      Fresh env x → env init = some c →
      Exec M (upd env x (some st.g.size)) (st.push (c :: ys) (c :: ys)) rest env' st' →
      Exec M env st (.parAt x init ys body yield :: rest) env' st'

/-- A loop's yield keeps what the iteration argument is claimed to wait for: it waits for the
claim directly, or for the iteration argument. -/
def LoopYield (M : Nat → List Nat) (arg yield : Nat) : Prop :=
  ∀ d ∈ M arg, d = yield ∨ d ∈ M yield ∨ arg = yield ∨ arg ∈ M yield

/-- The conditions on `M` (D86). -/
inductive OK (M : Nat → List Nat) : List Stmt → Prop
  | nil : OK M []
  | ev : (∀ d ∈ M x, d ∈ deps ∨ ∃ d0 ∈ deps, d ∈ M d0) → OK M rest → OK M (.ev x deps :: rest)
  | br : (∀ r ∈ regions, OK M r) → (∀ d ∈ M x, ∀ y ∈ yields, d = y ∨ d ∈ M y) → OK M rest →
      OK M (.br x regions yields :: rest)
  | loop : OK M body → (∀ d ∈ M arg, d = init ∨ d ∈ M init) → LoopYield M arg yield →
      (∀ d ∈ M x, d ∈ M arg) → OK M rest → OK M (.loop x arg init body yield :: rest)
  | par : OK M body → (∀ d ∈ M x, d = init ∨ d ∈ M init) → OK M rest →
      OK M (.par x init body yield :: rest)

/-- A claim names only earlier tokens. -/
def MDown (M : Nat → List Nat) : Prop := ∀ t d, d ∈ M t → d < t

/-! ### Invariants -/

def G (st : St) : DepGraph := ⟨st.g⟩
def H (st : St) : DepGraph := ⟨st.h⟩

/-- What holds at every point of an execution. -/
structure Inv (M : Nat → List Nat) (env : Env) (st : St) : Prop where
  size : st.h.size = st.g.size
  fwd : ∀ v u, u ∈ (G st).predsOf v → u < v
  sub : ∀ v u, u ∈ (H st).predsOf v → u ∈ (G st).predsOf v
  edge : ∀ v u, u ∈ (G st).predsOf v → ∃ w ∈ (H st).predsOf v, DepGraph.Reach (G st) u w
  bound : ∀ t e, env t = some e → e < st.g.size
  sound : ∀ t d e e', d ∈ M t → env t = some e → env d = some e' → DepGraph.Reach (G st) e' e

/-- What the statement at the head needs besides `OK`: for a running loop, the carried event
waits for what the iteration argument is claimed to. -/
def Pre (M : Nat → List Nat) (env : Env) (st : St) : List Stmt → Prop
  | .loopAt x arg c body yield :: rest =>
      OK M body ∧ LoopYield M arg yield ∧ (∀ d ∈ M x, d ∈ M arg) ∧ OK M rest ∧
      c < st.g.size ∧ ∀ d e', d ∈ M arg → env d = some e' → DepGraph.Reach (G st) e' c
  | .parAt x init ys body _ :: rest =>
      OK M body ∧ (∀ d ∈ M x, d = init ∨ d ∈ M init) ∧ OK M rest ∧
      (∀ y ∈ ys, y < st.g.size) ∧ (env init).isSome
  | ss => OK M ss

/-- The graph only grows. -/
def Grows (st st' : St) : Prop :=
  st.g.size ≤ st'.g.size ∧ ∀ u v, u ∈ (G st).predsOf v → u ∈ (G st').predsOf v

def Ext (env env' : Env) : Prop := ∀ t e, env t = some e → env' t = some e

/-! ### Lemmas -/

theorem upd_self (env : Env) (x : Nat) (v : Option Nat) : upd env x v x = v := by simp [upd]

theorem upd_ne {env : Env} {x t : Nat} (v : Option Nat) (h : t ≠ x) : upd env x v t = env t := by
  simp [upd, h]

theorem fresh_none {env : Env} {x : Nat} (h : Fresh env x) : env x = none := by
  cases hx : env x with
  | none => rfl
  | some _ => exact absurd (h x (by simp [hx])) (Nat.lt_irrefl _)

theorem ext_upd {env : Env} {x : Nat} (v : Option Nat) (h : Fresh env x) : Ext env (upd env x v) := by
  intro t e ht
  have : t ≠ x := fun e' => by subst e'; rw [fresh_none h] at ht; cases ht
  rw [upd_ne _ this]; exact ht

theorem Ext.trans {a b c : Env} (h1 : Ext a b) (h2 : Ext b c) : Ext a c :=
  fun t e h => h2 t e (h1 t e h)

theorem Grows.refl (st : St) : Grows st st := ⟨Nat.le_refl _, fun _ _ h => h⟩

theorem Grows.trans {a b c : St} (h1 : Grows a b) (h2 : Grows b c) : Grows a c :=
  ⟨Nat.le_trans h1.1 h2.1, fun u v h => h2.2 u v (h1.2 u v h)⟩

theorem predsOf_push_lt {a : Array (List Nat)} {p : List Nat} {v : Nat} (hv : v < a.size) :
    DepGraph.predsOf ⟨a.push p⟩ v = DepGraph.predsOf ⟨a⟩ v := by
  simp [DepGraph.predsOf, Array.getElem?_push, Nat.ne_of_lt hv]

theorem predsOf_push_size {a : Array (List Nat)} {p : List Nat} :
    DepGraph.predsOf ⟨a.push p⟩ a.size = p := by
  simp [DepGraph.predsOf]

theorem predsOf_ge {a : Array (List Nat)} {v : Nat} (hv : a.size ≤ v) :
    DepGraph.predsOf ⟨a⟩ v = [] := by
  simp [DepGraph.predsOf, Array.getElem?_eq_none hv]

theorem mem_predsOf_push {a : Array (List Nat)} {p : List Nat} {u v : Nat}
    (h : u ∈ DepGraph.predsOf ⟨a.push p⟩ v) :
    (v < a.size ∧ u ∈ DepGraph.predsOf ⟨a⟩ v) ∨ (v = a.size ∧ u ∈ p) := by
  rcases Nat.lt_or_ge v a.size with hv | hv
  · exact Or.inl ⟨hv, by rwa [predsOf_push_lt hv] at h⟩
  · rcases Nat.lt_or_ge v (a.size + 1) with hv' | hv'
    · have : v = a.size := by omega
      subst this; exact Or.inr ⟨rfl, by rwa [predsOf_push_size] at h⟩
    · rw [predsOf_ge (by simp; omega)] at h; cases h

theorem grows_push (st : St) (pg ph : List Nat) : Grows st (st.push pg ph) := by
  refine ⟨by simp [St.push], fun u v h => ?_⟩
  rcases Nat.lt_or_ge v st.g.size with hv | hv
  · simp only [G, St.push]; rw [predsOf_push_lt hv]; exact h
  · simp only [G] at h; rw [predsOf_ge hv] at h; cases h

theorem Grows.reach {st st' : St} (hg : Grows st st') {u v : Nat}
    (r : DepGraph.Reach (G st) u v) : DepGraph.Reach (G st') u v :=
  DepGraph.Reach.mono hg.2 r

/-- Pushing an event keeps the invariant's graph parts, given the new event's own edges. -/
theorem inv_push {M : Nat → List Nat} {env : Env} {st : St} (hi : Inv M env st)
    {pg ph : List Nat} (hf : ∀ u ∈ pg, u < st.g.size) (hs : ∀ u ∈ ph, u ∈ pg)
    (he : ∀ u ∈ pg, ∃ w ∈ ph, DepGraph.Reach (G st) u w) (env' : Env)
    (hb : ∀ t e, env' t = some e → e < st.g.size + 1)
    (hsound : ∀ t d e e', d ∈ M t → env' t = some e → env' d = some e' →
      DepGraph.Reach (G (st.push pg ph)) e' e) :
    Inv M env' (st.push pg ph) := by
  have hgr := grows_push st pg ph
  refine ⟨by simp [St.push, hi.size], ?_, ?_, ?_, by simpa [St.push] using hb, hsound⟩
  · intro v u h
    simp only [G, St.push] at h
    rcases mem_predsOf_push h with ⟨hv, hp⟩ | ⟨hv, hp⟩
    · exact hi.fwd v u hp
    · subst hv; exact hf u hp
  · intro v u h
    simp only [H, St.push] at h
    rcases mem_predsOf_push h with ⟨hv, hp⟩ | ⟨hv, hp⟩
    · simp only [G, St.push]; rw [predsOf_push_lt (by rw [← hi.size]; exact hv)]
      exact hi.sub v u hp
    · subst hv; simp only [G, St.push]; rw [hi.size, predsOf_push_size]; exact hs u hp
  · intro v u h
    simp only [G, St.push] at h
    rcases mem_predsOf_push h with ⟨hv, hp⟩ | ⟨hv, hp⟩
    · obtain ⟨w, hw, r⟩ := hi.edge v u hp
      refine ⟨w, ?_, hgr.reach r⟩
      simp only [H, St.push]; rw [predsOf_push_lt (by rw [hi.size]; exact hv)]; exact hw
    · subst hv
      obtain ⟨w, hw, r⟩ := he u hp
      refine ⟨w, ?_, hgr.reach r⟩
      simp only [H, St.push]; rw [← hi.size, predsOf_push_size]; exact hw

/-- Moving to a bigger graph keeps the claims of an environment whose events are in the old one. -/
theorem inv_rebase {M : Nat → List Nat} {env env1 : Env} {st st1 : St} (hi : Inv M env st)
    (hi1 : Inv M env1 st1) (hg : Grows st st1) : Inv M env st1 :=
  ⟨hi1.size, hi1.fwd, hi1.sub, hi1.edge,
    fun t e h => Nat.lt_of_lt_of_le (hi.bound t e h) hg.1,
    fun t d e e' hd ht he => hg.reach (hi.sound t d e e' hd ht he)⟩

theorem pre_of_ok {M : Nat → List Nat} {env : Env} {st : St} {ss : List Stmt} (h : OK M ss) :
    Pre M env st ss := by
  cases h <;> simp only [Pre] <;> constructor <;> assumption

/-- Some number is above every element of a list. -/
theorem exists_bound (l : List Nat) : ∃ N, ∀ d ∈ l, d < N := by
  induction l with
  | nil => exact ⟨0, by simp⟩
  | cons a l ih =>
    obtain ⟨N, hN⟩ := ih
    refine ⟨max N (a + 1), fun d hd => ?_⟩
    simp only [List.mem_cons] at hd
    rcases hd with rfl | hd
    · omega
    · have := hN d hd; omega

/-- A dependency `keep` drops is waited for by one it keeps. -/
theorem kept_cover {M : Nat → List Nat} (hM : MDown M) {env : Env} {g : DepGraph}
    (hs : ∀ t d e e', d ∈ M t → env t = some e → env d = some e' → DepGraph.Reach g e' e)
    {deps : List Nat} (hdef : ∀ d ∈ deps, (env d).isSome) :
    ∀ d ∈ deps, ∃ t ∈ deps, keep M deps t = true ∧
      ∀ e e', env d = some e' → env t = some e → DepGraph.Reach g e' e := by
  obtain ⟨N, hN⟩ := exists_bound deps
  suffices H : ∀ k, ∀ d ∈ deps, N - d ≤ k → ∃ t ∈ deps, keep M deps t = true ∧
      ∀ e e', env d = some e' → env t = some e → DepGraph.Reach g e' e from
    fun d hd => H _ d hd (Nat.le_refl _)
  intro k
  induction k with
  | zero => intro d hd hk; have := hN d hd; omega
  | succ k ih =>
    intro d hd hk
    cases hkd : keep M deps d with
    | true =>
      refine ⟨d, hd, hkd, fun e e' h1 h2 => ?_⟩
      rw [h1] at h2; cases h2; exact .refl _
    | false =>
      simp only [keep, Bool.not_eq_false', List.any_eq_true, List.contains_iff_mem] at hkd
      obtain ⟨s, hsd, hds⟩ := hkd
      have hlt := hM s d hds
      have hsN := hN s hsd
      obtain ⟨t, ht, hkt, hr⟩ := ih s hsd (by omega)
      refine ⟨t, ht, hkt, fun e e' h1 h2 => ?_⟩
      obtain ⟨es, hes⟩ := Option.isSome_iff_exists.mp (hdef s hsd)
      exact (hs s d es e' hds hes h1).trans (hr e es hes h2)

/-! ### The invariant holds through every execution -/

theorem exec_inv {M : Nat → List Nat} (hM : MDown M) {env : Env} {st : St} {ss : List Stmt}
    {env' : Env} {st' : St} (hx : Exec M env st ss env' st') :
    Pre M env st ss → Inv M env st → Inv M env' st' ∧ Ext env env' ∧ Grows st st' := by
  induction hx with
  | nil => intro _ hi; exact ⟨hi, fun _ _ h => h, Grows.refl _⟩
  | @ev env st x deps rest env' st' hfr hdef _ ih =>
    intro hp hi
    simp only [Pre] at hp
    cases hp with
    | ev hc hok =>
    have hgr := grows_push st (deps.filterMap env) ((deps.filter (keep M deps)).filterMap env)
    have hi' : Inv M (upd env x (some st.g.size))
        (st.push (deps.filterMap env) ((deps.filter (keep M deps)).filterMap env)) := by
      apply inv_push hi
      · intro u hu
        obtain ⟨d, _, hdu⟩ := List.mem_filterMap.mp hu
        exact hi.bound d u hdu
      · intro u hu
        obtain ⟨d, hd, hdu⟩ := List.mem_filterMap.mp hu
        exact List.mem_filterMap.mpr ⟨d, (List.mem_filter.mp hd).1, hdu⟩
      · intro u hu
        obtain ⟨d, hd, hdu⟩ := List.mem_filterMap.mp hu
        obtain ⟨t, ht, hkt, hr⟩ := kept_cover hM hi.sound hdef d hd
        obtain ⟨et, het⟩ := Option.isSome_iff_exists.mp (hdef t ht)
        exact ⟨et, List.mem_filterMap.mpr ⟨t, List.mem_filter.mpr ⟨ht, hkt⟩, het⟩, hr et u hdu het⟩
      · intro t e h
        by_cases htx : t = x
        · subst htx; rw [upd_self] at h; cases h; omega
        · rw [upd_ne _ htx] at h; have := hi.bound t e h; omega
      · intro t d e e' hd ht hde
        have hdt := hM t d hd
        by_cases htx : t = x
        · subst htx
          rw [upd_self] at ht; cases ht
          have hdx : d ≠ t := Nat.ne_of_lt hdt
          rw [upd_ne _ hdx] at hde
          have hlast : st.g.size = st.g.size := rfl
          rcases hc d hd with hdd | ⟨d0, hd0, hdd0⟩
          · apply DepGraph.Reach.single
            simp only [G, St.push]; rw [predsOf_push_size]
            exact List.mem_filterMap.mpr ⟨d, hdd, hde⟩
          · obtain ⟨e0, he0⟩ := Option.isSome_iff_exists.mp (hdef d0 hd0)
            refine DepGraph.Reach.step (hgr.reach (hi.sound d0 d e0 e' hdd0 he0 hde)) ?_
            simp only [G, St.push]; rw [predsOf_push_size]
            exact List.mem_filterMap.mpr ⟨d0, hd0, he0⟩
        · rw [upd_ne _ htx] at ht
          by_cases hdx : d = x
          · subst hdx
            have := hfr t (by simp [ht]); omega
          · rw [upd_ne _ hdx] at hde
            exact hgr.reach (hi.sound t d e e' hd ht hde)
    obtain ⟨h1, h2, h3⟩ := ih (pre_of_ok hok) hi'
    exact ⟨h1, (ext_upd _ hfr).trans h2, hgr.trans h3⟩
  | @br env st regions k r yields y x env1 st1 e rest env' st' hr hy hfr _ hey _ ihr ih =>
    intro hp hi
    simp only [Pre] at hp
    cases hp with
    | br hregs hc hok =>
    obtain ⟨hi1, hext1, hg1⟩ := ihr (pre_of_ok (hregs r (List.mem_of_getElem? hr))) hi
    have hbase := inv_rebase hi hi1 hg1
    have hi' : Inv M (upd env x (some e)) st1 := by
      refine ⟨hi1.size, hi1.fwd, hi1.sub, hi1.edge, ?_, ?_⟩
      · intro t e2 h
        by_cases htx : t = x
        · subst htx; rw [upd_self] at h; cases h; exact hi1.bound y e hey
        · rw [upd_ne _ htx] at h; exact hbase.bound t e2 h
      · intro t d e2 e' hd ht hde
        have hdt := hM t d hd
        by_cases htx : t = x
        · subst htx
          rw [upd_self] at ht; cases ht
          rw [upd_ne _ (Nat.ne_of_lt hdt)] at hde
          rcases hc d hd y (List.mem_of_getElem? hy) with rfl | hdy
          · rw [hext1 d e' hde] at hey; cases hey; exact .refl _
          · exact hi1.sound y d _ e' hdy hey (hext1 d e' hde)
        · rw [upd_ne _ htx] at ht
          by_cases hdx : d = x
          · subst hdx; have := hfr t (by simp [ht]); omega
          · rw [upd_ne _ hdx] at hde; exact hbase.sound t d e2 e' hd ht hde
    obtain ⟨h1, h2, h3⟩ := ih (pre_of_ok hok) hi'
    exact ⟨h1, (ext_upd _ hfr).trans h2, hg1.trans h3⟩
  | @loop env init c st x arg body yield rest env' st' hc _ ih =>
    intro hp hi
    simp only [Pre] at hp
    cases hp with
    | loop hb hinit hly hx hok =>
    refine ih ⟨hb, hly, hx, hok, hi.bound init c hc, fun d e' hd hde => ?_⟩ hi
    rcases hinit d hd with rfl | hdi
    · rw [hc] at hde; cases hde; exact .refl _
    · exact hi.sound init d c e' hdi hc hde
  | @loopStep env arg c st body env1 st1 yield c' x rest env' st' hfa _ hy _ ihb ih =>
    intro hp hi
    obtain ⟨hb, hly, hx, hok, hcb, hinv⟩ := hp
    have hia : Inv M (upd env arg (some c)) st := by
      refine ⟨hi.size, hi.fwd, hi.sub, hi.edge, ?_, ?_⟩
      · intro t e h
        by_cases hta : t = arg
        · subst hta; rw [upd_self] at h; cases h; exact hcb
        · rw [upd_ne _ hta] at h; exact hi.bound t e h
      · intro t d e e' hd ht hde
        have hdt := hM t d hd
        by_cases hta : t = arg
        · subst hta
          rw [upd_self] at ht; cases ht
          rw [upd_ne _ (Nat.ne_of_lt hdt)] at hde
          exact hinv d e' hd hde
        · rw [upd_ne _ hta] at ht
          by_cases hda : d = arg
          · subst hda; have := hfa t (by simp [ht]); omega
          · rw [upd_ne _ hda] at hde; exact hi.sound t d e e' hd ht hde
    obtain ⟨hi1, hext1, hg1⟩ := ihb (pre_of_ok hb) hia
    have hca : env1 arg = some c := hext1 arg c (upd_self _ _ _)
    refine (fun ⟨h1, h2, h3⟩ => ⟨h1, h2, hg1.trans h3⟩) (ih ⟨hb, hly, hx, hok, hi1.bound yield c' hy, ?_⟩
      (inv_rebase hi hi1 hg1))
    intro d e' hd hde
    have hda : d ≠ arg := Nat.ne_of_lt (hM arg d hd)
    have hde1 : env1 d = some e' := hext1 d e' (by rw [upd_ne _ hda]; exact hde)
    rcases hly d hd with rfl | hdy | rfl | hay
    · rw [hde1] at hy; cases hy; exact .refl _
    · exact hi1.sound yield d c' e' hdy hy hde1
    · rw [hca] at hy; cases hy; exact hg1.reach (hinv _ e' hd hde)
    · exact (hg1.reach (hinv d e' hd hde)).trans (hi1.sound yield arg c' c hay hy hca)
  | @loopDone env x c st rest env' st' arg body yield hfr _ ih =>
    intro hp hi
    obtain ⟨_, _, hx, hok, hcb, hinv⟩ := hp
    have hi' : Inv M (upd env x (some c)) st := by
      refine ⟨hi.size, hi.fwd, hi.sub, hi.edge, ?_, ?_⟩
      · intro t e h
        by_cases htx : t = x
        · subst htx; rw [upd_self] at h; cases h; exact hcb
        · rw [upd_ne _ htx] at h; exact hi.bound t e h
      · intro t d e e' hd ht hde
        have hdt := hM t d hd
        by_cases htx : t = x
        · subst htx
          rw [upd_self] at ht; cases ht
          rw [upd_ne _ (Nat.ne_of_lt hdt)] at hde
          exact hinv d e' (hx d hd) hde
        · rw [upd_ne _ htx] at ht
          by_cases hdx : d = x
          · subst hdx; have := hfr t (by simp [ht]); omega
          · rw [upd_ne _ hdx] at hde; exact hi.sound t d e e' hd ht hde
    obtain ⟨h1, h2, h3⟩ := ih (pre_of_ok hok) hi'
    exact ⟨h1, (ext_upd _ hfr).trans h2, h3⟩
  | @par env init st x body yield rest env' st' hin _ ih =>
    intro hp hi
    simp only [Pre] at hp
    cases hp with
    | par hb hc hok => exact ih ⟨hb, hc, hok, by simp, hin⟩ hi
  | @parStep env st body env1 st1 yield y x init ys rest env' st' _ hy _ ihb ih =>
    intro hp hi
    obtain ⟨hb, hc, hok, hys, hin⟩ := hp
    obtain ⟨hi1, _, hg1⟩ := ihb (pre_of_ok hb) hi
    refine (fun ⟨h1, h2, h3⟩ => ⟨h1, h2, hg1.trans h3⟩)
      (ih ⟨hb, hc, hok, ?_, hin⟩ (inv_rebase hi hi1 hg1))
    intro u hu
    simp only [List.mem_cons] at hu
    rcases hu with rfl | hu
    · exact hi1.bound yield u hy
    · exact Nat.lt_of_lt_of_le (hys u hu) hg1.1
  | @parDone env x init c st ys rest env' st' body yield hfr hc _ ih =>
    intro hp hi
    obtain ⟨_, hcx, hok, hys, _⟩ := hp
    have hgr := grows_push st (c :: ys) (c :: ys)
    have hcl : c < st.g.size := hi.bound init c hc
    have hi' : Inv M (upd env x (some st.g.size)) (st.push (c :: ys) (c :: ys)) := by
      apply inv_push hi
      · intro u hu; simp only [List.mem_cons] at hu; rcases hu with rfl | hu
        · exact hcl
        · exact hys u hu
      · exact fun u hu => hu
      · exact fun u hu => ⟨u, hu, .refl _⟩
      · intro t e h
        by_cases htx : t = x
        · subst htx; rw [upd_self] at h; cases h; omega
        · rw [upd_ne _ htx] at h; have := hi.bound t e h; omega
      · intro t d e e' hd ht hde
        have hdt := hM t d hd
        by_cases htx : t = x
        · subst htx
          rw [upd_self] at ht; cases ht
          rw [upd_ne _ (Nat.ne_of_lt hdt)] at hde
          have hedge : c ∈ DepGraph.predsOf (G (st.push (c :: ys) (c :: ys))) st.g.size := by
            simp only [G, St.push]; rw [predsOf_push_size]; simp
          rcases hcx d hd with rfl | hdi
          · rw [hc] at hde; cases hde; exact .single hedge
          · exact .step (hgr.reach (hi.sound init d c e' hdi hc hde)) hedge
        · rw [upd_ne _ htx] at ht
          by_cases hdx : d = x
          · subst hdx; have := hfr t (by simp [ht]); omega
          · rw [upd_ne _ hdx] at hde; exact hgr.reach (hi.sound t d e e' hd ht hde)
    obtain ⟨h1, h2, h3⟩ := ih (pre_of_ok hok) hi'
    exact ⟨h1, (ext_upd _ hfr).trans h2, hgr.trans h3⟩

/-! ### The pruned graph has the same reachability -/

/-- A subgraph in which every dropped edge's source still reaches its target's kept
dependency reaches what the graph reaches. -/
theorem reach_of_edge {g h : DepGraph} (hf : g.Forward) (hsub : ∀ v u, u ∈ h.predsOf v → u ∈ g.predsOf v)
    (he : ∀ v u, u ∈ g.predsOf v → ∃ w ∈ h.predsOf v, DepGraph.Reach g u w) :
    ∀ u v, DepGraph.Reach g u v → DepGraph.Reach h u v := by
  intro u v
  induction v using Nat.strongRecOn with
  | _ v ih =>
    intro r
    cases r with
    | refl => exact .refl _
    | step r hp =>
      rename_i w'
      obtain ⟨w, hw, rw⟩ := he v w' hp
      have hwv : w < v := hf v w (hsub v w hw)
      exact .step (ih w hwv (r.trans rw)) hw

/-- **Pruning keeps every execution's order.** Run from a state where the invariant holds (for
example no events and no visible tokens), a program whose claims satisfy `OK` builds a pruned
graph with exactly the reachability of the full one, whatever regions and iteration counts the
execution takes. -/
theorem prune_sameReach {M : Nat → List Nat} (hM : MDown M) {ss : List Stmt} (hok : OK M ss)
    {env env' : Env} {st st' : St} (hi : Inv M env st) (hx : Exec M env st ss env' st') :
    ∀ u v, DepGraph.Reach (G st') u v ↔ DepGraph.Reach (H st') u v := by
  obtain ⟨hi', _, _⟩ := exec_inv hM hx (pre_of_ok hok) hi
  intro u v
  exact ⟨reach_of_edge hi'.fwd hi'.sub hi'.edge u v, DepGraph.Reach.mono (fun u v h => hi'.sub v u h)⟩

/-- The empty start: no events, no visible tokens. -/
theorem inv_empty (M : Nat → List Nat) : Inv M (fun _ => none) ⟨#[], #[]⟩ := by
  refine ⟨rfl, ?_, ?_, ?_, by simp, by simp⟩ <;> intro v u h <;> simp [G, H, DepGraph.predsOf] at h

/-! ### The analysis

`anaL` computes the claims `air-dependency-canonicalize` uses, in one pass in program order:

* an async op waits for its dependencies and what they wait for;
* a branch op's token, for what every region's yield waits for (or is);
* a loop's iteration argument is first assumed to keep its initial token's claim (the token and
  what it waits for). If the yield then waits for the iteration argument, that holds in every
  iteration (D26) and the loop's token has the same claim; if not, the body is analysed again
  with no claim for the iteration argument, and the loop's token has none;
* an `scf.parallel`'s token, for its initial token and what that waits for.

Every claim of `t` keeps only tokens numbered before `t`, so `MDown` holds whatever the program.
`ok_ana`: on a program numbered in order (`WFL`), the claims satisfy `OK`, so
`prune_ana` applies `prune_sameReach` to them. -/

def setM (M : Nat → List Nat) (x : Nat) (S : List Nat) : Nat → List Nat :=
  fun t => if t = x then S else M t

/-- What every yield in `ys` is or waits for. -/
def meet (M : Nat → List Nat) : List Nat → List Nat
  | [] => []
  | y :: ys => (y :: M y).filter fun d => ys.all fun y' => d == y' || (M y').contains d

mutual
def anaS (M : Nat → List Nat) : Stmt → (Nat → List Nat)
  | .ev x deps => setM M x ((deps ++ deps.flatMap M).filter (· < x))
  | .br x regions yields =>
      let M' := anaR M regions
      setM M' x ((meet M' yields).filter (· < x))
  | .loop x arg init body yield =>
      let A := (init :: M init).filter (· < arg)
      let MA := anaL (setM M arg A) body
      if arg == yield || (MA yield).contains arg then setM MA x (A.filter (· < x))
      else setM (anaL (setM M arg []) body) x []
  | .loopAt .. => M
  | .par x init body _ =>
      setM (anaL M body) x ((init :: M init).filter (· < x))
  | .parAt .. => M
def anaL (M : Nat → List Nat) : List Stmt → (Nat → List Nat)
  | [] => M
  | s :: rest => anaL (anaS M s) rest
def anaR (M : Nat → List Nat) : List (List Stmt) → (Nat → List Nat)
  | [] => M
  | r :: rs => anaR (anaL M r) rs
end

/-- The claims for a whole program. -/
def ana (ss : List Stmt) : Nat → List Nat := anaL (fun _ => []) ss

/-! A program numbered in order: the tokens a statement defines lie in `[lo, hi)`, the regions of
a branch op and the body of a loop before its token, an iteration argument before the body, and
every token a statement names (a dependency, a yield, an initial token) before the token it
defines. -/
mutual
def WFS (lo hi : Nat) : Stmt → Prop
  | .ev x deps => lo ≤ x ∧ x < hi ∧ ∀ d ∈ deps, d < x
  | .br x regions yields => WFR lo x regions ∧ x < hi ∧ ∀ y ∈ yields, y < x
  | .loop x arg init body yield => lo ≤ arg ∧ init < arg ∧ WFL (arg + 1) x body ∧ yield < x ∧ x < hi
  | .loopAt .. => False
  | .par x init body yield => init < lo ∧ WFL lo x body ∧ yield < x ∧ x < hi
  | .parAt .. => False
def WFL (lo hi : Nat) : List Stmt → Prop
  | [] => lo ≤ hi
  | s :: rest => ∃ mid, WFS lo mid s ∧ WFL mid hi rest
def WFR (lo hi : Nat) : List (List Stmt) → Prop
  | [] => lo ≤ hi
  | r :: rs => ∃ mid, WFL lo mid r ∧ WFR mid hi rs
end

theorem setM_self (M : Nat → List Nat) (x : Nat) (S : List Nat) : setM M x S x = S := by simp [setM]

theorem setM_ne {M : Nat → List Nat} {x t : Nat} (S : List Nat) (h : t ≠ x) : setM M x S t = M t := by
  simp [setM, h]

mutual
theorem wfS_le {lo hi : Nat} : ∀ {s : Stmt}, WFS lo hi s → lo ≤ hi
  | .ev _ _, h => by obtain ⟨h1, h2, _⟩ := h; omega
  | .br _ regions _, h => by obtain ⟨h1, h2, _⟩ := h; have := wfR_le h1; omega
  | .loop .., h => by obtain ⟨h1, _, h3, _, h5⟩ := h; have := wfL_le h3; omega
  | .loopAt .., h => h.elim
  | .par _ _ body _, h => by obtain ⟨_, h2, _, h4⟩ := h; have := wfL_le h2; omega
  | .parAt .., h => h.elim
theorem wfL_le {lo hi : Nat} : ∀ {ss : List Stmt}, WFL lo hi ss → lo ≤ hi
  | [], h => h
  | _ :: _, h => by obtain ⟨mid, h1, h2⟩ := h; have := wfS_le h1; have := wfL_le h2; omega
theorem wfR_le {lo hi : Nat} : ∀ {rs : List (List Stmt)}, WFR lo hi rs → lo ≤ hi
  | [], h => h
  | _ :: _, h => by obtain ⟨mid, h1, h2⟩ := h; have := wfL_le h1; have := wfR_le h2; omega
end

/-! The analysis of a statement changes only the claims of the tokens it defines. -/
mutual
theorem frameS {lo hi : Nat} (M : Nat → List Nat) {t : Nat} (ht : t < lo ∨ hi ≤ t) :
    ∀ {s : Stmt}, WFS lo hi s → anaS M s t = M t
  | .ev x deps, h => by
    obtain ⟨h1, h2, _⟩ := h
    simp only [anaS]; rw [setM_ne _ (by omega)]
  | .br x regions yields, h => by
    obtain ⟨h1, h2, _⟩ := h
    have := wfR_le h1
    simp only [anaS]; rw [setM_ne _ (by omega)]
    exact frameR M (by omega) h1
  | .loop x arg init body yield, h => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := h
    have := wfL_le h3
    simp only [anaS]
    split
    · rw [setM_ne _ (by omega), frameL _ (by omega) h3, setM_ne _ (by omega)]
    · rw [setM_ne _ (by omega), frameL _ (by omega) h3, setM_ne _ (by omega)]
  | .par x init body yield, h => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    have := wfL_le h2
    simp only [anaS]; rw [setM_ne _ (by omega)]
    exact frameL M (by omega) h2
theorem frameL {lo hi : Nat} (M : Nat → List Nat) {t : Nat} (ht : t < lo ∨ hi ≤ t) :
    ∀ {ss : List Stmt}, WFL lo hi ss → anaL M ss t = M t
  | [], _ => rfl
  | s :: rest, h => by
    obtain ⟨mid, h1, h2⟩ := h
    have := wfS_le h1; have := wfL_le h2
    simp only [anaL]
    rw [frameL _ (by omega) h2, frameS M (by omega) h1]
theorem frameR {lo hi : Nat} (M : Nat → List Nat) {t : Nat} (ht : t < lo ∨ hi ≤ t) :
    ∀ {rs : List (List Stmt)}, WFR lo hi rs → anaR M rs t = M t
  | [], _ => rfl
  | r :: rs, h => by
    obtain ⟨mid, h1, h2⟩ := h
    have := wfL_le h1; have := wfR_le h2
    simp only [anaR]
    rw [frameR _ (by omega) h2, frameL M (by omega) h1]
end

/-! Every claim names earlier tokens. -/
theorem mdown_setM {M : Nat → List Nat} (hM : MDown M) (x : Nat) {S : List Nat}
    (hS : ∀ d ∈ S, d < x) : MDown (setM M x S) := by
  intro t d hd
  by_cases htx : t = x
  · subst htx; rw [setM_self] at hd; exact hS d hd
  · rw [setM_ne _ htx] at hd; exact hM t d hd

theorem lt_of_mem_filter_lt {l : List Nat} {x d : Nat} (h : d ∈ l.filter (· < x)) : d < x := by
  simpa using (List.mem_filter.mp h).2

mutual
theorem mdownS {M : Nat → List Nat} (hM : MDown M) : ∀ (s : Stmt), MDown (anaS M s)
  | .ev x deps => mdown_setM hM x fun _ h => lt_of_mem_filter_lt h
  | .br x regions yields => mdown_setM (mdownR hM regions) x fun _ h => lt_of_mem_filter_lt h
  | .loop x arg init body yield => by
    simp only [anaS]
    split
    · exact mdown_setM (mdownL (mdown_setM hM arg fun _ h => lt_of_mem_filter_lt h) body) x
        fun _ h => lt_of_mem_filter_lt h
    · exact mdown_setM (mdownL (mdown_setM hM arg (by simp)) body) x (by simp)
  | .loopAt .. => hM
  | .par x init body yield => mdown_setM (mdownL hM body) x fun _ h => lt_of_mem_filter_lt h
  | .parAt .. => hM
theorem mdownL {M : Nat → List Nat} (hM : MDown M) : ∀ (ss : List Stmt), MDown (anaL M ss)
  | [] => hM
  | s :: rest => mdownL (mdownS hM s) rest
theorem mdownR {M : Nat → List Nat} (hM : MDown M) : ∀ (rs : List (List Stmt)), MDown (anaR M rs)
  | [] => hM
  | r :: rs => mdownR (mdownL hM r) rs
end

/-! The claims satisfy `OK`. `F` is the claims of the whole program; it agrees with the analysis
of a statement on every token before the statement's end. -/

/-- `OK`'s conditions on one statement. -/
def OKS (M : Nat → List Nat) : Stmt → Prop
  | .ev x deps => ∀ d ∈ M x, d ∈ deps ∨ ∃ d0 ∈ deps, d ∈ M d0
  | .br x regions yields => (∀ r ∈ regions, OK M r) ∧ ∀ d ∈ M x, ∀ y ∈ yields, d = y ∨ d ∈ M y
  | .loop x arg init body yield => OK M body ∧ (∀ d ∈ M arg, d = init ∨ d ∈ M init) ∧
      LoopYield M arg yield ∧ ∀ d ∈ M x, d ∈ M arg
  | .loopAt .. => False
  | .par x init body _ => OK M body ∧ ∀ d ∈ M x, d = init ∨ d ∈ M init
  | .parAt .. => False

theorem ok_cons {M : Nat → List Nat} {s : Stmt} {rest : List Stmt} (h : OKS M s) (hr : OK M rest) :
    OK M (s :: rest) := by
  cases s with
  | ev => exact .ev h hr
  | br => exact .br h.1 h.2 hr
  | loop => exact .loop h.1 h.2.1 h.2.2.1 h.2.2.2 hr
  | loopAt => exact h.elim
  | par => exact .par h.1 h.2 hr
  | parAt => exact h.elim

theorem mem_meet {M : Nat → List Nat} {ys : List Nat} {d : Nat} (h : d ∈ meet M ys) :
    ∀ y ∈ ys, d = y ∨ d ∈ M y := by
  cases ys with
  | nil => simp [meet] at h
  | cons y0 ys =>
    simp only [meet, List.mem_filter, List.all_eq_true, Bool.or_eq_true, beq_iff_eq,
      List.contains_iff_mem, List.mem_cons] at h
    obtain ⟨h0, hall⟩ := h
    intro y hy
    simp only [List.mem_cons] at hy
    rcases hy with rfl | hy
    · exact h0
    · exact hall y hy

mutual
theorem okS {lo hi : Nat} (M F : Nat → List Nat) :
    ∀ {s : Stmt}, WFS lo hi s → (∀ t < hi, F t = anaS M s t) → OKS F s
  | .ev x deps, h, hF => by
    obtain ⟨_, h2, h3⟩ := h
    intro d hd
    rw [hF x h2] at hd
    simp only [anaS, setM_self, List.mem_filter, List.mem_append, List.mem_flatMap] at hd
    rcases hd.1 with hdd | ⟨d0, hd0, hdd0⟩
    · exact Or.inl hdd
    · refine Or.inr ⟨d0, hd0, ?_⟩
      have hlt := h3 d0 hd0
      rw [hF d0 (by omega)]; simp only [anaS]; rw [setM_ne _ (by omega)]; exact hdd0
  | .br x regions yields, h, hF => by
    obtain ⟨h1, h2, h3⟩ := h
    have hR : ∀ t < x, F t = anaR M regions t := fun t ht => by
      rw [hF t (by omega)]; simp only [anaS]; rw [setM_ne _ (by omega)]
    refine ⟨okR M F h1 hR, fun d hd y hy => ?_⟩
    rw [hF x h2] at hd
    simp only [anaS, setM_self] at hd
    rw [hR y (h3 y hy)]
    exact mem_meet (List.mem_filter.mp hd).1 y hy
  | .loop x arg init body yield, h, hF => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := h
    have hbl := wfL_le h3
    simp only [anaS] at hF
    split at hF
    · rename_i hc
      have hB : ∀ t < x, F t = anaL (setM M arg ((init :: M init).filter (· < arg))) body t :=
        fun t ht => by rw [hF t (by omega), setM_ne _ (by omega)]
      have hFarg : F arg = (init :: M init).filter (· < arg) := by
        rw [hB arg (by omega), frameL _ (by omega) h3, setM_self]
      have hFinit : F init = M init := by
        rw [hB init (by omega), frameL _ (by omega) h3, setM_ne _ (by omega)]
      refine ⟨okL _ F h3 hB, fun d hd => ?_, fun d _ => ?_, fun d hd => ?_⟩
      · rw [hFarg] at hd; rw [hFinit]
        have := (List.mem_filter.mp hd).1
        simpa using this
      · simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at hc
        rw [hB yield h4]
        rcases hc with hc | hc
        · exact Or.inr (Or.inr (Or.inl hc))
        · exact Or.inr (Or.inr (Or.inr hc))
      · rw [hF x h5, setM_self] at hd
        rw [hFarg]; exact (List.mem_filter.mp hd).1
    · have hB : ∀ t < x, F t = anaL (setM M arg []) body t :=
        fun t ht => by rw [hF t (by omega), setM_ne _ (by omega)]
      have hFarg : F arg = [] := by rw [hB arg (by omega), frameL _ (by omega) h3, setM_self]
      refine ⟨okL _ F h3 hB, by simp [hFarg], by simp [LoopYield, hFarg], fun d hd => ?_⟩
      rw [hF x h5, setM_self] at hd; cases hd
  | .par x init body yield, h, hF => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    have hbl := wfL_le h2
    have hB : ∀ t < x, F t = anaL M body t := fun t ht => by
      rw [hF t (by omega)]; simp only [anaS]; rw [setM_ne _ (by omega)]
    refine ⟨okL M F h2 hB, fun d hd => ?_⟩
    rw [hF x h4] at hd
    simp only [anaS, setM_self, List.mem_filter, List.mem_cons] at hd
    rw [hB init (by omega), frameL _ (by omega) h2]
    exact hd.1
  | .loopAt .., h, _ => h.elim
  | .parAt .., h, _ => h.elim
termination_by structural s => s
theorem okL {lo hi : Nat} (M F : Nat → List Nat) :
    ∀ {ss : List Stmt}, WFL lo hi ss → (∀ t < hi, F t = anaL M ss t) → OK F ss
  | [], _, _ => .nil
  | s :: rest, h, hF => by
    obtain ⟨mid, h1, h2⟩ := h
    have := wfL_le h2
    refine ok_cons (okS M F h1 fun t ht => ?_) (okL (anaS M s) F h2 hF)
    rw [hF t (by omega)]; simp only [anaL]; rw [frameL _ (by omega) h2]
termination_by structural ss => ss
theorem okR {lo hi : Nat} (M F : Nat → List Nat) :
    ∀ {rs : List (List Stmt)}, WFR lo hi rs → (∀ t < hi, F t = anaR M rs t) → ∀ r ∈ rs, OK F r
  | [], _, _ => by simp
  | r :: rs, h, hF => by
    obtain ⟨mid, h1, h2⟩ := h
    have := wfR_le h2
    intro r' hr'
    simp only [List.mem_cons] at hr'
    rcases hr' with hr' | hr'
    · rw [hr']
      exact okL M F h1 fun t ht => by
        rw [hF t (by omega)]; simp only [anaR]; rw [frameR _ (by omega) h2]
    · exact okR (anaL M r) F h2 hF r' hr'
termination_by structural rs => rs
end

theorem ok_ana {lo hi : Nat} {ss : List Stmt} (h : WFL lo hi ss) : OK (ana ss) ss :=
  okL _ _ h fun _ _ => rfl

theorem mdown_ana (ss : List Stmt) : MDown (ana ss) :=
  mdownL (fun _ _ h => by simp at h) ss

/-- **The analysis is safe.** For a program numbered in order, dropping each dependency that
another dependency of the same op waits for by `ana`'s claims keeps every execution's order. -/
theorem prune_ana {lo hi : Nat} {ss : List Stmt} (h : WFL lo hi ss) {env' : Env} {st' : St}
    (hx : Exec (ana ss) (fun _ => none) ⟨#[], #[]⟩ ss env' st') :
    ∀ u v, DepGraph.Reach (G st') u v ↔ DepGraph.Reach (H st') u v :=
  prune_sameReach (mdown_ana ss) (ok_ana h) (inv_empty _) hx

/-! ### The loop decision does not depend on what outer tokens are claimed to wait for

When an outer loop's body is analysed again (its yield does not wait for its iteration argument),
the claims differ from the first analysis only in what tokens defined before the body wait for.
`agreeL`: claims that agree on whether each token from `L` on is waited for stay in agreement
through the analysis. So every inner loop takes the same decision in both analyses
(`loop_decision_agree`), and an implementation may keep the decision of the first. -/

/-- `M` and `M'` agree on whether each token from `L` on is claimed. -/
def Agree (L : Nat) (M M' : Nat → List Nat) : Prop := ∀ t a, L ≤ a → (a ∈ M t ↔ a ∈ M' t)

theorem agree_setM {L : Nat} {M M' : Nat → List Nat} (h : Agree L M M') (x : Nat) {S S' : List Nat}
    (hS : ∀ a, L ≤ a → (a ∈ S ↔ a ∈ S')) : Agree L (setM M x S) (setM M' x S') := by
  intro t a ha
  by_cases htx : t = x
  · subst htx; rw [setM_self, setM_self]; exact hS a ha
  · rw [setM_ne _ htx, setM_ne _ htx]; exact h t a ha

theorem mem_meet_iff {M : Nat → List Nat} {ys : List Nat} {a : Nat} :
    a ∈ meet M ys ↔ ∃ y0 rest, ys = y0 :: rest ∧ (a = y0 ∨ a ∈ M y0) ∧
      ∀ y ∈ rest, a = y ∨ a ∈ M y := by
  cases ys with
  | nil => simp [meet]
  | cons y0 rest =>
    simp only [meet, List.mem_filter, List.mem_cons, List.all_eq_true, Bool.or_eq_true, beq_iff_eq,
      List.contains_iff_mem, List.cons.injEq]
    constructor
    · rintro ⟨h0, h1⟩; exact ⟨y0, rest, ⟨rfl, rfl⟩, h0, h1⟩
    · rintro ⟨_, _, ⟨rfl, rfl⟩, h0, h1⟩; exact ⟨h0, h1⟩

mutual
theorem agreeS {L lo hi : Nat} (hL : L ≤ lo) {M M' : Nat → List Nat} (h : Agree L M M') :
    ∀ {s : Stmt}, WFS lo hi s → Agree L (anaS M s) (anaS M' s)
  | .ev x deps, _ => by
    simp only [anaS]
    refine agree_setM h x fun a ha => ?_
    simp only [List.mem_filter, List.mem_append, List.mem_flatMap]
    constructor
    · rintro ⟨h1 | ⟨d, hd, had⟩, h2⟩
      · exact ⟨Or.inl h1, h2⟩
      · exact ⟨Or.inr ⟨d, hd, (h d a ha).mp had⟩, h2⟩
    · rintro ⟨h1 | ⟨d, hd, had⟩, h2⟩
      · exact ⟨Or.inl h1, h2⟩
      · exact ⟨Or.inr ⟨d, hd, (h d a ha).mpr had⟩, h2⟩
  | .br x regions yields, hw => by
    obtain ⟨h1, _, _⟩ := hw
    have hR := agreeR hL h h1
    simp only [anaS]
    refine agree_setM hR x fun a ha => ?_
    simp only [List.mem_filter, mem_meet_iff]
    constructor
    · rintro ⟨⟨y0, rest, he, h0, hr⟩, hx⟩
      refine ⟨⟨y0, rest, he, ?_, fun y hy => ?_⟩, hx⟩
      · rcases h0 with h0 | h0
        · exact Or.inl h0
        · exact Or.inr ((hR y0 a ha).mp h0)
      · rcases hr y hy with h0 | h0
        · exact Or.inl h0
        · exact Or.inr ((hR y a ha).mp h0)
    · rintro ⟨⟨y0, rest, he, h0, hr⟩, hx⟩
      refine ⟨⟨y0, rest, he, ?_, fun y hy => ?_⟩, hx⟩
      · rcases h0 with h0 | h0
        · exact Or.inl h0
        · exact Or.inr ((hR y0 a ha).mpr h0)
      · rcases hr y hy with h0 | h0
        · exact Or.inl h0
        · exact Or.inr ((hR y a ha).mpr h0)
  | .loop x arg init body yield, hw => by
    obtain ⟨h1, _, h3, _, _⟩ := hw
    have hA : ∀ a, L ≤ a → (a ∈ (init :: M init).filter (· < arg) ↔
        a ∈ (init :: M' init).filter (· < arg)) := by
      intro a ha
      simp only [List.mem_filter, List.mem_cons]
      constructor
      · rintro ⟨h0 | h0, h2⟩
        · exact ⟨Or.inl h0, h2⟩
        · exact ⟨Or.inr ((h init a ha).mp h0), h2⟩
      · rintro ⟨h0 | h0, h2⟩
        · exact ⟨Or.inl h0, h2⟩
        · exact ⟨Or.inr ((h init a ha).mpr h0), h2⟩
    have hMA := agreeL (Nat.le_trans hL (Nat.le_succ_of_le h1)) (agree_setM h arg hA) h3
    have hM0 := agreeL (Nat.le_trans hL (Nat.le_succ_of_le h1))
      (agree_setM h arg (S := []) (S' := []) fun _ _ => Iff.rfl) h3
    have hdec := hMA yield arg (Nat.le_trans hL h1)
    simp only [anaS]
    by_cases hc : (arg == yield || (anaL (setM M arg ((init :: M init).filter (· < arg))) body yield).contains arg) = true
    · have hc' : (arg == yield || (anaL (setM M' arg ((init :: M' init).filter (· < arg))) body yield).contains arg) = true := by
        simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at hc ⊢
        rcases hc with hc | hc
        · exact Or.inl hc
        · exact Or.inr (hdec.mp hc)
      simp only [hc, hc', ↓reduceIte]
      refine agree_setM hMA x fun a ha => ?_
      have hAa := hA a ha
      simp only [List.mem_filter] at hAa ⊢
      exact ⟨fun ⟨h0, h2⟩ => ⟨hAa.mp h0, h2⟩, fun ⟨h0, h2⟩ => ⟨hAa.mpr h0, h2⟩⟩
    · have hc' : ¬ (arg == yield || (anaL (setM M' arg ((init :: M' init).filter (· < arg))) body yield).contains arg) = true := by
        simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at hc ⊢
        intro hc'; apply hc
        rcases hc' with hc' | hc'
        · exact Or.inl hc'
        · exact Or.inr (hdec.mpr hc')
      simp only [Bool.not_eq_true] at hc hc'
      simp only [hc, hc', Bool.false_eq_true, ↓reduceIte]
      exact agree_setM hM0 x fun _ _ => Iff.rfl
  | .par x init body yield, hw => by
    obtain ⟨_, h2, _, _⟩ := hw
    simp only [anaS]
    refine agree_setM (agreeL hL h h2) x fun a ha => ?_
    simp only [List.mem_filter, List.mem_cons]
    constructor
    · rintro ⟨h0 | h0, h2⟩
      · exact ⟨Or.inl h0, h2⟩
      · exact ⟨Or.inr ((h init a ha).mp h0), h2⟩
    · rintro ⟨h0 | h0, h2⟩
      · exact ⟨Or.inl h0, h2⟩
      · exact ⟨Or.inr ((h init a ha).mpr h0), h2⟩
  | .loopAt .., hw => hw.elim
  | .parAt .., hw => hw.elim
termination_by structural s => s
theorem agreeL {L lo hi : Nat} (hL : L ≤ lo) {M M' : Nat → List Nat} (h : Agree L M M') :
    ∀ {ss : List Stmt}, WFL lo hi ss → Agree L (anaL M ss) (anaL M' ss)
  | [], _ => h
  | s :: rest, hw => by
    obtain ⟨mid, h1, h2⟩ := hw
    exact agreeL (Nat.le_trans hL (wfS_le h1)) (agreeS hL h h1) h2
termination_by structural ss => ss
theorem agreeR {L lo hi : Nat} (hL : L ≤ lo) {M M' : Nat → List Nat} (h : Agree L M M') :
    ∀ {rs : List (List Stmt)}, WFR lo hi rs → Agree L (anaR M rs) (anaR M' rs)
  | [], _ => h
  | r :: rs, hw => by
    obtain ⟨mid, h1, h2⟩ := hw
    exact agreeR (Nat.le_trans hL (wfL_le h1)) (agreeL hL h h1) h2
termination_by structural rs => rs
end

/-- **A loop's decision is the same under claims that agree from `L` on.** Two analyses of the
same loop whose claims agree on every token from `L` on (`L` at most the loop's start), for
example a first analysis of an enclosing loop's body and its second one, decide alike whether
the yield waits for the iteration argument. -/
theorem loop_decision_agree {L lo hi x arg init yield : Nat} {body : List Stmt}
    (hw : WFS lo hi (.loop x arg init body yield)) (hL : L ≤ lo) {M M' : Nat → List Nat}
    (h : Agree L M M') :
    (arg ∈ anaL (setM M arg ((init :: M init).filter (· < arg))) body yield ↔
      arg ∈ anaL (setM M' arg ((init :: M' init).filter (· < arg))) body yield) := by
  obtain ⟨h1, _, h3, _, _⟩ := hw
  have hA : ∀ a, L ≤ a → (a ∈ (init :: M init).filter (· < arg) ↔
      a ∈ (init :: M' init).filter (· < arg)) := by
    intro a ha
    simp only [List.mem_filter, List.mem_cons]
    constructor
    · rintro ⟨h0 | h0, h2⟩
      · exact ⟨Or.inl h0, h2⟩
      · exact ⟨Or.inr ((h init a ha).mp h0), h2⟩
    · rintro ⟨h0 | h0, h2⟩
      · exact ⟨Or.inl h0, h2⟩
      · exact ⟨Or.inr ((h init a ha).mpr h0), h2⟩
  exact agreeL (Nat.le_trans hL (Nat.le_succ_of_le h1)) (agree_setM h arg hA) h3 yield arg
    (Nat.le_trans hL h1)

/-- The two analyses of a loop body differ only in the iteration argument's claim, which names
tokens before the loop: they agree from the body on. -/
theorem agree_reanalysis (M : Nat → List Nat) (arg : Nat) (A : List Nat) (hA : ∀ a ∈ A, a < arg) :
    Agree (arg + 1) (setM M arg A) (setM M arg []) := by
  intro t a ha
  by_cases htx : t = arg
  · subst htx; rw [setM_self, setM_self]
    constructor
    · intro h; have := hA a h; omega
    · intro h; cases h
  · rw [setM_ne _ htx, setM_ne _ htx]

/-! ### Examples -/

/-- `/tmp/air043/min2.mlir`: `%6 = wait_all [%1, %5]`, `%5` an `scf.if` whose then region waits
for `%1` and whose else region does not. `%1` is kept. -/
def exBranch : List Stmt :=
  [.ev 0 [], .ev 1 [0], .br 5 [[.ev 2 [1]], [.ev 3 []]] [2, 3], .ev 6 [1, 5]]

example : keep (ana exBranch) [1, 5] 1 = true := by decide
example : WFL 0 7 exBranch := by
  refine ⟨1, ?_, 2, ?_, 6, ⟨⟨3, ⟨3, ?_, ?_⟩, 4, ⟨4, ?_, ?_⟩, ?_⟩, ?_⟩, 7, ?_, ?_⟩ <;>
    simp [WFS, WFL, WFR]

/-- `min3.mlir`: in an `scf.for` whose yield does not wait for the iteration argument `%2`,
`%3 = wait_all [%2, %1]` keeps `%1`. -/
def exLoop (yield : Nat) : List Stmt :=
  [.ev 0 [], .ev 1 [0], .loop 6 2 1 [.ev 3 [2, 1], .ev 4 []] yield]

example : keep (ana (exLoop 4)) [2, 1] 1 = true := by decide
/-- With the yield waiting for the iteration argument (`yield %3`), `%1` may go. -/
example : keep (ana (exLoop 3)) [2, 1] 1 = false := by decide
example : WFL 0 7 (exLoop 4) := by
  refine ⟨1, ?_, 2, ?_, 7, ⟨?_, ?_, ⟨4, ?_, 5, ?_, ?_⟩, ?_⟩, ?_⟩ <;> simp [WFS, WFL]

end

end AirFormal.TokPrune
