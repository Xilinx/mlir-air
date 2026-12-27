module

public import AirFormal.Channels

namespace AirFormal

open Veir

@[expose] public section

/-! # D77's rules: an order derived from conflicts

Not the meaning of ops written without `async` (that is line by line, D81), and not applied by the
instantiation or by any `air-veir` command. A set of rules for turning line-by-line code into an
async program (SEMANTICS.md D77); no pass is claimed to follow them. Event `u` before event `v` in
program order, at least one of them written without `async`, gets an edge `u → v` when

- they touch a common element and one of them writes it (RAW, WAR, WAW), or
- `u` is written without `async` and `v` reads a result of it (an offset included, D62); a result
  of an async op is still ordered only by a token path (D4, D57), or
- they are transfers of one direction on one subchannel (D33),

unless one is a put and the other a get of a subchannel it feeds: in the async program the
transfer is a rendezvous, which needs both running. When the other edges still put one end before
the other, the async program deadlocks without a buffer: the compiler must copy or reject (D81).

Edges join the events themselves, inside hierarchy bodies too (not the hierarchy ops around them).
A hierarchy op written without `async` makes each event inside it count as written without `async`
for the events outside it. An async hierarchy op is a boundary: edges are derived only between
events inside the same async hierarchy instances. Events of two instances of one concurrent op
(herd tiles, segment, launch and rank instances, the iterations of a parallel loop) get no edge from
program order.
-/

/-- Whether two events part at two instances of one concurrent op. -/
def threadsConcurrent : List (Bool × Nat × List Int) → List (Bool × Nat × List Int) → Bool
  | a :: as, b :: bs =>
    if a == b then threadsConcurrent as bs else a.1 == b.1 && a.2.1 == b.2.1
  | _, _ => false

/-- Whether two lists of ranges `[lo, hi)` share a position. -/
def rangesMeet (as bs : List (Int × Int)) : Bool :=
  as.any fun (a0, a1) => bs.any fun (b0, b1) => max a0 b0 < min a1 b1

/-- The positions of `as` outside every range of `bs`. -/
def rangesMinus (as bs : List (Int × Int)) : List (Int × Int) :=
  as.flatMap fun r => bs.foldl (init := [r]) fun acc (b0, b1) =>
    acc.flatMap fun (l, h) =>
      if b1 ≤ l || h ≤ b0 then [(l, h)]
      else (if l < b0 then [(l, b0)] else []) ++ (if b1 < h then [(b1, h)] else [])

/-- At least one of two accesses writes. -/
def conflictKinds (a b : RAcc) : Bool := a.kind == .write || b.kind == .write

/-- What the derivation reads of a program. -/
structure DeriveInput where
  /-- What each event touches. -/
  accs : Nat → List RAcc
  /-- A transfer's subchannel and direction, as a number whose parity is the direction (D33). -/
  slot : Nat → Option Nat
  /-- The events written without `async` whose results it reads. -/
  vals : Nat → List Nat
  /-- Whether `u` is ordered before `v` when they conflict (`orders` in `deriveInput`). -/
  ord : Nat → Nat → Bool
  /-- Whether a write of `w` is ordered after everything earlier that touched what it writes, and
  in program order with everything `v` is in program order with. -/
  covers : Nat → Nat → Bool
  /-- Whether an event is a transfer. -/
  isEnd : Nat → Bool
  /-- Whether two events are the two ends of a transfer. -/
  ends : Nat → Nat → Bool
  /-- `false` when no pair is ordered (`ord` is always `false`): nothing to derive. -/
  active : Bool := true

/-- The earlier events touching what access `a` touches that it must follow, from `L` (earlier
accesses to its buffer, newest first). A write by a covering event orders everything earlier that
touched its positions, so they are not looked at further back (`rem` is what is left), except by
the other ends of a transfer that covering event is (`cov`). -/
def scanMem (ord covers isEnd : Nat → Bool) (ends : Nat → Nat → Bool) (a : RAcc) :
    List (Nat × RAcc) → List (Int × Int) → List Nat → List Nat
  | [], _, _ => []
  | (u, b) :: rest, rem, cov =>
    if rem.isEmpty && cov.isEmpty then []
    else if conflictKinds a b && rangesMeet a.ranges b.ranges && ord u then
      (if rangesMeet rem b.ranges || cov.any (ends u) then [u] else []) ++
        scanMem ord covers isEnd ends a rest
          (if rangesMeet rem b.ranges && b.kind == .write && covers u then rangesMinus rem b.ranges
           else rem)
          (if rangesMeet rem b.ranges && b.kind == .write && covers u && isEnd u then u :: cov
           else cov)
    else scanMem ord covers isEnd ends a rest rem cov

/-- The earlier transfers of the same subchannel and direction it must follow, from `L`, newest
first: up to the newest covering one, itself ordered after the rest. -/
def scanSlot (ord covers : Nat → Bool) : List Nat → List Nat
  | [] => []
  | u :: rest =>
    if ord u then u :: (if covers u then [] else scanSlot ord covers rest)
    else scanSlot ord covers rest

/-- The earlier accesses by buffer and the earlier transfers by slot, newest first. -/
structure DIndex where
  byBuf : Std.HashMap Nat (List (Nat × RAcc)) := {}
  bySlot : Std.HashMap Nat (List Nat) := {}

def addAccs (v : Nat) : Std.HashMap Nat (List (Nat × RAcc)) → List RAcc →
    Std.HashMap Nat (List (Nat × RAcc))
  | m, [] => m
  | m, a :: as => addAccs v (m.insert a.buf ((v, a) :: m.getD a.buf [])) as

def DIndex.add (inp : DeriveInput) (ix : DIndex) (v : Nat) : DIndex :=
  { byBuf := addAccs v ix.byBuf (inp.accs v)
    bySlot := match inp.slot v with
      | some k => ix.bySlot.insert k (v :: ix.bySlot.getD k [])
      | none => ix.bySlot }

namespace DeriveInput

/-- Event `v`'s edges, from the index of the events before it. -/
def edgesWith (inp : DeriveInput) (ix : DIndex) (v : Nat) : List Nat :=
  (inp.vals v).filter (fun u => decide (u < v) && inp.ord u v) ++
  (inp.accs v).flatMap (fun a => scanMem (inp.ord · v) (inp.covers · v) inp.isEnd inp.ends a
      (ix.byBuf.getD a.buf []) a.ranges []) ++
  (match inp.slot v with
    | some k => scanSlot (inp.ord · v) (inp.covers · v) (ix.bySlot.getD k [])
    | none => [])

/-- The index of the events before `v`. -/
def index (inp : DeriveInput) : Nat → DIndex
  | 0 => {}
  | v + 1 => (inp.index v).add inp v

/-- The edges the derivation gives event `v`. -/
def edges (inp : DeriveInput) (v : Nat) : List Nat := inp.edgesWith (inp.index v) v

/-- The edges of events `0 .. n-1`, the index built once. -/
def allEdges (inp : DeriveInput) (n : Nat) : Array (List Nat) :=
  ((List.range n).foldl (fun (st : DIndex × Array (List Nat)) v =>
    (st.1.add inp v, st.2.push (inp.edgesWith st.1 v))) ({}, #[])).2

/-- The rule itself, every pair: `u` before `v`, ordered when they conflict, and in conflict. -/
def fullEdge (inp : DeriveInput) (u v : Nat) : Bool :=
  decide (u < v) && inp.ord u v &&
    ((inp.vals v).contains u ||
     (inp.accs v).any (fun a => (inp.accs u).any fun b =>
        a.buf == b.buf && conflictKinds a b && rangesMeet a.ranges b.ranges) ||
     ((inp.slot v).isSome && inp.slot u == inp.slot v))

/-- The rule's edges into `v`. -/
def fullEdges (inp : DeriveInput) (v : Nat) : List Nat := (List.range v).filter (inp.fullEdge · v)

/-- What the reduction needs of the program. -/
structure Ok (inp : DeriveInput) : Prop where
  endsEnd : ∀ u w, inp.ends u w = true → inp.isEnd w = true
  cover : ∀ u w v, inp.covers w v = true → inp.ord u v = true → inp.ends u w = false →
    inp.ord u w = true
  slotEnds : ∀ u w k, inp.slot u = some k → inp.slot w = some k → inp.ends u w = false
  inactive : inp.active = false → ∀ u v, inp.ord u v = false

end DeriveInput

/-- The ranges a pattern touches from `base`, in traversal order, a row of the innermost
dimension at stride 1 as one range. -/
def dimRuns (base : Int) : List Dim → List (Int × Int)
  | [] => [(base, base + 1)]
  | [d] =>
    if d.stride == 1 then
      if d.size == 0 then [] else [(base + d.offset, base + d.offset + d.size)]
    else (List.range d.size).map fun (k : Nat) => let p := base + (d.offset + k) * d.stride; (p, p + 1)
  | d :: ds => (List.range d.size).flatMap fun (k : Nat) => dimRuns (base + (d.offset + k) * d.stride) ds

/-- One range after the ones before it (newest first), joined to the newest if it follows it. -/
def joinStep : List (Int × Int) → Int × Int → List (Int × Int)
  | (l, h) :: rest, (lo, hi) => if lo == h then (l, hi) :: rest else (lo, hi) :: (l, h) :: rest
  | [], (lo, hi) => [(lo, hi)]

/-- Ranges that follow each other joined. -/
def joinRuns (rs : List (Int × Int)) : List (Int × Int) := (rs.foldl joinStep []).reverse

/-- What a channel event touches, for the derived order: the positions its pattern names (a get's padding
included, which it writes zeros to, D31), or its whole buffer when they are only known when it runs
(an offset an event computes, or an `air.channel.issue`). -/
def IProgram.shapeAccess (ip : IProgram) (v : Nat) (sh : EpShape) : RAcc :=
  let whole := sh.shiftBy.isSome || !sh.dynShift.isEmpty ||
    ((ip.chans[v]?).bind (·.issueId)).isSome
  let ranges :=
    if whole then [(0, (ip.buffers[sh.buf]!.type.numel : Int))]
    else match sh.view with
      | some P => runsOf P.toList
      | none =>
        -- A get's padding widens each dimension it pads (`paddedDst`).
        let dims := if sh.isPut || sh.padBefore.isEmpty then sh.dims
          else (sh.dims.zip (sh.padBefore.toList.zip sh.padAfter.toList)).map fun (d, b, a) =>
            { d with size := d.size + b.toNat + a.toNat }
        joinRuns ((dimRuns 0 dims).map fun (lo, hi) => (lo + sh.shift, hi + sh.shift))
  { buf := sh.buf, kind := if sh.isPut then .read else .write, ranges }

/-- Whether two endpoints are the two ends of a transfer: a put and a get of a slot it feeds. -/
def endsOf : Option EpShape → Option EpShape → Bool
  | some a, some b =>
    a.chan == b.chan && a.isPut != b.isPut &&
      (if a.isPut then a.feeds.contains b.slot else b.feeds.contains a.slot)
  | _, _ => false

/-- The concurrent instances an event belongs to (`EventCtx.thread`). -/
def IProgram.threadOf (ip : IProgram) (v : Nat) : List (Bool × Nat × List Int) :=
  (ip.ctxs[v]?.map (·.thread)).getD []

/-- Whether an event is written without `async`. -/
def IProgram.derivedEv (ip : IProgram) (v : Nat) : Bool :=
  (ip.prog.events[v]?.map (·.kind.derived)).getD false

/-- The hierarchy ops without `async` around an event, by their start events. -/
def IProgram.syncScopesOf (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) : List Nat :=
  (ip.threadOf v).filterMap fun (loop, s, _) =>
    if !loop && (ip.prog.events[s]?.map (·.op.getNumResults! ctx == 0)).getD false then some s
    else none

/-- The async hierarchy instances around an event: their start events and points. Order is
derived only within one of them; across their boundary only tokens order. -/
def IProgram.asyncScopesOf (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) :
    List (Nat × List Int) :=
  (ip.threadOf v).filterMap fun (loop, s, pt) =>
    if !loop && (ip.prog.events[s]?.map (·.op.getNumResults! ctx != 0)).getD false then some (s, pt)
    else none

/-- What the derived order is computed from, for a program. -/
def IProgram.deriveInput (ctx : IRContext OpCode) (ip : IProgram) : DeriveInput :=
  let events := ip.prog.events
  let n := events.size
  -- Computed only when there is something to derive (`active`).
  let fps : Thunk (Array (List RAcc)) := Thunk.mk fun _ => (ip.footprintsR ctx).1
  let epsT : Thunk (Array (Option EpShape)) := Thunk.mk fun _ =>
    (Array.range n).map fun v => match ip.endpointShape v with
      | .ok (some ep) => some ep
      | _ => none
  let thread := ip.threadOf
  let syncScopes := ip.syncScopesOf ctx
  let derived := ip.derivedEv
  -- Subchannels numbered in order of first use; twice that, plus one for a put.
  let slotNo : Thunk (Std.HashMap (String × List Int) Nat) := Thunk.mk fun _ =>
    epsT.get.foldl (init := {}) fun m e => match e with
    | some ep => if m.contains (ep.chan, ep.slot) then m else m.insert (ep.chan, ep.slot) m.size
    | none => m
  -- What each event touches, computed once: `accs` is called for each event more than once.
  let accArr : Thunk (Array (List RAcc)) := Thunk.mk fun _ => (Array.range n).map fun v =>
    (fps.get[v]?.getD []) ++ (match epsT.get[v]?.join with
      | some ep => [ip.shapeAccess v ep]
      | none => [])
  { accs := fun v => accArr.get[v]?.getD []
    slot := fun v => epsT.get[v]?.join.bind fun ep =>
      slotNo.get[(ep.chan, ep.slot)]?.map fun k => 2 * k + if ep.isPut then 1 else 0
    vals := fun v => ((events[v]?.map (·.dataDeps)).getD [] ++
      ((ip.offsetReads[v]?.getD []).map (·.1))).filter derived
    -- One of them written without `async`: itself, or a hierarchy op around one and not the other.
    ord := fun u v => (derived u || derived v || syncScopes u != syncScopes v) &&
      !endsOf epsT.get[u]?.join epsT.get[v]?.join && !threadsConcurrent (thread u) (thread v) &&
      ip.asyncScopesOf ctx u == ip.asyncScopesOf ctx v
    covers := fun w v => derived w && (thread w).isPrefixOf (thread v) &&
      ip.asyncScopesOf ctx w == ip.asyncScopesOf ctx v
    isEnd := fun v => epsT.get[v]?.join.isSome
    ends := fun u v => endsOf epsT.get[u]?.join epsT.get[v]?.join
    -- Past both arrays an event is neither written without `async` nor inside a hierarchy op.
    active := (List.range (max n ip.ctxs.size)).any fun v => derived v || !(syncScopes v).isEmpty }

/-- D77's rules: each event's dependencies, with the edges derived for the ops written without `async`
(`DeriveInput.reach_edges_iff`: the same order as the rule's every edge). -/
def IProgram.deriveOrder (ctx : IRContext OpCode) (ip : IProgram) : IProgram :=
  let inp := ip.deriveInput ctx
  -- Only async ops, and no hierarchy op without `async`: nothing to derive.
  if !inp.active then ip else
  let added := inp.allEdges ip.prog.events.size
  let events := ip.prog.events.mapIdx fun v e => { e with implicitDeps := e.implicitDeps ++ added[v]! }
  { ip with prog := { ip.prog with events } }

end

end AirFormal
