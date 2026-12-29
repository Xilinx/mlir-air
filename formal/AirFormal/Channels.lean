module

public import AirFormal.Instance
public import AirFormal.BlockPattern

namespace AirFormal

open Veir

@[expose] public section

/-! # Layer 4: channel endpoints, from IR

What each channel op moves, computed from IR (trusted glue, not proven):
- a subchannel (a channel and its indices) is an ordered stream of elements (D28, D34);
- a put's stream, with padding zeros (D31, D20); a get's destination positions, with the padded
  ones marked (D31);
- the subchannels a put feeds: its own, every destination of a broadcast, or the one `dest`
  selects (D29).

Two rules are checked here: endpoints on one subchannel in one direction are ordered by tokens
(D33), and instances of one `air.launch` do not communicate (D37).

Everything else -- deadlock, races, the outcome -- is decided on the proven channel model
(`AirFormal.ChanSem`, `ChanMem`, `ChanFast`), built from these endpoints by `AirFormal.ChanGlue`.
-/

/-- A get's padded destination positions, in order, each marked if it is padding (written zero)
rather than taken from the stream (D31). -/
def paddedDst (base : Int) : List (Dim × Nat × Nat) → List (Int × Bool)
  | [] => [(base, false)]
  | (d, b, a) :: ds =>
    (List.range (b + d.size + a)).flatMap fun (k : Nat) =>
      let inner := paddedDst (base + (d.offset + k) * d.stride) ds
      if k < b || k ≥ b + d.size then inner.map fun (p, _) => (p, true) else inner

/-- The subchannels a put feeds (D29). -/
def feedSlots (d : ChanDecl) (idx : List Int) (dest : Option Int) : Except String (List (List Int)) := do
  match d.broadcast with
  | none =>
    -- D64: without a broadcast there is one consumer, the one at index 0.
    if let some k := dest then
      if k != 0 then
        throw s!"@{d.name}: `dest` = {k} on a channel without broadcast_shape; only 0 names its one consumer (D64)"
    return [idx]
  | some b =>
    if b.length != d.size.length || idx.length != d.size.length then
      throw s!"@{d.name}: broadcast_shape, size and indices differ in rank"
    let bdims := ((d.size.zip b).zipIdx.filter fun ((s, bb), _) => s == 1 && bb > 1).map (·.2)
    if dest.isSome && bdims.length != 1 then
      throw s!"@{d.name}: `dest` needs exactly one broadcast dimension"
    let choices ← ((d.size.zip b).zip idx).zipIdx.mapM fun (((s, bb), i), dim) => do
      if s == bb then pure [i]
      else if s == 1 then
        match dest with
        | some x => if bdims.contains dim then pure [x] else pure [i]
        | none => pure ((List.range bb).map Int.ofNat)
      else throw s!"@{d.name}: size {s} cannot broadcast to {bb}"
    return choices.foldr (init := [[]]) fun opts acc => opts.flatMap fun o => acc.map (o :: ·)

structure Endpoint where
  event : Nat
  isPut : Bool
  sync : Bool
  chan : String
  slot : List Int
  /-- The subchannels it feeds (a put) or reads (a get: just its own). -/
  feeds : List (List Int)
  /-- A put's stream by index (`none` is a padded zero); empty for a get. -/
  srcPat : PosSrc := .list #[]
  /-- A get's destination positions by index, its padding left out; empty for a put. -/
  dstPat : PosSrc := .list #[]
  /-- A get's padding positions, each marked (written zero, D31); empty for a put. -/
  dst : List (Int × Bool) := []
  buf : Nat
  /-- D54: the `air.channel.issue` whose run-time offset (in elements) is added to every position
  when it runs; `none` if the positions are those above. -/
  shiftBy : Option Nat := none
  /-- D56, D76: the `air.launch` instance it belongs to, or its `air.segment` instance when every
  endpoint of its channel is inside a segment; each has its own streams. -/
  inst : Option (Nat × List Int) := none
  /-- D23: offsets computed by events, read when the transfer runs: each value times its stride
  is added to every position. -/
  dynShift : List (HVal × Int) := []
deriving Inhabited

def Endpoint.count (e : Endpoint) : Nat :=
  if e.isPut then e.srcPat.count else e.dstPat.count

structure ChanAnalysis where
  endpoints : Std.HashMap Nat Endpoint
  /-- D33 and D37 violations. -/
  errors : List String
  /-- D54: the `air.channel.issue` that starts each transfer tagged `air.device_issue`. -/
  issueOf : Std.HashMap Nat Nat := {}

/-- A channel event's pattern before its positions are listed: a whole view's positions, or
dimensions, padding and a shift (`IProgram.endpoint` lists them). -/
structure EpShape where
  isPut : Bool
  sync : Bool
  chan : String
  slot : List Int
  feeds : List (List Int)
  buf : Nat
  /-- A whole view: its elements' positions in the buffer. -/
  view : Option (Array Int) := none
  dims : List Dim := []
  padBefore : Array Int := #[]
  padAfter : Array Int := #[]
  /-- D54: an offset the issue gives before running, added to every position. -/
  shift : Int := 0
  shiftBy : Option Nat := none
  inst : Option (Nat × List Int) := none
  dynShift : List (HVal × Int) := []

/-- The pattern of a channel event, from what is known before running. -/
def IProgram.endpointShape (ip : IProgram) (v : Nat) (issue : Option Nat := none) :
    Except String (Option EpShape) := do
  let some info := ip.chans[v]? | return none
  let c := ip.ctxs[v]!
  let e := ip.prog.events[v]!
  let what := s!"event {v}{pathStr c.path} (@{info.chan})"
  let some decl := ip.chanDecls[info.chan]? | throw s!"{what}: undeclared channel"
  let bufOfH (h : HVal) : Option Nat := match h with
    | .val (.buf b) => some b
    | .result e i => ip.resultBufs[(e, i)]?
    | _ => none
  let sync := e.kind == .putBlocking || e.kind == .getBlocking
  let feeds ← if info.isPut then feedSlots decl info.indices info.dest else pure [info.indices]
  -- A whole view: its elements, where they lie in the buffer (`IProgram.viewPos`).
  let whole := info.side.offsets.isEmpty && info.side.sizes.isEmpty && info.side.strides.isEmpty
  let viewP : Option (Nat × Array Int) := match c.env[info.side.memref]? with
    | some (.result e i) => if whole then ip.viewPos[(e, i)]? else none
    | _ => none
  if let some (vb, P) := viewP then
    if issue.isSome then throw s!"{what}: an air.channel.issue on a view is not supported"
    return some { isPut := info.isPut, sync, chan := info.chan, slot := info.indices, feeds,
                  buf := vb, view := some P, inst := c.launchInst }
  let some buf := c.env[info.side.memref]? >>= bufOfH | throw s!"{what}: unknown buffer"
  let t := ip.buffers[buf]!.type
  let entries (xs : Array (Int ⊕ ValuePtr)) : Except String (Array Int) :=
    match xs.mapM fun | .inl n => some n | .inr vp => (c.env[vp]? >>= fun | .val x => x.toInt? | _ => none) with
    | some a => pure a
    | none => throw s!"{what}: a channel transfer's pattern must be known before running"
  -- D23: an offset an event computes is read when the transfer runs; it is 0 here, and shifts every
  -- position by its value times its dimension's stride. Sizes and strides must be known.
  let strides0 ← entries info.side.strides
  let mut dynShift : List (HVal × Int) := []
  let mut offs : Array Int := #[]
  for o in info.side.offsets, d in [0:info.side.offsets.size] do
    match o with
    | .inl n => offs := offs.push n
    | .inr vp =>
      match c.env[vp]? with
      | some (.val x) =>
        match x.toInt? with
        | some n => offs := offs.push n
        | none =>
          -- A scalar argument not given (`--args`): any value. Its positions are not known, as
          -- for an offset an event computes (D23): the whole buffer.
          if let .undef := x then
            offs := offs.push 0
            dynShift := dynShift ++ [(.val x, strides0[d]!)]
          else throw s!"{what}: a channel transfer's pattern must be known before running"
      | some h@(.result _ _) =>
        offs := offs.push 0
        dynShift := dynShift ++ [(h, strides0[d]!)]
      | _ => throw s!"{what}: a channel transfer's pattern must be known before running"
  -- D54: the issue gives the outermost length, or an offset in elements added to every position:
  -- known before running (host values), or read when the issue runs.
  let mut sizes ← entries info.side.sizes
  let mut strides0 := strides0
  let mut shift : Int := 0
  let mut shiftBy : Option Nat := none
  if let some i := issue then
    let some ii := ip.issues[i]? | throw s!"{what}: internal error: no issue {i}"
    let ic := ip.ctxs[i]!
    if let some lv := ii.length then
      match ic.env[lv]? with
      | some (.val x) =>
        match x.toInt? with
        | some n =>
          -- A whole transfer is its memref's shape, row-major: the length replaces the outermost
          -- dimension's extent there too.
          if whole then
            if t.unranked || t.leadingDyn || t.shape.isEmpty then
              throw s!"{what}: a length on a whole transfer of this memref is not supported"
            sizes := (t.shape.map (Int.ofNat ·)).toArray
            strides0 := t.strides.toArray
            offs := Array.replicate t.shape.length 0
          if sizes.size > 0 then sizes := sizes.set! 0 n
        | none => throw s!"{what}: the length air.channel.issue gives is not known before running (pass --args)"
      | _ => throw s!"{what}: a length computed by an event is not supported (D54: a host issue gives a launch value)"
    if let some ov := ii.offset then
      match ic.env[ov]? with
      | some (.val x) =>
        match x.toInt? with
        | some n => shift := n
        | none => throw s!"{what}: the offset air.channel.issue gives is not known (pass --args)"
      | some (.result _ _) => shiftBy := some i
      | _ => throw s!"{what}: the offset air.channel.issue gives is not a value"
  let dims ← sidePositions t offs sizes strides0
  return some { isPut := info.isPut, sync, chan := info.chan, slot := info.indices, feeds, buf,
                dims, padBefore := info.padBefore, padAfter := info.padAfter, shift, shiftBy,
                inst := c.launchInst, dynShift }

/-- The endpoint of a channel event, from what is known before running: its pattern, its
positions not listed. -/
def IProgram.endpoint (ip : IProgram) (v : Nat) (issue : Option Nat := none) :
    Except String (Option Endpoint) := do
  let some sh ← ip.endpointShape v issue | return none
  let base : Endpoint := { event := v, isPut := sh.isPut, sync := sh.sync, chan := sh.chan,
                           slot := sh.slot, feeds := sh.feeds, buf := sh.buf, shiftBy := sh.shiftBy,
                           inst := sh.inst, dynShift := sh.dynShift }
  if let some P := sh.view then
    return some (if sh.isPut then { base with srcPat := .list (P.map some) }
                 else { base with dstPat := .list (P.map some) })
  let t := ip.buffers[sh.buf]!.type
  let what := s!"event {v}{pathStr ip.ctxs[v]!.path} (@{sh.chan})"
  let checked := sh.shiftBy.isNone && sh.dynShift.isEmpty
  if sh.isPut then
    if sh.padBefore.isEmpty then
      -- The pattern's positions are not listed; bounds from its extremes (the listing names the
      -- first position out of bounds).
      if checked && !dimsInBounds t sh.dims sh.shift then
        checkBounds t ip.buffers[sh.buf]!.name ((positions sh.dims).map (· + sh.shift))
      return some { base with srcPat := .dims sh.shift sh.dims }
    let stream := (← srcStream sh.dims sh.padBefore sh.padAfter).map (·.map (· + sh.shift))
    if checked then
      checkBounds t ip.buffers[sh.buf]!.name (stream.filterMap id)
    return some { base with srcPat := .list stream.toArray }
  else
    if !sh.padBefore.isEmpty && sh.padBefore.size != sh.dims.length then
      throw s!"{what}: padding rank differs from the pattern's"
    if sh.padBefore.isEmpty then
      if checked && !dimsInBounds t sh.dims sh.shift then
        checkBounds t ip.buffers[sh.buf]!.name ((positions sh.dims).map (· + sh.shift))
      return some { base with dstPat := .dims sh.shift sh.dims }
    let dst0 := paddedDst 0 (sh.dims.zip ((sh.padBefore.toList.map Int.toNat).zip (sh.padAfter.toList.map Int.toNat)))
    let dst := dst0.map fun (q, pad) => (q + sh.shift, pad)
    if checked then
      checkBounds t ip.buffers[sh.buf]!.name (dst.map (·.1))
    return some { base with dstPat := .list ((dst.filter (!·.2)).map (some ·.1)).toArray,
                            dst := dst.filter (·.2) }

/-- D63: a bare pointer's extent is how far its accesses reach: one past the largest position an
access known before running touches, and at least 1. An access whose positions are not known
(D23) is taken as that whole extent, which meets every access that is known; past it no access
known before running reaches. -/
def IProgram.sizeBarePointers (ctx : IRContext OpCode) (ip : IProgram) : IProgram := Id.run do
  let bare := (List.range ip.buffers.size).filter fun b =>
    ip.buffers[b]!.type.unranked || ip.buffers[b]!.type.leadingDyn
  if bare.isEmpty then return ip
  let mut top : Std.HashMap Nat Int := {}
  let (fps, _) := ip.footprints ctx
  for acc in fps do
    for a in acc do
      if bare.contains a.buf then
        top := top.insert a.buf (a.elems.foldl max (top.getD a.buf 0))
  for v in [0:ip.prog.events.size] do
    let .ok (some ep) := ip.endpoint v | continue
    if bare.contains ep.buf then
      let qs := if ep.isPut then ep.srcPat.toList.filterMap id
        else ep.dst.map (·.1) ++ ep.dstPat.toList.filterMap id
      top := top.insert ep.buf (qs.foldl max (top.getD ep.buf 0))
  let buffers := ip.buffers.mapIdx fun b x =>
    if x.type.unranked then { x with type := { x.type with shape := [(top.getD b 0).toNat + 1] } }
    -- D70: whole rows of the inner dimensions, up to the furthest access.
    else if x.type.leadingDyn then
      let inner := (x.type.shape.drop 1).foldl (· * ·) 1
      let rows := if inner == 0 then 1 else ((top.getD b 0).toNat + 1 + inner - 1) / inner
      { x with type := { x.type with shape := rows :: x.type.shape.drop 1 } }
    else x
  return { ip with buffers }

def IProgram.analyzeChannels (ip : IProgram) : Except String ChanAnalysis := do
  let p := ip.prog
  let g := p.graph
  let rows := g.reachRows
  let n := p.events.size
  -- D54: pair each tagged transfer with the issue of its `issue_id`, in order, within one launch
  -- instance; any other count is an error.
  let mut issueOf : Std.HashMap Nat Nat := {}
  let mut keys : List (Nat × Option (Nat × List Int)) := []
  for v in [0:n] do
    if let some id := (ip.chans[v]?).bind (·.issueId) then
      let k := (id, ip.ctxs[v]!.launchInst)
      if !keys.contains k then keys := keys ++ [k]
    if let some ii := ip.issues[v]? then
      let k := (ii.issueId, ip.ctxs[v]!.launchInst)
      if !keys.contains k then keys := keys ++ [k]
  for (id, li) in keys do
    let tagged := (List.range n).filter fun v =>
      ((ip.chans[v]?).bind (·.issueId)) == some id && ip.ctxs[v]!.launchInst == li
    let issues := (List.range n).filter fun v =>
      ((ip.issues[v]?).map (·.issueId)) == some id && ip.ctxs[v]!.launchInst == li
    let chainIssue := issues.any fun i => (ip.issues[i]?.map (·.hostChain)) == some true
    let chainTagged := tagged.any fun t => ((ip.chans[t]?).map (·.hostChain)) == some true
    if chainIssue || chainTagged then
      -- D89: one issue per launch instance gives every transfer of its ops its length; they wait
      -- for it. A count is the number of those transfers.
      if !(issues.all fun i => (ip.issues[i]?.map (·.hostChain)) == some true) ||
         !(tagged.all fun t => ((ip.chans[t]?).map (·.hostChain)) == some true) then
        throw s!"issue_id {id}: a host chain's issue and air.device_issue mixed (D89)"
      -- A loop template runs a few trips of a loop whose trip count is not known (or large): a
      -- count checked against those trips says nothing of the others.
      if !ip.sample.symLoops.isEmpty then
        throw s!"issue_id {id}: a host chain in a loop template (D89: its count is checked against the trips that run; pass --args)"
      let [i] := issues
        | throw s!"issue_id {id}: {issues.length} air.channel.issue(s) of a host chain in one launch instance (D89: one)"
      if let some cv := (ip.issues[i]?).bind (·.count) then
        match ip.ctxs[i]!.env[cv]? with
        | some (.val x) =>
          match x.toInt? with
          | some n =>
            if n != tagged.length then
              throw s!"issue_id {id}: the host chain's count is {n}, its ops run {tagged.length} time(s) (D89)"
          | none => throw s!"issue_id {id}: the host chain's count is not known (pass --args)"
        | _ => throw s!"issue_id {id}: a host chain's count computed by an event is not supported (D89)"
      for t in tagged do
        issueOf := issueOf.insert t i
      continue
    if tagged.length != issues.length then
      throw s!"issue_id {id}: {issues.length} air.channel.issue(s) for {tagged.length} transfer(s) tagged air.device_issue in one launch instance (D54)"
    for t in tagged, i in issues do
      issueOf := issueOf.insert t i
  let mut eps : Std.HashMap Nat Endpoint := {}
  for v in [0:n] do
    if let some ep ← ip.endpoint v issueOf[v]? then eps := eps.insert v ep
  -- D76: a channel whose endpoints are all inside one `air.segment` op has its own streams in
  -- each instance of it. Endpoints in two segment ops (or one outside every segment) share the
  -- streams of their launch instance, as the channel belongs to no single segment.
  let segOf (v : Nat) := ip.ctxs[v]!.segInst
  let segOpOf (v : Nat) : Option OperationPtr := (segOf v).map fun (start, _) => p.events[start]!.op
  let oneSegment : Std.HashMap String (Option OperationPtr) :=
    eps.fold (fun m v ep =>
      let here := segOpOf v
      match m[ep.chan]? with
      | none => m.insert ep.chan here
      | some prev => m.insert ep.chan (if prev == here then prev else none)) {}
  let inOneSegment (chan : String) : Bool := ((oneSegment[chan]?).bind id).isSome
  eps := eps.fold (fun m v ep =>
    if inOneSegment ep.chan then m.insert v { ep with inst := segOf v } else m) eps
  let mut errors : List String := []
  -- D33: one subchannel, one direction, one launch instance (D56): totally ordered by tokens.
  let list := (List.range n).filterMap fun v => eps[v]?
  for a in list do
    for b in list do
      if a.event < b.event && a.chan == b.chan && a.isPut == b.isPut && a.slot == b.slot &&
          a.inst == b.inst && !g.reachFast rows a.event b.event then
        errors := errors ++ [s!"channel order race (D33): two {if a.isPut then "puts" else "gets"} on @{a.chan}{a.slot} (events {a.event} and {b.event}) with no token path between them"]
  -- D37, D56: each launch instance has its own streams, so instances cannot communicate. A put
  -- whose slot only another instance gets from is an attempt to.
  for P in list do
    if !P.isPut then continue
    for slot in P.feeds do
      let mine := list.any fun G => !G.isPut && G.chan == P.chan && G.slot == slot && G.inst == P.inst
      if mine then continue
      if let some G := list.find? fun G => !G.isPut && G.chan == P.chan && G.slot == slot && G.inst != P.inst then
        if let (some (_, pi), some (_, gi)) := (P.inst, G.inst) then
          let (kind, why) := if inOneSegment P.chan then ("air.segment", "D37, D76") else ("air.launch", "D37, D56")
          errors := errors ++ [s!"@{G.chan}{G.slot}: event {P.event}'s put in {kind} instance {pi} feeds a slot only instance {gi} gets from (event {G.event}); each instance has its own streams and instances do not communicate ({why})"]
  return { endpoints := eps, errors, issueOf }

end

end AirFormal
