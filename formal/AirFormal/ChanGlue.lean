module

public import AirFormal.Channels
public import AirFormal.ChanEventReach
public import AirFormal.ChanRange
public import AirFormal.ChanScratch

namespace AirFormal

open Veir

@[expose] public section

/-! # From IR to the proven model of channels and DMAs

`AirFormal.ChanSem` and `AirFormal.ChanMem` state the semantics and prove the checks. This file builds
their input, a `Chan.Prog`, from a program's events, its channel endpoints
(`IProgram.analyzeChannels`) and its DMAs, and runs the checks. A DMA whose patterns are known is a
stream from the event to itself, element by element, unbuffered: reads may run ahead of writes,
so D20 and D21 follow from the model rather than being checked separately. A DMA whose patterns
are only known when running stays one event (D7, D23).
- deadlock: `Chan.checkH` on the execution `Chan.genTrace` proposes (`checkH_true`,
  `checkH_false`);
- races: `Chan.racesOkRangeE` on that execution (`raceFree_of_racesOkRangeE`), with the footprints
  below as ranges (`labelRFp`);
- the outcome: that execution, run on concrete memory. When it is race-free, every execution
  ends the same way (`Chan.outcome_uniqueR`).

**Not proven** (this file is the trusted glue):
- that the elements built here are those D28–D34 and D51 describe for the IR;
- that the concrete effects (`IProgram.finish`, the copies below) are framed by the footprints
  (`Chan.LFramed`).

Puts from different subchannels feeding one stream with no token order (packet fan-in) arrive
whole in any order (D52): `putOrders` lists the orders, and each gives its own model; the
program's executions are those of all of them.

Not covered yet, and refused: a slot fed both by a broadcast put and by other puts.
-/

/-- One end of a block: the buffer, its pattern, and the pattern index of the block's first
member; the issue (D54) and the computed offsets (D23) that shift it. -/
structure SideInfo where
  buf : Nat
  pat : PosSrc
  j0 : Nat
  shift : Option Nat := none
  dyn : List (HVal × Int) := []
deriving Inhabited

/-- Where member `a` of the block lies, at this end. -/
def SideInfo.locAt (sd : SideInfo) (a : Nat) : Option (Nat × Int) :=
  (sd.pat.posOf (sd.j0 + a)).map (sd.buf, ·)

/-- What a block's members share beyond its `Chan.Block`: its stream, the position of its first
member there, and its ends. -/
structure BlockMeta where
  name : String
  pos0 : Nat
  src : Option SideInfo
  /-- The buffer its put reads (for a padded zero's type). -/
  srcBuf : Nat
  dsts : List (Option SideInfo)
deriving Inhabited

/-- The channel model, by blocks (phase 1b): the element program is `Chan.expand blocks graph`,
built only when asked for (`prog`). -/
structure ChanModel where
  graph : DepGraph
  blocks : Array Chan.Block
  bmeta : Array BlockMeta
  /-- Each block's first element (`Chan.startsArr`). -/
  starts : Array Nat
  elemsT : Thunk (Array Chan.Elem)
  /-- DMAs whose transfer is modelled element by element (`IProgram.staticDma`). -/
  dmaEvents : Std.HashSet Nat := {}
  /-- The buffer number of the values in flight (`IProgram.slotBuf`). -/
  slotBuf : Nat := 0

/-- The element program (`Chan.expand`, `Chan.expandFrom_zero`). -/
def ChanModel.prog (cm : ChanModel) : Chan.Prog := ⟨cm.graph, cm.elemsT.get⟩

/-- Element `k`'s block, and its index there (`Chan.blockOf_member`). -/
def ChanModel.blockAt (cm : ChanModel) (k : Nat) : Option (BlockMeta × Nat) :=
  (Chan.blockOf cm.starts cm.blocks.size k).bind fun (c, a) => cm.bmeta[c]?.map (·, a)

/-! Element `k`'s data. The rest of the glue and its proofs read the model through these. -/

/-- Where element `k` is read from (`none`: a padded zero, or no put). -/
def ChanModel.srcLocAt (cm : ChanModel) (k : Nat) : Option (Nat × Int) :=
  (cm.blockAt k).bind fun (m, a) => m.src.bind (·.locAt a)
/-- The buffer element `k`'s put reads (for a padded zero's type). -/
def ChanModel.srcBufAt (cm : ChanModel) (k : Nat) : Nat :=
  ((cm.blockAt k).map (·.1.srcBuf)).getD 0
/-- D54: the issue whose run-time offset shifts element `k`'s source. -/
def ChanModel.srcShiftAt (cm : ChanModel) (k : Nat) : Option Nat :=
  (cm.blockAt k).bind fun (m, _) => m.src.bind (·.shift)
/-- D23: offsets computed by events that shift element `k`'s source. -/
def ChanModel.srcDynAt (cm : ChanModel) (k : Nat) : List (HVal × Int) :=
  ((cm.blockAt k).bind fun (m, _) => m.src.map (·.dyn)).getD []
/-- Where element `k` lands, per slot. -/
def ChanModel.dstLocsAt (cm : ChanModel) (k : Nat) : List (Option (Nat × Int)) :=
  match cm.blockAt k with
  | some (m, a) => m.dsts.map (·.bind (·.locAt a))
  | none => []
/-- How many slots element `k` has. -/
def ChanModel.nDsts (cm : ChanModel) (k : Nat) : Nat :=
  ((cm.blockAt k).map (·.1.dsts.length)).getD 0
/-- D23: offsets computed by events that shift element `k`'s destination at slot `i`. -/
def ChanModel.dstDynAt (cm : ChanModel) (k i : Nat) : List (HVal × Int) :=
  ((cm.blockAt k).bind fun (m, _) => (m.dsts[i]?).join.map (·.dyn)).getD []
/-- Element `k`'s position in its stream. -/
def ChanModel.posAt (cm : ChanModel) (k : Nat) : Nat :=
  ((cm.blockAt k).map fun (m, a) => m.pos0 + a).getD 0
/-- Element `k`'s stream, for messages. -/
def ChanModel.slotNameAt (cm : ChanModel) (k : Nat) : String :=
  ((cm.blockAt k).map (·.1.name)).getD ""

/-- The streams of a program: the slots a put feeds together (one, or a broadcast's), and slots
only gets read. -/
abbrev StreamKey := String × List (List Int) × Option (Nat × List Int)

def streamsOf (list : List Endpoint) : List StreamKey := Id.run do
  let mut streams : List StreamKey := []
  for ep in list do
    if ep.isPut then
      if !streams.contains (ep.chan, ep.feeds, ep.inst) then streams := streams ++ [(ep.chan, ep.feeds, ep.inst)]
  for ep in list do
    if !ep.isPut && !(streams.any fun (c, fs, i) => c == ep.chan && fs.contains ep.slot && i == ep.inst) then
      streams := streams ++ [(ep.chan, [ep.slot], ep.inst)]
  return streams

/-- The orders of `xs` in which every `a` with `before a b` comes before `b`, at most `limit`. -/
partial def linearOrders (xs : List Nat) (before : Nat → Nat → Bool) (limit : Nat) : List (List Nat) :=
  match xs with
  | [] => [[]]
  | _ => Id.run do
    let mut out : List (List Nat) := []
    for x in xs do
      if xs.any fun y => y != x && before y x then continue
      for rest in linearOrders (xs.erase x) before limit do
        if out.length ≥ limit then return out
        out := out ++ [x :: rest]
    return out

/-- D52: puts from different subchannels feeding one stream with no token order between them
arrive whole, in any order. Every order the tokens allow, per stream (events of its puts). -/
def IProgram.putOrders (ip : IProgram) (ca : ChanAnalysis) (limit : Nat := 64) :
    Except String (List (List (StreamKey × List Nat))) := do
  let g := ip.prog.graph
  let rows := g.reachRows
  let list := (List.range ip.prog.events.size).filterMap fun v => ca.endpoints[v]?
  let mut choices : List (List (StreamKey × List Nat)) := [[]]
  for (chan, slots, inst) in streamsOf list do
    let puts := list.filter fun ep => ep.isPut && ep.chan == chan && ep.feeds == slots && ep.inst == inst
    -- Puts on one subchannel must be ordered by tokens (D33); only different subchannels may race.
    for a in puts do
      for b in puts do
        if a.event < b.event && a.slot == b.slot && !g.reachFast rows a.event b.event then
          throw s!"@{chan}{a.slot}: puts of events {a.event} and {b.event} on one subchannel with no token path between them (D33)"
    let orders := linearOrders (puts.map (·.event)) (fun a b => g.reachFast rows a b) (limit + 1)
    if orders.length > limit then
      throw s!"@{chan} {slots}: more than {limit} orders of the puts feeding it (D52); too many to check one by one"
    choices := choices.flatMap fun c => orders.map fun o => c ++ [((chan, slots, inst), o)]
    if choices.length > limit then
      throw s!"more than {limit} orders of puts across the program's streams (D52); too many to check one by one"
  return choices

/-- The most elements the element model is checked or run on: past it, that takes minutes and
gigabytes. The model is built by blocks whatever its size; only what needs elements is refused. -/
def maxElems : Nat := 4000000

/-- Where a block of a segment starts: at the segment's start, and, when members join (buffered,
or with slots), at every member that reads the buffer it writes (it would break the chunk
condition), else at every member. `self j`: member `j` of the segment reads where it writes. -/
def blockStarts (len : Nat) (joinable : Bool) (self : Option (Nat → Bool)) : List Nat :=
  if len == 0 then [] else
  if !joinable then List.range len else
  match self with
  | none => [0]
  | some f => 0 :: ((List.range' 1 (len - 1)).filter f)

def IProgram.chanModel (ip : IProgram) (ca : ChanAnalysis)
    (putOrder : List (StreamKey × List Nat) := []) : Except String ChanModel := do
  let p := ip.prog
  let g := p.graph
  let rows := g.reachRows
  let n := p.events.size
  let list := (List.range n).filterMap fun v => ca.endpoints[v]?
  let streams := streamsOf list
  -- A slot belongs to one stream: no put feeds it together with other slots and another alone.
  for (c, fs, i) in streams do
    for (c', fs', i') in streams do
      if c == c' && i == i' && fs != fs' && fs.any fs'.contains then
        throw s!"@{c}: slot(s) fed both as {fs} and as {fs'}; mixing broadcast and other puts on one slot is not in the proven channel model yet"
  let mut blocks : Array Chan.Block := #[]
  let mut bm : Array BlockMeta := #[]
  let mut nElems := 0
  -- Pushes the blocks of a segment of a stream: members `[0, len)` from stream position `pos0`.
  let pushSeg (blocks : Array Chan.Block) (bm : Array BlockMeta) (first : Bool) (pos0 len : Nat)
      (src : Option Nat) (dsts : List (Option Nat)) (buffered : Bool) (name : String)
      (srcSide : Option SideInfo) (srcBuf : Nat) (dstSides : List (Option SideInfo)) :
      Array Chan.Block × Array BlockMeta := Id.run do
    let dstBufs := dstSides.filterMap (·.map (·.buf))
    let self : Option (Nat → Bool) := match srcSide with
      | some sd => if dstBufs.contains sd.buf then some fun j => (sd.pat.posOf (sd.j0 + j)).isSome else none
      | none => none
    let starts := blockStarts len (buffered || !dsts.isEmpty) self
    let ends := starts.tail ++ [len]
    let mut blocks := blocks
    let mut bm := bm
    for cs in starts, ce in ends do
      let prev := if first && cs == 0 then none else some (blocks.size - 1)
      blocks := blocks.push ⟨src, dsts, buffered, prev, ce - cs⟩
      let shiftSide (o : Option SideInfo) := o.map fun sd => { sd with j0 := sd.j0 + cs }
      bm := bm.push ⟨name, pos0 + cs, shiftSide srcSide, srcBuf, dstSides.map shiftSide⟩
    return (blocks, bm)
  for (chan, slots, inst) in streams do
    let puts0 := list.filter fun ep => ep.isPut && ep.chan == chan && ep.feeds == slots && ep.inst == inst
    let name := if slots.length == 1 then s!"@{chan}{slots.head!}" else s!"@{chan} broadcast to {slots}"
    -- The stream's order: the token order (D33, D34), or the order chosen for puts the tokens
    -- leave unordered (D52, `putOrders`).
    let puts := match putOrder.lookup (chan, slots, inst) with
      | some evs => evs.filterMap fun v => puts0.find? fun (ep : Endpoint) => ep.event == v
      | none => puts0
    for (a, b) in puts.zip puts.tail do
      if !g.reachFast rows a.event b.event && (putOrder.lookup (chan, slots, inst)).isNone then
        throw s!"{name}: puts of events {a.event} and {b.event} feed it with no token path between them; choose an order (D52, putOrders)"
    -- Each end, its first position in the stream, and its count.
    let mut pr : Array (Endpoint × Nat × Nat) := #[]
    let mut ps := 0
    for ep in puts do
      let n := ep.srcPat.count
      pr := pr.push (ep, ps, n)
      ps := ps + n
    let mut grs : Array (Array (Endpoint × Nat × Nat) × Nat) := #[]
    for slot in slots do
      let gets := list.filter fun ep => !ep.isPut && ep.chan == chan && ep.slot == slot && ep.inst == inst
      for (a, b) in gets.zip gets.tail do
        if !g.reachFast rows a.event b.event then
          throw s!"@{chan}{slot}: gets of events {a.event} and {b.event} read it with no token path between them (D33)"
      let mut gr : Array (Endpoint × Nat × Nat) := #[]
      let mut gs := 0
      for ep in gets do
        let n := ep.dstPat.count
        gr := gr.push (ep, gs, n)
        gs := gs + n
      grs := grs.push (gr, gs)
    let total := grs.foldl (fun acc (_, gs) => max acc gs) ps
    nElems := nElems + total
    -- Segments: where the put and every slot's get stay the same.
    let mut cuts : Array Nat := #[0]
    for (_, s, n) in pr do cuts := (cuts.push s).push (s + n)
    for (gr, _) in grs do
      for (_, s, n) in gr do cuts := (cuts.push s).push (s + n)
    let cutList := ((cuts.filter (· < total)).qsort (· < ·)).toList.eraseDups
    let covering (ends : Array (Endpoint × Nat × Nat)) (m : Nat) : Option (Endpoint × Nat × Nat) :=
      ends.find? fun (_, s, n) => s ≤ m && m < s + n
    for b in cutList, e in cutList.tail ++ [total] do
      let src := covering pr b
      let dsts := grs.toList.map fun (gr, _) => covering gr b
      -- D81: a synchronous put completes when its data is handed to the channel: its elements are
      -- buffered. From an async put every transfer is a rendezvous, whatever its gets are, and a
      -- broadcast element meets every get at once (D29, D53).
      let buffered := (src.map (·.1.sync)).getD false
      let srcSide : Option SideInfo := src.map fun (ep, s, _) =>
        { buf := ep.buf, pat := ep.srcPat, j0 := b - s, shift := ep.shiftBy, dyn := ep.dynShift }
      let dstSides : List (Option SideInfo) := dsts.map (·.map fun (ep, s, _) =>
        { buf := ep.buf, pat := ep.dstPat, j0 := b - s, shift := ep.shiftBy, dyn := ep.dynShift })
      (blocks, bm) := pushSeg blocks bm (b == 0) b (e - b) (src.map (·.1.event))
        (dsts.map (·.map (·.1.event))) buffered name srcSide ((src.map (·.1.buf)).getD 0) dstSides
  -- DMAs with known patterns: a stream from the event to itself, unbuffered (D20, D21).
  let mut dmaEvents : Std.HashSet Nat := {}
  for v in [0:n] do
    let some (sb, sp, db, dp) := ip.staticDmaPat v | continue
    dmaEvents := dmaEvents.insert v
    let cnt := dp.count
    nElems := nElems + cnt
    let name := s!"event {v}{pathStr ip.ctxs[v]!.path} (air.dma_memcpy_nd)"
    (blocks, bm) := pushSeg blocks bm true 0 cnt (some v) [some v] false name
      (some { buf := sb, pat := sp, j0 := 0 }) sb [some { buf := db, pat := dp, j0 := 0 }]
  -- D54: a transfer an issue starts begins after the issue has run.
  let g' : DepGraph := ⟨g.preds.mapIdx fun v ps =>
    match ca.issueOf[v]? with
    | some i => ps ++ [i]
    | none => ps⟩
  let bs := blocks
  return { graph := g', blocks, bmeta := bm, starts := Chan.startsArr blocks,
           elemsT := Thunk.mk fun _ => (Chan.expandFrom bs 0 0).toArray, dmaEvents,
           slotBuf := ip.buffers.size }

/-- A fresh buffer number for the values in flight. -/
def IProgram.slotBuf (ip : IProgram) : Nat := ip.buffers.size

/-- A fresh buffer number for event results: location `(resultBuf, u)` holds event `u`'s results. -/
def IProgram.resultBuf (ip : IProgram) : Nat := ip.buffers.size + 1

/-- The events whose results event `v` reads when it finishes: those its body uses (D4), and, for
a DMA, those its buffers or pattern come from. -/
def IProgram.resultReads (ip : IProgram) (v : Nat) : List Nat := Id.run do
  let some e := ip.prog.events[v]? | return []
  let mut out := e.dataDeps
  if let (some info, some c) := (ip.dmas[v]?, ip.ctxs[v]?) then
    let vps := [info.src.memref, info.dst.memref] ++
      ([info.src.offsets, info.src.sizes, info.src.strides, info.dst.offsets, info.dst.sizes,
        info.dst.strides].flatMap fun xs => xs.toList.filterMap fun | .inr vp => some vp | .inl _ => none)
    for vp in vps do
      if let some (.result u _) := c.env[vp]? then
        if !out.contains u then out := out ++ [u]
  return out

/-- Where element `k` lands at slot `i`. -/
def ChanModel.dstAt (cm : ChanModel) (k i : Nat) : Option (Nat × Int) :=
  (cm.blockAt k).bind fun (m, a) => (m.dsts[i]?).join.bind (·.locAt a)

/-- The issue whose run-time offset shifts element `k`'s destination at slot `i` (D54). -/
def ChanModel.dstShiftAt (cm : ChanModel) (k i : Nat) : Option Nat :=
  (cm.blockAt k).bind fun (m, _) => (m.dsts[i]?).join.bind (·.shift)

/-- Element `k`'s write at slot `i`: one location; or, when its position is computed when running
(D23, D54), any location of the buffer and the values it is computed from. A location it may
write but need not is also read: where it does not write, the location keeps what it held, which
the effect then depends on (`Chan.LFramed`). -/
def ChanModel.dstAccess (cm : ChanModel) (ip : IProgram) (k i : Nat) : List Access :=
  let dyn := cm.dstDynAt k i
  let dynReads : List Access := dyn.filterMap fun (h, _) => match h with
    | .result e _ => some ⟨ip.resultBuf, .read, [Int.ofNat e]⟩
    | _ => none
  let whole (b : Nat) : List Access :=
    let ps := (List.range ip.buffers[b]!.type.numel).map Int.ofNat
    [⟨b, .write, ps⟩, ⟨b, .read, ps⟩]
  match cm.dstAt k i, cm.dstShiftAt k i with
  | some (b, _), some iss => whole b ++ [⟨ip.resultBuf, .read, [Int.ofNat iss]⟩] ++ dynReads
  | some (b, q), none => if dyn.isEmpty then [⟨b, .write, [q]⟩] else whole b ++ dynReads
  | none, _ => []

/-- D23: the shift an element's run-time offsets give, from the values computed so far. -/
def dynValue (m : MState) (dyn : List (HVal × Int)) : Option Int :=
  dyn.foldlM (fun acc (h, st) => do
    let v ← m.resolve h >>= Val.toInt?
    pure (acc + v * st)) 0

/-- What each label reads and writes (`Chan.MemSpec.fp` on this program). -/
def IProgram.labelFp (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (fps0 : Array (List Access)) : Chan.LFp
  -- D62: a transfer reads, as it starts, the results its offsets, sizes or strides use.
  | .start v => (ip.offsetReads.getD v []).map fun (e, _) => ⟨ip.resultBuf, .read, [Int.ofNat e]⟩
  | .finish v =>
    -- Results are memory too: written when the event finishes, read by the events using them.
    -- An event need not write all of its results (a DMA, an issue writes none): what it leaves
    -- keeps what it held, so the finish also reads its own (`Chan.LFramed`).
    let results : List Access :=
      ⟨ip.resultBuf, .write, [Int.ofNat v]⟩ :: ⟨ip.resultBuf, .read, [Int.ofNat v]⟩ ::
        (ip.resultReads v).map fun u => ⟨ip.resultBuf, .read, [Int.ofNat u]⟩
    results ++
    if cm.dmaEvents.contains v then [] else
    match ca.endpoints[v]? with
    | some ep => if ep.isPut then [] else [⟨ep.buf, .write, (ep.dst.filter (·.2)).map (·.1)⟩]
    | none => fps0[v]?.getD []
  | .read k =>
    let slotW : Access := ⟨ip.slotBuf, .write, [k]⟩
    let whole (b : Nat) : List Int := (List.range ip.buffers[b]!.type.numel).map Int.ofNat
    let dyn := cm.srcDynAt k
    let dynReads : List Access := dyn.filterMap fun (h, _) => match h with
      | .result e _ => some ⟨ip.resultBuf, .read, [Int.ofNat e]⟩
      | _ => none
    match cm.srcLocAt k, cm.srcShiftAt k with
    -- Shifted at run time (D54, D23): any element of the buffer, and the offsets read.
    | some (b, _), some i => [slotW, ⟨b, .read, whole b⟩, ⟨ip.resultBuf, .read, [Int.ofNat i]⟩] ++ dynReads
    | some (b, q), none =>
      if dyn.isEmpty then [slotW, ⟨b, .read, [q]⟩] else [slotW, ⟨b, .read, whole b⟩] ++ dynReads
    | none, _ => [slotW]
  | .push _ => []
  | .pull k i =>
    let slotR : Access := ⟨ip.slotBuf, .read, [k]⟩
    slotR :: cm.dstAccess ip k i
  | .xfer k =>
    let slotR : Access := ⟨ip.slotBuf, .read, [k]⟩
    slotR :: ((List.range (cm.nDsts k)).flatMap fun i => cm.dstAccess ip k i)

/-- `dstAccess` as ranges: a run-time offset (D54, D23) is the whole buffer, one range. -/
def ChanModel.dstAccessR (cm : ChanModel) (ip : IProgram) (k i : Nat) : List RAcc :=
  let dyn := cm.dstDynAt k i
  let dynReads : List RAcc := dyn.filterMap fun (h, _) => match h with
    | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
    | _ => none
  let whole (b : Nat) : List RAcc :=
    [⟨b, .write, [(0, (ip.buffers[b]!.type.numel : Int))]⟩, ⟨b, .read, [(0, (ip.buffers[b]!.type.numel : Int))]⟩]
  match cm.dstAt k i, cm.dstShiftAt k i with
  | some (b, _), some iss => whole b ++ [⟨ip.resultBuf, .read, [(Int.ofNat iss, Int.ofNat iss + 1)]⟩] ++ dynReads
  | some (b, q), none => if dyn.isEmpty then [⟨b, .write, [(q, q + 1)]⟩] else whole b ++ dynReads
  | none, _ => []

/-- What each label reads and writes, as ranges (`labelFp`'s positions, `Chan.toLFp`). -/
def IProgram.labelRFp (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (rfps0 : Array (List RAcc)) : Chan.RFp
  | .start v => (ip.offsetReads.getD v []).map fun (e, _) => ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
  | .finish v =>
    let results : List RAcc :=
      ⟨ip.resultBuf, .write, [(Int.ofNat v, Int.ofNat v + 1)]⟩ ::
        ⟨ip.resultBuf, .read, [(Int.ofNat v, Int.ofNat v + 1)]⟩ ::
        (ip.resultReads v).map fun u => ⟨ip.resultBuf, .read, [(Int.ofNat u, Int.ofNat u + 1)]⟩
    results ++
    if cm.dmaEvents.contains v then [] else
    match ca.endpoints[v]? with
    | some ep => if ep.isPut then [] else [⟨ep.buf, .write, runsOf ((ep.dst.filter (·.2)).map (·.1))⟩]
    | none => rfps0[v]?.getD []
  | .read k =>
    let slotW : RAcc := ⟨ip.slotBuf, .write, [(Int.ofNat k, Int.ofNat k + 1)]⟩
    let whole (b : Nat) : List (Int × Int) := [(0, (ip.buffers[b]!.type.numel : Int))]
    let dyn := cm.srcDynAt k
    let dynReads : List RAcc := dyn.filterMap fun (h, _) => match h with
      | .result e _ => some ⟨ip.resultBuf, .read, [(Int.ofNat e, Int.ofNat e + 1)]⟩
      | _ => none
    match cm.srcLocAt k, cm.srcShiftAt k with
    | some (b, _), some i => [slotW, ⟨b, .read, whole b⟩, ⟨ip.resultBuf, .read, [(Int.ofNat i, Int.ofNat i + 1)]⟩] ++ dynReads
    | some (b, q), none =>
      if dyn.isEmpty then [slotW, ⟨b, .read, [(q, q + 1)]⟩] else [slotW, ⟨b, .read, whole b⟩] ++ dynReads
    | none, _ => [slotW]
  | .push _ => []
  | .pull k i =>
    let slotR : RAcc := ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩
    slotR :: cm.dstAccessR ip k i
  | .xfer k =>
    let slotR : RAcc := ⟨ip.slotBuf, .read, [(Int.ofNat k, Int.ofNat k + 1)]⟩
    slotR :: ((List.range (cm.nDsts k)).flatMap fun i => cm.dstAccessR ip k i)

structure LState where
  m : MState
  slots : Std.HashMap Nat Val := {}
  /-- D54: the offset each issue gave when it ran. -/
  shifts : Std.HashMap Nat Int := {}

/-- The memory, taken out of the state, and the state without it: a later `insert` on the
memory then updates it in place instead of copying it (it is no longer shared with the state). -/
@[inline] def LState.takeMem (s : LState) : Std.HashMap (Nat × Int) Val × LState :=
  (s.m.mem, { s with m := { s.m with mem := {} } })

@[inline] def LState.putMem (s : LState) (mem : Std.HashMap (Nat × Int) Val) : LState :=
  { s with m := { s.m with mem } }

/-- The same for the slots of elements in flight. -/
@[inline] def LState.takeSlots (s : LState) : Std.HashMap Nat Val × LState :=
  (s.slots, { s with slots := {} })

/-- What the read of element `k` puts in its slot, or why it faults. A position computed when
running must lie in its buffer's extent, which for a bare pointer (D63, D70) is what the accesses
known before running reach: the footprint of such a read is that extent. -/
def IProgram.readElem (ip : IProgram) (cm : ChanModel) (s : LState) (k : Nat) :
    Except String Val :=
  let what := s!"the read of element {k}"
  let b := cm.srcBufAt k
  if s.m.freed.contains b then .error s!"{what}: a buffer it uses was deallocated" else
  match cm.srcLocAt k with
  | none => .ok (zeroOf ip.buffers[b]!.type)
  | some (b', q) =>
    match dynValue s.m (cm.srcDynAt k) with
    | none => .error s!"{what}: an offset computed by an event is not known yet"
    | some dshift =>
      let p := q + dshift + match cm.srcShiftAt k with
        | some i => s.shifts.getD i 0
        | none => 0
      if p < 0 || p ≥ (ip.buffers[b']!.type.numel : Int) then
        .error s!"{what}: position {p} is outside {ip.buffers[b']!.name}"
      else .ok (s.m.mem[(b', p)]?.getD .undef)

/-- Where element `k` is written at slot `i` (`none`: nowhere), or why it faults. As for reads
(`readElem`), a position computed when running must lie in its buffer's extent. -/
def IProgram.dstPos (ip : IProgram) (cm : ChanModel) (s : LState) (k i : Nat) :
    Except String (Option (Nat × Int)) :=
  let what := s!"element {k}'s write"
  match cm.dstAt k i with
  | none => .ok none
  | some (b, q₀) =>
    match dynValue s.m (cm.dstDynAt k i) with
    | none => .error s!"{what}: an offset computed by an event is not known yet"
    | some dshift =>
      let q := q₀ + dshift + ((cm.dstShiftAt k i).map (s.shifts.getD · 0)).getD 0
      if s.m.freed.contains b then .error s!"{what}: a buffer it uses was deallocated"
      else if q < 0 || q ≥ (ip.buffers[b]!.type.numel : Int) then
        .error s!"{what}: position {q} is outside {ip.buffers[b]!.name}"
      else .ok (some (b, q))

/-- One label on concrete memory (`Chan.MemSpec.eff` on this program). -/
def IProgram.fireLabel (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (s : LState) (l : Chan.Label) : LState := Id.run do
  if s.m.fault.isSome then return s
  -- A function of the state it is given (not a closure over `s`), so that `s` is not kept alive
  -- and its memory can be updated in place.
  let freed (s : LState) (who : String) : LState :=
    { s with m := { s.m with fault := some s!"{who}: a buffer it uses was deallocated" } }
  match l with
  | .start _ | .push _ => return s
  | .finish v =>
    if cm.dmaEvents.contains v then return s
    -- D54: an issue reads its offset when it runs.
    if let some ii := ip.issues[v]? then
      if let some ov := ii.offset then
        match ip.ctxs[v]!.env[ov]? >>= s.m.resolve >>= Val.toInt? with
        | some n => return { s with shifts := s.shifts.insert v n }
        | none => return { s with m := { s.m with fault := some s!"event {v} (air.channel.issue): its offset is not known when it runs" } }
      return s
    match ca.endpoints[v]? with
    | some ep =>
      if ep.isPut then return s
      if s.m.freed.contains ep.buf then return freed s s!"event {v}"
      let zero := zeroOf ip.buffers[ep.buf]!.type
      let (mem, s) := s.takeMem
      return s.putMem (((ep.dst.filter (·.2)).map fun (q, _) => (ep.buf, q)).foldl
        (fun m bq => m.insert bq zero) mem)
    | none => return { s with m := ip.finish ctx v s.m }
  | .read k =>
    match ip.readElem cm s k with
    | .ok v =>
      let (slots, s) := s.takeSlots
      return { s with slots := slots.insert k v }
    | .error e => return { s with m := { s.m with fault := some e } }
  | .pull k i =>
    match ip.dstPos cm s k i with
    | .ok none => return s
    | .ok (some (b, q)) =>
      let v := s.slots[k]?.getD .undef
      let (mem, s) := s.takeMem
      return s.putMem (mem.insert (b, q) v)
    | .error e => return { s with m := { s.m with fault := some e } }
  | .xfer k =>
    let n := cm.nDsts k
    match (List.range n).mapM (ip.dstPos cm s k) with
    | .ok ps =>
      let v := s.slots[k]?.getD .undef
      let (mem, s) := s.takeMem
      return s.putMem ((ps.filterMap id).foldl (fun m bq => m.insert bq v) mem)
    | .error e => return { s with m := { s.m with fault := some e } }

/-! ### Do the effects stay within the footprints?

`Chan.deterministic` and the race checks assume the effects are framed by the footprints
(`Chan.LFramed`): a label changes only what its footprint writes, and what it writes depends only
on what its footprint reads. `fireLabel` is not proven to be. `framingCheck` tests it on one
execution: before each label, it compares the state after the label with the state before, and
with the state after the label run on a copy whose locations the footprint does not read were
changed. A test on the states that execution reaches, not a proof. -/

/-- A part of the state, as the footprints name it: memory, a slot of an element in flight, an
event's result (`resultBuf`, by event), an issue's offset (its event's result). -/
inductive StateKey where
  | mem (b : Nat) (q : Int)
  | slot (k : Nat)
  | result (e i : Nat)
  | shift (v : Nat)
deriving BEq, Hashable, Repr

def StateKey.loc (ip : IProgram) : StateKey → Loc
  | .mem b q => (b, q)
  | .slot k => (ip.slotBuf, (k : Int))
  | .result e _ => (ip.resultBuf, (e : Int))
  | .shift v => (ip.resultBuf, (v : Int))

def LState.parts (s : LState) : Std.HashMap StateKey Val := Id.run do
  let mut out : Std.HashMap StateKey Val := {}
  for ((b, q), x) in s.m.mem.toList do out := out.insert (.mem b q) x
  for (k, x) in s.slots.toList do out := out.insert (.slot k) x
  for ((e, i), x) in s.m.results.toList do out := out.insert (.result e i) x
  for (v, n) in s.shifts.toList do out := out.insert (.shift v) (.rv (.int 64 (.val (BitVec.ofInt 64 n))))
  return out

/-- A different value, for the copy. -/
def perturb (x : Val) : Val := .opaque 4000000000 (hash (showVal x) + 7)

/-- `s` with every part the predicate does not keep changed. -/
def LState.perturbed (s : LState) (keep : StateKey → Bool) : LState :=
  { s with
    m := { s.m with
      mem := s.m.mem.fold (fun acc (b, q) x => acc.insert (b, q) (if keep (.mem b q) then x else perturb x)) {},
      results := s.m.results.fold (fun acc (e, i) x => acc.insert (e, i) (if keep (.result e i) then x else perturb x)) {} },
    slots := s.slots.fold (fun acc k x => acc.insert k (if keep (.slot k) then x else perturb x)) {},
    shifts := s.shifts.fold (fun acc v n => acc.insert v (if keep (.shift v) then n else n + 1000003)) {} }

/-- What `framingCheck` found wrong with one label. -/
structure FramingIssue where
  label : Chan.Label
  msg : String

/-- `fireLabel` on the execution `t`, label by label, against the footprints `fp`. -/
def IProgram.framingCheck (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (fp : Chan.RFp) (t : List Chan.Label) : List FramingIssue := Id.run do
  let mut s : LState := { m := ip.initState }
  let mut out : List FramingIssue := []
  for l in t do
    if s.m.fault.isSome then break
    let after := ip.fireLabel ctx ca cm s l
    -- A fault ends the execution; what the state holds then does not matter.
    if after.m.fault.isSome then
      if (ip.fireLabel ctx ca cm (s.perturbed fun k => Chan.lreadsBR fp l (k.loc ip)) l).m.fault.isNone then
        out := out ++ [{ label := l, msg := "faults on one state and not on the other: it reads outside its footprint" }]
      break
    let before := s.parts
    let now := after.parts
    let writes (k : StateKey) : Bool := Chan.lwritesBR fp l (k.loc ip)
    let reads (k : StateKey) : Bool := Chan.lreadsBR fp l (k.loc ip)
    -- What changed: in either, with different values.
    let changed := (before.toList.filterMap fun (k, x) => if now[k]? != some x then some k else none) ++
      (now.toList.filterMap fun (k, _) => if before.contains k then none else some k)
    for k in changed do
      if !writes k then
        out := out ++ [{ label := l, msg := s!"changes {repr k}, which its footprint does not write" }]
    for b in after.m.freed.toList do
      if !s.m.freed.contains b && !(fp l).any (fun a => a.buf == b && a.kind == .write) then
        out := out ++ [{ label := l, msg := s!"deallocates buffer {b}, which its footprint does not write" }]
    -- What it writes, from a state that differs only where its footprint does not read.
    let after' := ip.fireLabel ctx ca cm (s.perturbed reads) l
    if after.m.fault.isSome != after'.m.fault.isSome then
      out := out ++ [{ label := l, msg := "faults on one state and not on the other: it reads outside its footprint" }]
    else
      let now' := after'.parts
      for k in changed do
        if writes k && now[k]? != now'[k]? then
          out := out ++ [{ label := l, msg := s!"writes {repr k} from something its footprint does not read" }]
    s := after
  return out

/-- The event a label belongs to, for grouping messages. -/
def ChanModel.owner (cm : ChanModel) : Chan.Label → Nat
  | .start v | .finish v => v
  | .read k | .push k => ((cm.prog.elems[k]?).bind (·.src)).getD 0
  | .pull k i => ((cm.prog.elems[k]?).bind fun e => e.dsts[i]?.join).getD 0
  | .xfer k => ((cm.prog.elems[k]?).bind fun e => e.dsts.head?.join).getD 0

/-- The checked verdicts: an execution, whether it completes (`none`: internal error), whether it
is race-free (`Chan.racesOkRangeE`), and witnesses of races for messages. -/
structure ChanVerdict where
  /-- A complete or deadlocked execution, element by element. Computed when asked for: on chunks it
  has one label per element. -/
  trace : Thunk (List Chan.Label)
  completes : Option Bool
  raceFree : Bool
  witnesses : List (Nat × Nat)
  /-- For the first race: an execution, checked by `Chan.checkH`, firing its two labels the other
  way round. -/
  alt : Option (Chan.Label × Chan.Label × List Chan.Label) := none
  /-- Phase 1: the verdicts were found on chunked transfers (`Chan.chunked_soundR`): how many chunks
  for how many elements. -/
  chunks : Option (Nat × Nat) := none
  /-- For each witness, the theorem that proves another complete execution fires it the other way
  round (from its certificate, `Chan.certify`). -/
  witnessThms : List String := []
  /-- No verdict: why (the program is too large for what was asked). -/
  refused : Option String := none
  /-- On blocks (`IProgram.blockVerdict`): the chunked execution, one label per block. -/
  ctrace : Option (List Chan.Label) := none

/-- Phase 1: consecutive elements of a stream that one put sends to the same gets, all buffered or
all not, are one chunk, unless an element reads the buffer it writes (the chunk condition would
fail). Checked by `Chan.validB` and `Chan.condB`, not trusted. -/
def ChanModel.chunking (cm : ChanModel) : Chan.Chunking := Id.run do
  let cp := cm.prog
  let n := cp.elems.size
  let mut members : Array (Array Nat) := #[]
  let mut cOf : Array Nat := Array.replicate n 0
  let mut pos : Array Nat := Array.replicate n 0
  for k in [0:n] do
    let e := cp.elems[k]!
    let srcB := (cm.srcLocAt k).map (·.1)
    let dstBs := (cm.dstLocsAt k).filterMap (·.map (·.1))
    let selfCopy := match srcB with | some b => dstBs.contains b | none => false
    let join : Option Nat := match e.prev with
      | some j =>
        if j < k && !selfCopy && (e.buffered || !e.dsts.isEmpty) then
          let c := cOf[j]!
          match members[c]? with
          | some mc =>
            if mc.back? == some j then
              let f := cp.elems[mc[0]!]!
              if f.src == e.src && f.dsts == e.dsts && f.buffered == e.buffered then some c else none
            else none
          | none => none
        else none
      | none => none
    match join with
    | some c =>
      cOf := cOf.set! k c
      pos := pos.set! k members[c]!.size
      members := members.modify c (·.push k)
    | none =>
      cOf := cOf.set! k members.size
      members := members.push #[k]
  return { members, cOf, pos }

/-- An execution the model proposes, as far as it goes: on chunked transfers, expanded, when the
chunking checks. For proposing values (`Running`); no verdict rests on it. -/
def ChanModel.someTrace (cm : ChanModel) : List Chan.Label :=
  let cp := cm.prog
  let ch := cm.chunking
  if ch.members.size < cp.elems.size && Chan.validB cp ch then
    let pc := Chan.chunked cp ch
    (Chan.genTrace pc (Chan.buildIndex pc)).flatMap (Chan.expandL ch)
  else Chan.genTrace cp (Chan.buildIndex cp)

/-- Whether label `x` must fire before label `y`, through the element labels each waits for in
`Chan.En` (its own earlier labels, and its `prev`'s). Paths through events are not followed. -/
def Chan.Prog.elemBefore (p : Chan.Prog) (x y : Chan.Label) : Bool := Id.run do
  let sent (j : Nat) : Chan.Label := if (p.elems[j]?.map (·.buffered)).getD false then .push j else .xfer j
  let got (j i : Nat) : Chan.Label := if (p.elems[j]?.map (·.buffered)).getD false then .pull j i else .xfer j
  let preds : Chan.Label → List Chan.Label
    | .read k => ((p.elems[k]? >>= (·.prev)).map fun j => [.read j]).getD []
    | .push k => .read k :: ((p.elems[k]? >>= (·.prev)).map fun j => [sent j]).getD []
    | .pull k i => .push k :: ((p.elems[k]? >>= (·.prev)).map fun j => [got j i]).getD []
    | .xfer k => .read k :: (match p.elems[k]? with
        | some e => (e.prev.map fun j => (List.range e.dsts.length).map (got j)).getD []
        | none => [])
    | _ => []
  let mut seen : Std.HashSet Chan.Label := {}
  let mut todo := preds y
  -- Each label at most once: the search ends.
  for _ in [0:4 * p.elems.size + 4] do
    match todo with
    | [] => return false
    | l :: rest =>
      todo := rest
      if l == x then return true
      if seen.contains l then continue
      seen := seen.insert l
      todo := preds l ++ todo
  return false

/-- Two members of the chunked label `X` (indices among its members) that access a position of
a buffer, one of them writing, and are not ordered: a race inside a chunk, which the races between
chunked labels do not show. For messages only. Members of one chunked label have the same events,
so only labels of elements order them (`Chan.Prog.elemBefore`). Members are scanned only when their
merged ranges show an overlap. -/
def chunkSelfRace (p : Chan.Prog) (ch : Chan.Chunking) (fp : Chan.RFp) (X : Chan.Label) :
    Option (Nat × Nat × Nat) := Id.run do
  let n := Chan.width ch X
  if n < 2 then return none
  let ordered (k k' : Nat) : Bool :=
    let (x, y) := (Chan.memL ch X k, Chan.memL ch X k')
    p.elemBefore x y || p.elemBefore y x
  let accs := (List.range n).flatMap fun k => (fp (Chan.memL ch X k)).map (k, ·)
  let len (rs : List (Int × Int)) : Int := (rs.map fun r => r.2 - r.1).sum
  let bufs := (accs.map (·.2.buf)).eraseDups
  for b in bufs do
    let ws := (accs.filter fun (_, a) => a.buf == b && a.kind == .write).flatMap (·.2.ranges)
    if ws.isEmpty then continue
    let rs := (accs.filter fun (_, a) => a.buf == b && a.kind != .write).flatMap (·.2.ranges)
    let mw := Chan.joinRanges ws
    let mr := Chan.joinRanges rs
    let meets := mw.any fun w => mr.any fun r => max w.1 r.1 < min w.2 r.2
    if len ws ≤ len mw && !meets then continue
    -- The last writer of each position, then each access against it.
    let mut wr : Std.HashMap Int Nat := {}
    for (k, a) in accs do
      if a.buf == b && a.kind == .write then
        for q in a.elems do
          if let some k' := wr[q]? then
            if k' != k && !ordered k' k then return some (k', k, b)
          wr := wr.insert q k
    for (k, a) in accs do
      if a.buf == b && a.kind != .write then
        for q in a.elems do
          if let some k' := wr[q]? then
            if k' != k && !ordered k' k then return some (k', k, b)
  return none

/-- The element-level verdicts (below), on every element. -/
def ChanModel.verdictElems (cm : ChanModel) (fp : Chan.RFp) (checkRaces := true) : ChanVerdict :=
  let cp := cm.prog
  let idx := Chan.buildIndex cp
  let t := Chan.genTrace cp idx
  -- `outcome_uniqueH` needs `Chan.wfB`; a model that fails it is an internal error.
  let c := if Chan.wfB cp then Chan.checkH cp idx t else none
  if c == some true && checkRaces then
    -- Orders between positions come from the event graph (`Chan.racesOkRangeE`): no matrix over
    -- every label of the execution.
    let ok := Chan.racesOkRangeE cp idx fp t
    -- One witness per pair of events and buffer: what the report prints.
    let ws := if ok then [] else Chan.raceWitnessesR cp idx fp t cm.owner
    let arr := t.toArray
    let alt := ws.head?.bind fun (i, j) =>
      let (x, y) := (arr[i]!, arr[j]!)
      (Chan.altTrace cp idx x y).map (x, y, ·)
    { trace := Thunk.pure t, completes := c, raceFree := ok, witnesses := ws, alt,
      witnessThms := ws.map fun _ => "Chan.witness_sound" }
  else { trace := Thunk.pure t, completes := c, raceFree := true, witnesses := [] }

/-- The checked verdicts, on chunked transfers when they are fewer than the elements and the
chunking and the chunk condition check (`Chan.chunked_soundR`, `Chan.chunked_deadlock`,
`Chan.outcome_uniqueCR`); the execution reported is the chunks' expanded (`Chan.expandL`). The
witnesses of a race found on chunks are members of chunked witnesses; when none is found, the
races are looked for again element by element. -/
def ChanModel.verdict (cm : ChanModel) (fp : Chan.RFp) (checkRaces := true) : ChanVerdict :=
  let cp := cm.prog
  let ch := cm.chunking
  if ch.members.size < cp.elems.size && Chan.validB cp ch && Chan.wfB cp then
    let pc := Chan.chunked cp ch
    let idx := Chan.buildIndex pc
    let tc := Chan.genTrace pc idx
    let c := Chan.checkH pc idx tc
    let t : Thunk (List Chan.Label) := Thunk.mk fun _ => tc.flatMap (Chan.expandL ch)
    let chunks := some (ch.members.size, cp.elems.size)
    if c == some true && checkRaces then
      -- Each chunked label's members visited once, for its footprint and both chunk checks:
      -- `Chan.summaryWith_fp` (the footprint is `Chan.chunkRFp`), `Chan.summaryWith_cond` (the
      -- condition is `Chan.condBR`).
      let memo := Chan.memoOnce (Chan.chunkSummary ch fp cm.slotBuf) (tc ++ tc.flatMap Chan.sources)
      let sum := Chan.summaryWith memo ch fp cm.slotBuf
      let cfp : Chan.RFp := fun X => (sum X).1
      if !Chan.condBRWith ch (fun X => (sum X).2.1) (fun X => (sum X).2.2) tc then
        cm.verdictElems fp checkRaces
      else if Chan.racesOkRangeE pc idx cfp tc then
        { trace := t, completes := c, raceFree := true, witnesses := [], chunks }
      else
        -- A race of chunked labels is one of members: their footprints are their members'
        -- positions, and an order of members' labels is one of their chunked labels. The
        -- witnesses, for messages, are members of the chunked witnesses.
        let tcA := tc.toArray
        let offs : Array Nat := tcA.foldl (fun acc X => acc.push (acc.back?.getD 0 + Chan.width ch X)) #[0]
        let member (X : Chan.Label) (a : RAcc) (q : Int) : Option Nat :=
          (List.range (Chan.width ch X)).find? fun k => (fp (Chan.memL ch X k)).any fun b =>
            b.buf == a.buf && Chan.inRanges b.ranges q && (b.kind == .write || a.kind != .write)
        let owner (X : Chan.Label) : Nat := cm.owner (Chan.memL ch X 0)
        let wcs := (Chan.raceWitnessesR pc idx cfp tc owner).filterMap fun (i, j) => do
          let X := tcA[i]!
          let Y := tcA[j]!
          let (a, b, q) ← (cfp X).findSome? fun a => (cfp Y).findSome? fun b =>
            if a.buf == b.buf && (a.kind == .write || b.kind == .write) then
              (Chan.commonPos a b).map (a, b, ·)
            else none
          let ka ← member X a q
          let kb ← member Y b q
          pure ((i, j), (offs[i]! + ka, offs[j]! + kb))
        -- Races inside a chunk, one per event and buffer, certified on the elements.
        let selfCands := (List.range tcA.size).filterMap fun i =>
          (chunkSelfRace cp ch fp tcA[i]!).map fun (k, k', b) =>
            (owner tcA[i]!, b, offs[i]! + min k k', offs[i]! + max k k')
        let selfWs : List (Nat × Nat) := if selfCands.isEmpty then [] else Id.run do
          let arrE := t.get.toArray
          let idxE := Chan.buildIndex cp
          let mut seen : Std.HashSet (Nat × Nat) := {}
          let mut out : List (Nat × Nat) := []
          for (o, b, a, a') in selfCands do
            if !seen.contains (o, b) && Chan.certify cp idxE arrE a a' Chan.windowFuel then
              seen := seen.insert (o, b)
              out := (a, a') :: out
          return out.reverse
        let ws := wcs.map (·.2) ++ selfWs
        let thms := wcs.map (fun _ => "Chan.witness_soundC") ++ selfWs.map fun _ => "Chan.witness_soundE"
        -- Another execution, on chunks, expanded (`Chan.expand_run`).
        let alt := wcs.head?.bind fun ((i, j), (wi, wj)) =>
          (Chan.altTrace pc idx tcA[i]! tcA[j]!).map fun ta =>
            let ea := t.get.toArray
            (ea[wi]!, ea[wj]!, ta.flatMap (Chan.expandL ch))
        if ws.isEmpty then cm.verdictElems fp checkRaces
        else { trace := t, completes := c, raceFree := false, witnesses := ws, alt, chunks,
               witnessThms := thms }
    else if c == some true || c == some false then
      { trace := t, completes := c, raceFree := true, witnesses := [], chunks }
    else cm.verdictElems fp checkRaces
  else cm.verdictElems fp checkRaces

/-- D72: the allocs with a copy per core (`IProgram.scratchCopies`) that the execution `t` does not
show written before read (`Chan.killsOk`; `Chan.scratch_irrelevant_of_killsOk`), or that a
herd taking them does not read: a herd that only writes a buffer leaves it to whatever reads it
next, so it is not scratch. -/
def ChanModel.unkilled (cm : ChanModel) (ip : IProgram) (fp : Chan.RFp) (t : List Chan.Label) :
    List OperationPtr :=
  let cp := cm.prog
  let idx := Chan.buildIndex cp
  let g := Chan.evGraph cp idx
  let reach := Chan.labelReach cp idx Chan.localDepth g g.reachRows t.toArray
  let reads (b : Nat) : Bool := t.any fun l => (fp l).any fun a => a.buf == b && a.kind == .read
  let copies := ip.scratchCopies.toList
  -- `Chan.scratch_irrelevant_of_killsOk` needs `t` checked complete on the element model.
  if !(Chan.wfB cp && Chan.checkH cp idx t == some true) then (copies.map (·.2.1)).eraseDups
  else (copies.filterMap fun (b, a, h) =>
    if Chan.killsOk reach fp t b &&
        copies.any (fun (b', a', h') => a' == a && h' == h && reads b') then none
    else some a).eraseDups

def IProgram.runLabels (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (t : List Chan.Label) : MState :=
  (t.foldl (ip.fireLabel ctx ca cm) { m := ip.initState }).m

/-- `runLabels` for proposing values: a use after deallocation (reported as a race by the checks)
does not stop it. -/
def IProgram.runLabelsLenient (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis)
    (cm : ChanModel) (t : List Chan.Label) : MState :=
  (t.foldl (ip.fireLabel ctx ca cm) { m := { ip.initState with lenient := true } }).m

/-- A label, for messages. -/
def ChanModel.labelName (cm : ChanModel) (eventAt : Nat → String) : Chan.Label → String
  | .start v => s!"start of {eventAt v}"
  | .finish v => s!"finish of {eventAt v}"
  | .read k => s!"the read of element {cm.posAt k} of {cm.slotNameAt k}"
  | .push k => s!"element {cm.posAt k} of {cm.slotNameAt k} entering the buffer"
  | .pull k i => s!"element {cm.posAt k} of {cm.slotNameAt k} leaving the buffer at slot {i}"
  | .xfer k => s!"the transfer of element {cm.posAt k} of {cm.slotNameAt k}"

end

end AirFormal
