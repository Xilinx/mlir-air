module

public import AirFormal.MemProgram
public import AirFormal.Affine
public import AirFormal.BlockPattern

namespace AirFormal

open Veir

@[expose] public section

/-! # Layers 2 and 3: instantiating a function's events

`instantiate` walks a function the way the host executes it: in program order, computing host
arithmetic, and running `scf.for` and `scf.parallel` loops iteration by iteration. Every
`air.execute`, `air.wait_all` and `air.dma_memcpy_nd` it meets becomes an event *instance*. Each
instance remembers:
- the values it captured: loop induction variables, loop-carried tokens, results of other
  instances;
- the buffers its own `memref.alloc`s create (a new one every time).

The events form an ordinary `Program`, so every layer-1 result about graphs applies to it.

Loop semantics (`SEMANTICS.md` D26, D27, from `docs/AIRComputeModel.md`):
- `scf.for`: iterations are issued in order, and iteration N+1 is ordered after iteration N
  only through the tokens its `iter_args` carry ("an op that does not depend on `%t_prev` may
  begin before iteration N's `scf.yield` fires").
- `scf.parallel`: all iterations are concurrent, and its result is its reduction of the
  iterations' values. The reduction region is instantiated as a left fold in iteration order,
  which is exact for the `air.wait_all` reductions AIR uses.

Loop bounds must be known: they are computed from constants and the scalar arguments given.
-/

/-- What the host knows a value to be while it walks the program. -/
inductive HVal where
  /-- The token of an event instance. -/
  | tok (event : Nat)
  /-- A value the host computed (`undef` when it depends on an argument not given). -/
  | val (v : Val)
  /-- Result `idx` (≥ 1) of an `air.execute` instance: available once that instance finished. -/
  | result (event : Nat) (idx : Nat)
deriving Inhabited, BEq

structure EventCtx where
  /-- The values from outside it that the instance uses. -/
  env : Std.HashMap ValuePtr HVal := {}
  /-- The buffer each `memref.alloc` in its body creates. -/
  allocBufs : Std.HashMap OperationPtr Nat := {}
  /-- The loop iterations and hierarchy instances it belongs to, outermost first. -/
  path : List Int := []
  /-- The `air.launch` instance it belongs to: the launch's start event, and the instance. -/
  launchInst : Option (Nat × List Int) := none
  /-- The `air.segment` instance it belongs to, likewise (D76). -/
  segInst : Option (Nat × List Int) := none
  /-- The concurrent instances it belongs to, outermost first: a hierarchy instance (`false`, its
  start event, its point) or a parallel loop iteration (`true`, the loop's number, its point).
  Two events part at two instances of one op when their lists differ there (used by D77's rules,
  `Derive.lean`). -/
  thread : List (Bool × Nat × List Int) := []
deriving Inhabited

/-- An `air.channel` declaration. -/
structure ChanDecl where
  name : String
  size : List Nat
  broadcast : Option (List Nat)
  type : String
  /-- D61: `air.refeed_count` on the declaration, the count of every put on the channel that
  carries none of its own. -/
  refeed : Option Nat := none
deriving Inhabited

/-- One channel endpoint: which subchannel, what it moves, and (for a put) the destination a
packet flow selects. -/
structure ChanInfo where
  chan : String
  isPut : Bool
  indices : List Int
  side : DmaSide
  padBefore : Array Int
  padAfter : Array Int
  dest : Option Int
  /-- `air.device_issue`: the `air.channel.issue` that starts this transfer (D54). -/
  issueId : Option Nat := none
  /-- D89: tagged `air.host_chain` instead: every transfer of the op takes that issue's length. -/
  hostChain : Bool := false
deriving Inhabited

/-- An `air.channel.issue` (D54): the transfer it starts, and the run-time offset (in elements,
added to the paired op's start) or outermost length it gives. -/
structure IssueInfo where
  chan : String
  issueId : Nat
  offset : Option ValuePtr
  length : Option ValuePtr
  /-- D89: an issue of a host chain (`air.host_chain`): it gives its length to every transfer of
  the ops tagged with its id in its launch instance; `count`, when given, is their number. -/
  hostChain : Bool := false
  count : Option ValuePtr := none
deriving Inhabited

/-- A control-flow decision (D59): its event, the event results it reads, and the values the
instantiation used (`none`: not known yet, so what the decision controls was not instantiated). -/
structure Decision where
  event : Nat
  reads : List (Nat × Nat)
  values : Option (List Int)
deriving Inhabited

/-- How a decision names a result across instantiations: the op of the event computing it, the
event's path, and the result's index. -/
abbrev ResultKey := OperationPtr × List Int × Nat

/-- A symbolic loop: its op, the path to it with symbolic iterations as 0, and the dimension. -/
abbrev SymKey := OperationPtr × List Int × Nat

/-- What sampling recorded: the symbolic loops, and the frames each event and buffer was made in. -/
structure SampleInfo where
  symLoops : Array (SymKey × Bool × Option Nat) := #[]
  evFrames : Array (List (Nat × Nat)) := #[]
  bufFrames : Array (List (Nat × Nat)) := #[]
deriving Inhabited

structure IProgram where
  prog : Program
  ctxs : Array EventCtx
  buffers : Array Buffer
  dmas : Std.HashMap Nat DmaInfo
  /-- The buffer an `air.execute` instance's memref result names. -/
  resultBufs : Std.HashMap (Nat × Nat) Nat
  /-- Memref results that are views (subviews, reshapes) of their buffer. -/
  viewResults : Std.HashSet (Nat × Nat)
  viewPos : Std.HashMap (Nat × Nat) (Nat × Array Int) := {}
  /-- The buffers of the memref arguments, with their names, in order. -/
  argBufs : Array Nat
  /-- How many loops were instantiated. -/
  loops : Nat
  chanDecls : Std.HashMap String ChanDecl := {}
  chans : Std.HashMap Nat ChanInfo := {}
  issues : Std.HashMap Nat IssueInfo := {}
  /-- D90: each `air.token.alloc` instance, its bound buffer and initial count. -/
  sems : Array (Nat × Int) := #[]
  /-- D90: each `air.token.acquire`/`release` event: its token, whether it acquires, the amount. -/
  semUses : Std.HashMap Nat (Nat × Bool × Int) := {}
  /-- Initial contents of buffers that have them (`memref.global`). -/
  inits : Std.HashMap Nat (Array Val) := {}
  /-- D59: the control-flow decisions on values events compute. -/
  decides : Array Decision := #[]
  /-- D62: transfers whose offsets, sizes or strides events compute; each reads those results
  at its start (`offsetReads`). -/
  offsets : Array Decision := #[]
  offsetReads : Std.HashMap Nat (List (Nat × Nat)) := {}
  /-- The key of each event result decisions read. -/
  resultKeys : Std.HashMap (Nat × Nat) ResultKey := {}
  /-- The contents the user gave for memref arguments, by argument position among the memrefs
  (D59: verdicts hold for that input). -/
  argData : Std.HashMap Nat (Array Int) := {}
  /-- Every branch op of the function in program order (`scf.if`, `affine.if`,
  `scf.index_switch`): its name, how many regions it has, and the regions that ran. Not a verdict:
  it says which parts of the program the input reached. -/
  branches : Array (String × Nat × List Nat) := #[]
  sample : SampleInfo := {}
deriving Inhabited

/-- Whether every decision's value was known, so the whole program was instantiated. -/
def IProgram.complete (ip : IProgram) : Bool := ip.decides.all (·.values.isSome)

structure IState where
  events : Array Event := #[]
  ctxs : Array EventCtx := #[]
  blocking : List Nat := []
  buffers : Array Buffer := #[]
  dmas : Std.HashMap Nat DmaInfo := {}
  resultBufs : Std.HashMap (Nat × Nat) Nat := {}
  viewResults : Std.HashSet (Nat × Nat) := {}
  /-- Where each view result's elements lie in its buffer (`viewPositions`). -/
  viewPos : Std.HashMap (Nat × Nat) (Nat × Array Int) := {}
  loops : Nat := 0
  chanDecls : Std.HashMap String ChanDecl := {}
  chans : Std.HashMap Nat ChanInfo := {}
  issues : Std.HashMap Nat IssueInfo := {}
  /-- D90: each `air.token.alloc` instance, its bound buffer and initial count. -/
  sems : Array (Nat × Int) := #[]
  /-- D90: each `air.token.acquire`/`release` event: its token, whether it acquires, the amount. -/
  semUses : Std.HashMap Nat (Nat × Bool × Int) := {}
  inits : Std.HashMap Nat (Array Val) := {}
  /-- The buffer of each `memref.global` read so far. -/
  globals : Std.HashMap String Nat := {}
  /-- The module's ops, to find globals. -/
  moduleOps : Array OperationPtr := #[]
  /-- The launch instance being walked. -/
  launchInst : Option (Nat × List Int) := none
  /-- The segment instance being walked. -/
  segInst : Option (Nat × List Int) := none
  /-- The concurrent instances being walked (`EventCtx.thread`). -/
  thread : List (Bool × Nat × List Int) := []
  /-- The `air.rank` instance being walked: its start event, the length of the path before its
  point, its point and its sizes (D49). -/
  rankInst : Option (Nat × Nat × List Int × List Int) := none
  /-- Each family of `memref.alloc {air.symmetric}` buffers, one per rank (D49), by the rank
  execution, the alloc and the path outside the rank's point. -/
  families : Std.HashMap (Nat × OperationPtr × List Int) (Array Nat) := {}
  /-- The family and rank of each symmetric buffer. -/
  symOf : Std.HashMap Nat ((Nat × OperationPtr × List Int) × Nat) := {}
  /-- D59: the values of the event results decisions read, as far as they are known. -/
  decisions : Std.HashMap ResultKey Int := {}
  decides : Array Decision := #[]
  resultKeys : Std.HashMap (Nat × Nat) ResultKey := {}
  /-- The regions each branch op ran, over all its instances (for coverage reports). -/
  taken : Std.HashMap OperationPtr (List Nat) := {}
  /-- Set when a decision's value is not known: the rest of the hierarchy instance (or function)
  is not walked. All of it would wait for the decision, which blocks (D60). -/
  cut : Bool := false
  /-- D61: the `air.refeed_count` of each buffer whose `memref.alloc` carries one. -/
  refeedBufs : Std.HashMap Nat Nat := {}
  /-- D61: the put that sends each such buffer; a second put on it is refused. -/
  refeedPut : Std.HashMap Nat OperationPtr := {}
  /-- D62: transfers reading results for their offsets, sizes or strides. -/
  offsets : Array Decision := #[]
  /-- Sampling (`LoopTemplate`): a loop whose trip count is not known, or above `sampleOver`, is
  *symbolic* and runs `sampleN` iterations (none if in `zeroLoops`). -/
  sampleN : Option Nat := none
  sampleOver : Nat := 4
  zeroLoops : List SymKey := []
  /-- The symbolic loops met: whether each is sequential, and its trip count if known. -/
  symLoops : Array (SymKey × Bool × Option Nat) := #[]
  /-- The symbolic loops around the op being walked and their iterations, outermost first. -/
  frames : List (Nat × Nat) := []
  /-- Where symbolic iterations are in the path. -/
  symPos : List Nat := []
  evFrames : Array (List (Nat × Nat)) := #[]
  bufFrames : Array (List (Nat × Nat)) := #[]
  /-- The frames (symbolic iterations and their places in the path) of the last parallel loop's
  iterations, in order: its reduction folds each iteration's value in that iteration's frame. -/
  iterFrames : List (List (Nat × Nat) × List Nat) := []
  /-- D85: the `air.channel.issue`s of each issue id and launch instance, counted by a first
  instantiation, for ops with `air.device_issue_count = 0`. -/
  issueCounts : Std.HashMap (Nat × Option (Nat × List Int)) Nat := {}
  /-- D85: `issueCounts` holds the counts (the second instantiation): an id it lacks ran none. -/
  issueCounted : Bool := false
  /-- D85: an op with `air.device_issue_count = 0` was met. -/
  uncounted : Bool := false

abbrev IM := StateT IState (Except String)

def liftE {α : Type} (x : Except String α) : IM α :=
  match x with
  | .ok a => pure a
  | .error e => throw e

/-- The number of symbolic loop `key`, registering it. -/
def symLoopId (key : SymKey) (seq : Bool) (trips : Option Nat) : IM Nat := do
  match (← get).symLoops.findIdx? (·.1 == key) with
  | some i =>
    -- One trip count per symbolic loop (else it is not known).
    if (← get).symLoops[i]!.2.2 != trips then
      modify fun st => { st with symLoops := st.symLoops.set! i (key, seq, none) }
    pure i
  | none => modifyGet fun st => (st.symLoops.size, { st with symLoops := st.symLoops.push (key, seq, trips) })

/-- A path with its symbolic iterations as 0. -/
def maskPath (path : List Int) (pos : List Nat) : List Int :=
  path.zipIdx.map fun (x, i) => if pos.contains i then 0 else x

/-- How many iterations a loop of `trips` (unknown: `none`) runs, and its symbolic number when
sampling makes it symbolic. -/
def sampleTrips (key : SymKey) (seq : Bool) (trips : Option Nat) : IM (Nat × Option Nat) := do
  let st ← get
  match st.sampleN, trips with
  | some sn, t =>
    if t.isNone || t.getD 0 > st.sampleOver then
      let id ← symLoopId key seq t
      return (if st.zeroLoops.contains key then 0 else sn, some id)
    else return (t.getD 0, none)
  | none, some t => return (t, none)
  | none, none => throw "internal error: a loop bound is not known"

/-- A program that instantiates more events than this is refused. -/
def maxEvents : Nat := 20000

def pathStr : List Int → String
  | [] => ""
  | p => s!" (iteration {p})"

def newBufferS (name : String) (ts : String) (dims : List Nat := []) (leadingBare := false) :
    IM Nat := do
  let ty ← liftE (parseMemRefType ts dims leadingBare)
  let buf : Buffer := { name, type := ty }
  modifyGet fun st =>
    (st.buffers.size, { st with buffers := st.buffers.push buf, bufFrames := st.bufFrames.push st.frames })

def newBufferI (name : String) (t : TypeAttr) (dims : List Nat := []) (leadingBare := false) :
    IM Nat := do
  let ty ← liftE (parseMemRefType (typeString t) dims leadingBare)
  let buf : Buffer := { name, type := ty }
  modifyGet fun st =>
    (st.buffers.size, { st with buffers := st.buffers.push buf, bufFrames := st.bufFrames.push st.frames })

/-- The sizes of `shape` at the dynamic dimensions of the memref type `ts`. -/
def dynDims (ts : String) (shape : List Nat) : List Nat :=
  let dimsPart := ((ts.drop "memref<".length).toString.splitOn ",").headD ""
  let toks := (dimsPart.splitOn "x").dropLast
  (toks.zip shape).filterMap fun (tok, n) => if tok.trimAscii.toString == "?" then some n else none

/-- D69: the dynamic sizes of a `memref.alloc` (its operands, one per `?` in order), as
instantiated; one not known before running is refused (a scalar argument not given is tried with
sample values, D67). -/
def allocDims (ctx : IRContext OpCode) (op : OperationPtr) (intOf : ValuePtr → Option Int)
    (what : String) : IM (List Nat) := do
  (op.getOperands! ctx).toList.mapM fun v => do
    match intOf v with
    | some n => if n < 0 then throw s!"{what}: memref.alloc with a negative size {n}" else pure n.toNat
    | none => throw s!"{what}: a dynamic size of memref.alloc is not known before running (D69)"

/-- The elements of a `dense<...>` initial value: a splat or a list of integers; anything else
(floats, bf16) is opaque (as non-integer `arith.constant`s are). -/
def denseValues (txt : String) (n w : Nat) (b : Nat) : Array Val :=
  let inner := ((txt.splitOn "dense<").getD 1 "").takeWhile (· != '>') |>.toString
  let toks := (inner.replace "[" "" |>.replace "]" "").splitOn "," |>.map (fun t => (t.trimAscii).toString) |>.filter (· != "")
  let val (t : String) (q : Nat) : Val :=
    match t.toInt? with
    | some i => if w > 0 then .rv (.int w (.val (BitVec.ofInt w i))) else .opaque 2000000 (hash t)
    | none => .opaque (2000000 + b) (mixHash (hash t) q.toUInt64)
  match toks with
  | [t] => (List.range n).toArray.map (val t ·)
  | ts => (ts.zipIdx.map fun (t, q) => val t q).toArray

/-- Whether an op carries a discardable unit attribute such as `air.symmetric`. -/
def hasAttrNamed (ctx : IRContext OpCode) (op : OperationPtr) (name : String) : Bool :=
  (op.getAttributes! ctx).entries.any (·.1 == name.toUTF8)

/-- The integer value of a discardable attribute, if it is one. -/
def intAttrNamed (ctx : IRContext OpCode) (op : OperationPtr) (name : String) : Option Int :=
  match (((op.getAttributes! ctx).entries.find? (·.1 == name.toUTF8)).map (·.2) : Option Attribute) with
  | some (.integerAttr i) => some i.value
  | _ => none

/-- D61: record the `air.refeed_count` a `memref.alloc` carries for the buffer it made. -/
def recordRefeed (ctx : IRContext OpCode) (alloc : OperationPtr) (b : Nat) (what : String) :
    IM Unit := do
  if let some n := intAttrNamed ctx alloc "air.refeed_count" then
    if n < 1 then throw s!"{what}: air.refeed_count = {n} (D61: it must be at least 1)"
    modify fun st => { st with refeedBufs := st.refeedBufs.insert b n.toNat }

/-- The single rank index of the rank instance being walked (D49). Cross-rank addressing names a
rank by one integer, so only a one-dimensional `air.rank` is supported. -/
def rankIndexSpace (what : String) : IM (Nat × Nat) := do
  let some (_, _, pt, sizes) := (← get).rankInst
    | throw s!"{what}: symmetric memory needs an enclosing air.rank (D49)"
  match pt, sizes with
  | [r], [n] => return (r.toNat, n.toNat)
  | _, _ => throw s!"{what}: symmetric memory in a multi-dimensional air.rank is not supported (a rank is named by one integer)"

/-- The buffer of `memref.alloc {air.symmetric}` for the current rank. The first time any rank
reaches the alloc, the whole family is created, one buffer per rank, so a rank can name a peer's
buffer before that peer has been walked (D49). -/
def symmetricBuffer (alloc : OperationPtr) (name : String) (t : TypeAttr) (path : List Int) : IM Nat := do
  let (r, n) ← rankIndexSpace s!"memref.alloc (air.symmetric){pathStr path}"
  let some (rs, pre, pt, _) := (← get).rankInst | unreachable!
  let key := (rs, alloc, path.take pre ++ path.drop (pre + pt.length))
  if let some fam := (← get).families[key]? then return fam[r]!
  let mut fam := #[]
  for k in [0:n] do
    let b ← newBufferI s!"{name} (symmetric, rank {k})" t
    fam := fam.push b
    modify fun st => { st with symOf := st.symOf.insert b (key, k) }
  modify fun st => { st with families := st.families.insert key fam }
  return fam[r]!

/-- Rank `to`'s buffer of the family `b` belongs to (D49). -/
def peerBuffer (what : String) (b : Nat) (to : Int) : IM Nat := do
  let st ← get
  let some (key, _) := st.symOf[b]?
    | throw s!"{what}: cross-rank access to a buffer not allocated with air.symmetric (D49)"
  let fam := st.families[key]!
  if to < 0 || to.toNat ≥ fam.size then
    throw s!"{what}: rank {to} is outside the air.rank's {fam.size} rank(s)"
  return fam[to.toNat]!

def lookupH (env : Std.HashMap ValuePtr HVal) (ctx : IRContext OpCode) (v : ValuePtr) (what : String) :
    Except String HVal :=
  match env[v]? with
  | some h => pure h
  | none =>
    match v with
    | .opResult ⟨d, _⟩ => throw s!"{what}: uses a value of '{opName ctx d}', which is not supported"
    | .blockArgument _ => throw s!"{what}: uses a block argument the host does not know"

def tokOf (env : Std.HashMap ValuePtr HVal) (ctx : IRContext OpCode) (what : String) (v : ValuePtr) :
    Except String Nat := do
  if let .blockArgument _ := v then
    if !env.contains v then
      throw s!"{what}: a token that is a block argument is not supported; tokens must come from \
        an event the host issues"
  match ← lookupH env ctx v what with
  | .tok e => pure e
  | _ => throw s!"{what}: a dependency operand is not the token of an event"

def knownInt (env : Std.HashMap ValuePtr HVal) (ctx : IRContext OpCode) (what : String) (v : ValuePtr) :
    Except String Int := do
  match ← lookupH env ctx v what with
  | .val x =>
    match x.toInt? with
    | some n => pure n
    | none => throw s!"{what}: a loop bound is not known (does it depend on an argument? pass --args)"
  | _ => throw s!"{what}: a loop bound is computed by an event, which is not supported"

/-- An integer of a value's type. -/
def intVal (ctx : IRContext OpCode) (v : ValuePtr) (n : Int) : Val :=
  let w := match typeString (v.getType! ctx) with
    | "index" => 64
    | t => match t.toList with
      | 'i' :: ds => (String.ofList ds).toNat?.getD 64
      | _ => 64
  .rv (.int w (.val (BitVec.ofInt w n)))

/-- Whether every result of an op is an integer or `index`. -/
def isIntegerResult (ctx : IRContext OpCode) (op : OperationPtr) : Bool :=
  (op.getResultTypes! ctx).all fun t =>
    let s := typeString t
    s == "index" || (s.startsWith "i" && (s.drop 1).toString.toNat?.isSome)

/-- Host arithmetic: computed when its operands are known, `undef` otherwise. -/
def evalHostArith (ctx : IRContext OpCode) (op : OperationPtr) (env : Std.HashMap ValuePtr HVal) :
    Except String (Std.HashMap ValuePtr HVal) := do
  let ins ← (op.getOperands! ctx).toList.mapM fun v => do
    match ← lookupH env ctx v s!"'{opName ctx op}'" with
    | .val x => pure (some x)
    | _ => pure none
  let mut env := env
  match ins.mapM (·.bind toRuntime?) with
  | some rs =>
    match evalArith ctx op rs.toArray with
    | .ok results =>
      for r in results, i in [0:results.size] do
        env := env.insert (.opResult ⟨op, i⟩) (.val (.rv r))
    | .error e =>
      -- VeIR's arith computes on integers only: a float result is an opaque value (D22).
      if !isIntegerResult ctx op then
        for i in [0:op.getNumResults! ctx] do
          env := env.insert (.opResult ⟨op, i⟩) (.val (opaqueOf (stableOpId ctx op) [] i))
      else throw e
  | none =>
    for i in [0:op.getNumResults! ctx] do
      env := env.insert (.opResult ⟨op, i⟩) (.val .undef)
  return env

/-- D90: the opaque value an `air.token.alloc` instance stands for carries this tag. -/
def semTag : Nat := 999999937

/-- D90: `init` or `amount` of an `air.token` op: a property of the op, or (as hand-written tests
have it) an attribute. -/
def tokenAttr (ctx : IRContext OpCode) (op : OperationPtr) (n : String) : Option Int :=
  match findProp (unregProps ctx op) n with
  | some (.integerAttr i) => some i.value
  | _ => intAttrNamed ctx op n

/-- The buffer a memref value names, as far as it is known before running. -/
def staticBuf (st : IState) (h : HVal) : Option Nat :=
  match h with
  | .val (.buf b) => some b
  | .result e i => st.resultBufs[(e, i)]?
  | _ => none

/-- Record an event instance. -/
def pushEvent (e : Event) (c : EventCtx) : IM Nat := do
  let st ← get
  if st.events.size ≥ maxEvents then
    throw s!"more than {maxEvents} event instances; the program is too large to instantiate"
  let id := st.events.size
  -- D81: an op written without `async` runs line by line: it waits for what comes before it and
  -- what comes after it waits for it (D24, D35, D39, D45).
  let blocking := e.kind.blocking
  -- A blocking event waits for the blocking events before it, so later events need only wait for
  -- the last one: the same order, with a linear number of edges.
  set { st with events := st.events.push { e with implicitDeps := st.blocking },
                ctxs := st.ctxs.push { c with launchInst := st.launchInst, segInst := st.segInst,
                                              thread := st.thread },
                evFrames := st.evFrames.push st.frames,
                blocking := if blocking then [id] else st.blocking }
  return id

/-- An affine attribute's text (kept verbatim by VeIR's parser). -/
def affineText (ctx : IRContext OpCode) (op : OperationPtr) (prop : String) : Option String :=
  match findProp (unregProps ctx op) prop with
  | some (.unregisteredAttr u) => some (Syntax.affineAttrText u.value)
  | _ => none

/-- The offsets, sizes and strides of a `memref.subview` or `memref.reinterpret_cast`, when all
are known. -/
def viewPattern (ctx : IRContext OpCode) (op : OperationPtr) (intOf : ValuePtr → Option Int) :
    Option (List Int × List Int × List Int) := do
  let props := unregProps ctx op
  let seg ← denseInts (findProp props "operandSegmentSizes")
  let operands := op.getOperands! ctx
  let dyn (k : Nat) : Array ValuePtr :=
    let start := (seg.toList.take k).foldl (fun a (n : Int) => a + n.toNat) 0
    operands.extract start (start + (seg[k]?.getD 0).toNat)
  let resolve (stat : Array Int) (d : Array ValuePtr) : Option (List Int) := do
    let xs ← (decodeList stat d).toOption
    let ys : Array Int ← xs.mapM fun (x : Int ⊕ ValuePtr) => match x with | .inl n => some n | .inr v => intOf v
    pure ys.toList
  let offs ← resolve (← denseInts (findProp props "static_offsets")) (dyn 1)
  let sizes ← resolve (← denseInts (findProp props "static_sizes")) (dyn 2)
  let strides ← resolve (← denseInts (findProp props "static_strides")) (dyn 3)
  return (offs, sizes, strides)

/-- Every multi-index of `sizes`, row-major. -/
def multiIndices (sizes : List Int) : List (List Int) :=
  sizes.foldr (init := [[]]) fun n acc => (List.range n.toNat).flatMap fun (i : Nat) => acc.map ((i : Int) :: ·)

/-- A `memref.subview` or `memref.reinterpret_cast` whose operands are known and that reaches
outside its source: the first position (`reinterpret_cast`, in the buffer) or source index
(`subview`, per dimension) outside, and the bound it exceeds. Out of bounds is undefined upstream:
refused, like a transfer out of bounds. -/
def viewOutOfBounds (ctx : IRContext OpCode) (op : OperationPtr) (src : Nat × Array Int)
    (srcShape : List Nat) (intOf : ValuePtr → Option Int) (bare : Bool := false) :
    Option (List Int × Nat) := do
  let name := opName ctx op
  let (offs, sizes, strides) ← viewPattern ctx op intOf
  let dot (xs ys : List Int) : Int := (xs.zip ys).foldl (fun a (x, y) => a + x * y) 0
  if name == "memref.reinterpret_cast" then
    let P := src.2
    if P != (List.range P.size).toArray.map Int.ofNat then none
    let off ← offs.head?
    let q ← (multiIndices sizes).find? fun i =>
      off + dot i strides < 0 || (!bare && off + dot i strides ≥ (P.size : Int))
    return ([off + dot q strides], P.size)
  if name != "memref.subview" || srcShape.length != offs.length then none
  let shape : List Int := srcShape.map Int.ofNat
  let i ← (multiIndices sizes).find? fun i =>
    ((i.zip (offs.zip strides)).zip shape).any fun ((x, (o, st)), n) => o + x * st < 0 || o + x * st ≥ n
  let srcIdx := (i.zip (offs.zip strides)).map fun (x, (o, st)) => o + x * st
  return (srcIdx, srcShape.foldl (· * ·) 1)

/-- Where each element of a view lies in its buffer, in the view's row-major order, from where the
source's elements lie (`src`) and the source's shape. `memref.subview` as upstream defines it (the
same as `Pattern.subviewFrom`); reshapes and casts keep the order; `memref.reinterpret_cast`
addresses the buffer itself. `none` for other views, or unknown operands. When the source is a
bare pointer (`bare`, D63), a `memref.cast` takes the result type's elements from its start and a
`memref.reinterpret_cast` has no upper bound. -/
def viewPositions (ctx : IRContext OpCode) (op : OperationPtr) (src : Nat × Array Int)
    (srcShape : List Nat) (intOf : ValuePtr → Option Int) (bare : Bool := false) :
    Option (Nat × Array Int) := do
  let name := opName ctx op
  -- The pointer itself, not a view of it.
  let bare := bare && src.2 == (List.range src.2.size).toArray.map Int.ofNat
  if bare && name == "memref.cast" then
    let t ← (parseMemRefType (typeString ((ValuePtr.opResult ⟨op, 0⟩).getType! ctx))).toOption
    return (src.1, (List.range t.numel).toArray.map Int.ofNat)
  if bare && name != "memref.reinterpret_cast" then none
  if ["memref.collapse_shape", "memref.expand_shape", "memref.reshape", "memref.cast"].contains name then
    return src
  if name == "memref.transpose" then
    -- Result dimension `k` is source dimension `perm[k]` (upstream): result element `j` is
    -- source element `i` with `i[perm[k]] = j[k]`, row-major in each shape.
    let text ← affineText ctx op "permutation"
    let rhs := ((text.splitOn "->").getD 1 "").replace "(" "" |>.replace ")" "" |>.replace ">" ""
    let perm ← (rhs.splitOn ",").mapM fun t =>
      let t := t.trimAscii.toString
      if t.startsWith "d" then (t.drop 1).toString.toNat? else none
    if perm.length != srcShape.length || !(List.range perm.length).all perm.contains then none
    if srcShape.foldl (· * ·) 1 != src.2.size then none
    let shape : List Int := srcShape.map Int.ofNat
    let rs : List Int := (List.range shape.length).map fun d => ((shape.drop (d + 1)).foldl (· * ·) 1)
    let rshape : List Int := perm.map fun d => shape[d]!
    let idxs : List (List Int) := rshape.foldr (init := [[]]) fun n acc =>
      (List.range n.toNat).flatMap fun (i : Nat) => acc.map ((i : Int) :: ·)
    let (b, P) := src
    let ps ← idxs.mapM fun j => do
      -- Source index: dimension `perm[k]` takes `j[k]`.
      let lin : Int := (perm.zip j).foldl (fun a (d, x) => a + x * rs[d]!) (0 : Int)
      P[lin.toNat]?
    return (b, ps.toArray)
  if name != "memref.subview" && name != "memref.reinterpret_cast" then none
  let (offs, sizes, strides) ← viewPattern ctx op intOf
  let (b, P) := src
  if name == "memref.reinterpret_cast" then
    -- Addresses the buffer: only over a whole buffer in its own order. Its elements are a
    -- pattern from the offset (D14).
    if P != (List.range P.size).toArray.map Int.ofNat then none
    if sizes.length != strides.length then none
    let off ← offs.head?
    let ps := positionsFrom off ((sizes.zip strides).map fun (n, st) => ⟨0, n.toNat, st⟩)
    if ps.any (fun q => q < 0 || (!bare && q ≥ (P.size : Int))) then none
    return (b, ps.toArray)
  -- subview: upstream's positions (`subviewFrom`) over the source's row-major shape, which must
  -- be the shape of the positions known, else nothing is claimed. Every index stays in its
  -- dimension (`inDims`), so every position is one of the source's (`subviewFrom_bounds`).
  if srcShape.prod != P.size || sizes.any (· < 0) then none
  if [offs.length, sizes.length, strides.length] != List.replicate 3 srcShape.length then none
  let ds := subviewDims offs (sizes.map Int.toNat) strides srcShape
  if !inDims ds srcShape then none
  let ps ← (subviewFrom 0 ds).mapM fun q => P[q.toNat]?
  return (b, ps.toArray)

/-- What a body (an `air.execute`'s, or the single op of a synchronous op, D45) captures:
the values from outside it, the events whose results it reads, the buffers its allocations
create, and which of its values name buffers or views. -/
structure Captured where
  captured : Std.HashMap ValuePtr HVal
  dataDeps : List Nat
  allocBufs : Std.HashMap OperationPtr Nat
  localBuf : Std.HashMap ValuePtr Nat
  localView : Std.HashSet ValuePtr
  /-- Views whose element positions are known (`viewPositions`). -/
  localViewPos : Std.HashMap ValuePtr (Nat × Array Int) := {}

def captureBody (ctx : IRContext OpCode) (what : String) (ops : Array OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (id : Nat) (path : List Int) : IM Captured := do
  let mut captured : Std.HashMap ValuePtr HVal := {}
  let mut dataDeps : List Nat := []
  let mut inBody : Std.HashSet OperationPtr := {}
  let mut allocBufs : Std.HashMap OperationPtr Nat := {}
  let mut localBuf : Std.HashMap ValuePtr Nat := {}
  let mut localView : Std.HashSet ValuePtr := {}
  let mut localViewPos : Std.HashMap ValuePtr (Nat × Array Int) := {}
  for inner in ops do
    let iname := opName ctx inner
    if iname == "air.execute" then
      throw s!"{what}: an air.execute nested in another is not supported (air-dependency produces it when run on async input)"
    let isOpaque := !(iname.startsWith "arith." || iname.startsWith "memref.") || iname == "memref.copy"
    if inner.getNumRegions! ctx ≠ 0 && !isOpaque then
      throw s!"{what}: '{iname}' has a region, which is not supported"
    -- Values from outside the body, including those an uninterpreted op's regions use.
    let uses := (inner.getOperands! ctx) ++ (if isOpaque then memrefOperands ctx inner else #[])
    for v in uses do
      let isLocal := match v with
        | .opResult ⟨d, _⟩ => inBody.contains d
        | .blockArgument _ => false
      if isLocal || captured.contains v then continue
      match env[v]? with
      | some h =>
        if let .tok _ := h then
          -- air.custom lists its dependencies among its operands (D49).
          if iname == "air.custom" then continue
          throw s!"{what}: '{iname}' uses a token as a value"
        if let .result e _ := h then
          if !dataDeps.contains e then dataDeps := dataDeps ++ [e]
        captured := captured.insert v h
      | none =>
        -- A value defined inside an uninterpreted op's region needs nothing from outside.
        if isOpaque then continue
        match v with
        | .opResult ⟨d, _⟩ => throw s!"{what}: '{iname}' reads a value of '{opName ctx d}', which is not supported"
        | .blockArgument _ => throw s!"{what}: '{iname}' reads a block argument the host does not know"
    if iname == "bufferization.to_tensor" then
      -- D22c: the tensor is a snapshot of the buffer, a buffer of its own.
      let ts := typeString ((ValuePtr.opResult ⟨inner, 0⟩).getType! ctx)
      if ts.startsWith "tensor<" then
        let nb ← newBufferS s!"tensor in event {id}{pathStr path}" ("memref<" ++ (ts.drop 7).toString)
        allocBufs := allocBufs.insert inner nb
        localBuf := localBuf.insert (.opResult ⟨inner, 0⟩) nb
    if iname == "memref.alloc" then
      let ty := (ValuePtr.opResult ⟨inner, 0⟩).getType! ctx
      let dims ← allocDims ctx inner (fun v => match captured[v]? <|> env[v]? with
        | some (.val x) => x.toInt?
        | _ => none) what
      let nb ← if hasAttrNamed ctx inner "air.symmetric" then
          symmetricBuffer inner s!"alloc in event {id}{pathStr path}" ty path
        else newBufferI s!"alloc in event {id}{pathStr path}" ty dims
      recordRefeed ctx inner nb s!"alloc in event {id}{pathStr path}"
      allocBufs := allocBufs.insert inner nb
      localBuf := localBuf.insert (.opResult ⟨inner, 0⟩) nb
    else if viewOps.contains iname then
      let src := (inner.getOperands! ctx)[0]!
      let sb := localBuf[src]? <|> (captured[src]? >>= staticBuf (← get))
      if let some sb := sb then localBuf := localBuf.insert (.opResult ⟨inner, 0⟩) sb
      localView := localView.insert (.opResult ⟨inner, 0⟩)
      -- Where its elements lie, when that is known before running.
      let st ← get
      let srcPos : Option (Nat × Array Int) :=
        localViewPos[src]? <|>
        (match captured[src]? with
         | some (.result e i) => st.viewPos[(e, i)]?
         | _ => none) <|>
        (if localView.contains src || (match captured[src]? with
              | some (.result e i) => st.viewResults.contains (e, i) | _ => false) then none
         else sb.map fun b => (b, (List.range st.buffers[b]!.type.numel).toArray.map Int.ofNat))
      -- The source's logical shape, whatever its layout (a view of a view is strided).
      let srcShape := (memrefShape? (typeString (src.getType! ctx))).getD []
      let intOf (v : ValuePtr) : Option Int :=
        match captured[v]? <|> env[v]? with
        | some (.val x) => x.toInt?
        | _ => none
      if let some sp := srcPos then
        let bare := st.buffers[sp.1]!.type.unranked
        if let some vp := viewPositions ctx inner sp srcShape intOf bare then
          localViewPos := localViewPos.insert (.opResult ⟨inner, 0⟩) vp
        else if let some (idx, n) := viewOutOfBounds ctx inner sp srcShape intOf bare then
          throw s!"{what}: '{iname}' reaches {idx} outside its source ({n} elements)"
    else if iname == "memref.load" || iname == "memref.store" ||
        iname == "affine.load" || iname == "affine.store" then
      let m := (inner.getOperands! ctx)[if iname == "memref.load" || iname == "affine.load" then 0 else 1]!
      if localView.contains m then throw s!"{what}: '{iname}' through a view is not supported"
    inBody := inBody.insert inner
  return { captured, dataDeps, allocBufs, localBuf, localView, localViewPos }

/-- An op without `async` that is not otherwise an event (`memref.dealloc`, `linalg.*`,
`func.call`, ...): a blocking event whose body is the op itself, so the host issues nothing after
it until it finished (D45). Its results are available once it finished, as an `air.execute`'s. -/
def syncOpInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"'{opName ctx op}'{pathStr path}"
  let id := (← get).events.size
  let cap ← captureBody ctx what #[op] env id path
  let yields := (List.range (op.getNumResults! ctx)).toArray.map fun i => ValuePtr.opResult ⟨op, i⟩
  let ev : Event := { op := op, kind := .syncOp, operandEvents := #[], implicitDeps := [],
                      dataDeps := cap.dataDeps, body := #[op], yields := yields }
  let _ ← pushEvent ev { env := cap.captured, allocBufs := cap.allocBufs, path := path }
  let mut out := env
  for y in yields, i in [0:yields.size] do
    out := out.insert y (.result id (i + 1))
    if let some b := cap.localBuf[y]? then
      modify fun st => { st with resultBufs := st.resultBufs.insert (id, i + 1) b }
    if cap.localView.contains y then
      modify fun st => { st with viewResults := st.viewResults.insert (id, i + 1) }
    if let some vp := cap.localViewPos[y]? then
      modify fun st => { st with viewPos := st.viewPos.insert (id, i + 1) vp }
  return out

/-- The integer a host value is, if it is known. -/
def knownIntH? (h : HVal) : Option Int :=
  match h with
  | .val x => x.toInt?
  | _ => none

/-- `affine.apply`: evaluated when its operands are known, `undef` otherwise. The map's dims
come first among the operands, then its symbols. -/
def affineApply (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"affine.apply{pathStr path}"
  let some map := affineText ctx op "map" | throw s!"{what}: missing map"
  let ins ← (op.getOperands! ctx).toList.mapM fun v => liftE (lookupH env ctx v what)
  let res := ValuePtr.opResult ⟨op, 0⟩
  match ins.mapM knownIntH? with
  | none => return env.insert res (.val .undef)
  | some ns =>
    let nDims := Affine.numDims "affine_map" map
    match Affine.evalMap map (ns.take nDims) (ns.drop nDims) with
    | .ok [v] => return env.insert res (.val (intVal ctx res v))
    | .ok _ => throw s!"{what}: expected a map with one result"
    | .error e => throw s!"{what}: {e}"

/-- D59, D60: a control op some of whose `operands` are results of events. It becomes a decision
event, blocking, that reads those results. When every value is decided, returns `env` with those
operands known; otherwise `none`, and the rest of the instance is cut. -/
def controlEnv (ctx : IRContext OpCode) (op : OperationPtr) (operands : List ValuePtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Option (Std.HashMap ValuePtr HVal)) := do
  let mut reads : List (Nat × Nat) := []
  for v in operands do
    if let some (.result e i) := env[v]? then
      if !reads.contains (e, i) then reads := reads ++ [(e, i)]
  if reads.isEmpty then return some env
  let st ← get
  let keys : List ResultKey := reads.map fun (e, i) => (st.events[e]!.op, st.ctxs[e]!.path, i)
  let ev : Event := { op := op, kind := .decide, operandEvents := #[], implicitDeps := [],
                      dataDeps := (reads.map (·.1)).eraseDups, body := #[], yields := #[] }
  let id ← pushEvent ev { path := path }
  for r in reads, k in keys do
    modify fun st => { st with resultKeys := st.resultKeys.insert r k }
  match keys.mapM (st.decisions[·]?) with
  | some ns =>
    modify fun st => { st with decides := st.decides.push { event := id, reads, values := some ns } }
    let mut out := env
    for v in operands do
      if let some (.result e i) := env[v]? then
        out := out.insert v (.val (intVal ctx v (ns[reads.idxOf (e, i)]!)))
    return some out
  | none =>
    modify fun st => { st with decides := st.decides.push { event := id, reads, values := none },
                                cut := true }
    return none

/-- D62: a transfer's integer operands (offsets, sizes, strides) that events compute. With values
decided (`IState.decisions`), they replace the results, and the transfer records that it reads
them at its start (`IState.offsets`, event `first`); otherwise the results stay, and the transfer
is over-approximated (D23) until a later round proposes them. -/
def transferValues (ctx : IRContext OpCode) (first : Nat) (operands : List ValuePtr)
    (captured : Std.HashMap ValuePtr HVal) : IM (Std.HashMap ValuePtr HVal) := do
  let mut reads : List (Nat × Nat) := []
  for v in operands do
    if isMemRefType (v.getType! ctx) then continue
    if let some (.result e i) := captured[v]? then
      if !reads.contains (e, i) then reads := reads ++ [(e, i)]
  if reads.isEmpty then return captured
  let st ← get
  let keys : List ResultKey := reads.map fun (e, i) => (st.events[e]!.op, st.ctxs[e]!.path, i)
  for r in reads, k in keys do
    modify fun st => { st with resultKeys := st.resultKeys.insert r k }
  match keys.mapM (st.decisions[·]?) with
  | some ns =>
    modify fun st => { st with offsets := st.offsets.push { event := first, reads, values := some ns } }
    let mut out := captured
    for v in operands do
      if isMemRefType (v.getType! ctx) then continue
      if let some (.result e i) := captured[v]? then
        out := out.insert v (.val (intVal ctx v (ns[reads.idxOf (e, i)]!)))
    return out
  | none =>
    modify fun st => { st with offsets := st.offsets.push { event := first, reads, values := none } }
    return captured

/-- Which region of `scf.if`, `affine.if` or `scf.index_switch` runs (`none`: no region, as in
an `scf.if` without `else` whose condition is false). The choice must be known before running:
a branch on a runtime value is refused. -/
def chosenRegion (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (what : String) : IM (Option Nat) := do
  let name := opName ctx op
  let ins ← (op.getOperands! ctx).toList.mapM fun v => liftE (lookupH env ctx v what)
  let unknown := s!"{what}: the branch condition is not known before running (a branch on a runtime value is not supported)"
  if name == "scf.if" then
    let some c := ins.head? >>= knownIntH? | throw unknown
    return if c != 0 then some 0 else some 1
  else if name == "affine.if" then
    let some set := affineText ctx op "condition" | throw s!"{what}: missing condition"
    let some ns := ins.mapM knownIntH? | throw unknown
    let nDims := Affine.numDims "affine_set" set
    match Affine.evalSet set (ns.take nDims) (ns.drop nDims) with
    | .ok b => return if b then some 0 else some 1
    | .error e => throw s!"{what}: {e}"
  else
    -- scf.index_switch: region 0 is the default, region i + 1 the i-th case.
    let some a := ins.head? >>= knownIntH? | throw unknown
    let cases := (denseInts (findProp (unregProps ctx op) "cases")).getD #[]
    match cases.toList.findIdx? (· == a) with
    | some i => return some (i + 1)
    | none => return some 0

/-- The integer casts `evalArith` computes although VeIR does not register them. -/
def castOps : List String :=
  ["arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui", "arith.trunci"]

/-- D14: the position of a view's element 0 in its buffer, when its positions are known. -/
def viewBase (st : IState) (key : Nat × Nat) : Option Int :=
  st.viewPos[key]? >>= fun (_, ps) => ps[0]?

/-- D14: a side of a transfer on a view, as a side on the view's buffer: a whole view whose
positions are known stays as it is; an explicit pattern starts at the view's element 0
(`DmaSide.fromBase`). A view whose positions are not known before running is refused. -/
def viewSide (st : IState) (key : Nat × Nat) (side : DmaSide) (padded : Bool) (what : String) :
    Except String DmaSide := do
  let whole := side.offsets.isEmpty && side.sizes.isEmpty && side.strides.isEmpty
  if whole && !padded && st.viewPos.contains key then return side
  if side.sizes.isEmpty || side.strides.isEmpty then
    throw s!"{what}: a transfer on a view whose element positions are not known before running (its offsets are computed when running) is not supported (D14)"
  match viewBase st key with
  | some 0 => return side
  | some b =>
    if padded then throw s!"{what}: padding on a view at a nonzero position is not supported (D14)"
    return side.fromBase b
  | none =>
    throw s!"{what}: a pattern on a view whose element positions are not known before running (its offsets are computed when running) is not supported (D14)"

/-- Ops that are control flow or address arithmetic, not effects: never a synchronous op. -/
def notSyncOp (name : String) : Bool :=
  !["affine.load", "affine.store"].contains name &&
    ["scf.", "affine.", "air.", "cf."].any fun (p : String) => name.startsWith p

/-- `affine.load`/`affine.store`'s indices: its `map` applied to its index operands (dimensions,
then symbols), as upstream MLIR defines them. -/
def affineIndices (ctx : IRContext OpCode) (op : OperationPtr) (ns : List Int) :
    Except String (List Int) := do
  let some map := affineText ctx op "map" | throw "missing map"
  let nDims := Affine.numDims "affine_map" map
  Affine.evalMap map (ns.take nDims) (ns.drop nDims)

/-- `air.translate %src, %from, %to, %bases`: rank `%to`'s buffer of `%src`'s family; `%src` must
be rank `%from`'s (D49). The heap bases are a runtime detail and play no part. -/
def translateInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"air.translate{pathStr path}"
  let ops := op.getOperands! ctx
  if ops.size != 4 then throw s!"{what}: expected 4 operands"
  let src ← liftE (lookupH env ctx ops[0]! what)
  let fromR ← liftE (knownInt env ctx s!"{what} (from rank)" ops[1]!)
  let toR ← liftE (knownInt env ctx s!"{what} (to rank)" ops[2]!)
  let some b := staticBuf (← get) src | throw s!"{what}: the source does not name a buffer the model knows"
  let some (_, k) := (← get).symOf[b]?
    | throw s!"{what}: the source is not allocated with air.symmetric (D49)"
  if (k : Int) != fromR then
    throw s!"{what}: the source is rank {k}'s buffer, not rank {fromR}'s (undefined, D49)"
  let pb ← peerBuffer what b toR
  return env.insert (.opResult ⟨op, 0⟩) (.val (.buf pb))

/-- `air.custom`: a user op, an event like an `air.execute` whose body is the op itself. It reads
and writes each memref operand whole and its values are opaque (D22); with a result it is async
and waits for its dependencies, without one it is blocking (D49). -/
def customInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"air.custom{pathStr path}"
  let some seg := denseInts (findProp (unregProps ctx op) "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  let nDeps := (seg[0]?.getD 0).toNat
  let deps ← ((op.getOperands! ctx).extract 0 nDeps).toList.mapM fun v => liftE (tokOf env ctx what v)
  let id := (← get).events.size
  let cap ← captureBody ctx what #[op] env id path
  let blocking := op.getNumResults! ctx = 0
  let ev : Event := { op := op, kind := if blocking then .syncOp else .execute,
                      operandEvents := deps.toArray, implicitDeps := [], dataDeps := cap.dataDeps,
                      body := #[op], yields := #[] }
  let _ ← pushEvent ev { env := cap.captured, allocBufs := cap.allocBufs, path := path }
  if blocking then return env
  return env.insert (.opResult ⟨op, 0⟩) (.tok id)

/-- The hierarchy ops (layer 5). -/
def hierarchyOps : List String := ["air.launch", "air.segment", "air.herd", "air.rank"]

/-- Every point of an iteration space, outermost dimension first. -/
def iterationPoints (sizes : List Int) : List (List Int) :=
  sizes.foldr (init := [[]]) fun n acc =>
    (List.range n.toNat).flatMap fun (k : Nat) => acc.map fun rest => (k : Int) :: rest

/-- The integers of a `dense<...>` attribute with `n` elements: a list, or a splat. -/
def denseIntList (a : Option Attribute) (n : Nat) : Option (List Int) := do
  let txt := Attribute.toString (← a)
  let inner := ((txt.splitOn "dense<").getD 1 "").takeWhile (· != '>') |>.toString
  if inner.startsWith "[" then
    ((inner.drop 1).takeWhile (· != ']') |>.toString.splitOn ",").mapM fun t => t.trimAscii.toString.toInt?
  else
    let v ← inner.trimAscii.toString.toInt?
    pure (List.replicate n v)

/-- The ops nested in an op's regions, in program order. -/
partial def nestedOps (ctx : IRContext OpCode) (op : OperationPtr) : Array OperationPtr := Id.run do
  let mut out := #[]
  for r in [0:op.getNumRegions! ctx] do
    -- AIR's regions have one block.
    let some b := (op.getRegion! ctx r).getFirstBlock! ctx | continue
    for o in blockOps ctx b do
      out := out.push o
      out := out ++ nestedOps ctx o
  return out

mutual

/-- Walk a block's operations (without its terminator) as the host does. -/
partial def walkOps (ctx : IRContext OpCode) (ops : Array OperationPtr)
    (env₀ : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let mut env := env₀
  for op in ops do
    if (← get).cut then break
    let name := opName ctx op
    let what := s!"'{name}'{pathStr path}"
    if name == "air.execute" then
      env ← executeInstance ctx op env path
      continue
    if name == "air.wait_all" then
      liftE (checkAsyncEventOp ctx op what)
      let deps ← (op.getOperands! ctx).toList.mapM fun v => liftE (tokOf env ctx what v)
      let kind := if op.getNumResults! ctx = 0 then EventKind.waitAllBlocking else EventKind.waitAll
      let ev : Event := { op := op, kind := kind, operandEvents := deps.toArray, implicitDeps := [],
                          dataDeps := [], body := #[], yields := #[] }
      let id ← pushEvent ev { path := path }
      if op.getNumResults! ctx = 1 then env := env.insert (.opResult ⟨op, 0⟩) (.tok id)
      continue
    -- D90: a counting token bound to a buffer, and its acquires and releases.
    if name == "air.token.alloc" then
      let some m := (op.getOperands! ctx)[0]?
        | throw s!"{what}: expected the memref the token is bound to (D90)"
      let h ← liftE (lookupH env ctx m what)
      let some b := staticBuf (← get) h
        | throw s!"{what}: the memref does not name a buffer the model knows (D90)"
      let id := (← get).sems.size
      modify fun st => { st with sems := st.sems.push (b, (tokenAttr ctx op "init").getD 0) }
      env := env.insert (.opResult ⟨op, 0⟩) (.val (.opaque semTag (UInt64.ofNat id)))
      continue
    if name == "air.token.acquire" || name == "air.token.release" then
      let operands := op.getOperands! ctx
      let some s := operands.back? | throw s!"{what}: expected the token (D90)"
      let sem ← match ← liftE (lookupH env ctx s what) with
        | .val (.opaque t i) => if t == semTag then pure i.toNat else
            throw s!"{what}: the last operand is not an air.token.alloc token (D90)"
        | _ => throw s!"{what}: the last operand is not an air.token.alloc token (D90)"
      let deps ← operands.pop.toList.mapM fun v => liftE (tokOf env ctx what v)
      let amount := (tokenAttr ctx op "amount").getD 1
      if amount < 1 then throw s!"{what}: amount {amount} (D90: at least 1)"
      let blocking := op.getNumResults! ctx = 0
      let ev : Event := { op := op, kind := if blocking then .waitAllBlocking else .waitAll,
                          operandEvents := deps.toArray, implicitDeps := [], dataDeps := [],
                          body := #[], yields := #[] }
      let id ← pushEvent ev { path := path }
      modify fun st => { st with semUses := st.semUses.insert id (sem, name == "air.token.acquire", amount) }
      if !blocking then env := env.insert (.opResult ⟨op, 0⟩) (.tok id)
      continue
    match op.getOpType! ctx with
    | .arith _ =>
      -- On a value an event computes, arith runs when the host reaches it: a blocking event
      -- (D45). Otherwise it is evaluated now.
      let onResult ← (op.getOperands! ctx).toList.anyM fun v => do
        match env[v]? with
        | some (.result _ _) => pure true
        | _ => pure false
      if onResult then env ← syncOpInstance ctx op env path
      else env ← evalHostArith ctx op env
    | .func .return => pure ()
    | .builtin .unregistered =>
      if name == "air.dma_memcpy_nd" then env ← dmaInstance ctx op env path
      else if name == "air.channel.put" then env ← channelInstance ctx op env path true
      else if name == "air.channel.get" then env ← channelInstance ctx op env path false
      else if name == "air.channel.issue" then env ← issueInstance ctx op env path
      else if name == "memref.alloc" then
        let ty := (ValuePtr.opResult ⟨op, 0⟩).getType! ctx
        let dims ← allocDims ctx op (fun v => env[v]? >>= knownIntH?) s!"memref.alloc{pathStr path}"
        let b ← if hasAttrNamed ctx op "air.symmetric" then
            symmetricBuffer op s!"host alloc{pathStr path}" ty path
          else newBufferI s!"host alloc{pathStr path}" ty dims
        recordRefeed ctx op b s!"memref.alloc{pathStr path}"
        env := env.insert (.opResult ⟨op, 0⟩) (.val (.buf b))
      else if name == "memref.get_global" then
        -- Upstream memref.global: one buffer per global, holding its initial value.
        let some (.flatSymbolRefAttr r) := findProp (unregProps ctx op) "name"
          | throw s!"{what}: missing name"
        let gname := if r.value.startsWith "@" then (r.value.drop 1).toString else r.value
        let b ← match (← get).globals[gname]? with
          | some b => pure b
          | none =>
            let ty := (ValuePtr.opResult ⟨op, 0⟩).getType! ctx
            let b ← newBufferI s!"global @{gname}" ty
            let g? := (← get).moduleOps.find? fun g =>
              opName ctx g == "memref.global" &&
                (match findProp (unregProps ctx g) "sym_name" with
                 | some (.stringAttr n) => String.fromUTF8! n.value == gname
                 | _ => false)
            if let some g := g? then
              if let some init := findProp (unregProps ctx g) "initial_value" then
                let n := (← get).buffers[b]!.type.numel
                let w := (← get).buffers[b]!.type.bitwidth
                let vals := denseValues (Attribute.toString init) n w b
                modify fun st => { st with inits := st.inits.insert b vals }
            modify fun st => { st with globals := st.globals.insert gname b }
            pure b
        env := env.insert (.opResult ⟨op, 0⟩) (.val (.buf b))
      else if name == "scf.for" then env ← forLoop ctx op env path
      else if name == "affine.for" then env ← affineForLoop ctx op env path
      else if name == "scf.parallel" then env ← parallelLoop ctx op env path
      else if name == "scf.forall" then env ← forallLoop ctx op env path
      else if name == "affine.parallel" then env ← affineParallelLoop ctx op env path
      else if hierarchyOps.contains name then env ← hierarchyInstance ctx op env path
      else if name == "air.translate" then env ← translateInstance ctx op env path
      else if name == "air.custom" then env ← customInstance ctx op env path
      else if name == "affine.apply" then
        -- On a value an event computes, a blocking event (D45); otherwise evaluated now.
        let onResult ← (op.getOperands! ctx).toList.anyM fun v => do
          match env[v]? with
          | some (.result _ _) => pure true
          | _ => pure false
        if onResult then env ← syncOpInstance ctx op env path
        else env ← affineApply ctx op env path
      else if castOps.contains name then
        -- Integer casts VeIR does not register: host arithmetic like `.arith` above.
        let onResult ← (op.getOperands! ctx).toList.anyM fun v => do
          match env[v]? with
          | some (.result _ _) => pure true
          | _ => pure false
        if onResult then env ← syncOpInstance ctx op env path
        else env ← evalHostArith ctx op env
      else if name == "veir.opaque_constant" then
        -- A non-integer constant: an opaque value (D22).
        env := env.insert (.opResult ⟨op, 0⟩) (.val (opaqueOf (stableOpId ctx op) [] 0))
      else if name == "scf.if" || name == "affine.if" || name == "scf.index_switch" then
        env ← branchInstance ctx op env path
      else if name == "air.universe.alloc" then
        -- The pool `air.rank` instances are placed in: a resource, not modelled.
        env := env.insert (.opResult ⟨op, 0⟩) (.val .undef)
      else if notSyncOp name then
        if op.getNumRegions! ctx ≠ 0 then
          throw s!"{what}: '{name}' opens a nested region or scope, which is not supported"
        else throw s!"{what}: '{name}' is not supported in a function body"
      else if op.getNumRegions! ctx ≠ 0 && !name.startsWith "linalg." then
        throw s!"{what}: '{name}' opens a nested region or scope, which is not supported"
      else env ← syncOpInstance ctx op env path
    | .func .call => env ← syncOpInstance ctx op env path
    | _ =>
      if op.getNumRegions! ctx ≠ 0 then
        throw s!"{what}: '{name}' opens a nested region or scope, which is not supported"
      throw s!"{what}: '{name}' is not supported in a function body"
  return env

/-- An `air.execute` instance. -/
partial def executeInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"air.execute{pathStr path}"
  liftE (checkAsyncEventOp ctx op what)
  let deps ← (op.getOperands! ctx).toList.mapM fun v => liftE (tokOf env ctx what v)
  let b ← liftE (singleBlock ctx op what)
  let bops := blockOps ctx b
  let some term := bops.back? | throw s!"{what}: expected a terminator"
  if opName ctx term != "air.execute_terminator" then
    throw s!"{what}: expected the body to end in air.execute_terminator"
  -- D66: blocking `air.wait_all`s that begin the body (nothing before them touches memory) make
  -- the whole execute wait for their tokens: they are its dependencies. A token anywhere else in
  -- the body is refused (`captureBody`).
  let isWait (o : OperationPtr) : Bool := opName ctx o == "air.wait_all" && o.getNumResults! ctx == 0
  let nWaits := (bops.pop.toList.takeWhile isWait).length
  let waitDeps ← ((bops.pop.extract 0 nWaits).toList.flatMap fun o => (o.getOperands! ctx).toList).mapM
    fun v => liftE (tokOf env ctx what v)
  let deps := deps ++ waitDeps
  let body := bops.pop.extract nWaits bops.pop.size
  let id := (← get).events.size
  let cap ← captureBody ctx what (body ++ #[term]) env id path
  let captured := cap.captured
  let dataDeps := cap.dataDeps
  let allocBufs := cap.allocBufs
  let localBuf := cap.localBuf
  let localView := cap.localView
  let yields := term.getOperands! ctx
  let results := op.getResultTypes! ctx
  if yields.size + 1 ≠ results.size then
    throw s!"{what}: the terminator yields {yields.size} value(s), but the operation declares {results.size - 1}"
  for i in [0:yields.size] do
    if (term.getOperandTypes! ctx)[i]! != results[i + 1]! then
      throw s!"{what}: the terminator yields {(term.getOperandTypes! ctx)[i]!} as value #{i}, but the operation declares {results[i + 1]!}"
  let ev : Event := { op := op, kind := .execute, operandEvents := deps.toArray, implicitDeps := [],
                      dataDeps := dataDeps, body := body, yields := yields }
  let _ ← pushEvent ev { env := captured, allocBufs := allocBufs, path := path }
  -- D54: an `air.execute` around an `air.channel.issue` (as air-dma-to-channel emits it after
  -- air-dependency) is that issue: it runs in the core's program order, and its token follows it.
  if let some iss := body.find? (opName ctx · == "air.channel.issue") then
    if body.size != 1 then
      throw s!"{what}: an air.channel.issue with other ops in one air.execute is not supported"
    let (ideps, info) ← liftE (issueOperands ctx iss what)
    if !ideps.isEmpty then throw s!"{what}: an air.channel.issue with its own dependencies inside an air.execute"
    modify fun st => { st with issues := st.issues.insert id info }
  let mut out := env.insert (.opResult ⟨op, 0⟩) (.tok id)
  for y in yields, i in [0:yields.size] do
    out := out.insert (.opResult ⟨op, i + 1⟩) (.result id (i + 1))
    let yb := localBuf[y]? <|> (captured[y]? >>= staticBuf (← get))
    if let some yb := yb then
      modify fun st => { st with resultBufs := st.resultBufs.insert (id, i + 1) yb }
    if localView.contains y then
      modify fun st => { st with viewResults := st.viewResults.insert (id, i + 1) }
    if let some vp := cap.localViewPos[y]? then
      modify fun st => { st with viewPos := st.viewPos.insert (id, i + 1) vp }
  return out

/-- An `air.dma_memcpy_nd` instance. -/
partial def dmaInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"air.dma_memcpy_nd{pathStr path}"
  let props := unregProps ctx op
  let rankOf (n : String) : Option Int := match findProp props n with
    | some (.integerAttr i) => some i.value
    | _ => none
  let srcRank := rankOf "src_rank"
  let dstRank := rankOf "dst_rank"
  let info ← liftE (decodeDma ctx op)
  let nDeps := ((denseInts (findProp (unregProps ctx op) "operandSegmentSizes")).getD #[0])[0]!.toNat
  let operands := op.getOperands! ctx
  let deps ← (operands.extract 0 nDeps).toList.mapM fun v => liftE (tokOf env ctx what v)
  let mut captured : Std.HashMap ValuePtr HVal := {}
  let mut dataDeps : List Nat := []
  for v in operands.extract nDeps operands.size do
    let h ← liftE (lookupH env ctx v what)
    if let .tok _ := h then throw s!"{what}: a token used as a DMA operand"
    if let .result e _ := h then
      if !dataDeps.contains e then dataDeps := dataDeps ++ [e]
    captured := captured.insert v h
  captured ← transferValues ctx (← get).events.size (operands.extract nDeps operands.size).toList captured
  -- A cross-rank side addresses that rank's buffer of the family (D49).
  if (srcRank.isSome || dstRank.isSome) && info.src.memref == info.dst.memref && srcRank != dstRank then
    throw s!"{what}: one memref on both sides with different ranks is not supported"
  for (m, r?) in [(info.src.memref, srcRank), (info.dst.memref, dstRank)] do
    if let some r := r? then
      let _ ← rankIndexSpace what
      let some b := staticBuf (← get) captured[m]! | throw s!"{what}: the DMA's memref does not name a buffer the model knows"
      let pb ← peerBuffer what b r
      captured := captured.insert m (.val (.buf pb))
  let mut info := info
  for isDst in [true, false] do
    let side := if isDst then info.dst else info.src
    let m := side.memref
    let st ← get
    if let .result e i := captured[m]! then
      if st.viewResults.contains (e, i) then
        -- A whole view whose element positions are known, or a pattern from the view's element 0
        -- (D14, D14b).
        let side' ← liftE (viewSide st (e, i) side (!info.padBefore.isEmpty) what)
        info := if isDst then { info with dst := side' } else { info with src := side' }
    if (staticBuf st captured[m]!).isNone then
      throw s!"{what}: the DMA's memref does not name a buffer the model knows"
  let blocking := op.getNumResults! ctx = 0
  let ev : Event := { op := op, kind := if blocking then .dmaBlocking else .dma,
                      operandEvents := deps.toArray, implicitDeps := [], dataDeps := dataDeps,
                      body := #[], yields := #[] }
  let id ← pushEvent ev { env := captured, path := path }
  modify fun st => { st with dmas := st.dmas.insert id info }
  if !blocking then return env.insert (.opResult ⟨op, 0⟩) (.tok id)
  return env

/-- An `air.channel.put` or `air.channel.get` instance (layer 4). -/
partial def channelInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) (isPut : Bool) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"{opName ctx op}{pathStr path}"
  let props := unregProps ctx op
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  if seg.size != (if isPut then 7 else 6) then throw s!"{what}: unexpected operand segments"
  let operands := op.getOperands! ctx
  let mut groups : Array (Array ValuePtr) := #[]
  let mut start := 0
  for n in seg do
    groups := groups.push (operands.extract start (start + n.toNat))
    start := start + n.toNat
  let some (.flatSymbolRefAttr chanRef) := findProp props "chan_name"
    | throw s!"{what}: missing chan_name"
  -- The symbol is stored as written, with its `@`.
  let chan := if chanRef.value.startsWith "@" then (chanRef.value.drop 1).toString else chanRef.value
  if !(← get).chanDecls.contains chan then
    throw s!"{what}: no air.channel @{chan} is declared in the module"
  let deps ← groups[0]!.toList.mapM fun v => liftE (tokOf env ctx what v)
  let indices₀ ← groups[1]!.toList.mapM fun v => liftE (knownInt env ctx s!"{what} (channel index)" v)
  -- D50: on a channel whose every dimension has size 1, no indices name subchannel [0, ..., 0].
  let size := (← get).chanDecls[chan]!.size
  let indices := if indices₀.isEmpty && size.all (· == 1) then size.map fun _ => (0 : Int) else indices₀
  if !indices.isEmpty && indices.length != size.length then
    throw s!"{what}: {indices.length} index(es) on @{chan}, which has {size.length} dimension(s); what that names is not defined"
  -- D83: a put names a subchannel within `size`; a get, a destination within `broadcast_shape`
  -- (`size` without one). An index outside them names no subchannel.
  let bcast := (← get).chanDecls[chan]!.broadcast
  let bound := if isPut then size else bcast.getD size
  for i in indices, b in bound, d in [0:indices.length] do
    if i < 0 || i ≥ b then
      throw s!"{what}: index {i} in dimension {d} of @{chan} is outside its {if isPut then "size" else "destinations"} {bound} (D83)"
  let some memref := groups[2]!.toList.head? | throw s!"{what}: no memref"
  let pre := if isPut then "src" else "dst"
  let arr (name : String) : IM (Array Int) :=
    match denseInts (findProp props name) with
    | some a => pure a
    | none => throw s!"{what}: missing {name}"
  let offs ← liftE (decodeList (← arr s!"static_{pre}_offsets") groups[3]!)
  let szs ← liftE (decodeList (← arr s!"static_{pre}_sizes") groups[4]!)
  let strs ← liftE (decodeList (← arr s!"static_{pre}_strides") groups[5]!)
  let side : DmaSide :=
    ({ memref := memref, offsets := offs, sizes := szs, strides := strs } : DmaSide).padFront
      (numelOf ctx memref)
  let dest ← if isPut && seg[6]! > 0 then
      some <$> liftE (knownInt env ctx s!"{what} (dest)" groups[6]![0]!)
    else pure none
  let padBefore := (denseInts (findProp props "pad_before")).getD #[]
  let padAfter := (denseInts (findProp props "pad_after")).getD #[]
  if padBefore.size != padAfter.size then throw s!"{what}: pad_before and pad_after differ in rank"
  let mut captured : Std.HashMap ValuePtr HVal := {}
  let mut dataDeps : List Nat := []
  for v in #[memref] ++ groups[3]! ++ groups[4]! ++ groups[5]! do
    let h ← liftE (lookupH env ctx v what)
    if let .tok _ := h then throw s!"{what}: a token used as an operand"
    if let .result e _ := h then
      if !dataDeps.contains e then dataDeps := dataDeps ++ [e]
    captured := captured.insert v h
  captured ← transferValues ctx (← get).events.size (#[memref] ++ groups[3]! ++ groups[4]! ++ groups[5]!).toList captured
  let st ← get
  let mut side := side
  if let .result e i := captured[memref]! then
    if st.viewResults.contains (e, i) then
      -- A whole view whose element positions are known, or a pattern from the view's element 0
      -- (D14, D14b).
      side ← liftE (viewSide st (e, i) side (!padBefore.isEmpty) what)
  if (staticBuf st captured[memref]!).isNone then
    throw s!"{what}: the memref does not name a buffer the model knows"
  let blocking := op.getNumResults! ctx = 0
  let kind : EventKind :=
    if isPut then (if blocking then .putBlocking else .put)
    else (if blocking then .getBlocking else .get)
  -- D54: a transfer an `air.channel.issue` starts; D58: `air.device_issue_count = N` makes it N
  -- transfers, the k-th started by the k-th issue, and its token waits for all N.
  let attrOf (n : String) : Option Int :=
    match (((op.getAttributes! ctx).entries.find? (·.1 == n.toUTF8)).map (·.2) : Option Attribute) with
    | some (.integerAttr i) => some i.value
    | _ => none
  let hostChainId := (attrOf "air.host_chain").map Int.toNat
  if hostChainId.isSome && (attrOf "air.device_issue").isSome then
    throw s!"{what}: air.host_chain and air.device_issue on one op (D89)"
  let issueId := ((attrOf "air.device_issue").map Int.toNat) <|> hostChainId
  -- D85: a count of 0 is as many transfers as issues of its id run in its launch instance,
  -- counted by a first instantiation (`instantiate`); until then, one.
  -- D89: each run of a host chain's op is one transfer.
  let count₀ := if hostChainId.isSome then 1 else ((attrOf "air.device_issue_count").getD 1).toNat
  let count ← if count₀ != 0 then pure count₀ else do
    modify fun st => { st with uncounted := true }
    let st ← get
    pure (st.issueCounts.getD (issueId.getD 0, st.launchInst) (if st.issueCounted then 0 else 1))
  let info : ChanInfo := { chan := chan, isPut := isPut, indices := indices, side := side,
                           padBefore := padBefore, padAfter := padAfter, dest := dest, issueId,
                           hostChain := hostChainId.isSome }
  -- D61: `air.refeed_count = N` on a put is N sends of its pattern, in order, as the loop
  -- air-annotate-refeed collapsed. The count is the put's own, else its channel's, or the one on
  -- the `memref.alloc` of the buffer it sends (an L2 producer).
  -- D87: on an L2 get, its own count is N receives of its pattern into the same place, in order,
  -- as the loop air-opt-memtile-dma-bds folded (the memtile's descriptor repeats for them); its
  -- channel's count does not apply to it. A count on any other get is refused: the lowering does
  -- not count it.
  let refeed ← if !isPut then
      match attrOf "air.refeed_count" with
      | some n =>
        if n < 1 then throw s!"{what}: air.refeed_count = {n} (D87: it must be at least 1)"
        let bufs := (← get).buffers
        let l2 := match staticBuf st captured[memref]! with
          | some b => bufs[b]!.type.space == 1
          | none => false
        if !l2 then
          throw s!"{what}: air.refeed_count on a get into a buffer outside L2 (D87: only an L2 get counts the rounds it receives)"
        pure n.toNat
      | none => pure 1
    else do
    let own ← match attrOf "air.refeed_count" with
      | some n => if n < 1 then throw s!"{what}: air.refeed_count = {n} (D61: it must be at least 1)"
                  else pure (some n.toNat)
      | none => pure ((← get).chanDecls[chan]? >>= (·.refeed))
    let some b := staticBuf st captured[memref]! | pure (own.getD 1)
    let some onBuf := (← get).refeedBufs[b]? | pure (own.getD 1)
    if let some other := (← get).refeedPut[b]? then
      if other != op then
        throw s!"{what}: {(← get).buffers[b]!.name} carries air.refeed_count = {onBuf} and is sent by more than one put; the count is their sum, and each put's share is unknown (D61)"
    modify fun st => { st with refeedPut := st.refeedPut.insert b op }
    if let some n := own then
      if n != onBuf then
        throw s!"{what}: air.refeed_count {n} on the put differs from {onBuf} on the buffer it sends (D61)"
    pure onBuf
  if refeed > 1 && count > 1 then
    throw s!"{what}: air.refeed_count and air.device_issue_count on one {if isPut then "put" else "get"} are not supported (D61, D87)"
  if refeed > 1 then
    -- N transfers, each of the op's own kind (sync stays buffered, D51), each after the one before.
    let mut ids : Array Nat := #[]
    for _ in [0:refeed] do
      let ev : Event := { op := op, kind := kind, operandEvents := deps.toArray ++ ids.back?.toArray,
                          implicitDeps := [], dataDeps := dataDeps, body := #[], yields := #[] }
      let id ← pushEvent ev { env := captured, path := path }
      modify fun st => { st with chans := st.chans.insert id info }
      ids := ids.push id
    if blocking then return env
    let join : Event := { op := op, kind := .waitAll, operandEvents := ids, implicitDeps := [],
                          dataDeps := [], body := #[], yields := #[] }
    let id ← pushEvent join { path := path }
    return env.insert (.opResult ⟨op, 0⟩) (.tok id)
  if count == 1 then
    let ev : Event := { op := op, kind := kind, operandEvents := deps.toArray, implicitDeps := [],
                        dataDeps := dataDeps, body := #[], yields := #[] }
    let id ← pushEvent ev { env := captured, path := path }
    modify fun st => { st with chans := st.chans.insert id info }
    if !blocking then return env.insert (.opResult ⟨op, 0⟩) (.tok id)
    return env
  -- The N transfers come from one op in a loop: in order, each after the one before.
  let mut ids : Array Nat := #[]
  for _ in [0:count] do
    let ev : Event := { op := op, kind := if isPut then .put else .get,
                        operandEvents := deps.toArray ++ ids.back?.toArray,
                        implicitDeps := [], dataDeps := dataDeps, body := #[], yields := #[] }
    let id ← pushEvent ev { env := captured, path := path }
    modify fun st => { st with chans := st.chans.insert id info }
    ids := ids.push id
  let join : Event := { op := op, kind := if blocking then .waitAllBlocking else .waitAll,
                        operandEvents := ids, implicitDeps := [], dataDeps := [], body := #[], yields := #[] }
  let id ← pushEvent join { path := path }
  if !blocking then return env.insert (.opResult ⟨op, 0⟩) (.tok id)
  return env

/-- An `air.channel.issue`'s operands: its dependencies, and what it starts (D54). -/
partial def issueOperands (ctx : IRContext OpCode) (op : OperationPtr) (what : String) :
    Except String (Array ValuePtr × IssueInfo) := do
  let props := unregProps ctx op
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  -- (dependencies, indices, offset, length, and since a host chain counts its runs, count)
  if seg.size != 4 && seg.size != 5 then throw s!"{what}: unexpected operand segments"
  let operands := op.getOperands! ctx
  let mut groups : Array (Array ValuePtr) := #[]
  let mut start := 0
  for n in seg do
    groups := groups.push (operands.extract start (start + n.toNat))
    start := start + n.toNat
  let some (.flatSymbolRefAttr chanRef) := findProp props "chan_name" | throw s!"{what}: missing chan_name"
  let chan := if chanRef.value.startsWith "@" then (chanRef.value.drop 1).toString else chanRef.value
  let some (.integerAttr iid) := findProp props "issue_id" | throw s!"{what}: missing issue_id"
  let hostChain := (op.getAttributes! ctx).entries.any (·.1 == "air.host_chain".toUTF8)
  return (groups[0]!, { chan, issueId := iid.value.toNat, offset := groups[2]![0]?, length := groups[3]![0]?,
                        hostChain, count := (groups[4]?.getD #[])[0]? })

/-- `air.channel.issue` (D54): an event that starts the transfer of the channel op tagged with its
`issue_id`. Its offset or length is read when it runs. -/
partial def issueInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"air.channel.issue{pathStr path}"
  let props := unregProps ctx op
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  -- (dependencies, indices, offset, length, and since a host chain counts its runs, count)
  if seg.size != 4 && seg.size != 5 then throw s!"{what}: unexpected operand segments"
  let operands := op.getOperands! ctx
  let mut groups : Array (Array ValuePtr) := #[]
  let mut start := 0
  for n in seg do
    groups := groups.push (operands.extract start (start + n.toNat))
    start := start + n.toNat
  let some (.flatSymbolRefAttr chanRef) := findProp props "chan_name" | throw s!"{what}: missing chan_name"
  let chan := if chanRef.value.startsWith "@" then (chanRef.value.drop 1).toString else chanRef.value
  let some (.integerAttr iid) := findProp props "issue_id" | throw s!"{what}: missing issue_id"
  let deps ← groups[0]!.toList.mapM fun v => liftE (tokOf env ctx what v)
  let offset := groups[2]![0]?
  let length := groups[3]![0]?
  -- a host chain's runs per dispatch: read when the issue runs, as its length is
  let count := (groups[4]?.getD #[])[0]?
  let mut captured : Std.HashMap ValuePtr HVal := {}
  let mut dataDeps : List Nat := []
  for v in (offset.toList ++ length.toList ++ count.toList) do
    let h ← liftE (lookupH env ctx v what)
    if let .tok _ := h then throw s!"{what}: a token used as an offset or length"
    if let .result e _ := h then
      if !dataDeps.contains e then dataDeps := dataDeps ++ [e]
    captured := captured.insert v h
  let blocking := op.getNumResults! ctx = 0
  let ev : Event := { op := op, kind := if blocking then .issueBlocking else .issue,
                      operandEvents := deps.toArray, implicitDeps := [], dataDeps := dataDeps,
                      body := #[], yields := #[] }
  let id ← pushEvent ev { env := captured, path := path }
  let hostChain := (op.getAttributes! ctx).entries.any (·.1 == "air.host_chain".toUTF8)
  let info : IssueInfo := { chan := chan, issueId := iid.value.toNat, offset := offset, length := length,
                            hostChain, count }
  modify fun st => { st with issues := st.issues.insert id info }
  if !blocking then return env.insert (.opResult ⟨op, 0⟩) (.tok id)
  return env

/-- An `air.launch`, `air.segment`, `air.herd` or `air.rank` (layer 5, D37-D43): a start event
carrying its dependencies, then the body once per point of its iteration space, then an end event
that waits for every event inside (its token). Inside an instance:
- every event waits for the start event, and a blocking op blocks only that instance (D39);
- each `memref.alloc` makes a new buffer, so allocations are private to the instance (D40);
- kernel operands are the outer values themselves: memrefs by reference, tokens as the outer
  events (D40, D42). The body is isolated from above, so nothing else is visible. -/
partial def hierarchyInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let name := opName ctx op
  let what := s!"'{name}'{pathStr path}"
  let props := unregProps ctx op
  if (findProp props "affinity").isSome || (findProp props "concurrency").isSome then
    throw s!"{what}: affinity/concurrency token lists are not implemented in AIR (D44)"
  let isRank := name == "air.rank"
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  if seg.size != (if isRank then 4 else 3) then throw s!"{what}: unexpected operand segments"
  let nDeps := seg[0]!.toNat
  let nUni := if isRank then seg[1]!.toNat else 0
  let nSizes := seg[if isRank then 2 else 1]!.toNat
  let operands := op.getOperands! ctx
  let deps ← (operands.extract 0 nDeps).toList.mapM fun v => liftE (tokOf env ctx what v)
  let sizes ← (operands.extract (nDeps + nUni) (nDeps + nUni + nSizes)).toList.mapM fun v =>
    liftE (knownInt env ctx s!"{what} (size)" v)
  let kernel ← (operands.extract (nDeps + nUni + nSizes) operands.size).toList.mapM fun v =>
    liftE (lookupH env ctx v what)
  let block ← liftE (singleBlock ctx op what)
  let args := block.getArguments! ctx
  if args.size != 2 * nSizes + kernel.length then
    throw s!"{what}: expected {2 * nSizes + kernel.length} block arguments, found {args.size}"
  let ops := blockOps ctx block
  let some term := ops.back? | throw s!"{what}: expected a terminator"
  if !(opName ctx term).endsWith "_terminator" then throw s!"{what}: expected a terminator"
  let startEv : Event := { op := op, kind := .scopeStart, operandEvents := deps.toArray,
                           implicitDeps := [], dataDeps := [], body := #[], yields := #[] }
  let start ← pushEvent startEv { path := path }
  let outer ← get
  let mut inner : Array Nat := #[start]
  for pt in iterationPoints sizes do
    modify fun st => { st with
      blocking := [start],
      thread := outer.thread ++ [(false, start, pt)],
      cut := false,
      launchInst := if name == "air.launch" then some (start, pt) else st.launchInst,
      segInst := if name == "air.segment" then some (start, pt) else st.segInst,
      rankInst := if isRank then some (start, path.length, pt, sizes) else st.rankInst }
    let first := (← get).events.size
    let mut env' : Std.HashMap ValuePtr HVal := {}
    for a in args.toList.take nSizes, i in pt do
      env' := env'.insert a (.val (intVal ctx a i))
    for a in (args.toList.drop nSizes).take nSizes, n in sizes do
      env' := env'.insert a (.val (intVal ctx a n))
    -- Kernel operands are passed by reference (D40): an L1 buffer allocated outside a herd is
    -- one buffer its cores share, never a copy per core (D46).
    for a in args.toList.drop (2 * nSizes), h in kernel do
      env' := env'.insert a h
    let _ ← walkOps ctx ops.pop env' (path ++ pt)
    inner := inner ++ (List.range' first ((← get).events.size - first)).toArray
  modify fun st => { st with blocking := outer.blocking, launchInst := outer.launchInst,
                              segInst := outer.segInst, thread := outer.thread,
                              rankInst := outer.rankInst, cut := outer.cut }
  let blocking := op.getNumResults! ctx = 0
  let endEv : Event := { op := op, kind := if blocking then .scopeEndBlocking else .scopeEnd,
                         operandEvents := inner, implicitDeps := [], dataDeps := [],
                         body := #[], yields := #[] }
  let fin ← pushEvent endEv { path := path }
  if !blocking then return env.insert (.opResult ⟨op, 0⟩) (.tok fin)
  return env

/-- `scf.if`, `affine.if`, `scf.index_switch`: the host runs the region the (known) condition
selects, as upstream MLIR does; its results are what that region yields. -/
partial def branchInstance (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"'{opName ctx op}'{pathStr path}"
  let some cenv ← controlEnv ctx op (op.getOperands! ctx).toList env path | return env
  let some r ← chosenRegion ctx op cenv what | return env
  let rs := (← get).taken.getD op []
  let rs := if rs.contains r then rs else (rs ++ [r]).mergeSort
  modify fun st => { st with taken := st.taken.insert op rs }
  if r ≥ op.getNumRegions! ctx then
    if op.getNumResults! ctx = 0 then return env
    throw s!"{what}: the chosen region does not exist"
  let some block := (op.getRegion! ctx r).getFirstBlock! ctx
    | if op.getNumResults! ctx = 0 then return env else throw s!"{what}: the chosen region is empty"
  let ops := blockOps ctx block
  let some term := ops.back? | throw s!"{what}: expected a terminator"
  let inner ← walkOps ctx ops.pop env path
  if (← get).cut then return env
  let ys ← (term.getOperands! ctx).toList.mapM fun v => liftE (lookupH inner ctx v what)
  let mut out := env
  for i in [0:op.getNumResults! ctx], h in ys do
    out := out.insert (.opResult ⟨op, i⟩) h
  return out

/-- The iterations of a counted loop, in order: `lb`, `lb + step`, ... below `ub`, each running
the body with the induction variable and the values the previous iteration yielded (D26). -/
partial def forIterations (ctx : IRContext OpCode) (op : OperationPtr) (what yieldName : String)
    (lb : Int) (ub : Option Int) (step : Int) (inits : Array ValuePtr) (env : Std.HashMap ValuePtr HVal)
    (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  if step ≤ 0 then throw s!"{what}: a step of {step} is not supported"
  let block ← liftE (singleBlock ctx op what)
  let args := block.getArguments! ctx
  let ops := blockOps ctx block
  let some term := ops.back? | throw s!"{what}: expected a terminator"
  if opName ctx term != yieldName then throw s!"{what}: expected the body to end in {yieldName}"
  let mut iter ← inits.toList.mapM fun v => liftE (lookupH env ctx v what)
  modify fun st => { st with loops := st.loops + 1 }
  let (trips, sym) ← sampleTrips (op, maskPath path (← get).symPos, 0) true
    (ub.map fun ub => if ub > lb then ((ub - lb + step - 1) / step).toNat else 0)
  let outer := ((← get).frames, (← get).symPos)
  for k in [0:trips] do
    if let some id := sym then
      modify fun st => { st with frames := outer.1 ++ [(id, k)], symPos := outer.2 ++ [path.length] }
    let iv := lb + k * step
    let mut env' := env.insert args[0]! (.val (intVal ctx args[0]! iv))
    for a in args.toList.drop 1, h in iter do
      env' := env'.insert a h
    env' ← walkOps ctx ops.pop env' (path ++ [iv])
    modify fun st => { st with frames := outer.1, symPos := outer.2 }
    if (← get).cut then return env
    iter ← (term.getOperands! ctx).toList.mapM fun v => liftE (lookupH env' ctx v what)
  let mut out := env
  for i in [0:op.getNumResults! ctx], h in iter do
    out := out.insert (.opResult ⟨op, i⟩) h
  return out

/-- `scf.for`: iterations in order; only the tokens `iter_args` carry order them (D26). -/
partial def forLoop (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"scf.for{pathStr path}"
  let operands := op.getOperands! ctx
  if operands.size < 3 then throw s!"{what}: expected bounds and a step"
  let some cenv ← controlEnv ctx op (operands.extract 0 3).toList env path | return env
  let lb ← liftE (knownInt cenv ctx what operands[0]!)
  -- Sampling: an unknown upper bound makes the loop symbolic.
  let ub ← if (← get).sampleN.isSome then pure (knownInt cenv ctx what operands[1]!).toOption
    else some <$> liftE (knownInt cenv ctx what operands[1]!)
  let step ← liftE (knownInt cenv ctx what operands[2]!)
  forIterations ctx op what "scf.yield" lb ub step (operands.extract 3 operands.size) env path

/-- `affine.for`, as upstream MLIR defines it: the lower bound is the largest result of
`lowerBoundMap`, the upper bound the smallest result of `upperBoundMap`, both applied to their
operands (dimensions, then symbols); `step` is a positive constant. Then as `scf.for` (D26). -/
partial def affineForLoop (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"affine.for{pathStr path}"
  let props := unregProps ctx op
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  if seg.size != 3 then throw s!"{what}: expected 3 operand segments"
  let operands := op.getOperands! ctx
  let nl := seg[0]!.toNat
  let nu := seg[1]!.toNat
  let lbOps := operands.extract 0 nl
  let ubOps := operands.extract nl (nl + nu)
  let some cenv ← controlEnv ctx op (lbOps ++ ubOps).toList env path | return env
  let bound (key : String) (ops : Array ValuePtr) (pick : List Int → Option Int) : IM Int := do
    let some map := affineText ctx op key | throw s!"{what}: missing {key}"
    let ns ← ops.toList.mapM fun v => liftE (knownInt cenv ctx what v)
    let nDims := Affine.numDims "affine_map" map
    match Affine.evalMap map (ns.take nDims) (ns.drop nDims) with
    | .ok rs => match pick rs with
      | some b => pure b
      | none => throw s!"{what}: {key} has no result"
    | .error e => throw s!"{what}: {key}: {e}"
  let lb ← bound "lowerBoundMap" lbOps fun rs => rs.foldl (fun m r => some (match m with | some x => max x r | none => r)) none
  let ub ← bound "upperBoundMap" ubOps fun rs => rs.foldl (fun m r => some (match m with | some x => min x r | none => r)) none
  let step ← match findProp props "step" with
    | some (.integerAttr i) => pure i.value
    | some (.indexAttr i) => pure i.value.toInt
    | _ => throw s!"{what}: missing step"
  forIterations ctx op what "affine.yield" lb (some ub) step (operands.extract (nl + nu) operands.size) env path

/-- The iterations of a parallel loop (D27): every point of the iteration space, outermost
dimension first, with no order between them. A blocking op inside an iteration orders only the
rest of that iteration; once the loop is done, the host waits for every iteration's blocking ops.
Returns the values `yields` take in each iteration, or `none` when the instance is cut (D59). -/
partial def parallelIterations (ctx : IRContext OpCode) (op : OperationPtr) (what : String)
    (yields : Array ValuePtr) (lbs : List Int) (ubs : List (Option Int)) (steps : List Int)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Option (List (List HVal))) := do
  if steps.any (· ≤ 0) then throw s!"{what}: a non-positive step is not supported"
  let block ← liftE (singleBlock ctx op what)
  let args := block.getArguments! ctx
  let ops := blockOps ctx block
  modify fun st => { st with loops := st.loops + 1 }
  -- Per dimension: its lower bound, step, trip count and symbolic number (sampling).
  let mut dims : List (Int × Int × Nat × Option Nat) := []
  for lb in lbs, ub in ubs, st in steps, d in [0:lbs.length] do
    let (t, sym) ← sampleTrips (op, maskPath path (← get).symPos, d) false
      (ub.map fun ub => if ub > lb then ((ub - lb + st - 1) / st).toNat else 0)
    dims := dims ++ [(lb, st, t, sym)]
  let points : List (List (Int × Nat)) :=
    dims.foldr (init := [[]]) fun (lb, st, t, _) acc =>
      (List.range t).flatMap fun (k : Nat) => acc.map fun rest => (lb + (k : Int) * st, k) :: rest
  let outer := (← get).blocking
  let outerT := (← get).thread
  let loopNo := (← get).loops
  let outerF := ((← get).frames, (← get).symPos)
  let mut after : List Nat := []
  let mut out : List (List HVal) := []
  let mut iterFrames : List (List (Nat × Nat) × List Nat) := []
  for pt in points do
    let fr := (dims.zip pt).filterMap fun ((_, _, _, sym), (_, k)) => sym.map (·, k)
    let pos := dims.zipIdx.filterMap fun ((_, _, _, sym), d) => sym.map fun _ => path.length + d
    iterFrames := iterFrames ++ [(outerF.1 ++ fr, outerF.2 ++ pos)]
    modify fun st => { st with blocking := outer, frames := outerF.1 ++ fr, symPos := outerF.2 ++ pos,
                               thread := outerT ++ [(true, loopNo, pt.map (·.1))] }
    let mut env' := env
    for a in args, iv in pt do
      env' := env'.insert a (.val (intVal ctx a iv.1))
    env' ← walkOps ctx ops.pop env' (path ++ pt.map (·.1))
    modify fun st => { st with frames := outerF.1, symPos := outerF.2, thread := outerT }
    if (← get).cut then return none
    for b in (← get).blocking do
      if !after.contains b then after := after ++ [b]
    out := out ++ [← yields.toList.mapM fun v => liftE (lookupH env' ctx v what)]
  modify fun st => { st with blocking := if points.isEmpty then outer else after, iterFrames }
  return some out

/-- `scf.parallel`: every iteration concurrent; the result is the reduction of the iterations'
values, folded in iteration order (D27). -/
partial def parallelLoop (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"scf.parallel{pathStr path}"
  let some seg := denseInts (findProp (unregProps ctx op) "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  if seg.size != 4 then throw s!"{what}: expected 4 operand segments"
  let n := seg[0]!.toNat
  let operands := op.getOperands! ctx
  let some cenv ← controlEnv ctx op (operands.extract 0 (3 * n)).toList env path | return env
  let ints (start : Nat) : IM (List Int) :=
    (operands.extract start (start + n)).toList.mapM fun v => liftE (knownInt cenv ctx what v)
  let lbs ← ints 0
  -- Sampling: an unknown upper bound makes the dimension symbolic.
  let ubs ← if (← get).sampleN.isSome then
      pure ((operands.extract n (2 * n)).toList.map fun v => (knownInt cenv ctx what v).toOption)
    else (← ints n).mapM fun x => pure (some x)
  let steps ← ints (2 * n)
  if steps.any (· ≤ 0) then throw s!"{what}: a non-positive step is not supported"
  let inits ← (operands.extract (3 * n) operands.size).toList.mapM fun v =>
    liftE (lookupH env ctx v what)
  let block ← liftE (singleBlock ctx op what)
  let ops := blockOps ctx block
  let some term := ops.back? | throw s!"{what}: expected a terminator"
  if opName ctx term != "scf.reduce" then throw s!"{what}: expected the body to end in scf.reduce"
  let some reduced ← parallelIterations ctx op what (term.getOperands! ctx) lbs ubs steps env path
    | return env
  -- Fold each reduction region over the iterations' values, each in its iteration's frame (when
  -- sampling, a step of the fold belongs to its iteration, not to what follows the loop).
  let iterFrames := (← get).iterFrames
  let outerF := ((← get).frames, (← get).symPos)
  let mut acc := inits
  for vs in reduced, k in [0:reduced.length] do
    if let some (fr, pos) := iterFrames[k]? then
      modify fun st => { st with frames := fr, symPos := pos }
    let mut next := []
    for j in [0:acc.length], a in acc, r in vs do
      let rb ← liftE (singleBlock ctx term s!"{what} reduction")
      let rb := if j = 0 then rb else
        match (term.getRegion! ctx j).getFirstBlock! ctx with | some b => b | none => rb
      let rargs := rb.getArguments! ctx
      let rops := blockOps ctx rb
      let some rterm := rops.back? | throw s!"{what}: expected scf.reduce.return"
      let mut renv := env.insert rargs[0]! a
      renv := renv.insert rargs[1]! r
      renv ← walkOps ctx rops.pop renv path
      next := next ++ [← liftE (lookupH renv ctx (rterm.getOperands! ctx)[0]! what)]
    acc := next
    modify fun st => { st with frames := outerF.1, symPos := outerF.2 }
  let mut out := env
  for i in [0:op.getNumResults! ctx], h in acc do
    out := out.insert (.opResult ⟨op, i⟩) h
  return out

/-- `scf.forall` without `shared_outs`: as `scf.parallel` (D27), over its static and dynamic
bounds. The `mapping` attribute does not change the meaning. -/
partial def forallLoop (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"scf.forall{pathStr path}"
  let props := unregProps ctx op
  let some seg := denseInts (findProp props "operandSegmentSizes")
    | throw s!"{what}: missing operandSegmentSizes"
  if seg.size != 4 then throw s!"{what}: expected 4 operand segments"
  if seg[3]! != 0 then throw s!"{what}: shared_outs (tensors) are not supported"
  let operands := op.getOperands! ctx
  let nl := seg[0]!.toNat
  let nu := seg[1]!.toNat
  let ns := seg[2]!.toNat
  let some cenv ← controlEnv ctx op (operands.extract 0 (nl + nu + ns)).toList env path | return env
  let side (key : String) (dyn : Array ValuePtr) : IM (List Int) := do
    let some stat := denseInts (findProp props key) | throw s!"{what}: missing {key}"
    let entries ← liftE (decodeList stat dyn)
    entries.toList.mapM fun
      | .inl n => pure n
      | .inr v => liftE (knownInt cenv ctx what v)
  let lbs ← side "staticLowerBound" (operands.extract 0 nl)
  let ubs ← side "staticUpperBound" (operands.extract nl (nl + nu))
  let steps ← side "staticStep" (operands.extract (nl + nu) (nl + nu + ns))
  let block ← liftE (singleBlock ctx op what)
  let some term := (blockOps ctx block).back? | throw s!"{what}: expected a terminator"
  if opName ctx term != "scf.forall.in_parallel" then
    throw s!"{what}: expected the body to end in scf.forall.in_parallel"
  let some _ ← parallelIterations ctx op what #[] lbs (ubs.map some) steps env path | return env
  return env

/-- `affine.parallel` without reductions, as upstream MLIR defines it: dimension i's lower bound
is the largest of its group of `lowerBoundsMap` results, its upper bound the smallest of its group
of `upperBoundsMap` results; then as `scf.parallel` (D27). -/
partial def affineParallelLoop (ctx : IRContext OpCode) (op : OperationPtr)
    (env : Std.HashMap ValuePtr HVal) (path : List Int) : IM (Std.HashMap ValuePtr HVal) := do
  let what := s!"affine.parallel{pathStr path}"
  let props := unregProps ctx op
  if op.getNumResults! ctx != 0 then throw s!"{what}: reductions are not supported"
  let steps ← match findProp props "steps" with
    | some (.arrayAttr arr) => arr.value.toList.mapM fun
        | .integerAttr i => pure i.value
        | _ => throw s!"{what}: a step is not an integer"
    | _ => throw s!"{what}: missing steps"
  let n := steps.length
  let operands := op.getOperands! ctx
  let some cenv ← controlEnv ctx op operands.toList env path | return env
  let some lMap := affineText ctx op "lowerBoundsMap" | throw s!"{what}: missing lowerBoundsMap"
  let some uMap := affineText ctx op "upperBoundsMap" | throw s!"{what}: missing upperBoundsMap"
  let nl := Affine.numDims "affine_map" lMap + Affine.numSyms "affine_map" lMap
  let ins ← operands.toList.mapM fun v => liftE (knownInt cenv ctx what v)
  let eval (map : String) (vs : List Int) : IM (List Int) := do
    let nDims := Affine.numDims "affine_map" map
    match Affine.evalMap map (vs.take nDims) (vs.drop nDims) with
    | .ok rs => pure rs
    | .error e => throw s!"{what}: {e}"
  let lrs ← eval lMap (ins.take nl)
  let urs ← eval uMap (ins.drop nl)
  let some lg := denseIntList (findProp props "lowerBoundsGroups") n
    | throw s!"{what}: missing lowerBoundsGroups"
  let some ug := denseIntList (findProp props "upperBoundsGroups") n
    | throw s!"{what}: missing upperBoundsGroups"
  let groups (rs : List Int) (gs : List Int) (pick : Int → Int → Int) : IM (List Int) := do
    let mut out := []
    let mut rest := rs
    for g in gs do
      let k := g.toNat
      let some first := rest.head? | throw s!"{what}: a bound group has no result"
      out := out ++ [(rest.take k).foldl pick first]
      rest := rest.drop k
    pure out
  let lbs ← groups lrs lg max
  let ubs ← groups urs ug min
  let block ← liftE (singleBlock ctx op what)
  let some term := (blockOps ctx block).back? | throw s!"{what}: expected a terminator"
  if opName ctx term != "affine.yield" then throw s!"{what}: expected the body to end in affine.yield"
  let some _ ← parallelIterations ctx op what #[] lbs (ubs.map some) steps env path | return env
  return env

end

/-- D68: the shape a dynamic memref argument is cast to (`memref.cast` to a static type), or copied
to or from (`memref.copy` with a static memref: upstream, both sides have one shape), directly or
through the `args` of launch, segment and herd; all of them must agree. -/
partial def castShapeOf (ctx : IRContext OpCode) (ops : Array OperationPtr) (a : ValuePtr) :
    Except String (Option (List Nat)) := do
  -- The values carrying `a`: itself and the block arguments of the hierarchy ops it is passed to.
  let mut carry : Std.HashSet ValuePtr := ({} : Std.HashSet ValuePtr).insert a
  for _ in [0:ops.size + 1] do
    let before := carry.size
    for op in ops do
      let name := opName ctx op
      if !hierarchyOps.contains name then continue
      let some seg := denseInts (findProp (unregProps ctx op) "operandSegmentSizes") | continue
      let isRank := name == "air.rank"
      let nDeps := seg[0]!.toNat
      let nUni := if isRank then seg[1]!.toNat else 0
      let nSizes := seg[if isRank then 2 else 1]!.toNat
      let base := nDeps + nUni + nSizes
      let operands := op.getOperands! ctx
      for j in [base:operands.size] do
        if !carry.contains operands[j]! then continue
        let some blk := (op.getRegion! ctx 0).getFirstBlock! ctx | continue
        if let some b := (blk.getArguments! ctx)[2 * nSizes + (j - base)]? then carry := carry.insert b
    if carry.size == before then break
  let mut shape : Option (List Nat) := none
  for op in ops do
    let name := opName ctx op
    let operands := op.getOperands! ctx
    -- The static type the argument meets: a cast's result, or a copy's other side.
    let other : Option ValuePtr :=
      if name == "memref.cast" then
        if operands[0]?.any carry.contains then some (.opResult ⟨op, 0⟩) else none
      else if name == "memref.copy" && operands.size == 2 then
        if carry.contains operands[0]! then some operands[1]!
        else if carry.contains operands[1]! then some operands[0]!
        else none
      else none
    let some o := other | continue
    let .ok t := parseMemRefType (typeString (o.getType! ctx)) | continue
    if t.unranked then continue
    match shape with
    | none => shape := some t.shape
    | some s => if s != t.shape then
        throw s!"{name}: one dynamic memref argument meets the shapes {s} and {t.shape} (D68)"
  return shape

def branchOpNames : List String := ["scf.if", "affine.if", "scf.index_switch"]


/-- D90: an event renumbering `pi` (old to new) applied to every event index the program holds. -/
def IProgram.renumber (ip : IProgram) (pi : Array Nat) : IProgram := Id.run do
  let n := pi.size
  let f (e : Nat) : Nat := pi[e]?.getD e
  let fh : HVal → HVal
    | .tok e => .tok (f e)
    | .result e i => .result (f e) i
    | h => h
  let fi (x : Option (Nat × List Int)) := x.map fun (e, l) => (f e, l)
  let mut events : Array Event := Array.replicate n default
  let mut ctxs : Array EventCtx := Array.replicate n default
  let mut evFrames : Array (List (Nat × Nat)) := Array.replicate ip.sample.evFrames.size []
  for v in [0:n] do
    let e := ip.prog.events[v]!
    events := events.set! (f v) { e with operandEvents := e.operandEvents.map f,
                                         implicitDeps := e.implicitDeps.map f,
                                         dataDeps := e.dataDeps.map f }
    let c := ip.ctxs[v]!
    ctxs := ctxs.set! (f v) { c with env := c.env.fold (fun m k h => m.insert k (fh h)) {},
                                     launchInst := fi c.launchInst, segInst := fi c.segInst,
                                     thread := c.thread.map fun (par, e, l) => (par, if par then e else f e, l) }
    if v < ip.sample.evFrames.size then evFrames := evFrames.set! (f v) ip.sample.evFrames[v]!
  let mapKeys {β : Type} (m : Std.HashMap Nat β) : Std.HashMap Nat β := m.fold (fun r k x => r.insert (f k) x) {}
  let mapPair {β : Type} (m : Std.HashMap (Nat × Nat) β) : Std.HashMap (Nat × Nat) β :=
    m.fold (fun r (e, i) x => r.insert (f e, i) x) {}
  let fd (d : Decision) : Decision := { d with event := f d.event, reads := d.reads.map fun (e, i) => (f e, i) }
  return { ip with
    prog := { ip.prog with events }, ctxs,
    dmas := mapKeys ip.dmas, resultBufs := mapPair ip.resultBufs,
    viewResults := ip.viewResults.fold (fun r (e, i) => r.insert (f e, i)) {},
    viewPos := mapPair ip.viewPos, chans := mapKeys ip.chans, issues := mapKeys ip.issues,
    semUses := mapKeys ip.semUses, decides := ip.decides.map fd, offsets := ip.offsets.map fd,
    offsetReads := ip.offsetReads.fold (fun r k l => r.insert (f k) (l.map fun (e, i) => (f e, i))) {},
    resultKeys := mapPair ip.resultKeys,
    sample := { ip.sample with evFrames } }

/-- D90: pair each `air.token.acquire` with the release that lets it through, make it wait for that
release, and number the events again so that every event comes after those it waits for.
- A token's acquires are totally ordered by tokens, and so are its releases.
- The j-th acquire, taking `a_j`, waits for the first release after which the initial count and
  the amounts released cover the amounts acquired up to it.
- An acquire the releases never cover, or a cycle of waits, deadlocks. -/
def IProgram.withTokens (ip : IProgram) : Except String IProgram := do
  if ip.semUses.isEmpty then return ip
  if !ip.sample.symLoops.isEmpty then
    throw "air.token acquires and releases in a loop template are not supported (D90; pass --args)"
  let g := ip.prog.graph
  let rows := g.reachRows
  let n := ip.prog.events.size
  let mut added : Std.HashMap Nat (List Nat) := {}
  for s in [0:ip.sems.size] do
    let init := ip.sems[s]!.2
    let uses := (List.range n).filterMap fun v =>
      (ip.semUses[v]?).bind fun (t, acq, a) => if t == s then some (v, acq, a) else none
    let ordered (xs : List (Nat × Bool × Int)) (what : String) :
        Except String (List (Nat × Bool × Int)) := do
      let sorted := (xs.toArray.qsort fun a b => g.reachFast rows a.1 b.1).toList
      for (a, b) in sorted.zip sorted.tail do
        if !g.reachFast rows a.1 b.1 then
          throw s!"air.token {s}: {what}s of events {a.1} and {b.1} with no token path between them (D90: a token's {what}s are ordered)"
      return sorted
    let acqs ← ordered (uses.filter (·.2.1)) "acquire"
    let rels ← ordered (uses.filter (!·.2.1)) "release"
    let mut need : Int := 0
    for (v, _, a) in acqs do
      need := need + a
      if need ≤ init then continue
      let mut got := init
      let mut rel? : Option Nat := none
      for (r, _, b) in rels do
        got := got + b
        if got ≥ need then
          rel? := some r
          break
      match rel? with
      | some r => added := added.insert v (added.getD v [] ++ [r])
      | none =>
        -- With a branch still undecided (D59), the releases that run after it are not
        -- instantiated yet: the instantiation is run again once it is decided.
        if ip.complete then
          throw s!"air.token {s}: the acquire of event {v} needs {need - init} released in all, more than its releases give (D90: the program deadlocks)"
  -- A topological order of the events with the added waits (Kahn); a cycle deadlocks.
  let preds : Array (List Nat) := g.preds.mapIdx fun v ps => ps ++ added.getD v []
  let mut succs : Array (List Nat) := Array.replicate n []
  let mut indeg : Array Nat := Array.replicate n 0
  for v in [0:n] do
    for u in preds[v]! do
      succs := succs.modify u (v :: ·)
      indeg := indeg.modify v (· + 1)
  -- the ready events, smallest first, so that the order stays close to the old one
  let mut ready : Array Nat := ((List.range n).filter fun v => indeg[v]! == 0).toArray
  let mut order : Array Nat := #[]
  while !ready.isEmpty do
    let v := ready.foldl min ready[0]!
    ready := ready.erase v
    order := order.push v
    for w in succs[v]! do
      indeg := indeg.modify w (· - 1)
      if indeg[w]! == 0 then ready := ready.push w
  if order.size < n then
    -- An undecided branch: no order yet; the waits come with the complete instantiation.
    if !ip.complete then return ip
    let stuck := (List.range n).filter fun v => indeg[v]! > 0
    throw s!"air.token acquires and releases wait for each other in a cycle: events {stuck.take 8} never finish (D90: the program deadlocks)"
  let mut pi : Array Nat := Array.replicate n 0
  for i in [0:n] do pi := pi.set! order[i]! i
  let events := ip.prog.events.mapIdx fun v e => { e with implicitDeps := e.implicitDeps ++ added.getD v [] }
  return ({ ip with prog := { ip.prog with events } }).renumber pi

/-- Instantiate a function, with the given scalar arguments (others are unknown) and the values
of event results decided so far (D59). -/
partial def instantiate (ctx : IRContext OpCode) (func : OperationPtr) (scalarArgs : List (Option Int))
    (decisions : Std.HashMap ResultKey Int := {}) (sampleN : Option Nat := none)
    (zeroLoops : List SymKey := [])
    (issueCounts : Option (Std.HashMap (Nat × Option (Nat × List Int)) Nat) := none) :
    Except String IProgram := do
  let .func .func := func.getOpType! ctx
    | throw s!"expected a func.func, but got '{opName ctx func}'"
  let block ← singleBlock ctx func "func.func"
  let ops := blockOps ctx block
  -- The module's `air.channel` declarations.
  let mut decls : Std.HashMap String ChanDecl := {}
  let mut mops : Array OperationPtr := #[]
  if let some m := func.getParentOp! ctx then
    if let some mb := (m.getRegion! ctx 0).getFirstBlock! ctx then
      mops := blockOps ctx mb
      for d in blockOps ctx mb do
        if opName ctx d == "air.channel" then
          let props := unregProps ctx d
          let some (.stringAttr nm) := findProp props "sym_name" | continue
          let ints (a : Option Attribute) : Option (List Nat) := match a with
            | some (.arrayAttr arr) => arr.value.toList.mapM fun
                | .integerAttr i => some i.value.toNat
                | .indexAttr i => some i.value.toNat
                | _ => none
            | _ => none
          let size := (ints (findProp props "size")).getD []
          let attrs := (d.getAttributes! ctx).entries
          let bAttr := (attrs.find? (·.1 == "broadcast_shape".toUTF8)).map (·.2)
          let broadcast := ints bAttr
          -- A broadcast shape that cannot be read must not be taken for no broadcast.
          if bAttr.isSome && broadcast.isNone then
            throw s!"air.channel @{String.fromUTF8! nm.value}: its broadcast_shape is not a list of integers"
          let type := match findProp props "channel_type" with
            | some (.stringAttr t) => String.fromUTF8! t.value
            | _ => "npu_dma_stream"
          let name := String.fromUTF8! nm.value
          let refeed ← match intAttrNamed ctx d "air.refeed_count" with
            | some n => if n < 1 then throw s!"air.channel @{name}: air.refeed_count = {n} (D61: it must be at least 1)"
                        else pure (some n.toNat)
            | none => pure none
          decls := decls.insert name { name, size, broadcast, type, refeed }
  let go : IM (Std.HashMap ValuePtr HVal × Array Nat) := do
    modify fun st => { st with chanDecls := decls, moduleOps := mops, decisions, sampleN, zeroLoops,
                               issueCounts := issueCounts.getD {}, issueCounted := issueCounts.isSome }
    let mut env : Std.HashMap ValuePtr HVal := {}
    let mut argBufs := #[]
    let mut scalars := scalarArgs
    for v in block.getArguments! ctx, i in [0:block.getNumArguments! ctx] do
      let t := v.getType! ctx
      if Air.isAsyncToken t.val then
        -- A token passed in has no event the model knows: `tokOf` refuses its uses.
        continue
      if isMemRefType t then
        -- D68: a dynamic argument has the shape it is cast to; else, D70, a leading dynamic
        -- dimension is a bare pointer's.
        let ts := typeString t
        let b ← if ts.contains '?' then do
            match ← liftE (castShapeOf ctx (nestedOps ctx func) v) with
            | some shape =>
              -- The `?`s take the cast's sizes, and the static sizes must be the cast's too.
              let ty ← liftE (parseMemRefType ts (dynDims ts shape))
              if ty.shape != shape then
                throw s!"%arg{i}: '{ts}' is cast to the shape {shape} (D68)"
              newBufferI s!"%arg{i}" t (dynDims ts shape)
            | none => newBufferI s!"%arg{i}" t [] (leadingBare := true)
          else newBufferI s!"%arg{i}" t
        argBufs := argBufs.push b
        env := env.insert v (.val (.buf b))
      else
        match scalars with
        | some n :: rest => env := env.insert v (.val (intVal ctx v n)); scalars := rest
        | none :: rest => env := env.insert v (.val .undef); scalars := rest
        | [] => env := env.insert v (.val .undef)
    let final ← walkOps ctx ops env []
    return (final, argBufs)
  let ((_, argBufs), st) ← go.run {}
  -- D85: with the issues counted, instantiate again so that each uncounted op makes that many.
  if st.uncounted && issueCounts.isNone then
    let mut counts : Std.HashMap (Nat × Option (Nat × List Int)) Nat := {}
    for (v, ii) in st.issues.toList do
      let k := (ii.issueId, st.ctxs[v]!.launchInst)
      counts := counts.insert k (counts.getD k 0 + 1)
    return ← instantiate ctx func scalarArgs decisions sampleN zeroLoops (some counts)
  let prog : Program := { func, events := st.events, hostOps := #[] }
  let ip : IProgram :=
         { prog, ctxs := st.ctxs, buffers := st.buffers, dmas := st.dmas,
           resultBufs := st.resultBufs, viewResults := st.viewResults, viewPos := st.viewPos,
           argBufs, loops := st.loops,
           chanDecls := st.chanDecls, chans := st.chans, issues := st.issues, inits := st.inits,
           sems := st.sems, semUses := st.semUses,
           decides := st.decides, resultKeys := st.resultKeys, offsets := st.offsets,
           offsetReads := st.offsets.foldl (fun m d => m.insert d.event (m.getD d.event [] ++ d.reads)) {},
           sample := { symLoops := st.symLoops, evFrames := st.evFrames, bufFrames := st.bufFrames },
           branches := (nestedOps ctx func).filterMap fun o =>
             let n := opName ctx o
             if branchOpNames.contains n then some (n, o.getNumRegions! ctx, st.taken.getD o [])
             else none }
  ip.withTokens

/-! ### Running -/

structure MState where
  results : Std.HashMap (Nat × Nat) Val := {}
  mem : Std.HashMap (Nat × Int) Val := {}
  freed : Std.HashSet Nat := {}
  fault : Option String := none
  /-- For proposing values only (`Running.proposeValues`): deallocation is not recorded, so that
  a use after it (a race the checks report) does not stop the run. -/
  lenient : Bool := false
deriving Inhabited

def MState.resolve (s : MState) (h : HVal) : Option Val :=
  match h with
  | .val v => some v
  | .result e i => s.results[(e, i)]?
  | .tok _ => none

def bufOfVal (x : Val) : Option Nat := match x with | .buf b => some b | _ => none

/-- A value that is not taken for a buffer. -/
def noBuf (x : Val) : Val := match x with | .buf _ => .undef | x => x

/-- A value from outside event `v`'s body, as the body reads it once available. A memref result
of an earlier event names the buffer `resultBufs` gives, as the footprint has it; any other result
is never taken for a buffer, so the buffers the body touches are those the footprint can name. -/
def IProgram.resolveIn (ip : IProgram) (s : MState) (h : HVal) : Option Val :=
  match h with
  | .result e i => (s.results[(e, i)]?).map fun x =>
    match ip.resultBufs[(e, i)]? with
    | some b => .buf b
    | none => noBuf x
  | h => s.resolve h

/-- The buffer a value from outside event `v`'s body names, known before running. -/
def IProgram.envBuf (ip : IProgram) (v : Nat) (o : ValuePtr) : Option Nat :=
  ip.ctxs[v]!.env[o]? >>= fun
    | .val (.buf b) => some b
    | .result e i => ip.resultBufs[(e, i)]?
    | _ => none

/-- The buffer a value of event `v`'s body names: one of its own, or one from outside, whether or
not that is available yet. -/
def IProgram.bufAt (ip : IProgram) (v : Nat) (vals : Std.HashMap ValuePtr Val) (o : ValuePtr) :
    Option Nat :=
  match vals[o]? with
  | some x => bufOfVal x
  | none => ip.envBuf v o

/-- Memref arguments hold the contents given (`argData`), or else `1000 · argument + element`
(integers) or an opaque value. -/
def IProgram.initState (ip : IProgram) : MState := Id.run do
  let mut mem := {}
  for b in ip.argBufs, j in [0:ip.argBufs.size] do
    let t := ip.buffers[b]!.type
    let given := ip.argData[j]?
    for q in [0:t.numel] do
      let n : Int := match given with
        | some vs => vs[q]?.getD 0
        | none => 1000 * j + q
      let x : Val := if t.bitwidth > 0 then .rv (.int t.bitwidth (.val (BitVec.ofInt t.bitwidth n)))
        else .opaque 1000000 n.toNat.toUInt64
      mem := mem.insert (b, (q : Int)) x
  for (b, vs) in ip.inits.toList do
    for x in vs, q in [0:vs.size] do
      mem := mem.insert (b, (q : Int)) x
  return { mem }

/-- Inserts each place's value, in order. -/
def insertPairs (mem : Std.HashMap (Nat × Int) Val) (l : List ((Nat × Int) × Val)) :
    Std.HashMap (Nat × Int) Val :=
  l.foldl (fun m (bq, x) => m.insert bq x) mem

/-- A DMA's offsets, sizes or strides, from the values `f` gives its operands. -/
def dmaEntries (f : ValuePtr → Option Val) (xs : Array (Int ⊕ ValuePtr)) : Option (Array Int) :=
  xs.mapM fun | .inl n => some n | .inr vp => f vp >>= Val.toInt?

/-- All six of a DMA's offsets, sizes and strides, if `f` gives every value they need. -/
def dmaKnown (f : ValuePtr → Option Val) (info : DmaInfo) :
    Option (Array Int × Array Int × Array Int × Array Int × Array Int × Array Int) := do
  pure (← dmaEntries f info.src.offsets, ← dmaEntries f info.src.sizes, ← dmaEntries f info.src.strides,
    ← dmaEntries f info.dst.offsets, ← dmaEntries f info.dst.sizes, ← dmaEntries f info.dst.strides)

/-- A DMA's source stream (`none` for padding) and destination positions, from its offsets, sizes
and strides `(so, sz, ss, dO, dz, ds)`, between buffers of types `st` and `dt`. -/
def dmaPattern (info : DmaInfo) (st dt : MemRefType)
    (e : Array Int × Array Int × Array Int × Array Int × Array Int × Array Int) :
    Except String (List (Option Int) × List Int) := do
  let (so, sz, ss, dO, dz, ds) := e
  let sdims ← sidePositions st so sz ss
  let ddims ← sidePositions dt dO dz ds
  let stream ← srcStream sdims info.padBefore info.padAfter
  pure (stream, positions ddims)

/-- Positions of a buffer of type `t` named `name` past the extent known before running (D70),
the first one. -/
def checkExtent (t : MemRefType) (name : String) (ps : List Int) : Except String Unit :=
  match ps.find? (· ≥ (t.numel : Int)) with
  | some p => .error s!"position {p} is past the extent of {name} known before running (D70)"
  | none => .ok ()

/-- What a DMA does when it runs, from the values `res` gives its operands and the buffers
deallocated: its source buffer and stream (`none` for padding), its destination buffer and
positions; or why it faults. -/
def IProgram.dmaPlan (ip : IProgram) (info : DmaInfo) (res : ValuePtr → Option Val)
    (freed : Std.HashSet Nat) : Except String (Nat × List (Option Int) × Nat × List Int) := do
  let some sb := res info.src.memref >>= bufOfVal | throw "its source buffer is not available"
  let some db := res info.dst.memref >>= bufOfVal | throw "its destination buffer is not available"
  if freed.contains sb || freed.contains db then throw "a buffer it uses was deallocated"
  let st := ip.buffers[sb]!.type
  let dt := ip.buffers[db]!.type
  let some so := dmaEntries res info.src.offsets | throw "a source offset is not known"
  let some sz := dmaEntries res info.src.sizes | throw "a source size is not known"
  let some ss := dmaEntries res info.src.strides | throw "a source stride is not known"
  let some dO := dmaEntries res info.dst.offsets | throw "a destination offset is not known"
  let some dz := dmaEntries res info.dst.sizes | throw "a destination size is not known"
  let some ds := dmaEntries res info.dst.strides | throw "a destination stride is not known"
  let (stream, dpos) ← dmaPattern info st dt (so, sz, ss, dO, dz, ds)
  if stream.length != dpos.length then
    throw s!"the source stream has {stream.length} element(s) but the destination pattern {dpos.length} (D20)"
  checkBounds st ip.buffers[sb]!.name (stream.filterMap id)
  checkBounds dt ip.buffers[db]!.name dpos
  checkExtent st ip.buffers[sb]!.name (stream.filterMap id)
  checkExtent dt ip.buffers[db]!.name dpos
  pure (sb, stream, db, dpos)

/-- The values of a DMA's source stream, read from `mem`: padding is zero. -/
def IProgram.streamVals (ip : IProgram) (mem : Std.HashMap (Nat × Int) Val) (sb : Nat)
    (stream : List (Option Int)) : List Val :=
  stream.map fun
    | some p => mem[(sb, p)]?.getD .undef
    | none => zeroOf ip.buffers[sb]!.type

/-- A DMA kept whole: its buffers are those the footprint can name (`resolveIn`, D73). It reads
the whole stream, then writes it in order (D21). -/
def IProgram.finishDma (ip : IProgram) (v : Nat) (s : MState) : MState :=
  let fail (m : String) : MState :=
    { s with fault := some s!"event {v} (air.dma_memcpy_nd{pathStr ip.ctxs[v]!.path}): {m}" }
  match ip.dmas[v]? with
  | none => fail "no DMA information"
  | some info =>
    match ip.dmaPlan info (fun vp => ip.ctxs[v]!.env[vp]? >>= ip.resolveIn s) s.freed with
    | .error m => fail m
    | .ok (sb, stream, db, dpos) =>
      let vals := ip.streamVals s.mem sb stream
      { s with mem := insertPairs s.mem ((dpos.zip vals).map fun (p, x) => ((db, p), x)) }

/-- A memref, or a tensor (which `bufferization.to_tensor` makes a buffer of its own, D22c). -/
def isBufferLike (t : TypeAttr) : Bool := isMemRefType t || (typeString t).startsWith "tensor<"

/-- D22b: the element positions the memref values of a body name, from what is known before
running: a value from outside is its buffer's whole (in order) or a view's known positions
(`IProgram.viewPos`); inside, an allocation's buffer whole, and a view as `viewPositions` computes
it from its source. Values with unknown positions are absent. Footprints and effects both use it,
so they agree. -/
def IProgram.bodyPositions (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) :
    Std.HashMap ValuePtr (Nat × Array Int) := Id.run do
  let c := ip.ctxs[v]!
  let e := ip.prog.events[v]!
  let wholeOf (b : Nat) : Nat × Array Int :=
    (b, (List.range ip.buffers[b]!.type.numel).toArray.map Int.ofNat)
  let outside (o : ValuePtr) : Option (Nat × Array Int) :=
    match c.env[o]? with
    | some (.val (.buf b)) => if ip.buffers[b]!.type.unranked || ip.buffers[b]!.type.leadingDyn then none
        else some (wholeOf b)
    | some (.result e' i) =>
      if ip.viewResults.contains (e', i) then ip.viewPos[(e', i)]?
      else (ip.resultBufs[(e', i)]?).map wholeOf
    | _ => none
  let mut pos : Std.HashMap ValuePtr (Nat × Array Int) := {}
  let mut ints : Std.HashMap ValuePtr Int := {}
  for inner in e.body do
    let iname := opName ctx inner
    let operands := inner.getOperands! ctx
    let intOf (o : ValuePtr) : Option Int :=
      ints[o]? <|> (match c.env[o]? with | some (.val x) => x.toInt? | _ => none)
    if iname.startsWith "arith." then
      let ins := operands.toList.map fun o => match intOf o with
        | some n => some (intVal ctx o n) | none => none
      if let some vs := ins.mapM id then
        if let some rs := vs.mapM toRuntime? then
          if let .ok results := evalArith ctx inner rs.toArray then
            for r in results, i in [0:results.size] do
              if let some n := (Val.rv r).toInt? then ints := ints.insert (.opResult ⟨inner, i⟩) n
    else if iname == "memref.alloc" || iname == "bufferization.to_tensor" then
      if let some b := c.allocBufs[inner]? then
        if !ip.buffers[b]!.type.leadingDyn then pos := pos.insert (.opResult ⟨inner, 0⟩) (wholeOf b)
    else if viewOps.contains iname then
      let some src := operands[0]? | continue
      let some sp := pos[src]? <|> outside src | continue
      let srcShape := (memrefShape? (typeString (src.getType! ctx))).getD []
      if let some vp := viewPositions ctx inner sp srcShape intOf then
        pos := pos.insert (.opResult ⟨inner, 0⟩) vp
  -- Values from outside, as the body's ops use them.
  for inner in e.body do
    for o in inner.getOperands! ctx do
      if !pos.contains o && isBufferLike (o.getType! ctx) then
        if let some p := outside o then pos := pos.insert o p
  return pos

/-- D22b: an op whose effects stay within its memref operands' elements: a linalg op, or
`memref.copy` (upstream semantics). D84: a `func.call`, whose callee reaches memory only through
the memrefs it is passed, so only their elements; it reads and writes every one of them. -/
def elementwiseOp (name : String) : Bool := name.startsWith "linalg." || name == "func.call"

/-- The source and target of an op that copies element by element, in order (upstream
semantics): `memref.copy`; `bufferization.to_tensor`, a snapshot of its buffer (D22c);
`bufferization.materialize_in_destination`, the tensor written into its destination. -/
def copyLike (ctx : IRContext OpCode) (inner : OperationPtr) : Option (ValuePtr × ValuePtr) :=
  let name := opName ctx inner
  let operands := inner.getOperands! ctx
  if name == "memref.copy" && operands.size == 2 then some (operands[0]!, operands[1]!)
  else if name == "bufferization.to_tensor" && operands.size == 1 then
    some (operands[0]!, .opResult ⟨inner, 0⟩)
  else if name == "bufferization.materialize_in_destination" && operands.size == 2 &&
      inner.getNumResults! ctx == 0 then some (operands[0]!, operands[1]!)
  else none

/-- The memref operands a linalg op writes: its `outs`. -/
def writtenOperands (ctx : IRContext OpCode) (inner : OperationPtr) : Array ValuePtr :=
  let operands := inner.getOperands! ctx
  match denseInts (findProp (unregProps ctx inner) "operandSegmentSizes") with
    | some #[nIns, nOuts] => operands.extract nIns.toNat (nIns.toNat + nOuts.toNat)
    | _ => operands

/-- The `outs` of a linalg op that it does not read: those whose block argument its payload does
not use (upstream `LinalgOp::payloadUsesValueFromOperand`), such as `linalg.fill`'s. -/
def unreadOutputs (ctx : IRContext OpCode) (inner : OperationPtr) : Array ValuePtr := Id.run do
  if !(opName ctx inner).startsWith "linalg." || inner.getNumRegions! ctx == 0 then return #[]
  let some #[nIns, nOuts] := denseInts (findProp (unregProps ctx inner) "operandSegmentSizes")
    | return #[]
  let some b := (inner.getRegion! ctx 0).getFirstBlock! ctx | return #[]
  let args := b.getArguments! ctx
  if args.size != nIns.toNat + nOuts.toNat then return #[]
  let used := ((blockOps ctx b).flatMap fun o => #[o] ++ nestedOps ctx o).flatMap (·.getOperands! ctx)
  let operands := inner.getOperands! ctx
  let ins := operands.extract 0 nIns.toNat
  let mut out := #[]
  for k in [0:nOuts.toNat] do
    let o := operands[nIns.toNat + k]!
    if !used.contains args[nIns.toNat + k]! && !ins.contains o then out := out.push o
  return out

/-- The buffers an uninterpreted op writes: a linalg op's `outs`, `memref.copy`'s target, none
for `vector.transfer_read` (D89), and otherwise every memref it touches (D22). -/
def writtenBuffers (ctx : IRContext OpCode) (inner : OperationPtr) (bufOf : ValuePtr → Option Nat) :
    Array Nat :=
  let name := opName ctx inner
  let operands := inner.getOperands! ctx
  if name == "memref.copy" then
    (operands.extract 1 2).filterMap bufOf
  else if name.startsWith "linalg." then
    match denseInts (findProp (unregProps ctx inner) "operandSegmentSizes") with
    | some #[nIns, nOuts] => (operands.extract nIns.toNat (nIns.toNat + nOuts.toNat)).filterMap bufOf
    | _ => (memrefOperands ctx inner).filterMap bufOf
  -- D89: upstream `vector.transfer_read` only reads its memref.
  else if name == "vector.transfer_read" then #[]
  else (memrefOperands ctx inner).filterMap bufOf

/-- What an `air.execute` (or synchronous op) body computes as it runs: the values of its ops,
the memory, and the buffers deallocated. -/
structure ExecSt where
  vals : Std.HashMap ValuePtr Val := {}
  mem : Std.HashMap (Nat × Int) Val
  freed : Std.HashSet Nat

/-- The linear position of an index tuple in a buffer of `shape` and `strides`, each index
within its dimension; `toInt` reads an index. -/
def linearPos {α : Type} (toInt : α → Option Int) (shape : List Nat) (strides : List Int)
    (idx : List α) : Except String Int :=
  (idx.zip (shape.zip strides)).foldlM (fun q (i, d, stv) =>
    match toInt i with
    | none => .error "an index is not a known integer"
    | some n =>
      if n < 0 || n ≥ (d : Int) then .error s!"index {n} is outside a dimension of size {d}"
      else .ok (q + n * stv)) 0

/-- Inserts at each place of `ps` the value `f` gives for it, in order. -/
def insertAll (mem : Std.HashMap (Nat × Int) Val) (ps : List (Nat × Int)) (f : Nat × Int → Val) :
    Std.HashMap (Nat × Int) Val :=
  insertPairs mem (ps.map fun bq => (bq, f bq))

/-- Copies element by element from `pa` in buffer `a` to `pb` in buffer `b`, in order, each read
from the memory as the copy has left it so far. -/
def copyElems (mem : Std.HashMap (Nat × Int) Val) (a : Nat) (pa : List Int) (b : Nat)
    (pb : List Int) : Std.HashMap (Nat × Int) Val :=
  (pa.zip pb).foldl (fun m (qa, qb) => m.insert (b, qb) (m[(a, qa)]?.getD .undef)) mem

/-- The value of operand `o` of an op named `iname`: a value of the body, or one from outside. -/
def IProgram.readIn (ip : IProgram) (v : Nat) (s : MState) (vals : Std.HashMap ValuePtr Val)
    (iname : String) (o : ValuePtr) : Except String Val :=
  match vals[o]? with
  | some x => .ok x
  | none =>
    match ip.ctxs[v]!.env[o]? with
    | some h =>
      match ip.resolveIn s h with
      | some x => .ok x
      | none =>
        let src := match h with | .result e' _ => s!"event {e'}" | _ => "a token"
        .error s!"'{iname}' read a result of {src} before it was available"
    | none => .error s!"'{iname}' read a value that is not available"

/-- The values of an op's operands: a value of the body, or one from outside. -/
def IProgram.execIns (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState)
    (vals : Std.HashMap ValuePtr Val) (inner : OperationPtr) : Except String (Array Val) := do
  let ops := (inner.getOperands! ctx).toList.filter fun o => !Air.isAsyncToken (o.getType! ctx).val
  let ins ← ops.mapM (ip.readIn v s vals (opName ctx inner))
  return ins.toArray

/-- The values the results of an op get, by index, where `f` gives one. -/
def insertResults (vals : Std.HashMap ValuePtr Val) (inner : OperationPtr) (n : Nat)
    (f : Nat → Option Val) : Std.HashMap ValuePtr Val :=
  (List.range n).foldl (fun vs i => match f i with
    | some x => vs.insert (.opResult ⟨inner, i⟩) x
    | none => vs) vals

/-- What an op of an `air.execute` body is, for its effect (`execOp`) and its footprint
(`opFootprint`) alike. -/
inductive OpKind where
  | alloc | view | dealloc | load | store | affineLoad | affineStore | arith | affineApply
  /-- An element-by-element copy between places the footprint knows (D22a, D22c). -/
  | copyLike
  /-- A linalg op or `memref.copy` on places the footprint knows (D22b). -/
  | elementwise
  /-- Anything else: not interpreted (D22). -/
  | other
deriving DecidableEq, Inhabited

/-- What an op is, from its name and whether the footprint knows the places of a copy (`copyOk`)
or of every memref operand (`elemOk`). -/
def kindOf (iname : String) (copyOk elemOk : Bool) : OpKind :=
  if iname == "memref.alloc" then .alloc
  else if viewOps.contains iname then .view
  else if iname == "memref.dealloc" then .dealloc
  else if iname == "memref.load" then .load
  else if iname == "memref.store" then .store
  else if iname == "affine.load" then .affineLoad
  else if iname == "affine.store" then .affineStore
  else if iname.startsWith "arith." then .arith
  else if iname == "affine.apply" then .affineApply
  else if copyOk then .copyLike
  else if elemOk then .elementwise
  else .other

def opKind (ctx : IRContext OpCode) (bpos : Std.HashMap ValuePtr (Nat × Array Int))
    (inner : OperationPtr) : OpKind :=
  kindOf (opName ctx inner)
    ((copyLike ctx inner).any fun (sv, dv) => bpos.contains sv && bpos.contains dv)
    (elementwiseOp (opName ctx inner) &&
      ((inner.getOperands! ctx).filter (fun o => isMemRefType (o.getType! ctx))).all bpos.contains)

/-- A value as the body sees it: one of its own, or one from outside. -/
def IProgram.lookupVal (ip : IProgram) (v : Nat) (s : MState) (vals : Std.HashMap ValuePtr Val)
    (m : ValuePtr) : Option Val :=
  vals[m]? <|> (ip.ctxs[v]!.env[m]? >>= ip.resolveIn s)

def notMemRefResult (ctx : IRContext OpCode) (inner : OperationPtr) (i : Nat) : Bool :=
  !isMemRefType ((ValuePtr.opResult ⟨inner, i⟩).getType! ctx)

def IProgram.execAlloc (ip : IProgram) (v : Nat) (st : ExecSt) (inner : OperationPtr) : ExecSt :=
  match ip.ctxs[v]!.allocBufs[inner]? with
  | some b => { st with vals := st.vals.insert (.opResult ⟨inner, 0⟩) (.buf b), freed := st.freed.erase b }
  | none => st

def execView (st : ExecSt) (inner : OperationPtr) (ins : Array Val) : ExecSt :=
  match ins[0]? with
  | some x => { st with vals := st.vals.insert (.opResult ⟨inner, 0⟩) x }
  | none => st

def IProgram.execDealloc (ip : IProgram) (s : MState) (st : ExecSt) (ins : Array Val) :
    Except String ExecSt :=
  match ins[0]? >>= bufOfVal with
  | none => .error "memref.dealloc of an unknown buffer"
  | some b =>
    if st.freed.contains b then .error s!"{ip.buffers[b]!.name} deallocated twice"
    else .ok { st with freed := if s.lenient then st.freed else st.freed.insert b }

/-- The place a `memref.load` / `memref.store` addresses: its buffer, the first index at `first`. -/
def IProgram.execPlace (ip : IProgram) (what unknown : String) (st : ExecSt) (ins : Array Val)
    (bufAt first : Nat) : Except String (Nat × Int) :=
  match ins[bufAt]? >>= bufOfVal with
  | none => .error unknown
  | some b =>
    if st.freed.contains b then .error s!"{what} after {ip.buffers[b]!.name} was deallocated"
    else
      let t := ip.buffers[b]!.type
      let idx := (ins.extract first ins.size).toList
      if idx.length != t.shape.length then .error s!"{what}: wrong number of indices"
      else match linearPos Val.toInt? t.shape t.strides idx with
        | .error m => .error s!"{what}: {m}"
        | .ok q => .ok (b, q)

def IProgram.execLoad (ip : IProgram) (st : ExecSt) (inner : OperationPtr) (ins : Array Val) :
    Except String ExecSt := do
  let (b, q) ← ip.execPlace "memref.load" "memref.load of an unknown buffer" st ins 0 1
  return { st with vals := st.vals.insert (.opResult ⟨inner, 0⟩) (noBuf (st.mem[(b, q)]?.getD .undef)) }

def IProgram.execStore (ip : IProgram) (st : ExecSt) (ins : Array Val) : Except String ExecSt := do
  let (b, q) ← ip.execPlace "memref.store" "memref.store to an unknown buffer" st ins 1 2
  return { st with mem := st.mem.insert (b, q) ins[0]! }

/-- The place an `affine.load` / `affine.store` addresses. -/
def IProgram.execAffinePlace (ctx : IRContext OpCode) (ip : IProgram) (what : String) (st : ExecSt)
    (inner : OperationPtr) (ins : Array Val) (bufAt first : Nat) : Except String (Nat × Int) :=
  match ins[bufAt]? >>= bufOfVal with
  | none => .error s!"{what} of an unknown buffer"
  | some b =>
    if st.freed.contains b then .error s!"{what} after {ip.buffers[b]!.name} was deallocated"
    else match (ins.extract first ins.size).toList.mapM Val.toInt? with
      | none => .error s!"{what}: an index is not a known integer"
      | some ns =>
        match affineIndices ctx inner ns with
        | .error m => .error s!"{what}: {m}"
        | .ok idx =>
          let t := ip.buffers[b]!.type
          if idx.length != t.shape.length then .error s!"{what}: wrong number of indices"
          else match linearPos some t.shape t.strides idx with
            | .error m => .error s!"{what}: {m}"
            | .ok q => .ok (b, q)

def IProgram.execAffineLoad (ctx : IRContext OpCode) (ip : IProgram) (st : ExecSt)
    (inner : OperationPtr) (ins : Array Val) : Except String ExecSt := do
  let (b, q) ← ip.execAffinePlace ctx "affine.load" st inner ins 0 1
  return { st with vals := st.vals.insert (.opResult ⟨inner, 0⟩) (noBuf (st.mem[(b, q)]?.getD .undef)) }

def IProgram.execAffineStore (ctx : IRContext OpCode) (ip : IProgram) (st : ExecSt)
    (inner : OperationPtr) (ins : Array Val) : Except String ExecSt := do
  let (b, q) ← ip.execAffinePlace ctx "affine.store" st inner ins 1 2
  return { st with mem := st.mem.insert (b, q) ins[0]! }

def execArith (ctx : IRContext OpCode) (st : ExecSt) (inner : OperationPtr) (ins : Array Val) :
    Except String ExecSt :=
  let nRes := inner.getNumResults! ctx
  match ins.toList.mapM toRuntime? with
  | some rs =>
    match evalArith ctx inner rs.toArray with
    | .ok results => .ok { st with vals := insertResults st.vals inner results.size fun i => results[i]?.map .rv }
    | .error m =>
      if isIntegerResult ctx inner then .error m
      -- A float result: opaque (D22).
      else .ok { st with vals := insertResults st.vals inner nRes fun i => some (opaqueOf (stableOpId ctx inner) ins.toList i) }
  | none =>
    let r : Val := if ins.any (· == .undef) then .undef else opaqueOf (stableOpId ctx inner) ins.toList 0
    .ok { st with vals := insertResults st.vals inner nRes fun _ => some r }

def execAffineApply (ctx : IRContext OpCode) (st : ExecSt) (inner : OperationPtr) (ins : Array Val) :
    Except String ExecSt :=
  -- On values events computed (D45): the map, evaluated when the event runs.
  match affineText ctx inner "map" with
  | none => .error "affine.apply: missing map"
  | some map =>
    let nDims := Affine.numDims "affine_map" map
    let res := ValuePtr.opResult ⟨inner, 0⟩
    match ins.toList.mapM Val.toInt? with
    | some ns =>
      match Affine.evalMap map (ns.take nDims) (ns.drop nDims) with
      | .ok [r] => .ok { st with vals := st.vals.insert res (intVal ctx res r) }
      | .ok _ => .error "affine.apply: the map does not have one result"
      | .error m => .error s!"affine.apply: {m}"
    | none => .ok { st with vals := st.vals.insert res .undef }

/-- Writing `src` at positions `pb` of buffer `b`, in order. -/
def copyPairs (b : Nat) (pb : Array Int) (src : Array Val) : List ((Nat × Int) × Val) :=
  (pb.toList.zip src.toList).map fun (q, x) => ((b, q), x)

def execCopyLike (ctx : IRContext OpCode) (bpos : Std.HashMap ValuePtr (Nat × Array Int))
    (st : ExecSt) (inner : OperationPtr) : Except String ExecSt :=
  let iname := opName ctx inner
  -- D22a, D22c: element by element, in order, between positions the footprint has.
  match copyLike ctx inner with
  | none => .error s!"'{iname}': no source and target"
  | some (sv, dv) =>
    let (a, pa) := bpos[sv]!
    let (b, pb) := bpos[dv]!
    if st.freed.contains a || st.freed.contains b then
      .error s!"'{iname}' used a buffer after it was deallocated"
    else if pa.size != pb.size then .error s!"'{iname}' between buffers of different sizes"
    else
      -- All reads before any write (the source as it was).
      let src := pa.map fun q => st.mem[(a, q)]?.getD .undef
      let vals := if iname == "bufferization.to_tensor" then
          st.vals.insert (.opResult ⟨inner, 0⟩) (.buf b) else st.vals
      .ok { st with vals, mem := insertPairs st.mem (copyPairs b pb src) }

def IProgram.execElementwise (ctx : IRContext OpCode) (ip : IProgram)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (st : ExecSt) (inner : OperationPtr)
    (ins : Array Val) : Except String ExecSt :=
  let iname := opName ctx inner
  let operands := inner.getOperands! ctx
  -- D22b: a linalg op whose operands' elements are all known reads and writes only those
  -- (upstream semantics), as its footprint says.
  let mops := operands.filter (fun o => isMemRefType (o.getType! ctx))
  match mops.find? (fun o => st.freed.contains bpos[o]!.1) with
  | some o => .error s!"'{iname}' used {ip.buffers[bpos[o]!.1]!.name} after it was deallocated"
  | none =>
    let unread := unreadOutputs ctx inner
    let readVals := ins.toList ++ (mops.filter (!unread.contains ·)).toList.flatMap fun o =>
      let (b, ps) := bpos[o]!
      ps.toList.map fun q => st.mem[(b, q)]?.getD .undef
    let h := hashInputs readVals
    let oid := stableOpId ctx inner
    let writes := ((writtenOperands ctx inner).toList.filterMap (bpos[·]?)).flatMap fun (b, ps) =>
      ps.toList.map (b, ·)
    .ok { st with
      vals := insertResults st.vals inner (inner.getNumResults! ctx) (fun i =>
        if notMemRefResult ctx inner i then some (opaqueOfH oid h (1000000 + i)) else none),
      mem := insertAll st.mem writes (fun (_, q) => opaqueOfH oid h q.toNat) }

/-- Whether a `memref.copy` is between whole buffers, both known. -/
def IProgram.wholeCopy (ctx : IRContext OpCode) (ip : IProgram) (inner : OperationPtr)
    (ins : Array Val) : Bool :=
  opName ctx inner == "memref.copy" && ins.size == 2 && (ins[0]! matches .buf _) &&
    (ins[1]! matches .buf _) &&
    ((inner.getOperands! ctx).toList.all fun o =>
      let t := typeString (o.getType! ctx)
      isMemRefType (o.getType! ctx) && !((t.splitOn "strided").length > 1) &&
        (match parseMemRefType t, bufOfVal (ins[0]!) with
          | .ok ty, some a => ty.numel == ip.buffers[a]!.type.numel
          | _, _ => false))

/-- The places of buffer `b`, in order. -/
def IProgram.placesOf (ip : IProgram) (b : Nat) : List Int :=
  (List.range ip.buffers[b]!.type.numel).map fun (q : Nat) => (q : Int)

/-- Not interpreted (D22), unless it is a `memref.copy` between whole buffers. -/
def IProgram.execOther (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (st : ExecSt) (inner : OperationPtr) (ins : Array Val) : Except String ExecSt :=
  let iname := opName ctx inner
  let bufOf := ip.bufAt v st.vals
  if ip.wholeCopy ctx inner ins then
    -- Upstream memref.copy on whole buffers: element by element (a refinement of D22's opaque
    -- value; the footprint is unchanged).
    match bufOfVal ins[0]!, bufOfVal ins[1]! with
    | none, _ => .error "memref.copy of an unknown buffer"
    | some _, none => .error "memref.copy to an unknown buffer"
    | some a, some b =>
      if st.freed.contains a || st.freed.contains b then .error "memref.copy on a deallocated buffer"
      else if ip.buffers[a]!.type.numel != ip.buffers[b]!.type.numel then
        .error "memref.copy between buffers of different sizes"
      else .ok { st with mem := copyElems st.mem a (ip.placesOf a) b (ip.placesOf a) }
  else
    let bufs := (memrefOperands ctx inner).filterMap bufOf
    match bufs.find? st.freed.contains with
    | some b => .error s!"'{iname}' used {ip.buffers[b]!.name} after it was deallocated"
    | none =>
      let unread := (unreadOutputs ctx inner).filterMap bufOf
      let readVals := ins.toList ++ (bufs.filter (!unread.contains ·)).toList.flatMap fun b =>
        (ip.placesOf b).map fun q => st.mem[(b, q)]?.getD .undef
      let h := hashInputs readVals
      let oid := stableOpId ctx inner
      let writes := (writtenBuffers ctx inner bufOf).toList.flatMap fun b =>
        (ip.placesOf b).map (b, ·)
      .ok { st with
        vals := insertResults st.vals inner (inner.getNumResults! ctx) (fun i =>
          if notMemRefResult ctx inner i then some (opaqueOfH oid h (1000000 + i)) else none),
        mem := insertAll st.mem writes (fun (_, q) => opaqueOfH oid h q.toNat) }

/-- One op of event `v`'s body (`finishExecute`), on state `s` before the body ran: the state
after it, or why it faults. -/
def IProgram.execOp (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (st : ExecSt) (inner : OperationPtr) :
    Except String ExecSt := do
  let ins ← ip.execIns ctx v s st.vals inner
  match opKind ctx bpos inner with
  | .alloc => return ip.execAlloc v st inner
  | .view => return execView st inner ins
  | .dealloc => ip.execDealloc s st ins
  | .load => ip.execLoad st inner ins
  | .store => ip.execStore st ins
  | .affineLoad => ip.execAffineLoad ctx st inner ins
  | .affineStore => ip.execAffineStore ctx st inner ins
  | .arith => execArith ctx st inner ins
  | .affineApply => execAffineApply ctx st inner ins
  | .copyLike => execCopyLike ctx bpos st inner
  | .elementwise => ip.execElementwise ctx bpos st inner ins
  | .other => ip.execOther ctx v st inner ins

/-- The values event `v`'s body yields, in order, once it ran to `st`; `none` if one is not
available. -/
def IProgram.yieldVals (ip : IProgram) (v : Nat) (s : MState) (st : ExecSt) (ys : Array ValuePtr) :
    Option (List Val) :=
  ys.toList.mapM fun y => st.vals[y]? <|> (ip.ctxs[v]!.env[y]? >>= s.resolve)

/-- The results of event `v`: result `i + 1` is the `i`-th value yielded. -/
def insertYields (results : Std.HashMap (Nat × Nat) Val) (v : Nat) (xs : List Val) :
    Std.HashMap (Nat × Nat) Val :=
  xs.zipIdx.foldl (fun r (x, i) => r.insert (v, i + 1) x) results

def IProgram.finishExecute (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState) : MState :=
  let c := ip.ctxs[v]!
  let e := ip.prog.events[v]!
  -- D22b: the elements the body's memref values name, as the footprint has them.
  let bpos := ip.bodyPositions ctx v
  let fail (m : String) : MState := { s with fault := some s!"event {v}{pathStr c.path}: {m}" }
  match e.body.foldlM (ip.execOp ctx v s bpos) { mem := s.mem, freed := s.freed } with
  | .error m => fail m
  | .ok st =>
    match ip.yieldVals v s st e.yields with
    | none => fail "it yields a value that was not available"
    | some xs => { s with results := insertYields s.results v xs, mem := st.mem, freed := st.freed }

def IProgram.finish (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (s : MState) : MState :=
  if s.fault.isSome then s else
  match ip.prog.events[v]? with
  | none => { s with fault := some s!"event {v} does not exist" }
  | some e =>
    match e.kind with
    | .execute | .syncOp => ip.finishExecute ctx v s
    | .dma | .dmaBlocking => ip.finishDma v s
    | _ => s

def IProgram.run (ctx : IRContext OpCode) (ip : IProgram) (order : List Nat) : MState :=
  order.foldl (fun s v => ip.finish ctx v s) ip.initState

/-- Every position of a pattern, shifted, is in bounds: from each dimension's extremes, without
listing them. -/
def dimsInBounds (t : MemRefType) (ds : List Dim) (shift : Int) : Bool :=
  if ds.any (·.size == 0) then true else
  let lo := ds.foldl (fun acc d => acc + min (d.offset * d.stride) ((d.offset + (d.size : Int) - 1) * d.stride)) shift
  let hi := ds.foldl (fun acc d => acc + max (d.offset * d.stride) ((d.offset + (d.size : Int) - 1) * d.stride)) shift
  t.inBounds lo && t.inBounds hi

/-- Ranges of a list of positions, or of a pattern's positions in its order, as `runsOf` gives
them: rows of the pattern joined where one ends where the next starts. -/
def PosSrc.runs (P : PosSrc) : List (Int × Int) :=
  match P with
  | .list ps => runsOf (ps.toList.filterMap id)
  | .dims _ _ =>
    ((P.ranges 0 P.count).foldl (fun (acc : List (Int × Int)) r => match acc with
      | (lo, hi) :: rest => if r.1 == hi then (lo, r.2) :: rest else r :: acc
      | [] => [r]) []).reverse

/-- A DMA's two sides as patterns, when known before running (`staticDma` lists them). -/
def IProgram.staticDmaPat (ip : IProgram) (v : Nat) : Option (Nat × PosSrc × Nat × PosSrc) := do
  let e ← ip.prog.events[v]?
  if e.kind != .dma && e.kind != .dmaBlocking then none
  let info ← ip.dmas[v]?
  let c ← ip.ctxs[v]?
  let staticOf (h : HVal) : Option Val := match h with | .val v => some v | _ => none
  let bufOfH (h : HVal) : Option Nat := match h with
    | .val (.buf b) => some b
    | .result e i => ip.resultBufs[(e, i)]?
    | _ => none
  -- A whole view: its elements, where they lie in the buffer (`viewPos`).
  let viewOf (vp : ValuePtr) (side : DmaSide) : Option (Nat × Array Int) :=
    match c.env[vp]? with
    | some (.result e i) =>
      if side.offsets.isEmpty && side.sizes.isEmpty && side.strides.isEmpty then ip.viewPos[(e, i)]? else none
    | _ => none
  -- A whole buffer: its positions in order.
  let wholeOf (vp : ValuePtr) (side : DmaSide) : Option (Nat × PosSrc) :=
    (c.env[vp]? >>= bufOfH).bind fun b =>
      if side.offsets.isEmpty && side.sizes.isEmpty && side.strides.isEmpty then
        some (b, .dims 0 [⟨0, ip.buffers[b]!.type.numel, 1⟩]) else none
  if (viewOf info.src.memref info.src).isSome || (viewOf info.dst.memref info.dst).isSome then
    if !info.padBefore.isEmpty then none
    let (sb, sp) ← ((viewOf info.src.memref info.src).map fun (b, P) => (b, PosSrc.list (P.map some))) <|>
      wholeOf info.src.memref info.src
    let (db, dp) ← ((viewOf info.dst.memref info.dst).map fun (b, P) => (b, PosSrc.list (P.map some))) <|>
      wholeOf info.dst.memref info.dst
    if sp.count != dp.count then none
    return (sb, sp, db, dp)
  let sb ← c.env[info.src.memref]? >>= bufOfH
  let db ← c.env[info.dst.memref]? >>= bufOfH
  let entries (xs : Array (Int ⊕ ValuePtr)) : Option (Array Int) :=
    xs.mapM fun | .inl n => some n | .inr vp => c.env[vp]? >>= staticOf >>= Val.toInt?
  let st := ip.buffers[sb]!.type
  let dt := ip.buffers[db]!.type
  let r : Except String _ := do
    let sdims ← sidePositions st (← (entries info.src.offsets).elim (throw "") pure)
      (← (entries info.src.sizes).elim (throw "") pure) (← (entries info.src.strides).elim (throw "") pure)
    let ddims ← sidePositions dt (← (entries info.dst.offsets).elim (throw "") pure)
      (← (entries info.dst.sizes).elim (throw "") pure) (← (entries info.dst.strides).elim (throw "") pure)
    let sp : PosSrc ← if info.padBefore.isEmpty then pure (.dims 0 sdims)
      else do
        let stream ← srcStream sdims info.padBefore info.padAfter
        checkBounds st "" (stream.filterMap id)
        pure (.list stream.toArray)
    if sp.count != inner ddims then throw ""
    if info.padBefore.isEmpty && !dimsInBounds st sdims 0 then throw ""
    if !dimsInBounds dt ddims 0 then throw ""
    pure (sb, sp, db, PosSrc.dims 0 ddims)
  match r with
  | .ok x => some x
  | .error _ => none

/-- A DMA whose patterns are known before running: its source stream (`none` is a padded zero)
and destination positions, listed. -/
def IProgram.staticDma (ip : IProgram) (v : Nat) :
    Option (Nat × List (Option Int) × Nat × List Int) :=
  (ip.staticDmaPat v).map fun (sb, sp, db, dp) => (sb, sp.toList, db, dp.toList.filterMap id)

theorem IProgram.staticDmaPat_none {ip : IProgram} {v : Nat} (h : ip.staticDma v = none) :
    ip.staticDmaPat v = none := by
  simpa [IProgram.staticDma] using h

/-! ### Footprints -/

/-- What the footprint of a body knows before running: the values of its ops computed from
constants, and the buffer each memref value names. -/
structure FpSt where
  vals : Std.HashMap ValuePtr Val := {}
  localBuf : Std.HashMap ValuePtr Nat := {}

/-- The buffer a memref value of event `v`'s body names, as known before running. -/
def IProgram.fpBufOf (ip : IProgram) (v : Nat) (st : FpSt) (o : ValuePtr) : Option Nat :=
  st.localBuf[o]? <|> ip.envBuf v o

/-- A value of event `v`'s body, as known before running. -/
def IProgram.fpValOf (ip : IProgram) (v : Nat) (st : FpSt) (o : ValuePtr) : Option Val :=
  st.vals[o]? <|> (ip.ctxs[v]!.env[o]? >>= fun | .val x => some x | _ => none)

/-- The linear position of indices `idx` in buffer `b`, as known before running. -/
def IProgram.fpIndex (ip : IProgram) (v : Nat) (st : FpSt) (b : Nat) (idx : List ValuePtr) :
    Option Int :=
  let t := ip.buffers[b]!.type
  if idx.length != t.shape.length then none
  else match idx.mapM fun i => ip.fpValOf v st i >>= Val.toInt? with
    | some ns => some ((ns.zip t.strides).foldl (fun q (n, stv) => q + n * stv) 0)
    | none => none

def IProgram.wholeOf (ip : IProgram) (b : Nat) : List (Int × Int) :=
  [(0, (ip.buffers[b]!.type.numel : Int))]

/-- A read at the place `index` gives, or anywhere in the buffer. -/
def IProgram.fpRead (ip : IProgram) (b : Nat) (q : Option Int) : List RAcc :=
  match q with
  | some q => [⟨b, .read, [(q, q + 1)]⟩]
  | none => [⟨b, .read, ip.wholeOf b⟩]

/-- A write at the place `index` gives; or anywhere in the buffer, and the others keep what they
held (so they are read). -/
def IProgram.fpWrite (ip : IProgram) (b : Nat) (q : Option Int) : List RAcc :=
  match q with
  | some q => [⟨b, .write, [(q, q + 1)]⟩]
  | none => [⟨b, .write, ip.wholeOf b⟩, ⟨b, .read, ip.wholeOf b⟩]

def IProgram.fpArith (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (st : FpSt)
    (inner : OperationPtr) : FpSt :=
  let ins := (inner.getOperands! ctx).toList.map fun o => (ip.fpValOf v st o).getD .undef
  match ins.mapM toRuntime? with
  | some rs =>
    match evalArith ctx inner rs.toArray with
    | .ok results => { st with vals := insertResults st.vals inner results.size fun i => results[i]?.map .rv }
    | .error _ => st
  | none => st

/-- The place an `affine.load` / `affine.store` addresses, as known before running. -/
def IProgram.fpAffineIndex (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (st : FpSt)
    (inner : OperationPtr) (b first : Nat) : Option Int :=
  let operands := inner.getOperands! ctx
  match (operands.extract first operands.size).toList.mapM (fun o => ip.fpValOf v st o >>= Val.toInt?) with
  | none => none
  | some ns =>
    match affineIndices ctx inner ns with
    | .error _ => none
    | .ok idx =>
      let t := ip.buffers[b]!.type
      if idx.length != t.shape.length then none
      else some ((idx.zip t.strides).foldl (fun q (n, stv) => q + n * stv) 0)

/-- One op of event `v`'s body: what it reads and writes, as far as is known before running
(`footprintsR`), and what is then known after it. -/
def IProgram.opFootprint (ctx : IRContext OpCode) (ip : IProgram) (v : Nat)
    (bpos : Std.HashMap ValuePtr (Nat × Array Int)) (st : FpSt) (inner : OperationPtr) :
    FpSt × List RAcc :=
  let c := ip.ctxs[v]!
  let iname := opName ctx inner
  let operands := inner.getOperands! ctx
  let bufOf := ip.fpBufOf v st
  match opKind ctx bpos inner with
  | .alloc =>
    match c.allocBufs[inner]? with
    | some b => ({ st with localBuf := st.localBuf.insert (.opResult ⟨inner, 0⟩) b }, [])
    | none => (st, [])
  | .view =>
    let st := match operands[0]? >>= bufOf with
      | some b => { st with localBuf := st.localBuf.insert (.opResult ⟨inner, 0⟩) b }
      | none => st
    -- `memref.reshape` reads its shape operand.
    let acc := if iname == "memref.reshape" then
        match operands[1]? >>= ip.fpBufOf v st with
        | some b => [⟨b, .read, ip.wholeOf b⟩]
        | none => []
      else []
    (st, acc)
  | .dealloc =>
    -- D17: it writes the whole buffer; and reads it, as it leaves the contents as they were.
    match operands[0]? >>= bufOf with
    | some b => (st, ip.fpWrite b none)
    | none => (st, [])
  | .load =>
    match operands[0]? >>= bufOf with
    | some b => (st, ip.fpRead b (ip.fpIndex v st b (operands.extract 1 operands.size).toList))
    | none => (st, [])
  | .store =>
    match operands[1]? >>= bufOf with
    | some b => (st, ip.fpWrite b (ip.fpIndex v st b (operands.extract 2 operands.size).toList))
    | none => (st, [])
  | .affineLoad =>
    match operands[0]? >>= bufOf with
    | some b => (st, ip.fpRead b (ip.fpAffineIndex ctx v st inner b 1))
    | none => (st, [])
  | .affineStore =>
    match operands[1]? >>= bufOf with
    | some b => (st, ip.fpWrite b (ip.fpAffineIndex ctx v st inner b 2))
    | none => (st, [])
  | .arith => (ip.fpArith ctx v st inner, [])
  | .affineApply => (st, [])
  | .copyLike =>
    let acc := match copyLike ctx inner with
      | some (sv, dv) =>
        let (a, pa) := bpos[sv]!
        let (b, pb) := bpos[dv]!
        [⟨a, .read, runsOf pa.toList⟩, ⟨b, .write, runsOf pb.toList⟩]
      | none => []
    -- The buffer of `bufferization.to_tensor`'s result: as `execCopyLike` has it.
    let st := if iname == "bufferization.to_tensor" then
        match copyLike ctx inner with
        | some (_, dv) => { st with localBuf := st.localBuf.insert (.opResult ⟨inner, 0⟩) bpos[dv]!.1 }
        | none => st
      else st
    (st, acc)
  | .elementwise =>
    -- D22b: the elements of its operands, read; those of what it writes, written.
    let unread := unreadOutputs ctx inner
    let reads := (operands.filter (fun o => isMemRefType (o.getType! ctx) && !unread.contains o)).toList.map
      fun o => let (b, ps) := bpos[o]!; (⟨b, .read, runsOf ps.toList⟩ : RAcc)
    let writes := (writtenOperands ctx inner).toList.filterMap fun o =>
      (bpos[o]?).map fun (b, ps) => (⟨b, .write, runsOf ps.toList⟩ : RAcc)
    (st, reads ++ writes)
  | .other =>
    let unread := unreadOutputs ctx inner
    let reads := (((memrefOperands ctx inner).filter (!unread.contains ·)).filterMap bufOf).toList.map
      fun b => (⟨b, .read, ip.wholeOf b⟩ : RAcc)
    let writes := (writtenBuffers ctx inner bufOf).toList.map fun b => (⟨b, .write, ip.wholeOf b⟩ : RAcc)
    (st, reads ++ writes)

/-- The value of a value from outside event `v`'s body, known before running. -/
def IProgram.envVal (ip : IProgram) (v : Nat) (o : ValuePtr) : Option Val :=
  ip.ctxs[v]!.env[o]? >>= fun | .val x => some x | _ => none

/-- What DMA `v` reads and writes, from what is known before running, and problems in it. Known
patterns (whole views included): the streams themselves. Otherwise its buffers as far as they are
known; an access whose elements are not known is the whole buffer (D23), and a destination
written only in part is read as well, as its other elements keep what they held. -/
def IProgram.dmaFootprint (ip : IProgram) (v : Nat) : List RAcc × List String :=
  let whole (b : Nat) : List (Int × Int) := [(0, (ip.buffers[b]!.type.numel : Int))]
  match ip.staticDmaPat v with
  | some (sb, sp, db, dp) => ([⟨sb, .read, sp.runs⟩, ⟨db, .write, dp.runs⟩], [])
  | none =>
    let info := ip.dmas[v]!
    match ip.envBuf v info.src.memref, ip.envBuf v info.dst.memref with
    | some sb, some db =>
      let st := ip.buffers[sb]!.type
      let dt := ip.buffers[db]!.type
      match dmaKnown (ip.envVal v) info with
      | none => ([⟨sb, .read, whole sb⟩, ⟨db, .write, whole db⟩, ⟨db, .read, whole db⟩], [])
      | some e =>
        match dmaPattern info st dt e with
        | .error m => ([⟨sb, .read, whole sb⟩, ⟨db, .write, whole db⟩], [s!"invalid air.dma_memcpy_nd: {m}"])
        | .ok (stream, dpos) =>
          let reads := stream.filterMap id
          let lenIssue := if stream.length != dpos.length then
              [s!"invalid air.dma_memcpy_nd: the source stream has {stream.length} element(s) but the destination pattern {dpos.length} (D20)"]
            else []
          let rIssue := match checkBounds st ip.buffers[sb]!.name reads with
            | .error m => [s!"air.dma_memcpy_nd reads out of bounds: {m}"]
            | .ok _ => []
          let wIssue := match checkBounds dt ip.buffers[db]!.name dpos with
            | .error m => [s!"air.dma_memcpy_nd writes out of bounds: {m}"]
            | .ok _ => []
          ([⟨sb, .read, runsOf reads⟩, ⟨db, .write, runsOf dpos⟩], lenIssue ++ rIssue ++ wIssue)
    | _, _ => ([], [])

/-- What event `v` (`e`) reads and writes, from what is known before running, and problems in it. -/
def IProgram.eventFootprint (ctx : IRContext OpCode) (ip : IProgram) (v : Nat) (e : Event) :
    List RAcc × List String :=
  match e.kind with
  | .dma | .dmaBlocking => ip.dmaFootprint v
  | .execute | .syncOp =>
    ((e.body.foldl (fun (st, acc) inner =>
      let (st, a) := ip.opFootprint ctx v (ip.bodyPositions ctx v) st inner
      (st, acc ++ a)) (({} : FpSt), ([] : List RAcc))).2, [])
  | _ => ([], [])

/-- What each event reads and writes, from what is known before running: constants, host
arithmetic (loop induction variables included), the scalar arguments given. An access whose
elements are not known is the whole buffer (D23). Also returns problems inside single DMAs. -/
def IProgram.footprintsR (ctx : IRContext OpCode) (ip : IProgram) :
    Array (List RAcc) × Array EventIssue :=
  let n := ip.prog.events.size
  let rs := (List.range n).map fun v => ip.eventFootprint ctx v ip.prog.events[v]!
  (rs.toArray.map (·.1), ((List.range n).zip rs).toArray.flatMap fun (v, r) => r.2.toArray.map (⟨v, ·⟩))

/-- The footprints as positions (`footprintsR`'s ranges listed). -/
def IProgram.footprints (ctx : IRContext OpCode) (ip : IProgram) :
    Array (List Access) × Array EventIssue :=
  let (r, i) := ip.footprintsR ctx
  (r.map (·.map RAcc.toAccess), i)

/-- The races, with a witness each: exactly `races` (proven exact by `raceFreeB_iff`). -/
def IProgram.raceReports (ip : IProgram) (fps : Array (List Access)) : List RaceReport :=
  let fp : Footprint := fun v => fps[v]?.getD []
  (races ip.prog.graph fp).filterMap fun (u, v) => do
    for a in fp u do
      for b in fp v do
        if a.conflictsB b then
          let bs : Std.HashSet Int := Std.HashSet.ofList b.elems
          if let some x := a.elems.find? bs.contains then
            let kind := match a.kind, b.kind with
              | .write, .read => "RAW" | .read, .write => "WAR" | _, _ => "WAW"
            return { first := u, second := v, kind, buffer := ip.buffers[a.buf]!.name, element := x }
    none

end

end AirFormal
