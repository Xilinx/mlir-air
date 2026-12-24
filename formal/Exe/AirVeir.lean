import Veir.Input
import Veir.Printer
import AirFormal.Rewrite
import AirFormal.Instance
import AirFormal.Channels
import AirFormal.ChanGlue
import AirFormal.AieCert
import AirFormal.Running
import AirFormal.LoopTemplate
import AirFormal.LoopDeadGen
import AirFormal.TokRace
import AirFormal.Permute
import AirFormal.GlueBlock
import AirFormal.Derive
import AirFormal.TokPrune
import AirFormal.ArgSplit
-- Proofs no command uses: imported so that every build checks them.
import AirFormal.GlueFacts
import AirFormal.GlueFrame
import AirFormal.GlueExec
import AirFormal.Schedule

/-! # `air-veir`: AIR async programs in VeIR

See `formal/README.md` for what each command establishes and what it does not. -/

open Veir
open AirFormal

def usage : String :=
"Usage: air-veir <command> [options] <file> [<file>]

Read MLIR-AIR in MLIR's generic form (`air-opt --mlir-print-op-generic`) and work on its
async events and the memory they touch: functions whose body is air.execute, air.wait_all,
air.dma_memcpy_nd, arith and memref.alloc, with air.execute bodies of arith, memref and
(uninterpreted) linalg operations. Anything else is refused with a diagnostic. See
formal/docs/SEMANTICS.md for what each construct means here.

Commands:
  graph <file>         print each function's event graph, the edges the
                       transitive reduction keeps, and any read of an execute's
                       result that is not ordered after it
  run <file>           interpret each function: the values every air.execute
                       yields in program order, and whether every finishing
                       order the dependencies allow computes the same thing
  races <file>         print every pair of events that read and write a common
                       element without a token path between them (RAW, WAR,
                       WAW), and problems inside single DMAs; exit 1 if any.
                       A function whose loop bounds are not known, or that is
                       too large to instantiate, is checked through a loop
                       template: race-free for every trip count, or the pair
                       not established
  template <file>      print each function's loop template: its
                       events, edges and footprints, and the certificate
  print <file>         read the module and print it back in MLIR's generic form
  reduce <file>        print the module with each event's dependency operands
                       reduced as air-dependency-canonicalize reduces them
  check <before> <after>
                       check that two versions of a module have the same events
                       and order them identically (sameReach, proven sound in
                       AirFormal.DepGraph); otherwise print an order one allows
                       and the other forbids, and whether the second only adds
                       order (keepsReach)
  aie <file>           explore every aie.device (after air-to-aie and
                       airrt-to-npu; formal/docs/AIE_SEMANTICS.md): every interleaving
                       of locks, DMA transfers, cores and the runtime sequence.
                       Prints a deadlock with a run reaching it, and the distinct
                       outcomes of host memory; exit 1 if either is wrong
  aie-cores <file>     each core of every aie.device as the model's program (T16:
                       calls to funcs with a body inlined), to compare two versions
                       of a device core by core
  framing <file>       test that each label's effect stays within its footprint, on the
                       executions the model proposes (not a proof: Chan.LFramed is assumed
                       by the proven checks)
  outcome <file>       one complete run's host memory per function, printed as
                       `aie` prints it (for a race-free program, its only outcome)

Options:
  --allow-unregistered-dialect   accepted and ignored: VeIR registers no `air` operation, so
                                 operations it does not register are always read (as
                                 unregistered operations; the model refuses those it has no
                                 meaning for)
  --max-orders=<n>               stop enumerating finishing orders after n (default 100000)
  --max-states=<n>               aie: stop exploring after n states (default 200000)
  --no-por                       aie: never fall back to partial-order reduction
  --all-outcomes                 aie: print every distinct outcome (default: the first 4)
  --args=<i,j,...>               values of the function's scalar (index, integer) arguments,
                                 in order; `?` leaves one unknown. `run` uses 0 for unknown
                                 ones; `races` treats them as unknown, so the accesses they
                                 shape cover their whole buffer, and splits those that only
                                 branches compare with constants into classes of values,
                                 one value checked for each
  --mem=<i>:<v,v,...>            contents of the i-th memref argument (counting memref
  --mem=<i>@<file>               arguments only), as integers; from a file, separated by
                                 commas or white space. Loop bounds and branch conditions
                                 computed on the device from them are followed (D59); the
                                 verdicts hold for that input
  --help                         print this message"

structure Args where
  command : String
  files : List String
  allowUnregistered : Bool := true
  maxOrders : Nat := 100000
  maxStates : Nat := 200000
  por : Bool := true
  allOutcomes : Bool := false
  scalarArgs : Option (List (Option Int)) := none
  /-- `--mem` options, as given. -/
  memSpecs : List String := []
  /-- Contents of memref arguments, by position among the memref arguments (D59), read from
  `memSpecs` by `loadArgData`. -/
  argData : Std.HashMap Nat (Array Int) := {}

/-- Integers separated by commas, spaces or newlines. -/
def parseInts (txt : String) : Option (Array Int) :=
  let words := (txt.split fun c => c == ',' || c == ' ' || c == '\n' || c == '\t' || c == '\r').toList
  ((words.map (·.toString)).filter (· ≠ "")).toArray.mapM String.toInt?

def parseArgs (args : List String) : Except String Args := do
  let mut positional : List String := []
  let mut allowUnregistered := true
  let mut maxOrders := 100000
  let mut maxStates := 200000
  let mut por := true
  let mut allOutcomes := false
  let mut scalarArgs : Option (List (Option Int)) := none
  let mut memSpecs : List String := []
  for a in args do
    if a == "--allow-unregistered-dialect" then allowUnregistered := true
    else if a.startsWith "--max-orders=" then
      let some n := (a.drop "--max-orders=".length).toString.toNat?
        | throw s!"invalid {a}"
      maxOrders := n
    else if a == "--no-por" then por := false
    else if a == "--all-outcomes" then allOutcomes := true
    else if a.startsWith "--max-states=" then
      let some n := (a.drop "--max-states=".length).toString.toNat?
        | throw s!"invalid {a}"
      maxStates := n
    else if a.startsWith "--args=" then
      -- `?` leaves an argument unknown.
      let some xs := ((a.drop "--args=".length).toString.splitOn ",").mapM fun w =>
          if w == "?" then some none else (String.toInt? w).map some
        | throw s!"invalid {a}"
      scalarArgs := some xs
    else if a.startsWith "--mem=" then
      -- `--mem=<i>:<v,v,...>` or `--mem=<i>@<file>`, read below.
      memSpecs := memSpecs ++ [(a.drop "--mem=".length).toString]
    else if a.startsWith "-" then throw s!"unknown option {a}"
    else positional := positional ++ [a]
  match positional with
  | command :: files => return { command, files, allowUnregistered, maxOrders, maxStates, por, allOutcomes, scalarArgs,
                                 memSpecs }
  | [] => throw "expected a command"

/-- Read `--mem=<i>:<v,v,...>` and `--mem=<i>@<file>`: the contents of the `i`-th memref argument. -/
def loadArgData (args : Args) : IO Args := do
  let mut data : Std.HashMap Nat (Array Int) := {}
  for m in args.memSpecs do
    let (iTxt, rest, fromFile) := match m.splitOn "@", m.splitOn ":" with
      | i :: r, _ => if i.toNat?.isSome && !r.isEmpty then (i, "@".intercalate r, true) else
          match m.splitOn ":" with
          | [i, r] => (i, r, false)
          | _ => ("", "", false)
      | _, _ => ("", "", false)
    let some i := iTxt.toNat? | throw (IO.userError s!"invalid --mem={m}: expected <i>:<values> or <i>@<file>")
    let txt ← if fromFile then IO.FS.readFile rest else pure rest
    let some vs := parseInts txt | throw (IO.userError s!"invalid --mem={m}: expected integers")
    data := data.insert i vs
  return { args with argData := data }

/-- The `func.func`s at the top level of a module. -/
def topLevelFuncs (ctx : IRContext OpCode) (top : OperationPtr) : Array OperationPtr :=
  if top.getNumRegions! ctx = 0 then #[] else
  match (top.getRegion! ctx 0).getFirstBlock! ctx with
  | none => #[]
  | some block => (blockOps ctx block).filter fun op =>
    -- A declaration (`func.func private @f(...)`, no body) has nothing to analyse.
    op.getOpType! ctx == .func .func && ((op.getRegion! ctx 0).getFirstBlock! ctx).isSome

def funcName (ctx : IRContext OpCode) (func : OperationPtr) : String :=
  String.fromUTF8! (func.getProperties! ctx (OpCode.func Func.func)).sym_name.value

/-- VeIR's `arith.constant` holds only integers and `index`. Rename every
`arith.constant` whose result is not an integer or `index` (floats, dense vectors) to the
unregistered `veir.opaque_constant`, whose value the model treats as opaque (D22). Only lines in
MLIR's generic form are rewritten, and only when VeIR refused the file for this reason. -/
def renameNonIntegerConstants (text : String) : String :=
  "\n".intercalate <| (text.splitOn "\n").map fun line =>
    if (line.splitOn "\"arith.constant\"()").length > 1 then
      let ty := ((line.splitOn "() -> ").getLast?.getD "").trimAscii.toString
      let isInt := ty == "index" || (ty.startsWith "i" && (ty.drop 1).toString.toNat?.isSome)
      if isInt then line else line.replace "\"arith.constant\"()" "\"veir.opaque_constant\"()"
    else line

def load (args : Args) (file : String) : IO (WfIRContext OpCode × OperationPtr) := do
  -- MLIR syntax VeIR's parser does not read, rewritten into syntax it does (`AirFormal.Syntax`).
  let content₀ := AirFormal.Syntax.normalize (← IO.FS.readBinFile file)
  let floatRefused (e : String) := (e.splitOn "expected 'value' to be an integer or index attribute").length > 1
  -- First try as written; if VeIR refuses a non-integer arith.constant, retry with non-integer constants renamed.
  let content ← match Veir.Input.parseSourceString content₀ file args.allowUnregistered with
    | .error e =>
      if floatRefused e && args.allowUnregistered then
        IO.eprintln s!"warning: {file}: VeIR's arith.constant holds integers only; non-integer constants read as opaque values"
        pure (renameNonIntegerConstants (String.fromUTF8! content₀)).toUTF8
      else pure content₀
    | .ok _ => pure content₀
  match Veir.Input.parseSourceString content file args.allowUnregistered with
  | .ok (ctx, top, _) => return (ctx, top)
  | .error e =>
    -- VeIR's verifier refuses `index` operands to arith integer ops, which MLIR allows
    -- (a known VeIR limitation). The model computes on `index` values, so read the program
    -- without VeIR's verifier in that case only, and say so.
    let isIndex := (e.splitOn "to have integer type").length > 1
    -- VeIR does not know that unregistered ops such as aie.next_bd may end a block.
    let isTerm := (e.splitOn "Expected the last operation of a block to be a terminator").length > 1
    if isIndex || isTerm then
      match Veir.Input.parseSourceString content file args.allowUnregistered (verifyAfterParse := false) with
      | .ok (ctx, top, _) =>
        let why := if isIndex then "rejects arith on index"
          else "requires a registered terminator at the end of each block"
        IO.eprintln s!"warning: {file}: VeIR's verifier {why}; read without it"
        return (ctx, top)
      | .error _ => throw (IO.userError e)
    else throw (IO.userError e)

def kindName : EventKind → String
  | .execute => "air.execute"
  | .waitAll => "air.wait_all async"
  | .waitAllBlocking => "air.wait_all (blocking)"
  | .dma => "air.dma_memcpy_nd"
  | .dmaBlocking => "air.dma_memcpy_nd (blocking)"
  | .put => "air.channel.put"
  | .putBlocking => "air.channel.put (sync)"
  | .get => "air.channel.get"
  | .getBlocking => "air.channel.get (sync)"
  | .scopeStart => "start of a hierarchy op"
  | .scopeEnd => "end of a hierarchy op"
  | .scopeEndBlocking => "end of a hierarchy op (sync)"
  | .syncOp => "a synchronous op"
  | .issue => "air.channel.issue"
  | .issueBlocking => "air.channel.issue (sync)"
  | .decide => "control-flow decision"

/-- An event as reports name it: its kind, and for a synchronous op the op itself (a call with its
callee), so that two reported ops can be told apart. -/
def eventName (ctx : IRContext OpCode) (e : Event) : String :=
  if e.kind != .syncOp then kindName e.kind else
    let n := opName ctx e.op
    if n == "func.call" then s!"func.call @{(Aie.symProp ctx e.op "callee").getD "?"}" else n

/-- Instantiate a function's events (AirFormal.Instance), with the scalar arguments given. -/
def extractOrThrow (ctx : IRContext OpCode) (func : OperationPtr) (scalars : List (Option Int) := []) :
    IO IProgram := do
  match instantiate ctx func scalars with
  | .ok ip =>
    let ip := ip.sizeBarePointers ctx
    unless ip.prog.graph.forwardB do
      throw (IO.userError s!"@{funcName ctx func}: the event graph is not topologically numbered")
    unless ip.decides.isEmpty do
      throw (IO.userError s!"@{funcName ctx func}: control flow on values events compute (D59) is \
        supported by races, run and outcome only")
    return ip
  | .error e => throw (IO.userError s!"@{funcName ctx func}: {e}")

/-- Instantiate with run-time control flow (D59, `AirFormal.Running`), on the memref contents given;
also returns the line saying what is known of the decisions, if there are any. -/
def extractRunningOnce (args : Args) (ctx : IRContext OpCode) (func : OperationPtr)
    (scalars : List (Option Int)) (partialOk : Bool) (keepShared : List OperationPtr) :
    IO (IProgram × Option String) := do
  let name := funcName ctx func
  match instantiateRunning ctx func scalars args.argData (keepShared := keepShared) with
  | .error e => throw (IO.userError s!"@{name}: {e}")
  | .ok (ip, _, status) =>
    unless ip.prog.graph.forwardB do
      throw (IO.userError s!"@{name}: the event graph is not topologically numbered")
    for (j, vs) in args.argData.toList do
      let some b := ip.argBufs[j]? | throw (IO.userError s!"@{name}: --mem={j}: there are {ip.argBufs.size} memref argument(s)")
      let t := ip.buffers[b]!.type
      if t.bitwidth == 0 then throw (IO.userError s!"@{name}: --mem={j}: only integer buffers can be given")
      -- A bare pointer (D63) takes any length; positions past the values given hold 0.
      if !t.unranked && vs.size != t.numel then
        throw (IO.userError s!"@{name}: --mem={j}: {vs.size} value(s) for {t.numel} element(s)")
    let values (d : Decision) : String :=
      let ev := ip.prog.events[d.event]!
      let vs := (d.reads.zip (d.values.getD [])).map fun ((e, _), n) => s!"event {e} = {n}"
      s!"'{opName ctx ev.op}'{pathStr ip.ctxs[d.event]!.path} ({", ".intercalate vs})"
    let all := ip.decides ++ ip.offsets.filter (·.values.isSome)
    let shown := (all.toList.take 6).map values
    let more := if all.size > 6 then s!", and {all.size - 6} more" else ""
    -- D59 decisions and D62 transfer values, counted apart.
    let kinds := s!"{ip.decides.size} control-flow decision(s), {all.size - ip.decides.size} transfer value(s) (D62)"
    if let .undetermined what := status then
      if !partialOk then
        throw (IO.userError s!"@{name}: {what}: the value deciding it (D59) is not computed in the \
          execution proposed for the part of the program before it (see `races`)")
    let line := match status with
      | .none => none
      | .undetermined what => some s!"  control flow on values events compute (D59): the value deciding \
          {what} is not computed in the execution proposed for the part of the program before it. \
          Below, the verdicts for that part alone, instantiated up to the decisions not known; a \
          deadlock there may come from what those decisions control, which is left out"
      | .proven _ => some s!"  values events compute, read by control flow (D59) and transfers (D62): {kinds}: \
          {"; ".intercalate shown}{more}. Every execution reads these values (proven, Chan.decision_readsRF)"
      | .notEstablished _ why => some s!"  values events compute, read by control flow (D59) and transfers (D62): {kinds}: \
          {"; ".intercalate shown}{more}. These are the values one execution computes; that every \
          execution reads them is not established ({why}), so the verdicts below are for this control flow"
    return (ip, line)

/-- D72: the allocs whose copies, on some order of the puts (D52), are not shown written before
they are read. A model that cannot be built, or does not complete, shows none of them. -/
def unkilledAllocs (ctx : IRContext OpCode) (ip : IProgram) : List OperationPtr := Id.run do
  let all := (ip.scratchCopies.toList.map (·.2.1)).eraseDups
  let .ok ca := ip.analyzeChannels | return all
  let .ok orders := ip.putOrders ca | return all
  let (fps0, _) := ip.footprintsR ctx
  let mut out : List OperationPtr := []
  for o in orders do
    let .ok cm := ip.chanModel ca o | return all
    -- D72's check is on the element program.
    if cm.nElems > maxElems then return all
    let fp := ip.labelRFp ca cm fps0
    let cv := cm.verdict fp (checkRaces := false)
    if cv.completes != some true then return all
    out := (out ++ cm.unkilled ip fp cv.trace.get).eraseDups
  return out

/-- `extractRunningOnce`, with each core's copy of a scratch buffer (D72) where every copy is
written before it is read; the other allocs are kept shared, and the program extracted again. -/
def extractRunning (args : Args) (ctx : IRContext OpCode) (func : OperationPtr) (scalars : List (Option Int))
    (partialOk : Bool := false) : IO (IProgram × Option String) := do
  let mut keep : List OperationPtr := []
  -- Each round keeps at least one more alloc shared, or ends.
  let timing := (← IO.getEnv "VEIR_TIMING").isSome
  let t0 ← IO.monoMsNow
  for round in [0:(nestedOps ctx func).size + 1] do
    let (ip, line) ← extractRunningOnce args ctx func scalars partialOk keep
    if timing then
      IO.eprintln s!"[timing] D72 round {round}: {ip.prog.events.size} events, \
        {ip.scratchCopies.size} copies, {keep.length} kept shared: {(← IO.monoMsNow) - t0} ms"
    if ip.scratchCopies.isEmpty then
      let note := if keep.isEmpty then none else
        some s!"  D72: {keep.length} buffer(s) outside a herd shared by its cores: a copy per core \
          is not shown to be written before it is read"
      return (ip, match line, note with
        | some l, some n => some (l ++ "\n" ++ n)
        | l, n => l <|> n)
    let bad := unkilledAllocs ctx ip
    if bad.isEmpty then
      let n := (ip.scratchCopies.toList.map (·.2.1)).eraseDups.length
      let note := s!"  D72: {n} buffer(s) outside a herd, one copy per core: every copy is written \
        before it is read, so what it holds before is never seen, in every complete execution \
        (proven, Chan.scratch_irrelevant_of_killsOk)\
        {if keep.isEmpty then "" else s!"; {keep.length} other(s) shared by the cores: a copy per core is not shown to be written before it is read"}"
      return (ip, some (match line with | some l => l ++ "\n" ++ note | none => note))
    keep := keep ++ bad
  throw (IO.userError s!"@{funcName ctx func}: internal error: D72 did not settle")
def runScalars (args : Args) : List (Option Int) :=
  (args.scalarArgs.getD []).map (fun x => some (x.getD 0)) ++ List.replicate 64 (some 0)

/-- A value as MLIR would write it. -/
def showValue : RuntimeValue → String
  | .int w (.val b) => s!"{b.toInt} : i{w}"
  | .int w .poison => s!"poison : i{w}"
  | r => toString r

/-- A value as MLIR would write it. -/
def showMemVal : Val → String
  | .rv r => showValue r
  | x => showVal x

/-- What a run computed: each execute's yielded values, the final contents of the argument
buffers, or the fault. -/
def outcome (ip : IProgram) (s : MState) : String :=
  match s.fault with
  | some f => s!"fault: {f}"
  | none =>
    let p := ip.prog
    let parts := (List.range p.events.size).filterMap fun v =>
      let e := p.events[v]!
      if e.kind ≠ .execute || e.yields.isEmpty then none else
        let vals := (List.range e.yields.size).map fun i =>
          match s.results[(v, i + 1)]? with
          | some r => showMemVal r
          | none => "?"
        some s!"event {v} = {vals}"
    let mems := ip.argBufs.toList.map fun b =>
      let buf := ip.buffers[b]!
      let n := buf.type.numel
      let vals := (List.range n).map fun (q : Nat) => showMemVal (s.mem[(b, (q : Int))]?.getD .undef)
      if n ≤ 64 then s!"{buf.name} = {vals}" else s!"{buf.name} = <{n} elements, hash {hash (toString vals) % 1000000}>"
    let all := parts ++ mems
    if all.isEmpty then "no values" else ", ".intercalate all

def cmdGraph (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  for func in topLevelFuncs ctx.raw top do
    let ip ← extractOrThrow ctx.raw func (args.scalarArgs.getD [])
    let p := ip.prog
    IO.println s!"@{funcName ctx.raw func}: {p.events.size} event(s)"
    let keep := p.reducedOperands
    for e in p.events, v in [0:p.events.size] do
      let ops := e.operandEvents.toList
      let kept := ((e.operandEvents.zip keep[v]!).filterMap fun (u, k) => if k then some u else none).toList
      IO.println s!"  event {v}{pathStr ip.ctxs[v]!.path}: {kindName e.kind} waits for {ops}, keeps {kept}\
        {if e.implicitDeps.isEmpty then "" else s!", after blocking {e.implicitDeps}"}\
        {if e.dataDeps.isEmpty then "" else s!", reads results of {e.dataDeps}"}"
    for (u, v) in p.unorderedReads do
      IO.println s!"  warning: event {v} reads a result of event {u} without waiting for it"

/-- The orders chosen for puts no token orders (D52), for messages. -/
def orderDesc (o : List (StreamKey × List Nat)) : String :=
  "; ".intercalate (o.filterMap fun ((c, _, _), evs) =>
    if evs.length > 1 then some s!"@{c}: events {evs}" else none)

/-- D82: the pairs of events that conflict, are not the two ends of a transfer, and that no token
path orders (`TokRace.tokRaceFree_of_tokRaceFreeCB`, `tokRaceFree_of_compact`), with the compacted
event footprints. -/
def d82Races (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel) (fps0 : Array (List RAcc)) :
    List (Nat × Nat) × (Nat → List RAcc) := Id.run do
  let p := ip.prog
  let n := p.graph.size
  -- D82: events ordered only through a channel are not ordered. Every conflicting pair, other
  -- than the two ends of a transfer, needs a token path (TokRace.tokRaceFree_of_tokRaceFreeCB).
  -- Each event's footprint, as ranges: what it touches itself, its channel pattern's positions
  -- (`IProgram.shapeAccess`: a get's padding included, the whole buffer when only known when it
  -- runs), and the results its start and finish read and write. Covering more is safe here.
  let fp := ip.labelRFp ca cm fps0
  let raw : Array (List RAcc) := (Array.range n).map fun v =>
    (fps0[v]?.getD []) ++ (match ip.endpointShape v with
      | .ok (some ep) => [ip.shapeAccess v ep]
      | _ => []) ++ fp (.start v) ++ fp (.finish v)
  -- Joined per buffer and kind (TokRace.tokRaceFree_of_compact).
  let compacted := raw.map compactAcc
  let fpE : Nat → List RAcc := fun v => compacted[v]?.getD []
  -- The two ends of each transfer, from one element per chunk of elements that share them.
  -- Every element has its block's put and gets.
  let reps : List Chan.Elem := cm.blocks.toList.map fun b => ⟨b.src, b.dsts, none, b.buffered⟩
  let mut endsSet : Std.HashSet (Nat × Nat) := {}
  for e in reps do
    if let some sEv := e.src then
      for d in e.dsts do
        if let some dEv := d then
          endsSet := (endsSet.insert (sEv, dEv)).insert (dEv, sEv)
  -- D54: an issue starts the transfer of the channel op it is paired with: it is that end too.
  for (w, i) in ca.issueOf.toList do
    for (a, b) in endsSet.toList do
      if a == w then endsSet := (endsSet.insert (i, b)).insert (b, i)
    endsSet := (endsSet.insert (w, i)).insert (i, w)
  let ex : Nat → Nat → Bool := fun u v => endsSet.contains (u, v)
  let nb := 1 + (List.range n).foldl (fun m v => (fpE v).foldl (fun m a => max m a.buf) m) 0
  -- `tokRaceFreeCB` is these pairs being none, every footprint's buffer below `nb` (true here):
  -- an access of single positions is compared with the events at those positions only.
  -- The indexes once (`tokCands` is `tokCandsOf` of them).
  let pts := ptIdx p.graph.size fpE
  let rng := bufIdx p.graph.size (fun v => (fpE v).filter fun a => !a.ranges.all isPt) nb
  let all := bufIdx p.graph.size fpE nb
  return ((tokRacesWith p.graph fpE ex (tokCandsOf pts rng all)).eraseDups, fpE)

def cmdRun (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  for func in topLevelFuncs ctx.raw top do
    let (ip, dline) ← extractRunning args ctx.raw func (runScalars args)
    let name := funcName ctx.raw func
    -- The proven model (AirFormal.ChanSem, ChanMem, ChanFast), built by AirFormal.ChanGlue.
    let ca ← match ip.analyzeChannels with
      | .ok ca => pure ca
      | .error e => throw (IO.userError s!"@{name}: {e}")
    let orders ← match ip.putOrders ca with
      | .ok os => pure os
      | .error e => do IO.println s!"@{name}: not covered: {e}"; continue
    -- Computed when a model is small enough to run.
    let fpsT : Thunk (Array (List RAcc)) := Thunk.mk fun _ => (ip.footprintsR ctx.raw).1
    let eventAt (v : Nat) := s!"event {v}{pathStr ip.ctxs[v]!.path} ({eventName ctx.raw ip.prog.events[v]!})"
    -- D52: one model per order of the puts no token orders; the program's executions are all of
    -- theirs.
    let mut lines : List String := []
    let mut outcomes : List (String × String) := []
    let mut header : Option String := none
    for o in orders do
      let tag := if orders.length > 1 then s!" [puts in order {orderDesc o}]" else ""
      let cm ← match ip.chanModel ca o with
        | .ok cm => pure cm
        | .error e => do header := header <|> some s!"not covered: {e}"; continue
      -- The values are computed element by element: past maxElems, nothing to compute them with.
      if cm.nElems > maxElems then
        -- Deadlock is still decided on the blocks (no footprints needed: `blocks_deadlock`).
        let cv := ip.blockVerdict ca cm #[] (checkRaces := false)
        if cv.completes == some false then
          header := header <|> some s!"deadlocks{tag} (see `races`)"
        else
          header := header <|> some s!"not covered: more than {maxElems} elements in transfers: too large to run element by element{tag}"
        continue
      let fps0 := fpsT.get
      let cv := ip.blockVerdict ca cm fps0
      if let some why := cv.refused then
        header := header <|> some s!"not covered: {why}{tag}"; continue
      match cv.completes with
      | some false => header := header <|> some s!"deadlocks{tag} (see `races`)"
      | none => header := header <|> some s!"internal error: the proposed execution failed its check{tag}"
      | some true =>
        let first := outcome ip (ip.runLabels ctx.raw ca cm cv.trace.get)
        if !outcomes.any (·.1 == first) then outcomes := outcomes ++ [(first, tag)]
        if cv.raceFree then
          let d82 := (d82Races ip ca cm fps0).1
          let thm := if cv.ctrace.isSome then "blocks_outcome, on chunks"
            else if cv.chunks.isSome then "Chan.outcome_uniqueCR, on chunks" else "Chan.outcome_uniqueR"
          if d82.isEmpty then
            lines := lines ++ [s!"  race-free: every execution ends with this memory ({thm}){tag}"]
          else
            lines := lines ++ [s!"  every execution ends with this memory ({thm}), but {d82.length} pair(s) of events are ordered only through a channel: races under D82 (see `races`){tag}"]
        else
          match cv.alt with
          | none => lines := lines ++ [s!"  races (see `races`): other executions may end differently{tag}"]
          | some (x, y, t2) =>
            let second := outcome ip (ip.runLabels ctx.raw ca cm t2)
            let names := cm.labelName eventAt
            if second == first then
              lines := lines ++ [s!"  races (see `races`); an execution with {names y} before {names x} ends the same{tag}"]
            else
              lines := lines ++ [s!"  races (see `races`); an execution with {names y} before {names x} ends differently: {second}{tag}"]
    match header with
    | some h => IO.println s!"@{name}: {h}"
    | none =>
      IO.println s!"@{name}: {(outcomes.head?.map (·.1)).getD "no outcome"}"
      if let some l := dline then IO.println l
      for l in lines.eraseDups do IO.println l
      for (o, tag) in outcomes.drop 1 do
        IO.println s!"  another order of puts ends differently (D52): {o}{tag}"

/-- D80: the iterations of the program's parallel loops (`scf.parallel`, `scf.forall`,
`affine.parallel`), each event's, from where it was instantiated, and which events block. -/
def d80Iters (ip : IProgram) : Chan.Iters :=
  let n := ip.prog.events.size
  let blkA := ip.prog.events.map (·.kind.blocking)
  let itA := (Array.range n).map fun v =>
    ((ip.ctxs[v]?.map (·.thread)).getD []).filterMap fun (f, L, pt) => if f then some (L, pt) else none
  Chan.Iters.ofArrays blkA itA

/-- The events whose start each label of `u` needs, among the tracked ones, as bits: a certificate
`Chan.ancOkB` checks. -/
def d80Anc (q : Chan.Prog) (u : List Chan.Label) (track : Nat → Bool) : Std.HashMap Chan.Label Nat := Id.run do
  let mut m : Std.HashMap Chan.Label Nat := {}
  for l in u do
    let own := match l with | .start v => if track v then 1 <<< v else 0 | _ => 0
    let bits := (Chan.hbPreds q l).foldl (fun acc z => acc ||| m.getD z 0) own
    m := m.insert l bits
  return m

/-- The iteration graph's edges, read from `anc`, each with the iteration that makes it:
`(A, A', B)`. -/
def d80Edges (n : Nat) (I : Chan.Iters) (anc : Chan.Label → Nat) : List (Chan.Node × Chan.Node × Chan.Node) := Id.run do
  let ev := (List.range n).filter fun e => !(I.it e).isEmpty
  let nodes := (ev.flatMap I.it).eraseDups
  let mut out : List (Chan.Node × Chan.Node × Chan.Node) := []
  for b in List.range n do
    if I.blk b then
      for A' in I.it b do
        let bits := anc (.finish b)
        for e in ev do
          if bits.testBit e then
            for B in I.it e do
              for A in nodes do
                if A.1 == B.1 && A != B && B != A' then out := (A, A', B) :: out
  return out.eraseDups

/-- Longest-path ranks of a graph, or none when it has a cycle. -/
def d80Ranks (nodes : List Chan.Node) (edges : List (Chan.Node × Chan.Node)) : Option (Std.HashMap Chan.Node Nat) := Id.run do
  let mut r : Std.HashMap Chan.Node Nat := nodes.foldl (fun m x => m.insert x 0) {}
  for _ in [0:nodes.length + 1] do
    let mut changed := false
    for (a, b) in edges do
      let ra := r.getD a 0
      if r.getD b 0 ≤ ra then
        r := r.insert b (ra + 1)
        changed := true
    if !changed then return some r
  return none

/-- A cycle of the iteration graph, as its edges with their witnesses. -/
def d80Cycle (edges : List (Chan.Node × Chan.Node × Chan.Node)) : Option (List (Chan.Node × Chan.Node × Chan.Node)) := Id.run do
  let starts := (edges.map (·.1)).eraseDups
  for s in starts do
    -- Breadth-first from `s`, remembering the edge into each node, until `s` is reached again.
    let mut prev : Std.HashMap Chan.Node (Chan.Node × Chan.Node × Chan.Node) := {}
    let mut frontier : List Chan.Node := [s]
    let mut found : Option (Chan.Node × Chan.Node × Chan.Node) := none
    for _ in [0:edges.length + 1] do
      if found.isSome || frontier.isEmpty then break
      let mut next : List Chan.Node := []
      for x in frontier do
        for (a, b, w) in edges do
          if a == x then
            if b == s && found.isNone then found := some (a, b, w)
            else if !prev.contains b && b != s then
              prev := prev.insert b (a, b, w)
              next := b :: next
      frontier := next
    if let some last := found then
      let mut path := [last]
      let mut cur := last.1
      for _ in [0:edges.length + 1] do
        if cur == s then break
        match prev[cur]? with
        | some ed => path := ed :: path; cur := ed.1
        | none => break
      return some path
  return none

/-- Orders to try for a deadlock: one placing each step's iteration before its witness, the
iterations' own order, and its reverse. -/
def d80Orders (nodes : List Chan.Node) (cycle : Option (List (Chan.Node × Chan.Node × Chan.Node))) :
    List (Chan.Node → Nat) := Id.run do
  let natural : Std.HashMap Chan.Node Nat := (nodes.zipIdx).foldl (fun m (x, i) => m.insert x i) {}
  let mut out : List (Chan.Node → Nat) := []
  if let some cyc := cycle then
    -- Sources get the lowest positions, witnesses the highest, the rest stay as they are.
    let srcs := cyc.map (·.1)
    let wits := cyc.map (·.2.2)
    let big := nodes.length + 1
    out := out ++ [fun x => if srcs.contains x then 0 else if wits.contains x then 2 * big + natural.getD x 0 else big + natural.getD x 0]
  out := out ++ [fun x => natural.getD x 0, fun x => nodes.length - natural.getD x 0]
  return out

/-- D80's verdict on one channel model: none when the program has no parallel loop or does not
complete when its iterations overlap. -/
def d80Lines (ip : IProgram) (cm : ChanModel) : List String := Id.run do
  let I := d80Iters ip
  let n := ip.prog.events.size
  let ev := (List.range n).filter fun e => !(I.it e).isEmpty
  if ev.isEmpty then return []
  let nodes := (ev.flatMap I.it).eraseDups
  let loops := (nodes.map (·.1)).eraseDups.length
  -- On blocks (`Chan.chunked_expand`, `Chan.valid_expand`), else the element program's chunking.
  let onBlocks := cm.blockRouteB ip
  let useChunks := onBlocks || (cm.nElems ≤ maxElems &&
    (let cp := cm.prog; let ch := cm.chunking
     ch.members.size < cp.elems.size && Chan.validB cp ch && Chan.wfB cp))
  if !useChunks && cm.nElems > maxElems then return []
  let q := if onBlocks then Chan.chunkProg cm.graph cm.blocks
    else if useChunks then Chan.chunked cm.prog cm.chunking else cm.prog
  let idx := Chan.buildIndex q
  let t := Chan.genTrace q idx
  if Chan.checkH q idx t != some true then return []
  let track : Nat → Bool := fun e => !(I.it e).isEmpty
  let ancM := d80Anc q t track
  let anc : Chan.Label → Nat := fun l => ancM.getD l 0
  let edges := d80Edges n I anc
  let thmF := if onBlocks then "Chan.d80_free_chunkedV, Chan.valid_expand" else if useChunks then "Chan.d80_free_chunked" else "Chan.d80_free"
  match d80Ranks nodes (edges.map fun (a, b, _) => (a, b)) with
  | some r =>
    if Chan.gssOkB q I t anc (fun x => r.getD x 0) then
      return [s!"  no deadlock in any order of the iterations of {loops} parallel loop(s) (proven, {thmF}; D80)"]
    else
      return [s!"  internal error: the D80 certificate does not check"]
  | none =>
    let thmD := if onBlocks then "Chan.d80_deadlock_chunkedV, Chan.valid_expand"
      else if useChunks then "Chan.d80_deadlock_chunked" else "Chan.d80_deadlock"
    for pos in d80Orders nodes (d80Cycle edges) do
      let qs := Chan.serialize q I pos
      let idx' := Chan.buildIndex qs
      let t' := Chan.genTrace qs idx'
      if Chan.checkH qs idx' t' == some false then
        let desc := (nodes.map (·.1)).eraseDups.map fun L =>
          let its := (nodes.filter (·.1 == L)).mergeSort (fun a b => pos a ≤ pos b)
          let first := (ev.find? fun e => (I.it e).any (·.1 == L)).getD 0
          s!"the parallel loop around event {first}{pathStr ((ip.ctxs[first]?.map (·.path)).getD [])}: " ++
            " then ".intercalate (its.map fun x => toString x.2)
        return [s!"  DEADLOCK under D80 (proven, {thmD}): the iterations of a parallel loop may run one at a time, and run so in this order no execution completes: {"; ".intercalate desc}"]
    return [s!"  error: not covered (D80): an order of the iterations of the parallel loops may deadlock; none tried does"]

/-- What `races` reports for one model (one order of the puts, D52): its proven verdicts. -/
def raceLines (ctx : IRContext OpCode) (ip : IProgram) (ca : ChanAnalysis) (cm : ChanModel)
    (fps0 : Array (List RAcc)) (eventAt : Nat → String) : List String := Id.run do
  let p := ip.prog
  let _ := ctx
  let mut out : List String := []
  let labelAt := cm.labelName eventAt
  let fp := ip.labelRFp ca cm fps0
  let cv := ip.blockVerdict ca cm fps0
  if let some why := cv.refused then return [s!"  not covered: {why}"]
  -- On blocks, counts are per block; the element program is not built.
  let onBlocks := cv.ctrace.isSome
  match cv.completes with
  | none => out := out ++ ["  internal error: the proposed execution failed its check"]
  | some false =>
    let fired : Std.HashSet Chan.Label := match cv.ctrace with
      | some tc => Std.HashSet.ofList tc
      | none => Std.HashSet.ofList cv.trace.get
    let unfinished := (List.range p.events.size).filter fun v => !fired.contains (.finish v)
    let firstWaiting : Option Nat := if onBlocks then (cm.waitingBlocks fired).2 else
      let cp := cm.prog
      ((List.range cp.elems.size).filter fun k =>
        match cp.elems[k]? with
        | some e => (List.range e.dsts.length).any (fun i => e.dsts[i]?.join.isSome && !Chan.gotH fired k i) ||
            e.src.isSome && !Chan.sentH fired k
        | none => false).head?
    let via := match cv.chunks with
      | some (n, m) => s!" [on {n} chunks of {m} elements: {if onBlocks then "blocks_deadlock" else "Chan.chunked_deadlock"}]"
      | none => ""
    out := out ++ [s!"  DEADLOCK (proven, Chan.checkH_false): no execution completes; these events never finish: {", ".intercalate (unfinished.map eventAt)}{via}"]
    if let some k := firstWaiting then
      out := out ++ [s!"  the first element that never moves: element {cm.posAt k} of {cm.slotNameAt k}"]
    -- Why, when the streams are unbalanced (a fragment of a program, D34).
    let (noPut, noGet) := if onBlocks then
        (cm.countBlocks (·.src.isNone), cm.countBlocks fun b => b.src.isSome && !b.buffered && b.dsts.any (·.isNone))
      else
        let cp := cm.prog
        (((List.range cp.elems.size).filter fun k => (cp.elems[k]?.map (·.src.isNone)).getD false).length,
         ((List.range cp.elems.size).filter fun k => match cp.elems[k]? with
          | some e => e.src.isSome && !e.buffered && e.dsts.any (·.isNone)
          | none => false).length)
    if noPut > 0 then
      out := out ++ [s!"  note: {noPut} element(s) that gets wait for no put provides"]
    if noGet > 0 then
      out := out ++ [s!"  note: {noGet} element(s) of puts no get takes (D34, D75)"]
  | some true =>
    let via := match cv.chunks with
      | some (n, m) => s!" [on {n} chunks of {m} elements: {if onBlocks then "blocks_sound" else "Chan.chunked_soundR"}]"
      | none => ""
    out := out ++ [s!"  no deadlock (proven, Chan.checkH_true): an execution completes, and every execution can (Chan.completes_from_anywhere){via}"]
    out := out ++ d80Lines ip cm
    -- D81, D75: elements of synchronous puts no get takes are left in the channel: an error.
    let left := if onBlocks then cm.countBlocks fun b => b.src.isSome && b.buffered && b.dsts.any (·.isNone)
      else
        let cp := cm.prog
        ((List.range cp.elems.size).filter fun k => match cp.elems[k]? with
          | some e => e.src.isSome && e.buffered && e.dsts.any (·.isNone)
          | none => false).length
    if left > 0 then
      out := out ++ [s!"  error: {left} element(s) of synchronous puts are never got: data left in the channel (D75, D81)"]
    let arr := if cv.witnesses.isEmpty then #[] else cv.trace.get.toArray
    let mut seen : Std.HashSet (Nat × Nat × String) := {}
    if !cv.raceFree && cv.witnesses.isEmpty then
      out := out ++ ["  race: the race check failed, and the reporter found no witness"]
    for ((i, j), n) in cv.witnesses.zipIdx do
      let thm := (cv.witnessThms[n]?).getD "Chan.witness_sound"
      -- Name the pair in event (program) order, not in the order this execution fired it.
      let (x, y) := if cm.owner arr[j]! < cm.owner arr[i]! then (arr[j]!, arr[i]!) else (arr[i]!, arr[j]!)
      let witness := (fp x).findSome? fun a => (fp y).findSome? fun b =>
        if a.buf == b.buf && (a.kind == .write || b.kind == .write) then
          (Chan.commonPos a b).map fun e =>
            let kind := match a.kind, b.kind with
              | .write, .read => "RAW" | .read, .write => "WAR" | _, _ => "WAW"
            (kind, if a.buf == ip.slotBuf then "an element in flight"
              else if a.buf == ip.resultBuf then "the results of an event"
              else ip.buffers[a.buf]!.name, e)
        else none
      if let some (kind, buffer, e) := witness then
        -- One message per pair of events and buffer.
        let key := (cm.owner x, cm.owner y, buffer)
        if !seen.contains key then
          seen := seen.insert key
          out := out ++ [s!"  race: {kind} on {buffer} element {e} between {labelAt x} and {labelAt y}, which no execution order fixes: another complete execution fires them the other way round ({thm})"]
    -- D82: events ordered only through a channel are not ordered.
    -- D82 only on a program the channel model finds race-free: there every pair it lists is
    -- ordered in every execution, through a channel and not by tokens.
    let (d82, fpE) := if cv.raceFree then d82Races ip ca cm fps0 else ([], fun _ => [])
    if cv.raceFree && !d82.isEmpty then
      let witnessed : Std.HashSet (Nat × Nat) := seen.fold (fun acc (u, v, _) => (acc.insert (u, v)).insert (v, u)) {}
      for (u, v) in d82 do
        if witnessed.contains (u, v) then continue
        let msg := (fpE u).findSome? fun a => (fpE v).findSome? fun b =>
          if a.conflictsB b then
            let q := (a.ranges.findSome? fun r => b.ranges.findSome? fun s =>
              if rangesMeetB r s then some (max r.1 s.1) else none).getD 0
            let kind := match a.kind, b.kind with
              | .write, .read => "RAW" | .read, .write => "WAR" | _, _ => "WAW"
            let buffer := if a.buf == ip.slotBuf then "an element in flight"
              else if a.buf == ip.resultBuf then "the results of an event"
              else ip.buffers[a.buf]!.name
            some s!"  race: {kind} on {buffer} element {q} between {eventAt u} and {eventAt v}: ordered only through a channel, with no token path between them (D82, TokRace.tokRaceFree_of_tokRaceFreeCB, tokRaceFree_of_compact)"
          else none
        if let some m := msg then out := out ++ [m]
  return out

/-- When a function cannot be instantiated (a loop bound not known, or too many
instances), race-freedom for every trip count of its symbolic loops, from a loop template
(`LoopTemplate`, trusted) and its certificate (`LoopCert.raceFree_of_certOk`, proven). `none`
when there is no template to try. -/
def templateVerdict (ctx : IRContext OpCode) (func : OperationPtr) (name : String) (scalars : List (Option Int))
    (why : String) : IO (Option Bool) := do
  match LoopTemplate.template ctx func scalars with
  | .ok none => return none
  | .error e =>
    IO.println s!"@{name}: {why}; no loop template either: {e}"
    return some false
  | .ok (some (T, s)) =>
    let what (t : Nat) : String :=
      match (List.range s.tev.size).find? (s.tev[·]! == t) with
      | some v => s!"'{opName ctx s.ip.prog.events[v]!.op}'"
      | none => s!"template event {t}"
    -- Completion for every trip count.
    let dead := match LoopDeadGen.certificate ctx T s with
      | .ok D =>
        if D.deadOk then "completes for every trip count (proven, LoopDead.completes_of_deadOk; \
          streams and loop lengths extracted, LoopDeadGen)"
        else s!"completion for every trip count not established: the ranking does not check \
          ({LoopDeadGen.failure D})"
      | .error e => s!"completion for every trip count not established: {e}"
    if T.certOk then
      IO.println s!"@{name}: {T.loops.size} template event(s), {T.nl} symbolic loop(s): race-free for \
        every trip count of the symbolic loops (proven, LoopCert.raceFree_of_certOk; the template is \
        extracted, LoopTemplate)"
      IO.println s!"  {dead}"
      if dead.startsWith "completes" then
        IO.println "  one outcome for every trip count (proven, LoopDead.outcome_every_trip)"
      return some true
    else
      let detail := match LoopTemplate.firstFailure T with
        | some (v, w, σ) =>
          let reg := ", ".intercalate (σ.map fun ((L, o) : Nat × Ordering) =>
            s!"loop {L}: {match (o : Ordering) with | .lt => "earlier" | .eq => "same" | .gt => "later"} iteration")
          s!": {what v} and {what w}{if reg.isEmpty then "" else s!" ({reg})"} are neither ordered nor disjoint"
        | none => ""
      IO.println s!"@{name}: {T.loops.size} template event(s), {T.nl} symbolic loop(s): race-freedom for \
        every trip count not established{detail}"
      IO.println s!"  {dead}"
      return some false

/-- Print each function's loop template: its events, edges, footprints and the closure's
size, and the first pair the certificate does not establish. -/
def cmdTemplate (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  for func in topLevelFuncs ctx.raw top do
    let name := funcName ctx.raw func
    let t0 ← IO.monoMsNow
    match LoopTemplate.template ctx.raw func (args.scalarArgs.getD []) with
    | .error e => IO.println s!"@{name}: no template: {e}"
    | .ok none => IO.println s!"@{name}: no symbolic loop"
    | .ok (some (T, s)) =>
      IO.println s!"@{name}: {T.nl} symbolic loop(s), {T.loops.size} template event(s), \
        {T.edges.length} edge(s), extracted in {(← IO.monoMsNow) - t0} ms"
      let t1 ← IO.monoMsNow
      let nf := T.facts.length
      IO.println s!"  closure: {nf} fact(s) in {(← IO.monoMsNow) - t1} ms"
      let t2 ← IO.monoMsNow
      let ok := T.certOk
      IO.println s!"  certificate: {ok} in {(← IO.monoMsNow) - t2} ms"
      for t in [0:T.loops.size] do
        let v? := (List.range s.tev.size).find? (s.tev[·]! == t)
        let desc := match v? with
          | some v => s!"'{opName ctx.raw s.ip.prog.events[v]!.op}' (event {v}{pathStr s.ip.ctxs[v]!.path})"
          | none => "?"
        IO.println s!"  t{t}: {desc}, loops {T.loops[t]!}"
        for a in T.fps[t]! do
          IO.println s!"    {if a.write then "writes" else "reads"} b{a.buf} coef {a.coef} \
            {a.offs.size} position(s) from {a.offs[0]?.getD 0}"
      for f in T.edges do
        IO.println s!"  edge t{f.src} -> t{f.dst} {repr f.pat} guard {f.guard}"
      IO.println s!"  {T.facts.length} fact(s) after closure; certificate: {T.certOk}"
      if let some (v, w, σ) := LoopTemplate.firstFailure T then
        IO.println s!"  first failure: t{v}, t{w}, region {σ.map fun ((L, o) : Nat × Ordering) => (L, repr o)}"

/-- `(events a and b)` in an extraction message, with each event described as race reports
describe it. -/
def describeEventPair (eventAt : Nat → String) (msg : String) : String :=
  match msg.splitOn "(events " with
  | [pre, rest] =>
    match rest.splitOn ")" with
    | inner :: post =>
      match inner.splitOn " and " with
      | [a, b] =>
        match a.toNat?, b.toNat? with
        | some x, some y => pre ++ "(" ++ eventAt x ++ " and " ++ eventAt y ++ ")" ++ ")".intercalate post
        | _, _ => msg
      | _ => msg
    | [] => msg
  | _ => msg

/-- `races` on one function with the scalar arguments `scalars`; `name` is how its lines start.
Whether it is clean (no race, deadlock or error). -/
def racesFunc (args : Args) (ctx : IRContext OpCode) (func : OperationPtr) (name : String)
    (scalars : List (Option Int)) : IO Bool := do
  let mut clean := true
  -- VEIR_TIMING=1: each phase's wall time on stderr.
  let timing := (← IO.getEnv "VEIR_TIMING").isSome
  let t0 ← IO.monoMsNow
  let mark (what : String) : IO Unit := do
    if timing then IO.eprintln s!"[timing] {what}: {(← IO.monoMsNow) - t0} ms"
  let res ← (extractRunning args ctx func scalars (partialOk := true)).toBaseIO
  mark "extract"
  let (ip, dline) ← match res with
    | .ok r => pure r
    | .error e =>
      let why := toString e
      if (why.splitOn "a loop bound is not known").length > 1 ||
          (why.splitOn "too large to instantiate").length > 1 then
        match ← templateVerdict ctx func name scalars why with
        | some ok => return ok
        | none => throw e
      else throw e
  let (fps0, issues) := ip.footprintsR ctx
  if timing then IO.eprintln s!"[timing] footprints ({fps0.size} events): {(← IO.monoMsNow) - t0} ms"
  let p := ip.prog
  let eventAt (v : Nat) := s!"event {v}{pathStr ip.ctxs[v]!.path} ({eventName ctx p.events[v]!})"
  -- Every verdict comes from the proven model (AirFormal.ChanSem, ChanMem, ChanFast, ChanGlue).
  let mut reports : List RaceReport := []
  let mut chanLines : List String := []
  let ca ← match ip.analyzeChannels with
    | .ok ca => pure ca
    | .error e => throw (IO.userError s!"@{name}: {e}")
  mark "channels"
  -- D33 and D37 come from the extraction; the rest from the proven channel model.
  chanLines := chanLines ++ ca.errors.map (s!"  error: " ++ describeEventPair eventAt ·)
  -- Offsets from scalar arguments not given: the whole buffer (D23).
  let unknownOffsets := ca.endpoints.toList.any fun (_, ep) =>
    ep.dynShift.any fun (h, _) => match h with | .val _ => true | _ => false
  if unknownOffsets then
    chanLines := chanLines ++ ["  note: transfer offsets from scalar arguments not given (--args) \
      stand for every value: those transfers are taken to touch their whole buffer (D23), so the \
      verdicts hold for every value, but a race reported on such an access may occur for none"]
  match ip.putOrders ca with
  | .error e => chanLines := chanLines ++ [s!"  error: not covered: {e}"]
  | .ok orders =>
    -- D52: one model per order of the puts no token orders; the program is all of them.
    let many := orders.length > 1
    if many then
      chanLines := chanLines ++ [s!"  {orders.length} orders of puts that no token orders (D52); each is checked"]
    for o in orders do
      match ip.chanModel ca o with
      | .error e => chanLines := chanLines ++ [s!"  error: not covered: {e}"]
      | .ok cm =>
        mark "channel model"
        let ls := raceLines ctx ip ca cm fps0 eventAt
        if timing then IO.eprintln s!"[timing] verdicts ({ls.length} lines): {(← IO.monoMsNow) - t0} ms"
        chanLines := chanLines ++ (if many then ls.map (· ++ s!" [puts in order {orderDesc o}]") else ls)
  let raceCount := reports.length + (chanLines.filter (·.startsWith "  race")).length
  IO.println s!"@{name}: {p.events.size} event(s), {ip.buffers.size} buffer(s), \
    {raceCount} race(s), {issues.size} problem(s) inside single events"
  if let some l := dline then IO.println l
  for l in chanLines do IO.println l
  for r in reports do
    IO.println s!"  race: {r.kind} on {r.buffer} element {r.element} between {eventAt r.first} and \
      {eventAt r.second}, with no token path between them"
  for i in issues do
    IO.println s!"  event {i.event}{pathStr ip.ctxs[i.event]!.path}: {i.msg}"
  unless ip.branches.isEmpty do
    let parts := ip.branches.toList.zipIdx.map fun ((n, k, rs), i) =>
      s!"#{i} {n} took {rs} of {k} region(s)"
    IO.println s!"  branches reached by this input (coverage, not a verdict): {"; ".intercalate parts}"
  let chanBad := chanLines.any fun l => l.startsWith "  error" || l.startsWith "  DEADLOCK" ||
    l.startsWith "  internal" || l.startsWith "  races not" || l.startsWith "  race"
  if !reports.isEmpty || !issues.isEmpty || chanBad || !ip.complete then clean := false
  return clean

/-- The scalar arguments a branch reads and `--args` does not give are split into classes
(`ArgSplit`): each class is checked with one value, and together they cover every value. -/
def cmdRaces (args : Args) (file : String) : IO Bool := do
  let (ctx, top) ← load args file
  let mut clean := true
  for func in topLevelFuncs ctx.raw top do
    let name := funcName ctx.raw func
    let known := args.scalarArgs.getD []
    let (splits, notes) ← match ArgSplit.plan ctx.raw func known with
      | .ok r => pure r
      | .error e => throw (IO.userError s!"@{name}: {e}")
    let sized ← match ArgSplit.sizeArgs ctx.raw func known splits with
      | .ok r => pure r
      | .error e => throw (IO.userError s!"@{name}: {e}")
    let sampled : List ArgSplit.Split := sized.map fun (pos, arg) =>
      { pos, arg, consts := [], values := ArgSplit.sizeSamples }
    let all := splits ++ sampled
    let tuples := ArgSplit.combos (all.map (·.values))
    if all.isEmpty || tuples.length > ArgSplit.maxTuples then
      if !all.isEmpty then
        IO.println s!"@{name}: {tuples.length} combinations of scalar argument values, more than \
          {ArgSplit.maxTuples}: not tried"
      let ok ← try racesFunc args ctx.raw func name known
        catch e =>
          if splits.isEmpty && !notes.isEmpty &&
              ((toString e).splitOn "the branch condition is not known").length > 1 then
            throw (IO.userError s!"{e}; scalar arguments not split (ArgSplit): {"; ".intercalate notes}")
          else throw e
      clean := clean && ok
      continue
    let names (xs : List ArgSplit.Split) := ", ".intercalate (xs.map (s!"%arg{·.arg}"))
    if !splits.isEmpty then
      IO.println s!"@{name}: branches read the scalar argument(s) {names splits}, not given: \
        {(ArgSplit.combos (splits.map (·.values))).length} class(es) of values, each checked with \
        one value; together they cover every value (proven, ArgSplit.reps_cover, \
        ArgSplit.eval_invariant, ArgSplit.combos_cover; that only comparisons with the constants \
        {splits.map (·.consts.eraseDups.mergeSort)} read them is extracted, ArgSplit.plan)"
    if !sampled.isEmpty then
      IO.println s!"@{name}: transfer sizes depend on the scalar argument(s) {names sampled}, not \
        given: each is tried with {ArgSplit.sizeSamples} (sizes are positive), and each verdict \
        below holds for its values only"
    -- An argument tried with sample values is accounted for.
    for n in notes do
      if !sampled.any fun x => n.startsWith s!"%arg{x.arg}:" then IO.println s!"  not split: {n}"
    let mut bad := 0
    for vs in tuples do
      let tag := ", ".intercalate ((all.zip vs).map fun (s, v) => s!"%arg{s.arg} = {v}")
      let ok ← try racesFunc args ctx.raw func s!"{name} [{tag}]" (ArgSplit.fill known all vs)
        catch e => do IO.println s!"{e} [{tag}]"; pure false
      if !ok then bad := bad + 1
    if bad == 0 && sampled.isEmpty then
      IO.println s!"@{name}: every class is clean: for every value of {names splits}"
    else if bad == 0 then
      let split := if splits.isEmpty then "" else s!"for every value of {names splits}, and "
      IO.println s!"@{name}: every case tried is clean: {split}for the values of {names sampled} \
        tried; other values are not checked"
      clean := false
    else
      IO.println s!"@{name}: {bad} of {tuples.length} case(s) not clean (above): not for every \
        value of {names all}"
      clean := false
  return clean

/-- Print a module in MLIR's generic form: VeIR's printer, then back into MLIR's syntax
(`AirFormal.Syntax.denormalize`). -/
def printMlir (raw : IRContext OpCode) (top : OperationPtr) : IO Unit := do
  let buf ← IO.mkRef ({} : IO.FS.Stream.Buffer)
  let old ← IO.setStdout (IO.FS.Stream.ofBuffer buf)
  try Veir.Printer.printModule raw top { printGenericOpForm := true }
  finally discard <| IO.setStdout old
  IO.print (AirFormal.Syntax.denormalize (String.fromUTF8! (← buf.get).data))

/-- Read the module and print it back, unchanged. -/
def cmdPrint (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  printMlir ctx.raw top

def cmdReduce (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  let mut programs := #[]
  for func in topLevelFuncs ctx.raw top do
    let ip ← extractOrThrow ctx.raw func (args.scalarArgs.getD [])
    if ip.loops > 0 then
      throw (IO.userError s!"@{funcName ctx.raw func}: reduce does not support loops; check can validate another tool's rewrite")
    if ip.prog.events.any (·.kind == .scopeStart) then
      throw (IO.userError s!"@{funcName ctx.raw func}: reduce does not support air.launch/segment/herd/rank; check can validate another tool's rewrite")
    let p := ip.prog
    -- The checker `sameReach_sound` covers; a `false` here would be a bug in `reducedGraph`.
    unless DepGraph.sameReach p.graph p.reducedGraph do
      throw (IO.userError s!"@{funcName ctx.raw func}: internal error: the reduction changed reachability")
    programs := programs.push p
  -- The context is rewritten in place, so nothing may read `ctx` from here on.
  let mut raw := ctx.raw
  for p in programs do
    raw := p.applyReduction raw
  printMlir raw top

/-- An order `h` allows and `g` forbids, if the enumeration finds one. -/
def counterexample (g h : DepGraph) (maxOrders : Nat) : Option (List Nat) :=
  (h.orders maxOrders).find? fun o => !g.allowsOrder o

def cmdCheck (args : Args) (before after : String) : IO Bool := do
  let (c1, t1) ← load args before
  let (c2, t2) ← load args after
  let fs1 := topLevelFuncs c1.raw t1
  let fs2 := topLevelFuncs c2.raw t2
  if fs1.size ≠ fs2.size then
    IO.println s!"FAIL: {fs1.size} function(s) before, {fs2.size} after"
    return false
  let mut ok := true
  for f1 in fs1, f2 in fs2 do
    let name := funcName c1.raw f1
    let ip1 ← extractOrThrow c1.raw f1 (args.scalarArgs.getD [])
    let ip2 ← extractOrThrow c2.raw f2 (args.scalarArgs.getD [])
    let p1 := ip1.prog
    let p2 := ip2.prog
    if p1.events.size ≠ p2.events.size then
      IO.println s!"FAIL @{name}: {p1.events.size} event(s) before, {p2.events.size} after"
      ok := false; continue
    let mut same := true
    for e1 in p1.events, e2 in p2.events, v in [0:p1.events.size] do
      if e1.kind ≠ e2.kind || e1.body.size ≠ e2.body.size || e1.yields.size ≠ e2.yields.size ||
          e1.dataDeps ≠ e2.dataDeps || e1.implicitDeps ≠ e2.implicitDeps then
        IO.println s!"FAIL @{name}: event {v} changed other than in its dependency operands"
        same := false
    if !same then ok := false; continue
    if DepGraph.sameReach p1.graph p2.graph then
      IO.println s!"OK @{name}: {p1.events.size} event(s), same reachability \
        ({p1.graph.preds.foldl (· + ·.length) 0} edge(s) before, \
        {p2.graph.preds.foldl (· + ·.length) 0} after)"
    else
      ok := false
      IO.println s!"FAIL @{name}: the dependency graphs order the events differently"
      if DepGraph.keepsReach p1.graph p2.graph then
        IO.println s!"  the second only adds order: every execution it allows, the first allows \
          (keepsReach, proven sound in AirFormal.DepGraph)"
      if let some o := counterexample p1.graph p2.graph args.maxOrders then
        IO.println s!"  the second allows finishing order {o}, which the first forbids"
        IO.println s!"  running that order: {outcome ip1 (ip1.run c1.raw o)}"
      if let some o := counterexample p2.graph p1.graph args.maxOrders then
        IO.println s!"  the first allows finishing order {o}, which the second forbids"
  return ok

/-- Values as runs: consecutive integers `a..b`, repeated values `v x n`. -/
def runs (vs : List Val) : String :=
  let rec go (acc : List String) (xs : List Val) : String := match xs with
    | [] => ", ".intercalate acc.reverse
    | v :: rest =>
      match v.toInt? with
      | some a =>
        let n := (rest.zip (List.range rest.length)).takeWhile (fun (w, k) => w.toInt? == some (a + k + 1)) |>.length
        if n ≥ 2 then go (s!"{a}..{a + n}" :: acc) (rest.drop n)
        else
          let m := rest.takeWhile (· == v) |>.length
          if m ≥ 2 then go (s!"{showVal v} x {m + 1}" :: acc) (rest.drop m) else go (showVal v :: acc) rest
      | none =>
        let m := rest.takeWhile (· == v) |>.length
        if m ≥ 1 then go (s!"{showVal v} x {m + 1}" :: acc) (rest.drop m) else go (showVal v :: acc) rest
  termination_by xs.length
  decreasing_by all_goals simp_wf; all_goals (try simp [List.length_drop]); all_goals omega
  go [] vs

/-- The host arguments' final contents, as `runs`; the same format as `aie` prints. -/
def hostOutcome (ip : IProgram) (s : MState) : String :=
  match s.fault with
  | some f => s!"fault: {f}"
  | none =>
    let parts := (ip.argBufs.toList.zip (List.range ip.argBufs.size)).map fun (b, j) =>
      let n := ip.buffers[b]!.type.numel
      s!"%arg{j} = [{runs ((List.range n).map fun (q : Nat) => s.mem[(b, (Int.ofNat q))]?.getD .undef)}]"
    ", ".intercalate parts

/-- `framing`: `IProgram.framingCheck` on the execution of every order of the puts (D52). -/
def cmdFraming (args : Args) (file : String) : IO Bool := do
  let (ctx, top) ← load args file
  let mut clean := true
  for func in topLevelFuncs ctx.raw top do
    let name := funcName ctx.raw func
    let (ip, _) ← extractRunning args ctx.raw func (runScalars args)
    let .ok ca := ip.analyzeChannels | IO.println s!"@{name}: not covered"; continue
    let .ok orders := ip.putOrders ca | IO.println s!"@{name}: not covered"; continue
    let (fps0, _) := ip.footprintsR ctx.raw
    let eventAt (v : Nat) := s!"event {v}{pathStr ip.ctxs[v]!.path} ({eventName ctx.raw ip.prog.events[v]!})"
    let mut labels := 0
    let mut issues : List String := []
    for o in orders do
      let .ok cm := ip.chanModel ca o | continue
      if cm.nElems > maxElems then continue
      let fp := ip.labelRFp ca cm fps0
      let cv := cm.verdict fp (checkRaces := false)
      if cv.completes != some true then continue
      labels := labels + cv.trace.get.length
      for i in ip.framingCheck ctx.raw ca cm fp cv.trace.get do
        let line := s!"  {cm.labelName eventAt i.label}: {i.msg}"
        if !issues.contains line then issues := issues ++ [line]
    if issues.isEmpty then
      IO.println s!"@{name}: every effect within its footprint, on {labels} label(s)"
    else
      clean := false
      IO.println s!"@{name}: {issues.length} effect(s) outside their footprints"
      for l in issues.take 20 do IO.println l
    -- What the proofs of an execute's and a whole DMA's finish assume (`labelFramed_finish_execute'`,
    -- `labelFramed_finish_wholeDma'`).
    let mut unmet : List String := []
    for e in ip.prog.events, v in [0:ip.prog.events.size] do
      let real := realBufs ip (fps0[v]?.getD [])
      let deps := ip.depsOk v
      match e.kind with
      | .execute | .syncOp =>
        if !(deps && ip.bodyOk ctx.raw v e && real) then
          unmet := unmet ++ [s!"  {eventAt v}: deps {deps}, body {ip.bodyOk ctx.raw v e}, buffers {real}"]
      | .dma | .dmaBlocking =>
        if (ip.staticDma v).isNone && !(deps && real) then
          unmet := unmet ++ [s!"  {eventAt v}: deps {deps}, buffers {real}"]
      | _ => pure ()
    if !unmet.isEmpty then
      clean := false
      IO.println s!"@{name}: {unmet.length} finish(es) the proofs do not cover"
      for l in unmet.take 20 do IO.println l
  return clean

/-- One complete run's host memory. For a program `races` finds race-free and
deadlock-free, it is the only outcome (`deterministic`). -/
def cmdOutcome (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  for func in topLevelFuncs ctx.raw top do
    let (ip, _) ← extractRunning args ctx.raw func (runScalars args)
    let name := funcName ctx.raw func
    let ca ← match ip.analyzeChannels with
      | .ok ca => pure ca
      | .error e => throw (IO.userError s!"@{name}: {e}")
    let orders ← match ip.putOrders ca with
      | .ok os => pure os
      | .error e => do IO.println s!"@{name}: not covered: {e}"; continue
    -- D52: every order of the puts no token orders.
    let mut outs : List String := []
    let mut bad : Option String := none
    for o in orders do
      let cm ← match ip.chanModel ca o with
        | .ok cm => pure cm
        | .error e => do bad := bad <|> some s!"not covered: {e}"; continue
      if cm.nElems > maxElems then
        bad := bad <|> some s!"not covered: more than {maxElems} elements in transfers"; continue
      let cv := cm.verdict (fun _ => []) (checkRaces := false)
      match cv.completes with
      | some true =>
        let r := hostOutcome ip (ip.runLabels ctx.raw ca cm cv.trace.get)
        if !outs.contains r then outs := outs ++ [r]
      | some false => bad := bad <|> some "deadlocks"
      | none => bad := bad <|> some "internal error: the proposed execution failed its check"
    match bad with
    | some b => IO.println s!"@{name}: {b}"
    | none => IO.println s!"@{name}: {" | ".intercalate outs}"

/-- Each core of every `aie.device` as the model's program. -/
def cmdAieCores (args : Args) (file : String) : IO Unit := do
  let (ctx, top) ← load args file
  let some mb := (top.getRegion! ctx.raw 0).getFirstBlock! ctx.raw | return
  for d in blockOps ctx.raw mb do
    if opName ctx.raw d != "aie.device" then continue
    let name := match findProp (unregProps ctx.raw d) "sym_name" with
      | some (.stringAttr s) => String.fromUTF8! s.value
      | _ => "?"
    match Aie.coreListing ctx.raw d with
    | .error e => IO.println s!"@{name}: refused: {e}"
    | .ok cores =>
      IO.println s!"@{name}: {cores.size} core(s)"
      for (c, r) in cores do
        match r with
        | .error e => IO.println s!"  {c}: refused: {e}"
        | .ok code =>
          IO.println s!"  {c}:"
          for i in code, k in [0:code.size] do IO.println s!"    {k}: {i}"

/-- Explore every `aie.device` (AIE_SEMANTICS.md, `AirFormal.Aie`). -/
def cmdAie (args : Args) (file : String) : IO Bool := do
  let (ctx, top) ← load args file
  let mut ok := true
  let some mb := (top.getRegion! ctx.raw 0).getFirstBlock! ctx.raw | return true
  for d in blockOps ctx.raw mb do
    if opName ctx.raw d != "aie.device" then continue
    let name := match findProp (unregProps ctx.raw d) "sym_name" with
      | some (.stringAttr s) => String.fromUTF8! s.value
      | _ => "?"
    match Aie.extract ctx.raw d with
    | .error e =>
      IO.println s!"@{name}: refused: {e}"
      ok := false
    | .ok m =>
      -- The exploration proposes a certificate; AirFormal.AieCert checks it.
      -- First without partial-order reduction, which can prove completeness; if that hits the
      -- bound, with it, which can still find reachable verdicts.
      let (c, hitLimit, usedPor) :=
        let (c, h) := m.exploreCert args.maxStates false
        if h && args.por then
          let (c', h') := m.exploreCert args.maxStates true
          (c', h', true)
        else (c, h, false)
      let parentsOk := c.parentsB m
      let closed := !hitLimit && c.closedB m
      IO.println s!"@{name}: {m.chans.size} DMA channel(s), {m.cores.size} core(s), {m.locks.size} lock(s), \
        {m.tasks.size} task(s); {c.states.size} state(s){if hitLimit then " (bound reached)" else ""}"
      if !parentsOk then
        IO.println "  internal error: the exploration's certificate failed its check"
        ok := false
        continue
      IO.println (if closed then
          "  proven (AieCert.Cert.exact): these are exactly the reachable states, so the verdicts below are complete"
        else if usedPor then
          "  every verdict below is reachable (AieCert.Cert.parents_sound); completeness rests on partial-order reduction, which is not proven"
        else
          "  every verdict below is reachable (AieCert.Cert.parents_sound); the bound was reached, so there may be more")
      let finals := (List.range c.states.size).filter fun i => (m.post c.states[i]!).isEmpty
      let deadlocks := finals.filter fun i => c.states[i]!.fault.isNone && c.states[i]!.rtPc < m.runtime.size
      let faults := finals.filter fun i => c.states[i]!.fault.isSome
      let mut outcomes : Array (Array (Array Val)) := #[]
      for i in finals do
        let st := c.states[i]!
        if st.fault.isNone && st.rtPc ≥ m.runtime.size then
          let host := m.hostArgs.map (st.mem[·]!)
          if !outcomes.contains host then outcomes := outcomes.push host
      match deadlocks.head? with
      | some i =>
        ok := false
        let tr := c.traceTo m i
        IO.println s!"  DEADLOCK: the runtime sequence cannot finish; a run reaching it ({tr.size} step(s)):"
        for l in tr.toList.drop (tr.size - min tr.size 12) do IO.println s!"    {l}"
      | none => IO.println (if closed then "  no deadlock" else "  no deadlock in the states explored")
      if let some i := faults.head? then
        ok := false
        IO.println s!"  FAULT: {c.states[i]!.fault.getD ""} (after {(c.traceTo m i).size} step(s))"
      IO.println s!"  {outcomes.size} distinct outcome(s) of host memory{if closed then "" else " in the states explored"}"
      for o in (if args.allOutcomes then outcomes.toList else outcomes.toList.take 4) do
        let parts := (m.hostArgs.toList.zip o.toList).map fun (b, vs) =>
          s!"{m.buffers[b]!.1} = [{runs vs.toList}]"
        IO.println s!"    {", ".intercalate parts}"
      -- Every buffer's final contents, as digests: to compare two versions of a design, also
      -- inside the device (T16). Information only.
      let mut digests : Array UInt64 := #[]
      let mut contents : Array (Array (Array Val)) := #[]
      for i in finals do
        let st := c.states[i]!
        if st.fault.isNone && st.rtPc ≥ m.runtime.size then
          let d := st.mem.foldl (fun h a => a.foldl (fun h v => mixHash h (hash (showVal v))) (mixHash h 13)) 17
          if !digests.contains d then
            digests := digests.push d
            contents := contents.push st.mem
      IO.println s!"  {digests.size} distinct final content(s) of all buffers: {(digests.qsort (· < ·)).toList.take 8}"
      if args.allOutcomes then
        for mem in contents do
          let parts := (List.range mem.size).map fun b => s!"{m.buffers[b]!.1} = [{runs mem[b]!.toList}]"
          IO.println s!"    {", ".intercalate parts}"
      -- Races: in a reachable state, two agents' next steps touch one buffer, one writing.
      match (List.range c.states.size).findSome? fun i => (m.raceAt c.states[i]!).map (i, ·) with
      | some (i, (l1, l2, b)) =>
        ok := false
        let tr := c.traceTo m i
        IO.println s!"  RACE: in a reachable state (AieCert.Cert.parents_sound), '{m.showLabel l1}' and \
          '{m.showLabel l2}' can each happen next and both touch {m.buffers[b]!.1}, one writing; a run \
          reaching it ({tr.size} step(s)):"
        for l in tr.toList.drop (tr.size - min tr.size 12) do IO.println s!"    {l}"
      | none =>
        IO.println (if closed then "  no race: no reachable state has two agents' next steps touching one buffer, one writing"
          else "  no race in the states explored")
      if outcomes.size > 1 then ok := false
      -- Verdicts on part of the states are not a clean bill.
      if !closed then ok := false
  return ok

def main (argv : List String) : IO UInt32 := do
  if argv.contains "--help" || argv.contains "-h" then
    IO.println usage
    return 0
  match parseArgs argv with
  | .error e =>
    IO.eprintln s!"error: {e}\n\n{usage}"
    return 2
  | .ok args =>
    try
      let args ← loadArgData args
      match args.command, args.files with
      | "graph", [f] => cmdGraph args f; return 0
      | "run", [f] => cmdRun args f; return 0
      | "reduce", [f] => cmdReduce args f; return 0
      | "print", [f] => cmdPrint args f; return 0
      | "races", [f] => return if ← cmdRaces args f then 0 else 1
      | "framing", [f] => return if ← cmdFraming args f then 0 else 1
      | "template", [f] => cmdTemplate args f; return 0
      | "check", [a, b] => return if ← cmdCheck args a b then 0 else 1
      | "aie", [f] => return if ← cmdAie args f then 0 else 1
      | "outcome", [f] => cmdOutcome args f; return 0
      | "aie-cores", [f] => cmdAieCores args f; return 0
      | _, _ =>
        IO.eprintln s!"error: bad command line\n\n{usage}"
        return 2
    catch e =>
      IO.eprintln s!"error: {e}"
      -- A position out of range may come from data the function reads (D62): the arguments
      -- hold placeholder contents unless --mem gives them.
      let msg := toString e
      if (msg.splitOn "is outside").length > 1 && (msg.splitOn "(D83)").length == 1 then
        IO.eprintln "note: memref arguments not given with --mem hold 1000 · argument + element; \
          if this position is computed from such data, give the contents the function expects"
      return 1
