import AirFormal

/-! `lake exe check-axioms`: every declaration of `AirFormal` depends on Lean's standard axioms
only (`propext`, `Quot.sound`, `Classical.choice`). Anything else -- `sorryAx`,
`Lean.ofReduceBool` (from `native_decide`), an axiom of our own -- is reported and fails, and so
is a dependency whose body is not loaded (whose axioms could not be collected). -/

open Lean

def allowed : List Name := [``propext, ``Quot.sound, ``Classical.choice]

unsafe def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  -- `level := .private` (the default) loads every proof, so nothing is left unresolved.
  let env ← importModules #[{ module := `AirFormal }] {} (trustLevel := 1024)
  -- Every declaration defined in a module of AirFormal: by module, not by name, so that private
  -- declarations (`_private.AirFormal....`) and generated ones are checked too.
  let ours (n : Name) : Bool := match env.getModuleIdxFor? n with
    | some i => (`AirFormal).isPrefixOf (env.header.moduleNames[i.toNat]!)
    | none => false
  let names := env.constants.toList.filterMap fun (n, _) => if ours n then some n else none
  let ctx : Core.Context := { fileName := "<check-axioms>", fileMap := default }
  let mut used : NameSet := {}
  let mut bad : Nat := 0
  for n in names do
    let (r, _) ← (collectAxiomsCore (m := CoreM) n).toIO ctx { env }
    for a in r.axioms do
      used := used.insert a
      unless allowed.contains a do
        IO.eprintln s!"{n} depends on {a}"
        bad := bad + 1
    unless r.unresolved.isEmpty do
      IO.eprintln s!"{n}: axioms not collected, bodies not loaded: {r.unresolved.toList.take 5}"
      bad := bad + 1
  IO.println s!"checked {names.length} declarations of the modules of AirFormal; axioms used: {used.toList}"
  return if bad == 0 then 0 else 1
