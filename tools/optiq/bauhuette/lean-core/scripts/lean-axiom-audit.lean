import Lean

/-!
Trusted axiom audit of every declaration in the Bauhuette theorem modules.
Run after `lake build`: `lake env lean --run scripts/lean-axiom-audit.lean` (cwd `lean-core`).
-/

open Lean

namespace BauhuetteAxiomAudit

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def isTheoremModule (m : Name) : Bool :=
  m == `Bauhuette ||
    (m.getPrefix == `Bauhuette && m != `Bauhuette.VerifyAxioms)

end BauhuetteAxiomAudit

open BauhuetteAxiomAudit in
def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Bauhuette }] {}
  let ctx : Core.Context := { fileName := "<bauhuette-axiom-audit>", fileMap := default }
  let state : Core.State := { env }
  let mut audited := 0
  let mut offending : Array String := #[]
  for h : idx in [0:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[idx]
    if !isTheoremModule modName then
      continue
    let some data := env.header.moduleData[idx]? | continue
    for c in data.constNames do
      let (axs, _) ← (collectAxioms c : CoreM (Array Name)).toIO ctx state
      audited := audited + 1
      let bad := axs.filter (fun a => !allowedAxioms.contains a)
      if !bad.isEmpty then
        offending := offending.push s!"{c} ({modName}): {bad.toList}"
  if audited == 0 then
    IO.eprintln "Axiom audit found no declarations in the theorem modules."
    return 1
  if !offending.isEmpty then
    for line in offending do
      IO.eprintln s!"Disallowed axiom: {line}"
    IO.eprintln s!"Axiom audit failed: {offending.size} of {audited} declaration(s) rest on disallowed axioms."
    return 1
  IO.println s!"Axiom audit passed: {audited} declaration(s) in the theorem modules rest on standard axioms only."
  return 0
