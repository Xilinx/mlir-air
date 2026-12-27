import AirFormal.AieCert

/-! The axioms the AIE exploration's certificate theorems rest on (`AirFormal.AieCert`). -/

open AirFormal.Aie

/--
info: 'AirFormal.Aie.Cert.parents_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Cert.parents_sound

/--
info: 'AirFormal.Aie.Cert.closed_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Cert.closed_complete

/--
info: 'AirFormal.Aie.Cert.exact' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Cert.exact
