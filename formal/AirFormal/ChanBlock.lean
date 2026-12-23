module

public import AirFormal.ChanChunk

namespace AirFormal

@[expose] public section

/-! # Chunks built from blocks (phase 1b, `SCALE_DESIGN.md` §2b)

Phase 1 builds the element program, then groups its elements into chunks and checks the grouping
element by element (`validB`). Here a program's streams are given as *blocks*: runs of a stream's
elements with one put, the same gets and buffering, and a previous block. The element program and
its chunking are definitions (`expand`, `chunkingOf`), never computed: `valid_expand` proves the
chunking valid from checks per block (`blocksOkB`), and `chunked_expand` proves the chunked
program is the one computed from the blocks directly (`chunkProg`). Every phase 1 theorem then
applies with `p := expand g bs`.
-/

namespace Chan

/-! ### Concatenated lists, indexed -/

/-- Where the `c`-th list starts in the concatenation of `F 0, F 1, ...`. -/
def offs (F : Nat → List α) (c : Nat) : Nat := ((List.range c).map fun i => (F i).length).sum

theorem offs_succ (F : Nat → List α) (c : Nat) : offs F (c + 1) = offs F c + (F c).length := by
  simp [offs, List.range_succ, List.sum_append]

theorem length_flatMap_range (F : Nat → List α) (n : Nat) :
    ((List.range n).flatMap F).length = offs F n := by
  induction n with
  | zero => simp [offs]
  | succ n ih => rw [List.range_succ, List.flatMap_append, List.length_append, ih, offs_succ]; simp

theorem offs_mono (F : Nat → List α) {c c' : Nat} (h : c ≤ c') : offs F c ≤ offs F c' := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [offs_succ]; omega

theorem getElem?_flatMap_range (F : Nat → List α) {n c a : Nat} (hc : c < n)
    (ha : a < (F c).length) : ((List.range n).flatMap F)[offs F c + a]? = (F c)[a]? := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append]
    by_cases hcn : c < n
    · rw [List.getElem?_append_left]
      · exact ih hcn
      · rw [length_flatMap_range]
        have := offs_mono F (Nat.succ_le_of_lt hcn)
        rw [offs_succ] at this
        omega
    · have hc' : c = n := by omega
      subst hc'
      rw [List.getElem?_append_right (by rw [length_flatMap_range]; omega), length_flatMap_range]
      simp

/-- Every position of the concatenation is in one list. -/
theorem exists_offs (F : Nat → List α) {n k : Nat} (hk : k < offs F n) :
    ∃ c, c < n ∧ ∃ a, a < (F c).length ∧ k = offs F c + a := by
  induction n with
  | zero => simp [offs] at hk
  | succ n ih =>
    rw [offs_succ] at hk
    by_cases h : k < offs F n
    · obtain ⟨c, hc, a, ha, rfl⟩ := ih h
      exact ⟨c, by omega, a, ha, rfl⟩
    · exact ⟨n, by omega, k - offs F n, by omega, by omega⟩

/-- A position is in one list only. -/
theorem offs_inj (F : Nat → List α) {c c' a a' : Nat} (ha : a < (F c).length)
    (ha' : a' < (F c').length) (h : offs F c + a = offs F c' + a') : c = c' ∧ a = a' := by
  rcases Nat.lt_trichotomy c c' with hlt | heq | hgt
  · have := offs_mono F (Nat.succ_le_of_lt hlt); rw [offs_succ] at this; omega
  · subst heq; exact ⟨rfl, by omega⟩
  · have := offs_mono F (Nat.succ_le_of_lt hgt); rw [offs_succ] at this; omega

theorem offs_congr {F : Nat → List α} {G : Nat → List β} (h : ∀ i, (F i).length = (G i).length) :
    offs F = offs G := by
  funext c; simp [offs, h]

/-! ### Blocks -/

/-- A run of a stream's elements with one put, the same gets and buffering. `prev` is the block
whose last element the first one follows. -/
structure Block where
  src : Option Nat
  dsts : List (Option Nat)
  buffered : Bool
  prev : Option Nat
  len : Nat
deriving Inhabited, Repr

variable (bs : Array Block)

def blen (c : Nat) : Nat := bs[c]!.len

/-- The lists of member positions: their lengths give each block's first element. -/
def shape (c : Nat) : List Nat := List.range (blen bs c)

/-- A block's first element. -/
def bstart (c : Nat) : Nat := offs (shape bs) c

/-- A block's last element. -/
def blast (c : Nat) : Nat := bstart bs c + blen bs c - 1

/-- Member `a` of block `c`. -/
def mkElem (c a : Nat) : Elem :=
  let b := bs[c]!
  ⟨b.src, b.dsts, if a = 0 then b.prev.map (blast bs) else some (bstart bs c + a - 1), b.buffered⟩

/-- The blocks' members of block `c`, as elements. -/
def blockElems (c : Nat) : List Elem := (List.range (blen bs c)).map (mkElem bs c)

/-- The element program the blocks describe. Not computed: the theorems speak of it. -/
def expand (g : DepGraph) : Prog := ⟨g, ((List.range bs.size).flatMap (blockElems bs)).toArray⟩

/-- Its chunking: one chunk per block. Not computed either. -/
def chunkingOf : Chunking where
  members := ((List.range bs.size).map fun c => ((shape bs c).map (bstart bs c + ·)).toArray).toArray
  cOf := ((List.range bs.size).flatMap fun c => List.replicate (blen bs c) c).toArray
  pos := ((List.range bs.size).flatMap (shape bs)).toArray

/-- What the chunking needs of each block: members, a previous block that is another block, and
an unbuffered block of several members has gets. -/
def blocksOkB : Bool :=
  (List.range bs.size).all fun c =>
    let b := bs[c]!
    decide (0 < b.len) &&
      (match b.prev with | none => true | some c' => decide (c' < bs.size) && c' != c) &&
      (decide (b.len ≤ 1) || b.buffered || !b.dsts.isEmpty)

variable {bs}

theorem offs_blockElems : offs (blockElems bs) = bstart bs :=
  offs_congr (by intro i; simp [blockElems, shape])

theorem offs_replicate : offs (fun c => List.replicate (blen bs c) c) = bstart bs :=
  offs_congr (by intro i; simp [shape])

theorem expand_size (g : DepGraph) : (expand bs g).elems.size = bstart bs bs.size := by
  simp only [expand, List.size_toArray]
  rw [length_flatMap_range, offs_blockElems]

theorem expand_el (g : DepGraph) {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    (expand bs g).el (bstart bs c + a) = mkElem bs c a := by
  have h := getElem?_flatMap_range (blockElems bs) hc (by simpa [blockElems] using ha)
  rw [offs_blockElems] at h
  simp only [Prog.el, expand]
  simp [h, blockElems, ha]

theorem chunkingOf_chunk {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    (chunkingOf bs).chunk (bstart bs c + a) = c := by
  have h := getElem?_flatMap_range (fun c => List.replicate (blen bs c) c) hc (by simpa using ha)
  rw [offs_replicate] at h
  simp only [Chunking.chunk, chunkingOf]
  simp [h, ha]

theorem chunkingOf_idx {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    (chunkingOf bs).idx (bstart bs c + a) = a := by
  have h := getElem?_flatMap_range (shape bs) hc (by simpa [shape] using ha)
  simp only [Chunking.idx, chunkingOf]
  simp [bstart, h, shape, ha]

theorem chunkingOf_len {c : Nat} (hc : c < bs.size) : (chunkingOf bs).len c = blen bs c := by
  simp [Chunking.len, chunkingOf, hc, shape]

theorem chunkingOf_mem {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    (chunkingOf bs).mem c a = bstart bs c + a := by
  simp [Chunking.mem, chunkingOf, hc, shape, ha]

theorem chunkingOf_size : (chunkingOf bs).members.size = bs.size := by
  simp [chunkingOf]

theorem bstart_succ (c : Nat) : bstart bs (c + 1) = bstart bs c + blen bs c := by
  simp [bstart, offs_succ, shape]

/-- A member lies in the element program. -/
theorem member_lt {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    bstart bs c + a < bstart bs bs.size := by
  have h1 : bstart bs (c + 1) ≤ bstart bs bs.size := offs_mono (shape bs) (Nat.succ_le_of_lt hc)
  rw [bstart_succ] at h1
  omega

/-- Every element is a member of one block. -/
theorem exists_member {k : Nat} (hk : k < bstart bs bs.size) :
    ∃ c, c < bs.size ∧ ∃ a, a < blen bs c ∧ k = bstart bs c + a := by
  obtain ⟨c, hc, a, ha, rfl⟩ := exists_offs (shape bs) hk
  exact ⟨c, hc, a, by simpa [shape] using ha, rfl⟩

theorem blocksOk_at (h : blocksOkB bs = true) {c : Nat} (hc : c < bs.size) :
    0 < blen bs c ∧
      (∀ c', bs[c]!.prev = some c' → c' < bs.size ∧ c' ≠ c) ∧
      (blen bs c ≤ 1 ∨ bs[c]!.buffered = true ∨ bs[c]!.dsts ≠ []) := by
  simp only [blocksOkB, List.all_eq_true, List.mem_range] at h
  have h := h c hc
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, Bool.not_eq_true',
    List.isEmpty_eq_false_iff] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  refine ⟨h1, fun c' hp => ?_, ?_⟩
  · rw [hp] at h2; simpa [bne_iff_ne] using h2
  · simp only [blen]; rcases h3 with (h3 | h3) | h3 <;> simp_all

theorem blast_eq {c : Nat} (hpos : 0 < blen bs c) :
    blast bs c = bstart bs c + (blen bs c - 1) := by
  simp [blast]; omega

/-- **The blocks' chunking is a chunking** of the element program they describe. -/
theorem valid_expand (g : DepGraph) (h : blocksOkB bs = true) : Valid (expand bs g) (chunkingOf bs) := by
  have hsz := expand_size (bs := bs) g
  refine ⟨?cover, ?mem, ?nonempty, ?prev, ?same, ?first, ?notSelf, ?xfer⟩
  case cover =>
    intro k hk
    rw [hsz] at hk
    obtain ⟨c, hc, a, ha, rfl⟩ := exists_member hk
    rw [chunkingOf_chunk hc ha, chunkingOf_idx hc ha, chunkingOf_size, chunkingOf_len hc,
      chunkingOf_mem hc ha]
    exact ⟨hc, ha, rfl⟩
  case mem =>
    intro c hc a ha
    rw [chunkingOf_size] at hc
    rw [chunkingOf_len hc] at ha
    rw [chunkingOf_mem hc ha, chunkingOf_chunk hc ha, chunkingOf_idx hc ha, hsz]
    exact ⟨rfl, rfl, member_lt hc ha⟩
  case nonempty =>
    intro c hc
    rw [chunkingOf_size] at hc
    rw [chunkingOf_len hc]
    exact (blocksOk_at h hc).1
  case prev =>
    intro c hc a ha
    rw [chunkingOf_size] at hc
    rw [chunkingOf_len hc] at ha
    rw [chunkingOf_mem hc ha, chunkingOf_mem hc (by omega), expand_el g hc ha]
    simp [mkElem]
  case same =>
    intro c hc a ha
    rw [chunkingOf_size] at hc
    rw [chunkingOf_len hc] at ha
    have h0 := (blocksOk_at h hc).1
    rw [chunkingOf_mem hc ha, chunkingOf_mem hc h0, expand_el g hc ha, expand_el g hc h0]
    simp [mkElem]
  case first =>
    intro c hc j hj
    rw [chunkingOf_size] at hc
    have h0 := (blocksOk_at h hc).1
    rw [chunkingOf_mem hc h0, expand_el g hc h0] at hj
    simp only [mkElem, ↓reduceIte, Option.map_eq_some_iff] at hj
    obtain ⟨c', hp, rfl⟩ := hj
    obtain ⟨hc', _⟩ := (blocksOk_at h hc).2.1 c' hp
    have h0' := (blocksOk_at h hc').1
    rw [blast_eq h0', chunkingOf_chunk hc' (by omega), chunkingOf_idx hc' (by omega),
      chunkingOf_len hc', hsz]
    exact ⟨member_lt hc' (by omega), by omega⟩
  case notSelf =>
    intro c hc j hj
    rw [chunkingOf_size] at hc
    have h0 := (blocksOk_at h hc).1
    rw [chunkingOf_mem hc h0, expand_el g hc h0] at hj
    simp only [mkElem, ↓reduceIte, Option.map_eq_some_iff] at hj
    obtain ⟨c', hp, rfl⟩ := hj
    obtain ⟨hc', hne⟩ := (blocksOk_at h hc).2.1 c' hp
    have h0' := (blocksOk_at h hc').1
    rw [blast_eq h0', chunkingOf_chunk hc' (by omega)]
    exact hne
  case xfer =>
    intro c hc hlen hb
    rw [chunkingOf_size] at hc
    rw [chunkingOf_len hc] at hlen
    have h0 := (blocksOk_at h hc).1
    rw [chunkingOf_mem hc h0, expand_el g hc h0] at hb ⊢
    simp only [mkElem] at hb ⊢
    rcases (blocksOk_at h hc).2.2 with h3 | h3 | h3
    · omega
    · rw [h3] at hb; cases hb
    · exact h3

/-- The chunked program, computed from the blocks: one element per block. -/
def chunkProg (g : DepGraph) (bs : Array Block) : Prog :=
  ⟨g, bs.map fun b => ⟨b.src, b.dsts, b.prev, b.buffered⟩⟩

/-- **The chunked program of the blocks' element program is `chunkProg`.** -/
theorem chunked_expand (g : DepGraph) (h : blocksOkB bs = true) :
    chunked (expand bs g) (chunkingOf bs) = chunkProg g bs := by
  simp only [chunked, chunkProg, Prog.mk.injEq]
  refine ⟨rfl, ?_⟩
  apply Array.ext
  · simp [chunkingOf_size]
  · intro c h1 h2
    simp only [List.size_toArray, List.length_range, chunkingOf_size, Array.size_map] at h1 h2
    have h0 := (blocksOk_at h h1).1
    simp only [Array.getElem_map, List.getElem_toArray, List.getElem_range]
    rw [chunkingOf_mem h1 h0]
    have he := expand_el (bs := bs) g h1 h0
    rw [he]
    simp only [mkElem, ↓reduceIte, Elem.mk.injEq]
    refine ⟨by simp [h1], by simp [h1], ?_, by simp [h1]⟩
    rw [Option.map_map]
    cases hp : bs[c]!.prev with
    | none => simp [getElem!_pos bs c h1] at hp ⊢; exact hp.symm
    | some c' =>
      obtain ⟨hc', _⟩ := (blocksOk_at h h1).2.1 c' hp
      have h0' := (blocksOk_at h hc').1
      have := chunkingOf_chunk (bs := bs) hc' (a := blen bs c' - 1) (by omega)
      simp only [Option.map_some, Function.comp_apply, blast_eq h0', this]
      simp [getElem!_pos bs c h1] at hp; simp [hp]

/-- Puts and gets name events of the graph, block by block. -/
def blocksWfB (g : DepGraph) (bs : Array Block) : Bool :=
  bs.all fun b =>
    (match b.src with | none => true | some s => decide (s < g.size)) &&
      b.dsts.all fun o => match o with | none => true | some d => decide (d < g.size)

theorem wfB_expand (g : DepGraph) (h : blocksWfB g bs = true) : wfB (expand bs g) = true := by
  simp only [wfB, List.all_eq_true, List.mem_range]
  intro k hk
  rw [expand_size] at hk
  obtain ⟨c, hc, a, ha, rfl⟩ := exists_member hk
  have hel := expand_el (bs := bs) g hc ha
  have hk' := member_lt hc ha
  rw [← expand_size (bs := bs) g] at hk'
  have hsome : (expand bs g).elems[bstart bs c + a]? = some ((expand bs g).el (bstart bs c + a)) := by
    simp [Prog.el, hk']
  rw [hsome, hel]
  simp only [blocksWfB, Array.all_eq_true] at h
  have hb := h c hc
  simp only [Bool.and_eq_true, List.all_eq_true] at hb ⊢
  obtain ⟨hb1, hb2⟩ := hb
  simp only [mkElem, getElem!_pos bs c hc, expand]
  refine ⟨?_, fun x hx => ?_⟩
  · cases hs : bs[c].src with
    | none => simp
    | some s => rw [hs] at hb1; simp at hb1; exact decide_eq_true hb1
  · have hx' := hb2 x hx
    cases x with
    | none => simp
    | some d => simp at hx'; exact decide_eq_true hx'

/-! ### Computing the element program without recomputing each block's start -/

variable (bs) in
/-- `mkElem` with the block's first element given: a previous block that is the one before is
found from it. -/
def mkElemFast (c start a : Nat) : Elem :=
  let b := bs[c]!
  ⟨b.src, b.dsts,
    if a = 0 then b.prev.map (fun c' => if c' + 1 = c then start - 1 else blast bs c')
    else some (start + a - 1), b.buffered⟩

theorem blast_eq_succ (c : Nat) : blast bs c = bstart bs (c + 1) - 1 := by
  simp [blast, bstart_succ]

theorem mkElemFast_eq {c a : Nat} : mkElemFast bs c (bstart bs c) a = mkElem bs c a := by
  simp only [mkElemFast, mkElem]
  congr 1
  split
  · congr 1; funext c'; split
    · rename_i h; subst h; rw [blast_eq_succ]
    · rfl
  · rfl

variable (bs) in
/-- The blocks' elements from block `c` on, block `c` starting at `start`. -/
def expandFrom (c start : Nat) : List Elem :=
  if c < bs.size then
    (List.range (blen bs c)).map (mkElemFast bs c start) ++ expandFrom (c + 1) (start + blen bs c)
  else []
termination_by bs.size - c

theorem expandFrom_eq (c : Nat) :
    expandFrom bs c (bstart bs c) = (List.range' c (bs.size - c)).flatMap (blockElems bs) := by
  induction h : bs.size - c generalizing c with
  | zero =>
    rw [expandFrom]
    have : ¬ c < bs.size := by omega
    simp [this]
  | succ n ih =>
    rw [expandFrom]
    have hc : c < bs.size := by omega
    have hr : List.range' c (n + 1) = c :: List.range' (c + 1) n := by simp [List.range'_succ]
    simp only [hc, ↓reduceIte]
    rw [hr, List.flatMap_cons, ← bstart_succ, ih (c + 1) (by omega)]
    congr 1
    simp only [blockElems]
    exact List.map_congr_left fun a _ => mkElemFast_eq

/-- **The element program, computed in one pass.** -/
theorem expandFrom_zero (g : DepGraph) : (expandFrom bs 0 0).toArray = (expand bs g).elems := by
  have h := expandFrom_eq (bs := bs) 0
  simp only [bstart, offs, List.range_zero, List.map_nil, List.sum_nil, Nat.sub_zero] at h
  simp [expand, h, List.range_eq_range']

/-! ### Each block's first element, and the block of an element -/

variable (bs) in
/-- Each block's first element, and the number of elements last. -/
def startsArr : Array Nat :=
  (List.range bs.size).foldl (fun acc c => acc.push (acc.back?.getD 0 + blen bs c)) #[0]

theorem startsArr_spec :
    (startsArr bs).size = bs.size + 1 ∧ ∀ c, c ≤ bs.size → (startsArr bs)[c]? = some (bstart bs c) := by
  suffices H : ∀ n, n ≤ bs.size →
      let acc := (List.range n).foldl (fun acc c => acc.push (acc.back?.getD 0 + blen bs c)) #[0]
      acc.size = n + 1 ∧ ∀ c, c ≤ n → acc[c]? = some (bstart bs c) from H bs.size (Nat.le_refl _)
  intro n
  induction n with
  | zero => intro _; simp [bstart, offs]
  | succ n ih =>
    intro hn
    obtain ⟨hsz, hget⟩ := ih (by omega)
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    refine ⟨by simp [hsz], fun c hc => ?_⟩
    have hback : ((List.range n).foldl (fun acc c => acc.push (acc.back?.getD 0 + blen bs c)) #[0]).back? =
        some (bstart bs n) := by
      rw [Array.back?, hsz]; simpa using hget n (Nat.le_refl _)
    rw [hback]
    simp only [Option.getD_some]
    rcases Nat.lt_or_ge c (n + 1) with hlt | hge
    · have hne : c ≠ ((List.range n).foldl (fun acc c => acc.push (acc.back?.getD 0 + blen bs c)) #[0]).size := by
        rw [hsz]; omega
      rw [Array.getElem?_push]; simp only [hne, ↓reduceIte]; exact hget c (by omega)
    · have : c = n + 1 := by omega
      subst this
      rw [Array.getElem?_push, hsz]; simp [bstart_succ]

/-- Binary search: the last index in `[lo, hi)` whose entry is at most `k`, given that `lo`'s is
and `hi`'s is not. -/
def findIn (st : Array Nat) (k lo hi : Nat) : Nat :=
  if lo + 1 < hi then
    let mid := (lo + hi) / 2
    if st[mid]?.getD 0 ≤ k then findIn st k mid hi else findIn st k lo mid
  else lo
termination_by hi - lo

theorem findIn_spec (st : Array Nat) (k : Nat) :
    ∀ lo hi, lo < hi → st[lo]?.getD 0 ≤ k → k < st[hi]?.getD 0 →
      lo ≤ findIn st k lo hi ∧ findIn st k lo hi < hi ∧
        st[findIn st k lo hi]?.getD 0 ≤ k ∧ k < st[findIn st k lo hi + 1]?.getD 0 := by
  intro lo hi
  induction h : hi - lo using Nat.strongRecOn generalizing lo hi with
  | _ n ih =>
    intro hlt hlo hhi
    rw [findIn]
    by_cases hc : lo + 1 < hi
    · simp only [hc, ↓reduceIte]
      by_cases hm : st[(lo + hi) / 2]?.getD 0 ≤ k
      · simp only [hm, ↓reduceIte]
        have := ih (hi - (lo + hi) / 2) (by omega) ((lo + hi) / 2) hi rfl (by omega) hm hhi
        exact ⟨by omega, this.2.1, this.2.2⟩
      · simp only [hm, ↓reduceIte]
        have := ih ((lo + hi) / 2 - lo) (by omega) lo ((lo + hi) / 2) rfl (by omega) hlo (by omega)
        exact ⟨this.1, by omega, this.2.2⟩
    · simp only [hc, ↓reduceIte]
      have : hi = lo + 1 := by omega
      subst this
      exact ⟨Nat.le_refl _, by omega, hlo, hhi⟩

/-- The block of element `k` and its index in it, from the blocks' first elements `st` (`startsArr`). -/
def blockOf (st : Array Nat) (n k : Nat) : Option (Nat × Nat) :=
  if k < st[n]?.getD 0 then
    let c := findIn st k 0 n
    some (c, k - st[c]?.getD 0)
  else none

/-- **The block of a member is its block.** -/
theorem blockOf_member {c a : Nat} (hc : c < bs.size) (ha : a < blen bs c) :
    blockOf (startsArr bs) bs.size (bstart bs c + a) = some (c, a) := by
  obtain ⟨_, hst⟩ := startsArr_spec (bs := bs)
  have hn : (startsArr bs)[bs.size]?.getD 0 = bstart bs bs.size := by rw [hst _ (Nat.le_refl _)]; rfl
  have hk := member_lt hc ha
  simp only [blockOf, hn, hk, ↓reduceIte]
  have h0 : (startsArr bs)[0]?.getD 0 ≤ bstart bs c + a := by
    rw [hst 0 (by omega)]; simp [bstart, offs]
  obtain ⟨-, hr, hlo, hhi⟩ := findIn_spec (startsArr bs) (bstart bs c + a) 0 bs.size (by omega) h0
    (by rw [hn]; exact hk)
  generalize findIn (startsArr bs) (bstart bs c + a) 0 bs.size = r at hr hlo hhi ⊢
  rw [hst r (by omega)] at hlo
  rw [hst (r + 1) (by omega)] at hhi
  simp only [Option.getD_some] at hlo hhi
  have mono : ∀ {x y : Nat}, x ≤ y → bstart bs x ≤ bstart bs y := fun h => offs_mono (shape bs) h
  have hrc : r = c := by
    rcases Nat.lt_trichotomy r c with h | h | h
    · have := mono (show r + 1 ≤ c by omega); omega
    · exact h
    · have h1 := mono (show c + 1 ≤ r by omega)
      have h2 := bstart_succ (bs := bs) c
      omega
  subst hrc
  rw [hst r (by omega)]
  simp

end Chan

end

end AirFormal
