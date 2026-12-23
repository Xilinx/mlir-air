module

public import Std.Data.HashMap

namespace AirFormal

@[expose] public section

/-! # Access patterns

An AIR access pattern (`air.dma_memcpy_nd`'s `offsets`, `sizes`, `strides`) and the elements of
the underlying buffer it touches, in the order it touches them.

The meaning is the one the AIR and mlir-aie lowerings implement (`SEMANTICS.md`, D14): element
`k` is at linear position `Σ (offsets[i] + k[i]) · strides[i]`. Each offset counts in units of its
own dimension's stride, and the number of dimensions is independent of the memref's rank. Upstream
`memref.subview` means something else, and this file states both and relates them, because
AIR's frontend folds subviews into patterns.
-/

/-- One dimension of an AIR access pattern. -/
structure Dim where
  offset : Int
  size : Nat
  stride : Int
deriving Repr, DecidableEq, Inhabited

/-- The linear positions a pattern touches from `base`, in traversal order: the first dimension is
the outermost. -/
def positionsFrom (base : Int) : List Dim → List Int
  | [] => [base]
  | d :: ds =>
    (List.range d.size).flatMap fun (k : Nat) => positionsFrom (base + (d.offset + k) * d.stride) ds

/-- The linear positions a pattern touches (D14). -/
def positions (ds : List Dim) : List Int := positionsFrom 0 ds

/-- A pattern touches `Π sizes` elements, counting repeats: the quantity D15 compares between a
DMA's source and destination. -/
theorem length_positionsFrom (base : Int) (ds : List Dim) :
    (positionsFrom base ds).length = (ds.map Dim.size).prod := by
  induction ds generalizing base with
  | nil => rfl
  | cons d ds ih =>
    simp only [positionsFrom, List.length_flatMap, List.map_cons, List.prod_cons, ih,
      List.map_const', List.length_range, List.sum_replicate_nat]

/-! ### `memref.subview`

One dimension of a subview of a strided source: `offset` is a coordinate in the source's shape,
`step` the subview's stride (how far apart, in that dimension, consecutive elements are), and
`layout` the source's linear stride in that dimension. -/

structure SubviewDim where
  offset : Int
  size : Nat
  step : Int
  layout : Int
deriving Repr, DecidableEq, Inhabited

/-- The linear positions a subview selects from a source whose layout offset is `base`, in
traversal order. This is `memref.subview`'s meaning: the result layout of
`subview %m[o] [n] [s]` over a source with strides `L` and offset `b` is `strided<[s·L], offset:
b + Σ o·L>`. -/
def subviewFrom (base : Int) : List SubviewDim → List Int
  | [] => [base]
  | d :: ds =>
    (List.range d.size).flatMap fun (k : Nat) =>
      subviewFrom (base + (d.offset + (k : Int) * d.step) * d.layout) ds

/-- How `air-copy-to-dma` and the `air.dma_memcpy_nd` canonicalizer fold a subview of an
identity-layout memref into a pattern, as observed: the offsets are copied, and the
strides become linear (`step · layout`). -/
def foldAsAIR (ds : List SubviewDim) : List Dim :=
  ds.map fun d => ⟨d.offset, d.size, d.step * d.layout⟩

/-- The linear offset a subview's offsets contribute. -/
def SubviewDim.linearOffset (ds : List SubviewDim) : Int :=
  (ds.map fun d => d.offset * d.layout).sum

/-- A fold that is right under D14: the subview's whole offset goes into one leading size-1,
stride-1 dimension, and every other dimension starts at 0. -/
def foldFixed (base : Int) (ds : List SubviewDim) : List Dim :=
  ⟨base + SubviewDim.linearOffset ds, 1, 1⟩ :: ds.map fun d => ⟨0, d.size, d.step * d.layout⟩

theorem positionsFrom_zeroOffsets (b : Int) (ds : List SubviewDim) :
    positionsFrom (b + SubviewDim.linearOffset ds) (ds.map fun d => ⟨0, d.size, d.step * d.layout⟩) =
      subviewFrom b ds := by
  induction ds generalizing b with
  | nil => simp [positionsFrom, subviewFrom, SubviewDim.linearOffset]
  | cons d ds ih =>
    simp only [List.map_cons, positionsFrom, subviewFrom]
    congr 1
    funext k
    rw [← ih]
    congr 1
    simp only [SubviewDim.linearOffset, List.map_cons, List.sum_cons]
    grind

/-- **The fixed fold is right**: it touches exactly the subview's elements, in the same order. -/
theorem positions_foldFixed (base : Int) (ds : List SubviewDim) :
    positions (foldFixed base ds) = subviewFrom base ds := by
  simp [positions, foldFixed, positionsFrom, positionsFrom_zeroOffsets]

/-- AIR's fold is right when every step is 1, which is when the two conventions agree. -/
theorem positions_foldAsAIR_of_unitSteps (ds : List SubviewDim) (h : ∀ d ∈ ds, d.step = 1) :
    positions (foldAsAIR ds) = subviewFrom 0 ds := by
  suffices ∀ b, positionsFrom b (foldAsAIR ds) = subviewFrom b ds by exact this 0
  induction ds with
  | nil => intro b; rfl
  | cons d ds ih =>
    intro b
    have hd : d.step = 1 := h d (List.mem_cons_self ..)
    have ih' := ih fun d' hd' => h d' (List.mem_cons_of_mem _ hd')
    simp only [foldAsAIR, List.map_cons, positionsFrom, subviewFrom] at ih' ⊢
    congr 1
    funext k
    rw [← ih']
    congr 1
    rw [hd]
    grind

/-! ### A subview of a known source

The extraction (`viewPositions`) uses these to place a subview's elements: `subviewFrom` with the
source's row-major strides as its layout, after `inDims` has checked that every index stays in
its dimension (upstream leaves an index outside it undefined). -/

/-- Row-major strides of a shape: `rowStrides [a, b, c] = [b * c, c, 1]`. -/
def rowStrides : List Nat → List Int
  | [] => []
  | _ :: ns => ((ns.prod : Nat) : Int) :: rowStrides ns

/-- `o + k * s` lies in `[0, n)` for every `k < size`: checked on the first and the last. -/
def inDim (o : Int) (size : Nat) (s : Int) (n : Nat) : Bool :=
  size == 0 || (0 ≤ o && o < n && 0 ≤ o + (size - 1 : Nat) * s && o + (size - 1 : Nat) * s < n)

theorem inDim_iff {o s : Int} {size n : Nat} :
    inDim o size s n = true ↔ ∀ k < size, 0 ≤ o + k * s ∧ o + k * s < n := by
  unfold inDim
  rcases Nat.eq_zero_or_pos size with rfl | hpos
  · simp
  · have hne : (size == 0) = false := by simp; omega
    simp only [hne, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩ k hk
      -- `k * s` lies between `0` and `(size - 1) * s`.
      have hk' : (k : Int) ≤ ((size - 1 : Nat) : Int) := by omega
      by_cases hs : 0 ≤ s
      · have a := Int.mul_le_mul_of_nonneg_right hk' hs
        have b : 0 ≤ (k : Int) * s := Int.mul_nonneg (by omega) hs
        generalize (k : Int) * s = x at *
        generalize ((size - 1 : Nat) : Int) * s = y at *
        omega
      · have a := Int.mul_le_mul_of_nonpos_right hk' (by omega : s ≤ 0)
        have b : (k : Int) * s ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) (by omega)
        generalize (k : Int) * s = x at *
        generalize ((size - 1 : Nat) : Int) * s = y at *
        omega
    · intro h
      have h0 := h 0 hpos
      have h1 := h (size - 1) (by omega)
      simp only [Int.natCast_zero, Int.zero_mul, Int.add_zero] at h0
      exact ⟨⟨⟨h0.1, h0.2⟩, h1.1⟩, h1.2⟩

/-- Every dimension of a subview stays in its source dimension. -/
def inDims (ds : List SubviewDim) (shape : List Nat) : Bool :=
  ds.length == shape.length && (ds.zip shape).all fun (d, n) => inDim d.offset d.size d.step n

/-- The subview dimensions of offsets, sizes and steps over a source of `shape`, row-major. -/
def subviewDims (offs : List Int) (sizes : List Nat) (steps : List Int) (shape : List Nat) :
    List SubviewDim :=
  ((offs.zip sizes).zip (steps.zip (rowStrides shape))).map fun ((o, n), (s, l)) => ⟨o, n, s, l⟩

/-- **A subview that stays in its dimensions stays in its source**: on a row-major source of
`shape`, each element's position from `base` is in `[base, base + Π shape)`. -/
theorem subviewFrom_bounds : ∀ (ds : List SubviewDim) (shape : List Nat) (base q : Int),
    ds.map (·.layout) = rowStrides shape → inDims ds shape = true →
    q ∈ subviewFrom base ds → base ≤ q ∧ q < base + (shape.prod : Nat)
  | [], [], base, q, _, _, hq => by simp [subviewFrom] at hq; subst hq; simp; omega
  | [], _ :: _, _, _, _, hin, _ => by simp [inDims] at hin
  | _ :: _, [], _, _, _, hin, _ => by simp [inDims] at hin
  | d :: ds, n :: ns, base, q, hl, hin, hq => by
    simp only [List.map_cons, rowStrides, List.cons.injEq] at hl
    simp only [inDims, List.length_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true,
      beq_iff_eq, Nat.add_right_cancel_iff] at hin
    obtain ⟨hlen, hd, hrest⟩ := hin
    have hin' : inDims ds ns = true := by simp [inDims, hlen, hrest]
    simp only [subviewFrom, List.mem_flatMap, List.mem_range] at hq
    obtain ⟨k, hk, hq⟩ := hq
    have hx := (inDim_iff.mp hd) k hk
    have ih := subviewFrom_bounds ds ns _ q hl.2 hin' hq
    rw [hl.1] at ih
    simp only [List.prod_cons, Int.natCast_mul]
    -- With `x = offset + k * step` in `[0, n)` and `P = Π ns ≥ 0`: `0 ≤ x * P`, `(x + 1) * P ≤ n * P`.
    have hP : 0 ≤ ((ns.prod : Nat) : Int) := Int.natCast_nonneg _
    generalize d.offset + (k : Int) * d.step = x at hx ih
    generalize ((ns.prod : Nat) : Int) = P at ih hP ⊢
    have a : 0 ≤ x * P := Int.mul_nonneg hx.1 hP
    have b : (x + 1) * P ≤ (n : Int) * P := Int.mul_le_mul_of_nonneg_right (by omega) hP
    rw [Int.add_mul, Int.one_mul] at b
    constructor <;> omega

/-- **Subview folding with a step.** With a step of 2, AIR's fold touches different elements than the subview:
`memref.subview %m[4] [4] [2]` selects 4, 6, 8, 10, and the folded pattern 8, 10, 12, 14. -/
theorem foldAsAIR_wrong :
    subviewFrom 0 [⟨4, 4, 2, 1⟩] = [4, 6, 8, 10] ∧
    positions (foldAsAIR [⟨4, 4, 2, 1⟩]) = [8, 10, 12, 14] := by
  decide

end

end AirFormal
