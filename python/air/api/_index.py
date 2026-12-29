# ./python/air/api/_index.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Affine index arithmetic for tile coordinates.

Tile coordinates written in the DSL (``tx * tm + row``) must reach the IR as a
single ``affine.apply``, not as a chain of ``arith.muli``/``arith.addi``: the AIR
dependency analysis and the DMA specialisation passes read affine offsets
directly, and lose track of them when the arithmetic is scattered across
``arith`` ops. ``programming_examples/eltwise_add/eltwise_add.py`` builds that
``affine.apply`` by hand; :class:`IndexExpr` builds the same thing from ordinary
Python operators.

Expressions are kept as an *affine linear form* -- a map from leaf to integer
coefficient, plus a constant. That representation makes the two things the
tracer needs cheap and exact:

  * ``(row + tm) - row`` folds to the constant ``tm``, which is how a slice
    like ``A[row : row + tm]`` recovers its static size; and
  * an expression with no leaves left is a plain Python ``int``, which
    ``split_static_dynamic`` then keeps in the static half of a memcpy's
    access pattern instead of materialising an SSA operand.

``x // k`` and ``x % k`` for a *constant* ``k`` are affine too, but they are not
linear, so they cannot be a coefficient on a leaf. They become a
:class:`DerivedLeaf` -- an opaque term that the linear form treats exactly like
a coordinate, and that expands back into ``affine.floordiv``/``affine.mod``
only at materialisation. That keeps ``((tw + 1) % sw) * 2`` linear in the thing
it is actually linear in, and it keeps the whole expression a single
``affine.apply``, which is what ``worker_to_worker`` builds by hand.

Genuinely non-affine combinations -- leaf * leaf, and floordiv/mod by a
coordinate -- are rejected with an explicit error rather than silently
degraded.

The six comparison operators are *not* index arithmetic: they do not return an
:class:`IndexExpr` but a :class:`Condition`, the operand of ``ops.branch``. That
is the same trade numpy makes with ``a == b``, and it has the same consequence
-- ``if tx == 0:`` is not a Python branch and must not silently behave like
one, so :class:`Condition` refuses ``bool()``.
"""

__all__ = ["IndexExpr", "Leaf", "DerivedLeaf", "coerce_index", "materialize_index"]


class Leaf:
    """A named index SSA value (a herd coordinate or a loop induction var).

    Identity is object identity: the tracer creates one ``Leaf`` per coordinate
    and reuses it, so two references to ``tx`` share a term and cancel properly
    under subtraction.
    """

    __slots__ = ("value", "name", "spatial")

    def __init__(self, value, name, spatial=False):
        self.value = value
        self.name = name
        # True for a herd/segment/launch coordinate -- an index that differs
        # between cores. A loop induction variable does not, and the difference
        # matters wherever something has to be the same on every core: a loop
        # bound with a channel operation inside is the case, since an unbalanced
        # trip count deadlocks the herd.
        self.spatial = spatial

    def leaves(self):
        return (self,)

    def _affine(self, symbol_of):
        return symbol_of(self)

    def __repr__(self):
        return self.name


class DerivedLeaf:
    """``expr // k`` or ``expr % k`` for a constant ``k``, used as a leaf.

    Neither operation is linear, so it cannot live in :class:`IndexExpr`'s
    coefficient map directly. Wrapping it makes it opaque to the linear form
    while remaining fully affine in the IR.

    Unlike :class:`Leaf`, identity here is *structural*: two separately built
    copies of ``(tw + 1) % sw`` must share a term so that they cancel under
    subtraction and materialise once.
    """

    __slots__ = ("kind", "expr", "k", "_key")

    def __init__(self, kind, expr, k):
        self.kind = kind
        self.expr = expr
        self.k = int(k)
        self._key = (kind, expr._key(), self.k)

    def leaves(self):
        return self.expr.leaves()

    @property
    def spatial(self):
        # differs between cores if anything it is computed from does
        return any(leaf.spatial for leaf in self.expr.leaves())

    def _affine(self, symbol_of):
        from air.ir import AffineExpr, AffineConstantExpr

        lhs = self.expr._affine(symbol_of)
        rhs = AffineConstantExpr.get(self.k)
        if self.kind == "mod":
            return AffineExpr.get_mod(lhs, rhs)
        return AffineExpr.get_floor_div(lhs, rhs)

    def __eq__(self, other):
        return isinstance(other, DerivedLeaf) and self._key == other._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        op = "mod" if self.kind == "mod" else "floordiv"
        return f"({self.expr} {op} {self.k})"


class IndexExpr:
    """An affine linear form over :class:`Leaf` values: ``sum(c_i * leaf_i) + k``."""

    __slots__ = ("terms", "const")

    def __init__(self, terms=None, const=0):
        # Drop zero coefficients so that cancellation yields a true constant.
        self.terms = {leaf: c for leaf, c in (terms or {}).items() if c != 0}
        self.const = int(const)

    # -- construction -------------------------------------------------------

    @staticmethod
    def leaf(value, name, spatial=False):
        leaf = Leaf(value, name, spatial)
        return IndexExpr({leaf: 1}, 0)

    @staticmethod
    def constant(k):
        return IndexExpr({}, int(k))

    # -- arithmetic ---------------------------------------------------------

    def _combine(self, other, sign):
        other = coerce_index(other)
        terms = dict(self.terms)
        for leaf, c in other.terms.items():
            terms[leaf] = terms.get(leaf, 0) + sign * c
        return IndexExpr(terms, self.const + sign * other.const)

    def __add__(self, other):
        return self._combine(other, 1)

    __radd__ = __add__

    def __sub__(self, other):
        return self._combine(other, -1)

    def __rsub__(self, other):
        return coerce_index(other)._combine(self, -1)

    def __mul__(self, other):
        other = coerce_index(other)
        if self.terms and other.terms:
            raise TypeError(
                f"non-affine index expression: cannot multiply {self} by {other} "
                "(at most one operand may depend on a tile coordinate)"
            )
        if other.terms:
            self, other = other, self
        k = other.const
        return IndexExpr(
            {leaf: c * k for leaf, c in self.terms.items()}, self.const * k
        )

    __rmul__ = __mul__

    def __neg__(self):
        return IndexExpr({leaf: -c for leaf, c in self.terms.items()}, -self.const)

    def _divide(self, other, kind):
        other = coerce_index(other)
        if other.terms:
            raise TypeError(
                f"non-affine index expression: cannot take {kind} of {self} by "
                f"{other} (the divisor must be a constant, not a tile "
                "coordinate)"
            )
        k = other.const
        if k <= 0:
            raise ValueError(
                f"index {kind} by {k}: the divisor must be a positive constant"
            )
        if not self.terms:
            # Python's // and % are floor-based, which is what affine.floordiv
            # and affine.mod implement, so the folded and emitted forms agree.
            return IndexExpr(
                {}, self.const // k if kind == "floordiv" else self.const % k
            )
        if k == 1:
            return IndexExpr({}, 0) if kind == "mod" else self
        return IndexExpr({DerivedLeaf(kind, self, k): 1}, 0)

    def __floordiv__(self, other):
        return self._divide(other, "floordiv")

    def __mod__(self, other):
        return self._divide(other, "mod")

    def __rfloordiv__(self, other):
        return coerce_index(other)._divide(self, "floordiv")

    def __rmod__(self, other):
        return coerce_index(other)._divide(self, "mod")

    # -- comparison ---------------------------------------------------------

    # These return a Condition rather than a bool, so IndexExpr stops being
    # hashable by the default rule. Nothing keys a dict on one -- the
    # coefficient map is keyed on Leaf/DerivedLeaf, which have their own
    # __hash__ -- but identity hashing is the pre-existing behaviour and there
    # is no reason to take it away.
    __hash__ = object.__hash__

    def _compare(self, other, predicate, symbol):
        from ._cond import Condition

        # A bool is the one non-index that must not fall through. Deferring on
        # it would make `tx == True` a silent Python False -- a trace-time
        # branch decision taken without the program saying so, which is exactly
        # what Condition.__bool__ exists to prevent one line further on.
        if isinstance(other, bool):
            raise TypeError(
                f"cannot compare a tile coordinate against the bool {other!r}. "
                "A coordinate is an index, and a comparison against it builds a "
                "condition for ops.branch; comparing it to True or False would "
                "otherwise be answered at trace time, silently and the same way "
                f"for every core. Compare against an integer instead: "
                f"`{self} {symbol} {int(other)}`."
            )
        try:
            other = coerce_index(other)
        except TypeError:
            # Not an index and not a bool -- an Ellipsis, a slice, a buffer.
            # Deferring to Python rather than raising is what keeps
            # `Ellipsis in key` working inside a subscript: `==` against
            # something incomparable is False, not an error, and only the
            # ordering operators (which have no such fallback) go on to raise.
            return NotImplemented
        return Condition(self, other, predicate, symbol)

    def __eq__(self, other):
        return self._compare(other, "eq", "==")

    def __ne__(self, other):
        return self._compare(other, "ne", "!=")

    def __lt__(self, other):
        return self._compare(other, "slt", "<")

    def __le__(self, other):
        return self._compare(other, "sle", "<=")

    def __gt__(self, other):
        return self._compare(other, "sgt", ">")

    def __ge__(self, other):
        return self._compare(other, "sge", ">=")

    # -- queries ------------------------------------------------------------

    def as_const(self):
        """The Python int value, or None if the expression is coordinate-dependent."""
        return self.const if not self.terms else None

    def _key(self):
        """A hashable structural key, so equal expressions share a DerivedLeaf."""
        return (frozenset(self.terms.items()), self.const)

    def leaves(self):
        """The distinct real :class:`Leaf` values this expression reads, in order."""
        seen = {}
        for term in self.terms:
            for leaf in term.leaves():
                seen.setdefault(leaf, None)
        return list(seen)

    def _affine(self, symbol_of):
        from air.ir import AffineExpr, AffineConstantExpr

        expr = None
        for term, coeff in self.terms.items():
            part = term._affine(symbol_of)
            if coeff != 1:
                part = AffineExpr.get_mul(part, AffineConstantExpr.get(coeff))
            expr = part if expr is None else AffineExpr.get_add(expr, part)
        if expr is None:
            return AffineConstantExpr.get(self.const)
        if self.const:
            expr = AffineExpr.get_add(expr, AffineConstantExpr.get(self.const))
        return expr

    def __repr__(self):
        parts = [
            (f"{c}*{leaf}" if c != 1 else str(leaf)) for leaf, c in self.terms.items()
        ]
        if self.const or not parts:
            parts.append(str(self.const))
        return " + ".join(parts)

    # -- lowering -----------------------------------------------------------

    def materialize(self):
        """Emit this expression, returning a Python int or an index-typed Value.

        A constant is returned as an ``int`` so that callers can keep it in the
        static half of an access pattern; anything else becomes a single
        ``affine.apply``.
        """
        if not self.terms:
            return self.const

        from air.ir import AffineMap, AffineSymbolExpr
        from air.dialects.affine import apply as affine_apply

        # One symbol per distinct real leaf, shared across every term -- a
        # DerivedLeaf expands in place rather than taking a symbol of its own,
        # so `(tw + 1) % sw` and `tw` reach the map as the same symbol.
        leaves = self.leaves()
        position = {leaf: i for i, leaf in enumerate(leaves)}
        expr = self._affine(lambda leaf: AffineSymbolExpr.get(position[leaf]))

        amap = AffineMap.get(0, len(leaves), [expr])
        return affine_apply(amap, [leaf.value for leaf in leaves])


def coerce_index(value):
    """Coerce an int, a Symbol, or an IndexExpr into an IndexExpr."""
    if isinstance(value, IndexExpr):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a valid index")
    if isinstance(value, int):
        return IndexExpr.constant(value)
    # A switch chosen at runtime: an scf.index_switch yielding an index, which
    # is a leaf like any other SSA index. Emitted once and memoised on the
    # switch, so using one as a loop bound and again as an offset inside that
    # loop is one op, not two.
    from .ops import _Switch
    from ._trace import RuntimeParam

    if isinstance(value, (_Switch, RuntimeParam)):
        return value.as_index()
    # One element of an L1 buffer, read by the core: `W[topk[i]]`.
    from ._value import BufferSlice, Tensor

    # A rank-0 integer tensor: a scalar kernel argument, read at dispatch, as
    # an index where it is used -- a run-time repeat count, or a DMA offset in
    # the launch body. The value is the argument bound at the current scope.
    if isinstance(value, Tensor) and not value.shape and not value.dtype.is_float:
        from air.dialects import arith
        from air.ir import IndexType

        if value.value is None:
            raise TypeError(f"{value!r} is not bound in this scope")
        # One leaf per binding and block, so that two reads are the same term
        # and cancel: `A[o : o + n]` with o built from the scalar has a static
        # size only if both ends share the leaf. Only within the block the cast
        # was made in, which it dominates.
        from air.ir import InsertionPoint

        here = InsertionPoint.current.block
        cached = getattr(value, "_index_leaf", None)
        if cached is not None and cached[0] == value.value and cached[1] == here:
            return cached[2]
        leaf = IndexExpr.leaf(arith.index_cast(IndexType.get(), value.value), "s")
        value._index_leaf = (value.value, here, leaf)
        return leaf

    if isinstance(value, BufferSlice):
        return IndexExpr.leaf(value.as_index(), "l1")
    # Symbol and anything else exposing __index__ resolves to its current value.
    if hasattr(value, "__index__"):
        return IndexExpr.constant(int(value))
    # An SSA value of index type: already the thing this builds, so take it as a
    # leaf rather than refusing it. IndexExpr.leaf is exactly "an opaque index I
    # cannot see inside", which is what one is -- arithmetic on it still goes
    # through the affine form. A body still written against the raw bindings
    # arrives here; fused_decode's per-layer DDR offsets are hand-built
    # arith.muli on the launch's induction variable.
    if str(getattr(value, "type", "")) == "index":
        # Unless it is a constant, which is not opaque at all. Reading it back
        # matters: a loop bound that arrives as an already-emitted
        # arith.constant would otherwise become a *dynamic* bound, losing the
        # static trip count and every check that depends on knowing it.
        owner = getattr(value, "owner", None)
        op = getattr(owner, "operation", owner)
        if op is not None and getattr(op, "name", None) == "arith.constant":
            try:
                return IndexExpr.constant(int(op.attributes["value"]))
            except (KeyError, ValueError, TypeError):
                pass
        return IndexExpr.leaf(value, "v", spatial=_is_spatial_value(value))
    raise TypeError(f"cannot use {value!r} ({type(value).__name__}) as an index")


def _is_spatial_value(value):
    """Whether this SSA index IS a live tile coordinate.

    Provenance matters because air.sequential refuses a bound built from one: a
    coordinate differs between cores, so the trip count would too, and a loop
    with a channel operation in it deadlocks on the cores that run fewer trips.
    An IndexExpr carries that on its leaf; a raw value arrives with nothing, and
    wrapping it as non-spatial would walk a converted body's raw `tx` straight
    past the check.

    Identity against the coordinates currently bound is what can be answered
    here, and it covers the case that matters -- a coordinate passed as the
    bound itself. A bound computed from one with raw arith is not detectable and
    is not claimed to be; air.sequential sees through that only when the
    arithmetic went through IndexExpr.

    All three levels count, and they are not reached the same way: a herd keeps
    its core position in ``_coords``, while a segment and a launch expose theirs
    as ``leaves``. The launch's *wave* is deliberately not among them -- a
    dispatch index is the same on every core, which is why a herd may loop on
    it.
    """
    from ._trace import current_herd, current_launch, current_segment

    herd = current_herd(required=False)
    segment = current_segment(required=False)
    try:
        launch = current_launch()
    except RuntimeError:
        launch = None

    for expr in getattr(herd, "_coords", ()) or ():
        for leaf in expr.leaves():
            if leaf.value is value:
                return True
    for ctx in (segment, launch):
        for leaf in getattr(ctx, "leaves", ()) or ():
            if leaf.value is value:
                return True
    return False


def materialize_index(value):
    """Materialize an int / Symbol / IndexExpr into an int or an SSA Value."""
    return coerce_index(value).materialize()
