module

public import Std.Data.HashMap

namespace AirFormal.Syntax

@[expose] public section

/-! # MLIR syntax VeIR's parser does not read, rewritten into syntax it does

`air-veir` reads MLIR-AIR in MLIR's generic form. Four things MLIR prints there are outside what
VeIR's parser reads, and VeIR's parser is not ours to change. `normalize` rewrites them, as text,
before VeIR parses the input, into syntax it reads and that means the same to this model:

* an integer literal without a type, ending an element of an array or a dictionary (`size = [1,
  1]`), which MLIR reads as an `i64`: it gets ` : i64`;
* the elements of an `i1` dense array, which MLIR prints as `true` and `false`: `1` and `0`;
* a `memref<...>` type: the unregistered type `!airveir.memref<...>`, body unchanged;
* an `affine_map<...>` or `affine_set<...>` attribute: the unregistered attribute
  `#airveir.affine_map<"...">`, body as a string (it holds `->` and `>=`, whose `>` VeIR's bracket
  matching would take for the closing one).

`typeString` and `affineText` (the model's readers of types and affine attributes) read the last
two back as `memref<...>` and `affine_map<...>`. `denormalize` turns printed IR back into MLIR's
syntax. Neither is proven: they are checked by the model giving byte-identical results on the
regression inputs before and after this replaced patches to VeIR's parser.

The scan follows the nesting of `<...>` (in which nothing is rewritten but `i1` array elements),
of string literals, and of `<{...}>` property dictionaries, `{...}` and `[...]`. A `>` after `-`
(`->`) or before `=` (`>=`) closes nothing. -/

def memrefPrefix : String := "!airveir."
def affinePrefix : String := "#airveir."

def isIdentByte (c : UInt8) : Bool :=
  (c ≥ 'a'.toUInt8 && c ≤ 'z'.toUInt8) || (c ≥ 'A'.toUInt8 && c ≤ 'Z'.toUInt8) ||
  (c ≥ '0'.toUInt8 && c ≤ '9'.toUInt8) || c == '_'.toUInt8 || c == '.'.toUInt8 ||
  c == '$'.toUInt8 || c == '%'.toUInt8 || c == '@'.toUInt8 || c == '^'.toUInt8 ||
  c == '#'.toUInt8 || c == '!'.toUInt8

def isDigit (c : UInt8) : Bool := c ≥ '0'.toUInt8 && c ≤ '9'.toUInt8

def isHexDigit (c : UInt8) : Bool :=
  isDigit c || (c ≥ 'a'.toUInt8 && c ≤ 'f'.toUInt8) || (c ≥ 'A'.toUInt8 && c ≤ 'F'.toUInt8)

def isSpace (c : UInt8) : Bool :=
  c == ' '.toUInt8 || c == '\n'.toUInt8 || c == '\t'.toUInt8 || c == '\r'.toUInt8

/-- Whether `b` holds `w` at `i`. -/
def bytesAt (b : ByteArray) (i : Nat) (w : String) : Bool :=
  let ws := w.toUTF8
  i + ws.size ≤ b.size && (List.range ws.size).all fun k => b[i + k]! == ws[k]!

def pushStr (out : ByteArray) (s : String) : ByteArray := out ++ s.toUTF8

/-- The end of an integer literal starting at `i` (an optional `-`, then decimal digits or `0x`
and hex digits), if one starts there and is not part of a longer token. -/
def intLiteralEnd (b : ByteArray) (i : Nat) : Option Nat := Id.run do
  let mut j := i
  if j < b.size && b[j]! == '-'.toUInt8 then j := j + 1
  if !(j < b.size && isDigit b[j]!) then return none
  if bytesAt b j "0x" then
    j := j + 2
    let s := j
    while j < b.size && isHexDigit b[j]! do j := j + 1
    if j == s then return none
  else
    while j < b.size && isDigit b[j]! do j := j + 1
  -- `1.5`, `1e5`, `1x`: not an integer literal.
  if j < b.size && (isIdentByte b[j]!) then return none
  return some j

/-- Rewrite the input as described above. -/
def normalize (b : ByteArray) : ByteArray := Id.run do
  let n := b.size
  let mut out : ByteArray := ByteArray.emptyWithCapacity (n + n / 8)
  -- 'A': `<...>`; 'P': `<{...}>`; 'B': `{...}`; 'S': `[...]`; 'I': the `<...>` of `array<i1:`.
  let mut stack : Array UInt8 := #[]
  let mut angles : Nat := 0
  let mut inStr := false
  let mut lastSig : UInt8 := ' '.toUInt8
  let mut i := 0
  while i < n do
    let c := b[i]!
    if inStr then
      out := out.push c
      if c == '\\'.toUInt8 && i + 1 < n then
        out := out.push b[i + 1]!
        i := i + 2
        continue
      if c == '"'.toUInt8 then inStr := false; lastSig := c
      i := i + 1
      continue
    let prev : UInt8 := if i = 0 then ' '.toUInt8 else b[i - 1]!
    let wordStart := !isIdentByte prev
    -- Types and attributes renamed.
    if wordStart && angles == 0 && bytesAt b i "memref<" then
      out := pushStr out (memrefPrefix ++ "memref<")
      stack := stack.push 'A'.toUInt8; angles := angles + 1
      i := i + "memref<".length; lastSig := '<'.toUInt8
      continue
    if wordStart && (bytesAt b i "affine_map<" || bytesAt b i "affine_set<") then
      -- The body, up to the matching `>`, becomes a string.
      let kw := if bytesAt b i "affine_map<" then "affine_map" else "affine_set"
      let start := i + kw.length + 1
      let mut j := start
      let mut depth := 1
      while j < n && depth > 0 do
        let d := b[j]!
        if d == '<'.toUInt8 then depth := depth + 1
        else if d == '>'.toUInt8 && b[j - 1]! != '-'.toUInt8 &&
            !(j + 1 < n && b[j + 1]! == '='.toUInt8) then depth := depth - 1
        if depth > 0 then j := j + 1
      out := pushStr out (affinePrefix ++ kw ++ "<\"")
      out := out ++ b.extract start j
      out := pushStr out "\">"
      i := j + 1; lastSig := '>'.toUInt8
      continue
    if bytesAt b i "array<i1:" then
      out := pushStr out "array<i1:"
      stack := stack.push 'I'.toUInt8; angles := angles + 1
      i := i + "array<i1:".length; lastSig := ':'.toUInt8
      continue
    if stack.back? == some 'I'.toUInt8 && wordStart then
      if bytesAt b i "true" && !(i + 4 < n && isIdentByte b[i + 4]!) then
        out := out.push '1'.toUInt8; i := i + 4; continue
      if bytesAt b i "false" && !(i + 5 < n && isIdentByte b[i + 5]!) then
        out := out.push '0'.toUInt8; i := i + 5; continue
    -- An untyped integer ending an element of an array or a dictionary.
    if angles == 0 && wordStart &&
        (lastSig == '['.toUInt8 || lastSig == ','.toUInt8 || lastSig == '='.toUInt8) then
      if let some j := intLiteralEnd b i then
        let mut k := j
        while k < n && isSpace b[k]! do k := k + 1
        out := out ++ b.extract i j
        if k < n && (b[k]! == ','.toUInt8 || b[k]! == ']'.toUInt8 || b[k]! == '}'.toUInt8) &&
            (stack.back? == some 'S'.toUInt8 || stack.back? == some 'B'.toUInt8 ||
             stack.back? == some 'P'.toUInt8) then
          out := pushStr out " : i64"
        i := j; lastSig := '0'.toUInt8
        continue
    -- Nesting.
    if c == '"'.toUInt8 then
      inStr := true
    else if c == '<'.toUInt8 then
      if i + 1 < n && b[i + 1]! == '{'.toUInt8 then
        out := out.push c; out := out.push b[i + 1]!
        stack := stack.push 'P'.toUInt8
        i := i + 2; lastSig := '{'.toUInt8
        continue
      stack := stack.push 'A'.toUInt8; angles := angles + 1
    else if c == '>'.toUInt8 then
      if prev != '-'.toUInt8 && !(i + 1 < n && b[i + 1]! == '='.toUInt8) then
        if stack.back? == some 'A'.toUInt8 || stack.back? == some 'I'.toUInt8 then
          stack := stack.pop; angles := angles - 1
    else if c == '{'.toUInt8 then
      stack := stack.push 'B'.toUInt8
    else if c == '}'.toUInt8 then
      if stack.back? == some 'B'.toUInt8 then stack := stack.pop
      else if stack.back? == some 'P'.toUInt8 then
        stack := stack.pop
        out := out.push c
        if i + 1 < n && b[i + 1]! == '>'.toUInt8 then
          out := out.push b[i + 1]!; i := i + 2
        else i := i + 1
        lastSig := '>'.toUInt8
        continue
    else if c == '['.toUInt8 then
      stack := stack.push 'S'.toUInt8
    else if c == ']'.toUInt8 then
      if stack.back? == some 'S'.toUInt8 then stack := stack.pop
    out := out.push c
    if !isSpace c then lastSig := c
    i := i + 1
  return out

/-- Printed IR back into MLIR's syntax: the renamed types and attributes, and `i1` array elements
as `true` and `false`. -/
def denormalize (s : String) : String := Id.run do
  let mut t := s.replace (memrefPrefix ++ "memref<") "memref<"
  for kw in ["affine_map", "affine_set"] do
    let parts := t.splitOn (affinePrefix ++ kw ++ "<\"")
    if parts.length > 1 then
      -- The body holds no quote: it ends at the first `">`.
      t := parts.head! ++ String.join (parts.tail!.map fun p =>
        let q := p.splitOn "\">"
        kw ++ "<" ++ q.headD "" ++ ">" ++ "\">".intercalate (q.drop 1))
  let parts := t.splitOn "array<i1:"
  if parts.length > 1 then
    t := parts.head! ++ String.join (parts.tail!.map fun p =>
      let q := p.splitOn ">"
      let elems := ((q.headD "").splitOn ",").map fun e =>
        match e.trimAscii.toString with
        | "1" => e.replace "1" "true"
        | "0" => e.replace "0" "false"
        | _ => e
      "array<i1:" ++ ",".intercalate elems ++ ">" ++ ">".intercalate (q.drop 1))
  return t

/-- A type's text as MLIR writes it: `!airveir.memref<...>` read back as `memref<...>`. -/
def typeText (s : String) : String :=
  if s.startsWith (memrefPrefix ++ "memref<") then (s.drop memrefPrefix.length).toString else s

/-- An affine attribute's text as MLIR writes it: `#airveir.affine_map<"...">` read back as
`affine_map<...>`. -/
def affineAttrText (s : String) : String := Id.run do
  for kw in ["affine_map", "affine_set"] do
    let p := affinePrefix ++ kw ++ "<\""
    if s.startsWith p && s.endsWith "\">" then
      return kw ++ "<" ++ ((s.drop p.length).dropRight 2).toString ++ ">"
  return s

end

end AirFormal.Syntax
