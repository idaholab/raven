# RAVEN Code Interface for TRACE — Design & Implementation Plan

## 1. Overview, goals, and source material

**Goal:** add a new RAVEN `Code` interface, `subType="Trace"`, under
`ravenframework/CodeInterfaceClasses/TRACE/`, that lets RAVEN drive the NRC
thermal-hydraulics code TRACE (V5.0) the same way it already drives RELAP5:
perturb sampled parameters into a TRACE input deck, launch the executable,
and hand the requested output channels back to RAVEN as a dict of arrays (or
a CSV, if the user asks for one).

**Source material consulted:**
- `ravenframework/CodeInterfaceClasses/RELAP5/` — `Relap5Interface.py`,
  `RELAPparser.py`, `relapdata.py` — the sibling card-based thermal-hydraulics
  interface this design mirrors, per the user's request.
- `ravenframework/CodeInterfaceClasses/TRACE/TRACE_User_manual_1.pdf`
  (Volume 1: Input Specification) — execution model, file-naming
  conventions, free-format/LOAD input rules, the 11 main input-data blocks,
  signal-variable/control-block/trip cards.
- `ravenframework/CodeInterfaceClasses/TRACE/TRACE_User_Manual_2.pdf`
  (Modeling Guidelines + Appendix B sample decks) — the **W4LOOP Test
  Problem**, a full Zion-plant 4-loop PWR deck, printed manual pages 305-355
  (PDF pages ~313-355 of file 2; it is the first and longest listing in
  Appendix B, "Sample Input Listings", which starts at printed page 305).
- `ravenframework/CodeInterfaceBaseClass.py` — the abstract contract
  (`generateCommand`, `createNewInput`, optional `finalizeCodeOutput`,
  `checkForOutputFailure`) every interface must satisfy.
- `doc/user_manual/code_interfaces/relap5.tex` / `relap7.tex` — the existing
  documentation convention a new `trace.tex` chapter should follow.
- [`xtvreader`](https://pypi.org/project/xtvreader/) (PyPI, v1.1.0, "Python
  module for reading TRACE XTV graphics files", originally by Josh Whitman)
  — a third-party pure-Python reader for the `trcxtv` binary format
  identified after the initial draft of this plan; it materially changes
  the output-extraction strategy in §6, see there for details and caveats.

**Non-goals for v1:** DET/HDET support (RELAP5's trip-driven dynamic event
tree mechanics do not map cleanly onto TRACE's trip model without a second
design pass), multi-deck/restart chaining, and automatic ROD/SLAB→HTSTR/POWER
legacy conversion. These are called out as possible follow-ups in §12.

## 2. What we reuse from the RELAP5 interface, and what must change

RELAP5's interface (`Relap5Interface.py` + `RELAPparser.py` + `relapdata.py`)
splits cleanly into three responsibilities, and the TRACE interface should
keep that same three-file split:

| Responsibility | RELAP5 file | TRACE equivalent |
|---|---|---|
| RAVEN-facing glue (`generateCommand`, `createNewInput`, `finalizeCodeOutput`, `checkForOutputFailure`, XML input handling) | `Relap5Interface.py` | `TraceInterface.py` |
| Input-deck parsing/editing (find a "card", change a "word" on it, write the deck back out) | `RELAPparser.py` | `TRACEparser.py` |
| Output-file parsing into `{var: numpy array}` | `relapdata.py` | `tracedata.py` |

**Directly reusable pattern** (same shape, ported almost 1:1):
- `_findInputFileIndex` — locate the TRACE input among `currentInputFiles`
  by extension.
- `generateCommand` — build the executable command line and the
  `(commandList, outputRootName)` tuple the base class expects.
- The **variable-naming convention** `card:word` (optionally
  `deck|card:word` for RELAP5's multi-deck case) that RAVEN samplers use to
  address a single number inside the input deck. TRACE has no concept of
  "multi-deck" in one file the way RELAP5 does (its analogue — chained
  restart cases — is handled by TRACE's restart mechanism between *separate*
  input files, not stacked decks separated by `.` in one file), so the
  `deck|` prefix is dropped; see §4 for the TRACE addressing scheme that
  replaces it.
- `createNewInput` control flow: find input index → instantiate parser →
  evaluate `<operator>` expressions → build a `modifDict` from
  `Kwargs['SampledVars']` → call `parser.modifyOrAdd()` → `parser.printInput()`.
- The `<operator>` feature (derive one sampled card from an algebraic
  expression of others) is code-agnostic in RELAP5 (it only manipulates
  `Kwargs['SampledVars']` before handing off to the parser) and can be
  copied verbatim into the TRACE interface.
- `getInputExtension` / `addDefaultExtension` — TRACE inputs are plain text;
  reuse the same `.i`/`.inp`/`.in` extension set RELAP5 and RELAP7 both
  accept (TRACE itself expects `.inp`, see §3).

**Must change** (real differences between the codes):
1. **No fixed card columns to key off of.** RELAP5 cards are numbered
   (`20100154`, `1180801:2`, …) and `RELAPparser` recognizes a card by
   testing `splitted[0].strip().isdigit()`. TRACE's free-format deck is
   positional/sectional instead: the same *shape* of card (e.g. "the 5
   scalar words after a `pipe` component's `ncells/nodes/jun1/jun2/epsw`
   line") recurs for every component, distinguished only by the component's
   `type`/`num` header card and its position in a fixed card sequence
   defined per-component-type in Chapter 6 of the manual. The parser
   therefore has to track "component data" and "array data" (`LOAD`-format
   `dx`, `vol`, `fa`, …) rather than numbered cards.
2. **`LOAD`-format arrays** (`f`, `i`, `m`, `r`, `s`, `e` repeat/fill/skip
   codes — see §3) do not exist in RELAP5 and need a dedicated encoder /
   decoder.
3. **Output.** RELAP5 prints the user's "Minor Edit" cards as columnar text
   that `relapdata.py` scrapes with regexes into the RAVEN output dict, and
   a run is judged successful by scanning the tail of `trcout`-equivalent
   text for a known phrase. TRACE's main results stream (`trcxtv`) is
   **binary**, and its text file (`trcout`) does not have an equivalent
   user-selectable "minor edit" table — see §6 for the output strategy this
   forces.
4. **File-naming / command line.** RELAP5 is invoked with `-i <input> -o
   <output>.o`. TRACE expects (by default) to find its input already named
   `tracin` in the working directory, unless the `--prefix <PREFIX>` /
   `-p <PREFIX>` command-line option is used, in which case all its files
   follow `<PREFIX>.<ext>` (`.inp`, `.out`, `.msg`, `.xtv`, `.dmp`, `.echo`).
   RAVEN must always pass `--prefix <jobOutputRoot>` rather than relying on
   the `tracin` default, exactly so each parallel RAVEN run (in its own
   working directory, but potentially sharing a filesystem) gets uniquely
   named output files and so `finalizeCodeOutput` knows what to open.

## 3. TRACE input/output format findings

### 3.1 Execution model and file naming (Manual 1, Ch. 1)

TRACE is a console app. Default behavior expects the deck copied/renamed to
`tracin` in the cwd; output files use fixed default names (`trcmsg`,
`trcout`, `trcdmp`, `trcxtv`, `trcinp`). The `-p PREFIX` / `--prefix PREFIX`
option replaces all of that with `PREFIX.<ext>`:

| Default name | `--prefix test` name | Content |
|---|---|---|
| `tracin` | `test.inp` | input deck (required) |
| `trcmsg` | `test.msg` | ASCII message/warning/error log |
| `trcout` | `test.out` | ASCII "short edit" / "large edit" snapshots + input echo |
| `trcdmp` | `test.dmp` | binary restart dump (snapshots for restart) |
| `trcxtv` | `test.xtv` | binary graphics file (header text + binary data blocks) — the actual time-history results |
| `trcinp` | `test.echo` | ASCII echo of the stripped/renumbered input, used for debugging input errors |
| `trcrst` | `test.rst` | binary restart file (copy of a prior run's `trcdmp`), required only for restart runs |

Other command-line flags worth wiring in later: `-i/--ip/--isInputRun` (input
check only, no solve — useful for `RAVENinterfaceCheck`-style dry runs),
`-x/--nocpu` (suppress CPU-time columns, which is good practice for RAVEN
runs so gold-file text comparisons stay deterministic), `--norand` (disables
"random control blocks", recommended for reproducible verification runs).

### 3.2 Free-format input rules (Manual 1, Ch. 5)

- First record of the file must literally contain the word `FREE`; this
  switches the whole deck into free-format mode (column-independent,
  whitespace-delimited, up to 80 columns/line, ≤5 data fields/line, no
  tabs). All modern decks (including W4LOOP) use this.
- Comments are asterisk-delimited (`*...*`); a line whose first non-blank
  character is `*` and that contains no closing `*` is a full comment line.
- "Scalar variable" cards: plain whitespace-delimited numbers/strings, 5
  values per card max, 14 chars/field max.
- "Array variable" cards use the **LOAD format**: a leading
  `* <name> *`-style marker line (by convention in decks, though not
  required by the parser) followed by values and control letters:
  - `e` = end of array (**required** terminator),
  - `s` = skip to next card/line (**not** end of array),
  - `fNN` = fill remainder starting at current index with this constant,
  - `rNN` = repeat the preceding constant `NN` times,
  - `mNN` = repeat the constant `10*NN` times,
  - `iNN` = interpolate `NN` evenly spaced values between this constant and
    the next.
  Examples straight out of the W4LOOP listing:
  `* fa * 6.0300e-01r02 4.2600e-01e` → `fa = [0.603, 0.603, 0.603, 0.426]`
  (value, then `r02` means "repeat the *previous* value 2 more times", then
  a final value, terminated by `e`); `* fric * f 0.0000e+00e` → fill the
  whole array with 0.0 and terminate immediately.
- NAMELIST blocks (`&INOPTS ... &END` or `$INOPTS ... $END`) carry global
  flags (e.g. `npower`, `nhtstr`, `cpuflg`, `graphLevel`). They have their
  own mini-grammar (no asterisk comments allowed inside, `&`/`$` must start
  in column 2) and are **not** LOAD-format and **not** 5-values/line scalar
  cards — the parser must special-case the block between the opening
  `&name`/`$name` and the `&end`/`$end` token.

### 3.3 Input data organization (Manual 1, Ch. 6)

A deck is 11 ordered major blocks (always in this order; most are
conditionally present based on flags set earlier in the same deck):

1. Main Data (title cards + `NUMTCR/IEOS/INOPT/NMAT/ID2O` + optional
   NAMELIST `INOPTS` + `DSTEP/TIMET`, `STDYST/TRANSI/NCOMP/NJUN/IPAK`,
   `EPSO/EPSS`, `OITMAX/SITMAX/ISOLUT/NCONTR/NCCFL`,
   `NTSV/NTCB/NTCF/NTRP/NTCP`, component `IORDER` array)
2. Countercurrent Flow Limitation (CCFL) Data — only if `NCCFL > 0`
3. Material Properties Data — only if `NMAT > 0`
4. Hydraulic-Path Steady-State (HPSS) Initialization Data — only if
   `STDYST = 3 or 4`
5. Constrained Steady-State (CSS) Controller Data — only if `STDYST = 2 or 4`
6. Signal Variable Data — `NTSV` cards (`IDSV, ISVN, ILCN, ICN1, ICN2`)
7. Control Block Data — `NTCB` cards (algebraic/PID blocks over signals)
8. Trip Data — `NTRP` cards (`IDTP, ISRT, ISET, ITST, IDSG` + setpoints)
9. General Table Data — only if `NUMGENTBL > 0`
10. **Component Data** — one block per component, header card
    `TYPE NUM ID CTITLE` followed by a type-specific sequence of scalar
    cards and LOAD arrays (this is where almost all of RAVEN's sampled
    perturbations will land — geometry, initial conditions, pump/valve/
    power parameters)
11. Timestep Data — one or more `DTMIN/DTMAX/TEND/RTWFP` +
    `EDINT/GFINT/DMPINT/SEDINT` card pairs, terminated by an `ENDFLAG` card
    with value `-1.0`

A single `.inp` file can contain **multiple cases back to back**
(W4LOOP's manual example file actually concatenates 2 unrelated test
problems — "W4LOOP" and "3 CHANs & POWER" — each restarting the full 11-block
structure); the parser only needs to understand the *first* case for
RAVEN's purposes, but must not be confused by a second `FREE`/`main data`
block appearing later in the same physical file if the user's deck happens
to be structured that way.

### 3.4 Output files — the practical reality

- `trcmsg`/`trcout`/`trcinp` are ASCII but there is **no user-configurable
  per-variable tabular "minor edit" block** the way RELAP5 has (RELAP5's
  `301/302/...` Minor Edit cards are a deliberate, user-authored list of
  scalar outputs printed every edit as columns — TRACE has no equivalent
  input card). `trcout`'s "short edit" is a half-page fixed-format
  convergence/timestep summary (time, dt, iteration counts, CPU time); its
  "large edit" is a full thermal-hydraulic snapshot of every cell/junction
  at one instant, not a time history.
- The actual time-history results RAVEN needs (pressures, temperatures,
  signal variables, control-block outputs, trip signals, …) live in
  `trcxtv`, which is **binary** (text header + binary data blocks,
  demultiplexable with the companion `xtv2dmx` tool) and is designed to be
  read by the proprietary `AcGrace` plotting tool, not scraped by a
  lightweight Python parser the way RELAP5's columnar text output is.
- Signal variables, control-block outputs, and trip signals are written to
  `trcxtv`, in increasing ID order, every graphics edit — this is the
  natural TRACE analogue of RELAP5's "minor edit" variables, just trapped
  in the binary file instead of text.
- `GRAPHLEVEL` NAMELIST option (`minimal`/`limited`/`full`) controls how
  much is written to `trcxtv`; it does not add an ASCII alternative.

This is the key format mismatch with RELAP5 and drives the output design in
§6: there is no column-oriented text file to regex-scrape, so the interface
cannot be a drop-in reskin of `relapdata.py` — at least not using only the
stdlib; §6 revisits this once a third-party binary reader is brought in.

## 4. Proposed file layout and class architecture

```
ravenframework/CodeInterfaceClasses/TRACE/
    __init__.py
    TraceInterface.py      # CodeInterfaceBase subclass "Trace" — RAVEN glue
    TRACEparser.py         # deck reader/editor/writer (free-format + LOAD)
    tracedata.py           # output extraction -> {var: np.array}
    TRACE_User_manual_1.pdf   # (already present)
    TRACE_User_Manual_2.pdf   # (already present)
```

Register it the same way every other interface is registered — one import
line added to `ravenframework/CodeInterfaceClasses/Factory.py`:

```python
from .TRACE.TraceInterface import Trace
```

(`registerAllSubtypes(CodeInterfaceBase)` auto-discovers it; `subType="Trace"`
in the user's `<Code>` XML node is all that is needed afterward, confirmed
against `[[raven-dev-conventions]]` — no XSD regeneration or extra factory
wiring required.)

### 4.1 Variable addressing scheme (replaces RELAP5's `deck|card:word`)

RELAP5 samples address `card:word` (e.g. `20100154:2`) because cards are
globally numbered. TRACE components are identified by `(TYPE, NUM)` and
their data is a positional sequence of scalar cards/LOAD arrays with no
global numbering, so the RAVEN-facing variable name instead needs three
coordinates: **component number, array/scalar-field name, and index into
that field** (1 for a scalar, 1-based position for an array element):

```
<componentNum>|<fieldName>:<index>
```

Examples against the W4LOOP `pump` component `NUM=4` (`rhead/rtork/rflow/
rrho/romega` scalar card) and `pipe` component `NUM=1` (`dx` LOAD array):

- `4|romega:1` → the pump's nominal speed scalar (card word, index always 1)
- `1|dx:2` → the 2nd element of PIPE #1's `dx` (cell-length) array
- `4|rhead:1` → PIMP #4's rated head

This mirrors RELAP5's `card:word` shape closely enough to feel familiar to
existing RAVEN users, while being meaningful for TRACE's named-field,
component-scoped layout. `_convertVariableNameInInfo()` (renamed from
RELAP5's `_convertVariablNameInInfo`, fixing the inherited typo) parses this
into `(componentNum, fieldName, index)` instead of RELAP5's
`(deck, card, word)`.

### 4.2 `TraceInterface.py` — method-by-method plan

| Method | Behavior |
|---|---|
| `__init__` | set `addDefaultExtension` to `('inp','i','in')`; init `self.operators = []`, `self.inputAliases = {}`, `self.outputDeckNumber` n/a (no multi-deck) |
| `_readMoreXML` | parse `<operator>` blocks (copied from RELAP5 almost verbatim — code-agnostic); parse `<prefix>` override (optional — default derived from the output root RAVEN already generates); parse `<datatypes><integers>` for fields that must stay integer (e.g. `nff`, `ncells`) |
| `generateCommand` | find the `.inp` input among `inputFiles`; build `outputfile = 'out~' + base`; command = `<executable> --prefix <outputfile> -x --norand <addflags>` (mirrors RELAP5's `out~<base>` naming so gold-file naming conventions stay consistent across interfaces); returns `([('parallel', cmd)], outputfile)` |
| `createNewInput` | find input index → instantiate `TRACEparser` → run `_evaluateOperators` → build `modifDict` from `Kwargs['SampledVars']` keyed by the §4.1 scheme → `parser.modifyOrAdd(modifDict)` → `parser.printInput(currentInputFiles[index])` |
| `finalizeCodeOutput` | instantiate `tracedata.tracedata(workingDir, output)`; return the dict of requested output channels (see §6) |
| `checkForOutputFailure` | scan the tail of `<output>.msg`/`<output>.out` for TRACE's run-ending phrases (to be confirmed against a real run — manual text suggests failures raise explicit `INPUT ERROR DETECTED` / fatal-error banners in `trcmsg`, analogous to RELAP5's `"Transient terminated by ..."` check) |

### 4.3 Why keep three files instead of one

Same reasoning RELAP5 already demonstrates: `TraceInterface.py` should stay
RAVEN-API-shaped and free of TRACE-format minutiae, `TRACEparser.py` should
be usable/testable independent of RAVEN (pure deck I/O), and `tracedata.py`
should be swappable later (e.g. if a future TRACE version adds a documented
ASCII/HDF5 output mode, only `tracedata.py` changes). This also matches how
a RAVEN maintainer reviewing the PR will expect the change to be organized,
based on the RELAP5/RELAP5inssJp/RELAP7 precedent already in the codebase.

## 5. `TRACEparser.py` design

### 5.1 Constructor / read pass

```python
class TRACEparser():
  def __init__(self, inputFile, datatypes=None):
    self.lines = open(inputFile, 'r').readlines()
    self.printTag = 'TRACE PARSER'
    self.components = {}     # {(type, num): {'headerLine': i, 'fields': {...}}}
    self.datatypes = datatypes or {}
    self._parseStructure()
```

Unlike RELAP5 (where every physical line is independently addressable by a
leading card number), the TRACE parser's unit of addressing is the
**component block**: everything from a `TYPE NUM ID CTITLE` header line up
to (but not including) the next header line or the `* time-step data *`
section marker. `_parseStructure()` walks `self.lines` once, and for every
component block further decomposes it into named *fields* in declaration
order:

- a **scalar card** of up to 5 values becomes `fields[name] = {'lineNumber':
  i, 'values': [...], 'kind': 'scalar'}` — `name` is synthesized from the
  `*  word1  word2  ...*` comment line directly above the data line when
  present (W4LOOP decks consistently comment every scalar card this way:
  `*        ncells           nodes             jun1          jun2`), falling
  back to a positional `wordN` name when no comment header exists;
- a **LOAD array** (recognized by the `* <name> *` leading marker and
  terminated by a line containing a bare `e` token) becomes
  `fields[name] = {'lineNumber': (startLine, endLine), 'values': [...],
  'kind': 'array', 'raw': <original LOAD-encoded tokens>}`, fully expanded
  to a flat numeric list by `_decodeLoad()` (§5.2) so that `modifyOrAdd` can
  address `fields[name]['values'][index-1]` directly;
- a NAMELIST block is stored once per file under `self.namelist`, parsed
  into a flat `{var: value}` dict (comma-separated `name=value` pairs,
  continued across lines until `&end`/`$end`), independent of any
  component.

This mirrors RELAP5's `getTripsMinorEditsAndControlVars`-style single pass,
just keyed by component+field instead of by card number.

### 5.2 LOAD-format codec

```python
def _decodeLoad(tokens):
  """ tokens: flat list of whitespace-split strings between the marker
      and the terminating 'e' (inclusive); returns the expanded float list. """
  values = []
  pending = None
  for tok in tokens:
    if tok == 'e':
      break
    m = re.match(r'^([fimr])(\d{0,2})$', tok, re.IGNORECASE)
    if m:
      op, nn = m.group(1).lower(), int(m.group(2) or 0)
      if op == 'r':
        values += [pending] * nn
      elif op == 'f':
        pass  # 'f' with no following constant fills to end-of-array with `pending`; handled by caller once NCELLS is known
      elif op == 'm':
        values += [pending] * (10 * nn)
      elif op == 'i':
        nextval = ...  # look ahead to following token
        values += list(np.linspace(pending, nextval, nn + 2))[1:-1]
    elif tok == 's':
      continue  # skip-to-next-line marker; no value
    else:
      pending = float(tok)
      values.append(pending)
  return values
```

`_encodeLoad()` is the inverse: given the (possibly RAVEN-modified) flat
value list, re-emit the shortest valid LOAD-format line RAVEN can produce
safely. **Design choice:** rather than trying to re-derive repeat-compression
(`rNN`) on write-back — which risks subtly changing a neighboring value a
user didn't intend to touch — the writer always re-emits a fully expanded,
one-value-per-slot LOAD line (`v1 v2 v3 ... vN e`, wrapping at 5
values/line per the free-format rule in §3.2). This loses the original
file's cosmetic compactness but guarantees correctness, and is the same
trade-off RELAP5's `replaceword()` makes implicitly (it rewrites the whole
line, not just the changed word). A comment is added above the rewritten
array noting it was expanded by RAVEN, for human readers diffing the deck.

### 5.3 `modifyOrAdd(modifyDict, save=True)`

Signature-compatible in spirit with RELAP5's: `modifyDict['components']` is
`{componentNum: {fieldName: [{'position': idx, 'value': v}, ...]}}`, built
by the interface from `Kwargs['SampledVars']` using the §4.1 address
scheme. For each `(componentNum, fieldName)`:

1. Resolve `componentNum` to the matching `(type, num)` block (error if not
   found — mirrors RELAP5's "number of decks found..." `IOError` style via
   `raiseAnError` per RAVEN logging conventions).
2. If `fields[fieldName]['kind'] == 'scalar'`: directly overwrite
   `values[idx-1]`, re-render the fixed-width line.
3. If `'array'`: overwrite `values[idx-1]` in the expanded list, re-encode
   per §5.2.
4. Prepend a `* RAVEN INPUT VALUES ... *` comment block above each modified
   component, exactly like RELAP5 does, for provenance/debuggability in the
   generated deck.

### 5.4 `retrieveCardValues(listOfFields)`

Needed for the `<operator>` feature (§2) — same role as RELAP5's method of
the same name: given a list of `(componentNum, fieldName, index)` tuples,
return their current values from the *original* (unmodified) deck so an
`<operator>`'s `%card%` token can be substituted before the expression is
evaluated.

### 5.5 `printInput(outfile)`

Write `self.lines` (with modifications applied in place by line number)
back out. Unlike RELAP5's `deckLines` dict keyed by deck number, TRACE has
one flat `self.lines` list (no multi-deck), so this is simpler than the
RELAP5 equivalent — closer to `MOOSEparser`'s single-pass line rewrite than
to `RELAPparser.printInput`.

### 5.6 Risk flagged for prototyping

The biggest unknown is **how reliably a scalar card's field names can be
recovered from the comment line above it.** The W4LOOP listing is
consistently well-commented (every example in Manual 2 Appendix B is,
because it's manual-quality), but user-authored decks exported from SNAP
or hand-written might omit these comment headers. Mitigation: fall back to
positional addressing `<componentNum>|card<N>:word<M>` (card index `N`
counted from the component header, word index `M` within that card) when no
comment header is present, and document both addressing modes. This should
be validated against a second, less-tidy real-world deck during
prototyping (§11, Milestone 2) before committing to comment-header parsing
as the primary mechanism.

## 6. Output-extraction strategy

This is the one place where the TRACE interface **cannot** mirror RELAP5's
`relapdata.py` line-for-line, because RELAP5's time-history results live in
plain text (`out~*.o`, scraped by regex) while TRACE's live in the binary
`trcxtv` file (§3.4). The first draft of this plan treated the `trcxtv`
binary layout as undocumented and the long-pole risk of the whole project
(reverse-engineering it from scratch). That risk is now substantially
reduced: a third-party package, **[`xtvreader`](https://pypi.org/project/xtvreader/)**
(PyPI, v1.1.0, pure Python, "Python module for reading TRACE XTV graphics
files"), already implements an `trcxtv` reader. Four options, in order of
preference:

**Option A — use `xtvreader` (new preferred option).**
```python
from xtvreader import XtvFile
with open(xtvPath, 'rb') as f:
    xtv = XtvFile(f)
    series = xtv.getTimeVector('alpn-1A02')   # example channel name from the package's own docs
```
Its README states the `XtvFile` class "reads header information and spawns
component objects dynamically," determines from that header exactly which
bytes correspond to a requested channel at a given edit, and linearly
interpolates when a requested time or axial location falls between edits
or mesh indices — i.e. it already solves the §3.4 binary-parsing problem,
and ships its own `xtv2csv.py` command-line converter as a reference
implementation RAVEN doesn't need to reinvent. `tracedata.py`'s `xtvreader`
backend becomes a thin wrapper: open the `.xtv` file, call
`getTimeVector()` once per RAVEN-requested output variable, and assemble
the `{var: np.array}` dict `finalizeCodeOutput` returns (plus a shared
`time` array — see the open question below about exactly what
`getTimeVector()` returns).

This option is adopted as `tracedata.py`'s default/primary backend,
replacing the former "Option A" plan of hand-rolling a binary parser.
**However, it is not yet a zero-risk drop-in** — see the new risks folded
into §12 before this is finalized: the channel-naming convention
`xtvreader` expects (`alpn-1A02`-style) does not obviously match the
manual's documented AcGrace convention (`var-ccc`/`var-ccciii`, §3.4/Table
3-1), no license is declared on the PyPI package page or in its
dependency `py-xdrlib`, and — as of this writing — the package's own
GitHub source (`github.com/NRC-Research/xtvReader`, referenced by its own
README for editable/git installs) returns HTTP 404, so its internals could
not be independently inspected beyond the PyPI long-description text
quoted above. All three must be resolved (license clarified, naming
convention reconciled against a real `.xtv` file, source accessibility
confirmed) before `xtvreader` is added as a RAVEN dependency — treat
Milestone 3 (§11) as exactly that validation spike, not as "integration is
already done."

**Option B — hand-roll a binary `trcxtv` parser (fallback if `xtvreader`
doesn't pan out).** The original plan: obtain the XTV binary format spec
from NRC/TRACE source if available under the project's license terms, or
reverse-engineer record markers/endianness/header grammar from a real
`trcxtv` file by binary-diffing known scalar values against AcGrace's
displayed plot values. Real reverse-engineering work; only pursue this if
Option A is blocked on license/access/correctness grounds.

**Option C — shell out to `xtv2dmx` (and/or a SNAP/AcGrace command-line
export) as a subprocess, then parse *its* output format.** `xtv2dmx` is
described only as a demultiplexing tool that still produces a file AcGrace
reads — the manual does not document an ASCII export mode for it. Lowest
priority of the four; only revisit if both A and B stall.

**Option D — use `trcout`'s large edits as the (coarser) output channel.**
Every `EDINT` seconds TRACE writes a full large-edit snapshot to the ASCII
`trcout` file. This is parseable with the same regex-over-text-blocks
technique `relapdata.py` already uses for RELAP5's minor edits, with zero
binary-format and zero third-party-dependency risk, at the cost of (a)
coarser time resolution than `trcxtv` typically carries for the same
interval settings, (b) no direct exposure of signal-variable/control-
block/trip values (those are graphics-file-only per §3.4 — large edits are
a thermal-hydraulic-cell dump, not a control-system dump), and (c) a
per-component-type parsing module (large-edit layout differs by component
type), closer in spirit to building a small "large-edit grammar" than to
RELAP5's flat minor-edit table. Kept in the plan as a **dependency-free
fallback / CI-safe default** — if `xtvreader`'s license or correctness
can't be confirmed in time, Option D still lets the interface ship with
some working output path.

**Recommended plan:** build `tracedata.py` so the *interface-facing* method
(`returnData()`, same name as RELAP5's) is agnostic to which backend
produced the dict. Attempt Option A (`xtvreader`) first, validated against
a real `.xtv` file in Milestone 3; keep Option D (`trcout`) implemented in
parallel as the no-dependency fallback. Expose the choice via a
`<resultsSource>trcxtv|trcout</resultsSource>` XML switch (default `trcxtv`
once Option A is validated; `trcout` remains available as an explicit
opt-in for sites that can't or don't want the extra dependency).
`checkForOutputFailure` and `hasAtLeastMinorData`-equivalent sanity checks
apply to whichever backend is active.

**Open question to resolve during the Milestone 3 spike:** the PyPI
README's only usage example is `data = xtv.getTimeVector('alpn-1A02');
print(data)` — it does not show whether this returns a bare value array
(requiring the interface to separately ask for a `time` channel) or a
`(time, value)` pair/structured array. `tracedata.py`'s `xtvreader` backend
cannot be finalized until this is confirmed against the installed package
directly (`help(XtvFile.getTimeVector)` / reading its source once
installed), rather than assumed from the README prose.

**Units reminder for implementers:** `trcxtv`/`trcout`/`trcdmp` solution
data is always SI; only the `trcout` echo/labels can be flipped to English
units via `IOOUT`/`IOLAB` NAMELIST flags. The interface should not attempt
unit conversion itself — document that RAVEN receives whatever units the
user's `INOPTS` NAMELIST selected, exactly as RELAP5's interface already
assumes SI pass-through.

## 7. RAVEN XML input specification for the TRACE interface

Mirrors RELAP5's `<Code subType="Relap5">` block shape as closely as the
format differences allow:

```xml
<Models>
  <Code name="MyTRACE" subType="Trace">
    <executable>~/path/to/xtrace</executable>
    <!-- optional: override the --prefix RAVEN would otherwise derive
         from the generated output root -->
    <resultsSource>trcout</resultsSource>  <!-- or trcxtv once available; see Sec. 6 -->
    <!-- same code-agnostic <operator> feature ported from RELAP5 -->
    <operator variables="4|romega:1">
      <expression>%card%*1.05</expression>
      <cards>4|romega:1</cards>
    </operator>
    <!-- same <datatypes> feature ported from RELAP5, for fields that
         must stay integer (e.g. ncells, nff) -->
    <datatypes>
      <integers>3|ncells:1</integers>
    </datatypes>
  </Code>
</Models>
```

Sampler variable names follow §4.1:

```xml
<Samplers>
  <MonteCarlo name="MC_samp">
    <samplerInit><limit>10</limit></samplerInit>
    <variable name="4|romega:1">        <!-- pump nominal speed -->
      <distribution>pumpSpeed</distribution>
    </variable>
    <variable name="1|dx:2">             <!-- pipe #1 cell-2 length -->
      <distribution>cellLength</distribution>
    </variable>
  </MonteCarlo>
</Samplers>
```

`<Files>` block: just the single TRACE `.inp` deck (TRACE decks are
typically self-contained — no RELAP5-style companion steam-table file like
`tpfh2o` is required as a separate RAVEN `<Input>`, since TRACE's property
tables are either built in or declared inline via Material Properties Data).

`getInputSpecification()` should be implemented using RAVEN's `InputData`
system from the start (unlike RELAP5, which still uses the legacy
`_readMoreXML` free-parsing path) — per `[[raven-dev-conventions]]` and the
`raven-developer` skill, new entities should define their spec with
`InputData.parameterInputFactory` nodes for `<operator>`, `<cards>`,
`<expression>`, `<datatypes>`, `<integers>`, and `<resultsSource>`, so the
interface gets automatic XML validation/documentation generation rather
than hand-rolled `ValueError`s on every malformed node.

A new `doc/user_manual/code_interfaces/trace.tex` chapter documents this
block (see §10), following the `relap5.tex` chapter's section structure
(`Files`/`Models`/`Distributions`/`Samplers`/`Steps` subsections with
worked XML snippets).

## 8. Worked example — W4LOOP Test Problem

**Location:** `TRACE_User_Manual_2.pdf`, Appendix B "Sample Input Listings",
printed page 305 (table of contents lists it at page 305; the full listing
runs to printed page 355, immediately followed by the manual's second
example deck, "3 CHANs & POWER Comp. Test Problem", at page 356).

**What it is:** a steady-state-only deck for a Zion-plant 4-loop PWR,
coarse-noded with one explicit "broken loop" and the other three loops
lumped into one "intact loop". It uses the modern `POWER`+`HTSTR`
component pair (not legacy `ROD`/`SLAB`), free format throughout, and
constrained-steady-state (CSS, `STDYST=4`) type-1/3/5 controllers to drive
pump speed, feedwater flow, and HTSTR surface-area/conductance to target
values — i.e. exactly the kind of deck a RAVEN UQ study over "what if the
pump curve / feedwater flow / fuel conductance were perturbed" would target.
Component count is roughly 50 (`pipe`, `pump`, `tee`, `valve`, `break`,
`fill`, `prizer`, `plenum`, `vessel`, `htstr`, `power`), numbered 1-174 with
gaps (HTSTR groups 126-174 model the core/steam-generator conductors).

**Concrete fields visible in the listing that make good first-pass sampled
variables:**

- `pump` component `NUM=4` (broken-loop pump): card
  `RHEAD RTORK RFLOW RRHO ROMEGA` = `8.43e2  4.285e4  5.58  1.0e3  1.244e2`
  → address `4|romega:1` for rated speed, `4|rhead:1` for rated head.
- `pipe` component `NUM=1` (broken-loop hot-leg): LOAD array
  `* dx * 7.2400e+00 1.5000e+00e` (2 cells) → `1|dx:1`, `1|dx:2`.
- `pipe` component `NUM=1` initial pressure: `* p * f 1.5513e+07e` (filled
  constant across all cells) → `1|p:1` (and, because of the `f` fill
  encoding, every other cell index aliases to the same expanded value per
  §5.2's full-expansion write-back policy).
- CSS controller card for the broken-loop pump (`NUMCSS=4`,
  `AMNCSS=0.0`, `AMXCSS=200.0`) — a good second-pass candidate once
  component-indexed addressing is extended to CSS-controller blocks (not
  in v1 scope; see §12).
- Signal variable #2 (`IDSV=2, ISVN=21, ILCN=15, ICN1=3`) ties a control
  block output into the control system — useful for designing the
  `<resultsSource>` Option A/C channel-naming convention once output
  extraction is implemented, since signal-variable IDs are exactly the
  handle a `trcxtv`/`trcout` reader needs to key its output dict.

**Planned RAVEN regression-test input** (`tests/framework/CodeInterfaceTests/
TRACE/test_trace_code_interface.xml`, interface-only / no-executable like
RELAP5's `test_relap5_code_interface.xml`):

```xml
<Models>
  <Code name="MyTRACE" subType="Trace">
    <executable><!-- left empty; test_interface_only --></executable>
  </Code>
</Models>
<Samplers>
  <MonteCarlo name="MC_samp">
    <samplerInit><limit>5</limit></samplerInit>
    <variable name="4|romega:1">
      <distribution>pumpSpeed</distribution>
    </variable>
    <variable name="1|dx:1">
      <distribution>hotLegCellLen</distribution>
    </variable>
  </MonteCarlo>
</Samplers>
```

with the W4LOOP listing (re-typed from the manual into a standalone
`w4loop.inp` fixture file, since the manual only provides it as print-quality
PDF text, not a machine-readable attachment) as the `<Files>` input and
`test_interface_only=True` in the `tests` file, following the exact pattern
`RELAP5interfaceTestNoExecutable` already establishes — i.e. this test
validates that `createNewInput`/`TRACEparser` round-trip correctly without
needing a licensed TRACE executable in CI, same as every RELAP5
interface-only regression test today.

## 9. Regression-test plan

Follow the RELAP5 test suite's shape (`tests/framework/CodeInterfaceTests/
RELAP5/`) one-for-one where the feature exists in TRACE's v1 scope:

| RELAP5 test | TRACE v1 equivalent | Notes |
|---|---|---|
| `RELAP5interfaceTestNoExecutable` (basic MonteCarlo sampling, no executable, checks input round-trip + dummy CSV) | `TRACEinterfaceTestNoExecutable` | uses the W4LOOP fixture from §8 |
| `RELAP5interfaceTestSingleRunNoExecutable` | `TRACEinterfaceTestSingleRunNoExecutable` | single deterministic run, checks the rewritten `.inp` text |
| `RELAP5interfaceTestAliasAliasNoExecutable` | `TRACEinterfaceTestAliasNoExecutable` | exercises `inputAliases`-equivalent if ported (§12 — not committed for v1) |
| `RELAP5interfaceMultDeckTestNoExecutable` / `...ChoosingDeck` | *(skip)* | TRACE has no in-file multi-deck analogue (§2) |
| `RELAP5interfaceTestOperator` (operator/continuation-line regression, issue #2425) | `TRACEinterfaceTestOperator` | verifies the ported `<operator>` feature against a TRACE LOAD-array continuation (the `s` skip-to-next-line marker is TRACE's analogue of RELAP5's `+` continuation line that issue #2425 was about) |
| `INSSrelap5JapanInterfaceSampling` | *(skip — code-specific to RELAP5-INSS)* | |
| `RELAP5interfaceDynamicET` / `...HybridDynamicET` | *(deferred, §1/§12)* | DET needs its own design pass against TRACE trips |
| *(new)* `TRACEinterfaceTestLargeEditOutput` | exercises Option C (`trcout` large-edit) output extraction end-to-end against a short real/mocked `trcout` fixture, once a sample output file is available | |
| *(new)* `TRACEinterfaceTestLoadArrayRoundTrip` | unit-style test isolated to `TRACEparser` only: decode→modify→encode a `fNN/rNN/iNN/mNN`-laden LOAD array and assert the expanded values, independent of RAVEN | akin to testing `RELAPparser.countNumberOfWords`/`replaceword` in isolation |

All `test_interface_only=True`, matching every current RELAP5 regression
test (none of them require a licensed RELAP5 executable in CI, and TRACE
is similarly license-gated, so the same "mechanics-only" testing strategy
is required rather than optional). Gold files follow the existing
convention: run the test once, verify the rewritten `.inp` and output CSV
by hand, then `git add -f` them under `gold/` per
`[[raven-dev-conventions]]` (recall RAVEN's root `.gitignore` blanket-
ignores `*.csv` and the framework tests dir ignores `*.xml`, so both the
test input XML and any gold CSV need the `-f` force-add).

A `TestInfo` block (author `wangc`, `classesTested:
Models.Code.Trace`, a `revisions` list, and a `requirements` tag if an
R-SI-style requirement ID is assigned) should head every new test XML,
matching the header already shown in `test_relap5_code_interface.xml`.

## 10. Documentation plan

1. `doc/user_manual/code_interfaces/trace.tex` — new chapter, structured
   like `relap5.tex` (`Files`/`Models`/`Distributions`/`Samplers`/`Steps`
   subsections), documenting:
   - the `<Code subType="Trace">` block and every XML node from §7,
   - the `<componentNum>|<fieldName>:<index>` sampling address scheme,
     with a side-by-side comparison to RELAP5's `card:word` scheme so
     users migrating between the two interfaces aren't surprised,
   - the `<resultsSource>` switch and its current limitations (§6),
   - a note that DET/multi-deck/restart chaining are not yet supported
     (so users don't assume parity with the RELAP5 interface).
2. `doc/user_manual/existing_interfaces.tex` — add
   `\input{code_interfaces/trace.tex}` alongside the existing
   `relap5.tex`/`relap7.tex` lines.
3. Module/class/method docstrings follow the RAVEN docstring convention
   already enforced by the `raven-developer` skill (`@ In`/`@ Out` tags,
   `@author: wangc`, `Created on <date>` header) — same shape as
   `Relap5Interface.py`'s own header.
4. If `run-raven-docs` conventions apply (per the skill listing), rebuild
   the user manual PDF once the `.tex` chapter is in place to confirm it
   compiles cleanly alongside the existing interface chapters.

## 11. Phased implementation milestones

**Milestone 1 — Parser skeleton (no RAVEN integration yet).**
Write `TRACEparser.py` against the re-typed W4LOOP fixture (§8): structure
discovery (`_parseStructure`), LOAD codec (`_decodeLoad`/`_encodeLoad`),
`retrieveCardValues`, `modifyOrAdd`, `printInput`. Validate purely with
standalone unit tests (no `Code` model, no executable) — decode a known
array, modify a known scalar, re-encode, diff against hand-computed
expected text. This is the highest-value, lowest-risk slice to build first
because it is entirely executable-independent and de-risks the
§5.6 comment-header-naming question early.

**Milestone 2 — RAVEN glue + interface-only regression tests.**
Write `TraceInterface.py` (`generateCommand`, `createNewInput`, the ported
`<operator>`/`<datatypes>` features, `getInputSpecification`), register it
in `Factory.py`, and get `TRACEinterfaceTestNoExecutable` /
`...SingleRunNoExecutable` / `...Operator` (§9) passing — these only need
`createNewInput` to produce a correctly modified `.inp`, no actual TRACE
run. Validate the comment-header field-naming assumption from §5.6 against
a second real-world deck if one can be obtained (e.g. from a RAVEN/TRACE
user elsewhere at INL) in addition to W4LOOP, before locking in the
addressing scheme in documentation.

**Milestone 3 — `xtvreader` validation spike (new; do this before writing
any binary-parsing code).** Before adding `xtvreader` as a real dependency:
(a) confirm its license (ask the maintainer / check for a `LICENSE` file
once the source repo is reachable — it currently 404s, see §12) is
Apache-2.0-compatible for inclusion via `dependencies.xml`; (b) `pip
install xtvreader`, open a real `.xtv` file from a real TRACE run, and
confirm what `getTimeVector()` actually returns (value array only, or
time+value) and how its `alpn-1A02`-style channel names map to the
manual's `var-ccc`/signal-variable-ID conventions (§3.4); (c) only then
write `tracedata.py`'s `xtvreader` backend. This spike needs a real TRACE
executable (to produce a `.xtv` fixture) and is the natural point to
coordinate with whoever at INL holds TRACE executable access — same
real-run dependency the old plan had, but now scoped to *validating a
library* rather than *reverse-engineering a binary format from scratch*.

**Milestone 4 — Output extraction, fallback path (`trcout` large edits,
Option D).** Write `tracedata.py`'s dependency-free `trcout`-backed path
and `checkForOutputFailure`, using the same real TRACE run's `trcout`
output. Can proceed in parallel with Milestone 3 against the same
fixture run. Whichever of Milestone 3 or 4 lands first becomes the
`<resultsSource>` default; the other stays available as the documented
alternative. Together these produce the first **end-to-end** (sample →
run → parse → RAVEN DataObject) milestone, regardless of which backend
gets there first.

**Milestone 5 — Documentation + polish.**
`trace.tex`, user-manual wiring, final pass over docstrings/error messages
for RAVEN logging convention compliance (`raiseAnError`/`raiseAWarning`
rather than bare `IOError`/`ValueError`, per the `raven-developer` skill —
note RELAP5's own interface predates that convention and still raises bare
exceptions; the new TRACE interface should use the modern convention
rather than copying that particular wart).

## 12. Open questions / risks

1. **`xtvreader` is an unvetted third-party dependency with four open
   questions, not a solved problem yet** (downgraded from "XTV binary
   format undocumented," the single biggest risk in the first draft of
   this plan — see §6/Milestone 3 for the full discussion):
   - *License:* neither `xtvreader` nor its own dependency `py-xdrlib`
     declares a license in PyPI metadata (`license_expression`/
     `classifiers` are both empty for `xtvreader`; `license` is `None` for
     `py-xdrlib`). RAVEN is Apache-2.0; adding an unlicensed dependency to
     `dependencies.xml` is a blocker until this is clarified directly with
     the maintainer, not just inferred from the repo being on PyPI.
   - *Source accessibility:* the README's own install instructions point
     at `github.com/NRC-Research/xtvReader`, which currently returns HTTP
     404 (checked via both `gh api` and a plain HTTPS request) — it may
     be private, renamed, or removed. This means the package's internals
     could only be inspected via the PyPI long-description text, not the
     actual source, as of this writing; re-check before relying on it
     further, and get written confirmation from NRC-Research/the
     maintainer before treating it as a stable dependency.
   - *Channel-naming mismatch:* the package's own example channel name
     (`alpn-1A02`) does not obviously match the manual's documented
     `var-ccc`/`var-ccciii` AcGrace convention (§3.4/Table 3-1) or the
     signal-variable-ID convention (§3.4) — `tracedata.py` needs a
     translation layer here, and that layer can't be designed until a
     real `.xtv` file is opened with the library and its available
     channel names enumerated.
   - *Return shape unconfirmed:* see the open question at the end of §6 —
     does `getTimeVector()` return values only, or time+value?
   - *Maturity:* single maintainer, both published releases (1.0.1 and
     1.1.0) dated the same day (2026-06-10) — i.e. very young, with no
     track record yet to lean on. If any of the above can't be resolved,
     fall back to Option D (`trcout` large edits, dependency-free) as the
     permanent primary path, accepting its coarser fidelity (no direct
     signal-variable/control-block/trip channel access, coarser time
     resolution) rather than Option B's from-scratch reverse-engineering.
2. **Access to a licensed TRACE executable** is needed starting at
   Milestone 3 to generate real `trcout`/`trcxtv` fixtures; nothing before
   that point requires it (Milestones 1-2 are manual/fixture-driven only).
3. **Comment-header field naming (§5.6)** is the parser's main structural
   assumption and is only validated against one manual-quality deck so
   far (W4LOOP). Needs a second, more "ordinary" user deck to stress-test
   before the addressing scheme is finalized in documentation.
4. **DET/HDET support** is explicitly out of v1 scope (§1). TRACE's trip
   model (Manual 1 Ch. 6, Trip Data) is structurally different enough from
   RELAP5's (no direct `cntrlvar`/trip-unit equivalence demonstrated yet)
   that porting `dynamicEventTreeForRELAP5`/`_writeBranchInfo` needs its
   own design pass, not a mechanical port.
5. **Multi-case files** (§3.3 — a single `.inp` concatenating multiple
   independent TRACE cases, as the manual's own combined W4LOOP + "3 CHANs
   & POWER" example demonstrates) are assumed *not* to occur in RAVEN's
   use case (one case per deck, restart handled as separate files); the
   parser should raise a clear, explicit error if it detects a second
   `main data` block rather than silently mis-parsing it.
6. **`checkForOutputFailure` phrase list** is currently a guess based on
   manual prose ("INPUT ERROR DETECTED...", fatal-error banners in
   `trcmsg`) rather than a confirmed string from a real run; must be
   verified against actual `trcmsg`/`trcout` output in Milestone 3.
