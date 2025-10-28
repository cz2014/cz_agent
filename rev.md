Below is a **high‑level design** for `python_exec_make_input` that fits your environment (same execution model and `ResultEnvelope` contract you’re already using), stays **software‑agnostic**, and cleanly splits responsibility between **LLM‑written text** and **LLM‑written code** that generates the heavy, precise strings.

---

## Design goals (mapped to your requirements)

1. **Software‑agnostic core**

   * The function knows nothing about VASP/QE/LAMMPS specifics.
   * It only understands the concepts of **templates** (LLM‑provided text with placeholders) and **fragments** (code‑generated strings to fill the placeholders).

2. **High‑level design, minimal assumptions**

   * Clear execution contract: the LLM supplies (a) a code snippet and (b) optional templates; the function executes the code, merges results into templates, validates, and writes.

3. **Split the work to maximize reliability**

   * **LLM provides**: human‑readable parts (namelists, comments, parameter choices) and **small helper code**.
   * **Code produces**: deterministic numeric/text blocks (coordinates, species lists, k‑point grids, cell matrices, velocity sections, long tables) **from structured context** you pass in (structure objects, pseudopotential mapping, k‑mesh, velocities, etc.).

4. **Explain the execution path clearly**

   * Bullet‑point workflow and a concrete **pw.in** example showing which parts are written by the LLM vs produced by code.

---

## Function contract (proposed)

```python
def python_exec_make_input(
    code: str,                      # LLM-supplied Python that builds fragments or files
    work_dir: str,                  # sandbox working directory for execution
    base_path: str,                 # where final files will be written
    software: str,                  # free-form, e.g. "QuantumESPRESSO", "VASP", "LAMMPS", "InHouse"
    templates: dict | None,         # {filename: template_text} with ${PLACEHOLDER} markers (optional)
    context: dict | None,           # structured inputs from prior tools (structure, pp_map, kmesh, etc.)
    dry_run: bool = False,          # if True, return rendered strings without writing
    strict: bool = True             # if True, error on any unresolved placeholders
) -> ResultEnvelope:
    """
    Execute LLM-provided code that renders numeric/structured blocks ("fragments"),
    merge fragments into LLM-provided templates, validate, and (optionally) write files.

    REQUIRED OUTPUTS FROM EXECUTED CODE (one of the following must be provided):
    - 'files'     : Dict[str, str]     # fully-rendered file contents (no templating required)
      OR
    - 'fragments' : Dict[str, str]     # named string fragments to inject into templates

    MERGE STRATEGY:
    - If 'files' is present, skip templating and use as-is.
    - Else render 'templates' by replacing ${NAME} with fragments[NAME].
      Unknown placeholders -> error in strict mode; warning otherwise.

    VALIDATION (generic, software-agnostic):
    - Placeholder coverage & empties
    - Line ending normalization
    - No absolute path escapes when writing
    - Optional structure-based sanity checks if 'structure' is in context:
      * counts against known blocks (e.g., number of positions == len(structure))
      * minimum interatomic distance (reuse your structure validator if available)

    RETURNS:
    - On success, .data includes:
        * "files": {filename: content}
        * "render_report": metrics (placeholders filled, lengths, warnings)
        * "file_paths": if written
    """
    ...
```

> **Why this contract?**
> • It’s **software‑agnostic** (no INCAR/namelist knowledge).
> • It allows two modes: *code renders everything* (returns `files`), or *code renders only the heavy parts* (returns `fragments`) and the function merges them into templates.
> • It centralizes **generic validation** and filesystem safety, leaving domain‑specific choices to the LLM.

---

## What the LLM should generate vs what the code should generate

**LLM (template & parameter choices):**

* Human‑readable scaffolding: headers, comments, namelists/keywords, and overall file layout.
* All **scalar parameter choices** (e.g., `calculation`, `smearing`, `ecutwfc`, `conv_thr`, thermostat selections, time steps) — these are short and easy for the LLM to pick.
* File names, prefixes, and directory names (short strings).
* Placeholder names to mark where computed blocks go (e.g., `${ATOMIC_SPECIES}`, `${ATOMIC_POSITIONS}`, `${CELL_PARAMETERS}`, `${KPOINTS_AUTOMATIC}`, `${NAT}`, `${NTYP}`, etc.).

**LLM‑generated code (deterministic fragments):**

* Long, precision‑sensitive blocks derived from structured inputs:

  * Atomic positions (Direct/Fractional or Cartesian) with fixed precision and alignment
  * Cell/lattice matrices with unit labels
  * Species + masses + pseudopotential filenames from a `pseudo_map`
  * K‑point grids or explicit K‑point lists
  * Velocities, constraints, index maps, region definitions, pair lists, etc.
* Auto‑computed counters (`NAT`, `NTYP`) to prevent mismatch.
* Any repetitive, tabular sections that would be brittle to “type out” in text.

**Why this split?**

* It **reduces tokens** (the LLM emits compact code + template instead of thousands of digits).
* It **improves correctness** (code computes counts and formats consistently).
* It **keeps the core generic** (no tool‑specific parameters inside `python_exec_make_input`).

---

## How `python_exec_make_input` runs (step‑by‑step)

* **Inputs:** `code`, optional `templates`, and a `context` dictionary that **you** assemble from prior tool calls (e.g., `structure`, `pseudo_map`, `kmesh`, `coord_type`, `cell_unit`, velocities, constraints).
* **Sandbox setup:** Execute `code` in the same sandbox model as your structure function (pymatgen/numpy/scipy available). Inject `context`.
* **Extraction:** After execution, read back either:

  * `files: Dict[str, str]` (already fully rendered), **or**
  * `fragments: Dict[str, str]` (named string blocks to substitute into `templates`).
* **Rendering:**

  * If `files` present → skip templating.
  * Else substitute `${NAME}` placeholders in each template with `fragments["NAME"]`.
  * Unknown placeholder → error (strict) or warning (non‑strict).
* **Validation (generic):**

  * Verify no unresolved placeholders.
  * Normalize line endings and strip trailing spaces.
  * If `structure` is present in `context`, optionally check:

    * number of positions lines equals number of sites
    * min interatomic distance ≥ threshold (reuse your existing validator)
* **Write (unless `dry_run=True`):**

  * Call your existing `make_input(...)` (or inline write) to produce files under `base_path`.
* **Return:**

  * `ResultEnvelope(ok=True, data={"files": ..., "file_paths": ..., "render_report": ...})` with a concise summary.

---

## Example: **pw.in** (Quantum ESPRESSO) — who does what?

> This is only an **example** to illustrate the split. The **function itself** remains generic and does not encode any QE/VASP/LAMMPS parameters.

### 1) **Template** (LLM‑provided text with placeholders)

```text
&CONTROL
  calculation = '${calculation}'
  prefix      = '${prefix}'
  outdir      = '${outdir}'
/
&SYSTEM
  ibrav = 0
  nat   = ${NAT}
  ntyp  = ${NTYP}
  ecutwfc = ${ecutwfc}
  occupations = '${occupations}'
/
&ELECTRONS
  conv_thr = ${conv_thr}
/
ATOMIC_SPECIES
${ATOMIC_SPECIES}

ATOMIC_POSITIONS ${coord_type}
${ATOMIC_POSITIONS}

CELL_PARAMETERS ${cell_unit}
${CELL_PARAMETERS}

K_POINTS automatic
${KPOINTS_AUTOMATIC}
```

**Provided directly by the LLM**

* All the small scalar values and strings: `${calculation}`, `${prefix}`, `${outdir}`, `${ecutwfc}`, `${occupations}`, `${conv_thr}`, `${coord_type}`, `${cell_unit}`.
* The overall shape and ordering of sections.

### 2) **Code** (LLM‑provided; generates numeric blocks & counters)

```python
# context expected keys (examples):
# - context["structure"]: pymatgen Structure (from read_structure)
# - context["pseudo_map"]: dict like {"Mo": "Mo.pbe-n-kjpaw_psl.1.0.0.UPF", "S":"S.pbe-n-kjpaw_psl.1.0.0.UPF"}
# - context["kmesh"]: [kx, ky, kz]
# - context["coord_type"]: "crystal" or "angstrom"
# - context["cell_unit"]: "angstrom" (or "bohr")

from pymatgen.core import Structure

def _fmt_float(x):        # stable formatting helper
    return f"{x: .9f}".replace("+", "").strip()

def fragments_from_context(ctx: dict) -> dict:
    s: Structure = ctx["structure"]

    # Count species and atoms
    nat  = len(s)
    syms = [str(sp.symbol) for sp in s.species]
    ntyp = len(sorted(set(syms)))

    # ATOMIC_SPECIES (mass via composition data; pp via pseudo_map)
    species_sorted = sorted(set(syms), key=lambda z: z)
    lines_species = []
    for el in species_sorted:
        mass = float(s.composition.element_composition[el].atomic_mass)
        pp   = ctx["pseudo_map"].get(el, f"{el}.UPF")
        lines_species.append(f"{el:2s}  {_fmt_float(mass)}  {pp}")
    atomic_species = "\n".join(lines_species)

    # Positions
    if ctx.get("coord_type", "crystal").lower().startswith("crys"):
        frac = s.frac_coords
        pos_lines = [f"{str(s[i].species_string):2s}  {_fmt_float(frac[i,0])}  {_fmt_float(frac[i,1])}  {_fmt_float(frac[i,2])}"
                     for i in range(nat)]
    else:
        cart = s.cart_coords
        pos_lines = [f"{str(s[i].species_string):2s}  {_fmt_float(cart[i,0])}  {_fmt_float(cart[i,1])}  {_fmt_float(cart[i,2])}"
                     for i in range(nat)]
    atomic_positions = "\n".join(pos_lines)

    # Cell
    a = s.lattice.matrix  # 3x3 in Angstrom
    cell_parameters = "\n".join(" ".join(_fmt_float(x) for x in row) for row in a)

    # K_POINTS (automatic)
    kx, ky, kz = ctx.get("kmesh", [1,1,1])
    kpoints_automatic = f"{int(kx)} {int(ky)} {int(kz)}  0 0 0"

    return {
        "NAT": str(nat),
        "NTYP": str(ntyp),
        "ATOMIC_SPECIES": atomic_species,
        "ATOMIC_POSITIONS": atomic_positions,
        "CELL_PARAMETERS": cell_parameters,
        "KPOINTS_AUTOMATIC": kpoints_automatic,
        "coord_type": ctx.get("coord_type", "crystal"),
        "cell_unit": ctx.get("cell_unit", "angstrom"),
    }

fragments = fragments_from_context(context)
```

**Produced by code**

* `${NAT}`, `${NTYP}` counters
* `${ATOMIC_SPECIES}`, `${ATOMIC_POSITIONS}`, `${CELL_PARAMETERS}`, `${KPOINTS_AUTOMATIC}`
* Re‑expose `${coord_type}`, `${cell_unit}` if the template references them (so the merge phase is self‑contained).

### 3) **Merge & write (inside `python_exec_make_input`)**

* Replace each placeholder in the template with the corresponding entry from `fragments`.
* Validate no unresolved placeholders remain (especially `NAT`/`NTYP`).
* Optionally verify number of positions equals `len(structure)`, run min‑distance check.
* Write to disk using your existing `make_input` routine.

---

## Why this design works well

* **Speed & reliability:** Numeric blocks are computed once by code; the LLM doesn’t stream thousands of digits.
* **General & future‑proof:** The core function never mentions INCAR, namelists, or LAMMPS commands. It just merges text with fragments.
* **Deterministic formatting:** You can centralize helper routines (precision, column widths, unit labels) so every file uses the same formatting rules.
* **Validatable:** Easy to add generic checks (placeholder coverage, counts, line endings) without touching any domain logic.

---

## Suggestions / optional enhancements

* **Built‑in helper library for rendering**
  Provide a tiny `helpers` module available in the sandbox (no external deps) with functions like:

  * `helpers.render_atomic_positions(structure, mode="crystal", precision=9)`
  * `helpers.render_cell_parameters(structure, unit="angstrom", precision=9)`
  * `helpers.render_kmesh(kx,ky,kz,shift=(0,0,0))`
    The LLM’s code then calls these helpers, reducing the amount of code it must generate and standardizing output.

* **Mini templating (no dependencies):**
  Use `string.Template` (`${NAME}` placeholders) to avoid logic in templates. Loops/lists should be pre‑rendered by code into one big string.

* **Strict/lenient modes:**

  * **Strict** fails on any unresolved `${...}` or empty critical blocks.
  * **Lenient** logs warnings and continues (useful for exploratory runs).

* **Provenance stamping:**
  On write, append a short comment footer indicating which placeholders were code‑generated and from which context keys (helps tracing).

* **Dry‑run previews:**
  Return the rendered strings without writing for quick inspection or diffs.

---

## Putting it all together (concise pseudo‑skeleton)

```python
def python_exec_make_input(code, work_dir, base_path, software, templates=None, context=None, dry_run=False, strict=True) -> ResultEnvelope:
    # 1) Execute code in sandbox with `context` injected
    #    Expect either `files` or `fragments` in extracted outputs
    result = exec_python_code(code, work_dir, data_keys=context or {},
                              extraction={"files": {"type": "dict"}, "fragments": {"type": "dict"}},
                              validators={})  # keep generic validators here

    if not result.ok:
        return result

    files = result.data.get("extracted", {}).get("files")
    fragments = result.data.get("extracted", {}).get("fragments")

    # 2) If needed, render templates with fragments
    rendered = {}
    if files:
        rendered = files
    else:
        if not templates:
            return ResultEnvelope(ok=False, errors=["No templates provided and no 'files' produced by code"],
                                  provenance={"tool": "python_exec.python_exec_make_input", "version": "1.0"})
        for fname, tmpl in templates.items():
            text = safe_template_substitute(tmpl, fragments or {}, strict=strict)  # ${NAME}
            rendered[fname] = normalize_line_endings(text)

    # 3) Generic validations (placeholders, empties, optional structure checks from `context`)
    warnings = generic_validate(rendered, fragments, context, strict=strict)

    # 4) Write or return
    if dry_run:
        return ResultEnvelope(ok=True, data={"files": rendered, "render_report": {"warnings": warnings}},
                              provenance={"tool": "python_exec.python_exec_make_input", "version": "1.0"})

    # Reuse your existing writer
    mi = MakeInputSchema(task_id=context.get("task_id", ""), software=software, base_path=base_path, files=rendered)
    write_res = make_input(mi)
    if not write_res.ok:
        return write_res

    # 5) Bubble up summary + files
    write_res.data["files"] = rendered
    write_res.data["render_report"] = {"warnings": warnings}
    return write_res
```

> Note: The above is a **skeleton** (intentionally light on implementation details), showing the separation of concerns and how you’d wire this into your existing `make_input` writer.

---

### Bottom line

* **Yes**, it’s better to have the LLM output **code + short templates** and let the code produce the long, precise strings (POSCAR blocks, `ATOMIC_POSITIONS`, etc.).
* The proposed `python_exec_make_input` keeps your core **generic**, improves **speed**, and raises **correctness** via deterministic formatting and validation.
* The **pw.in** example shows a clean division: *LLM chooses parameters and structure*, while *code emits the heavy blocks*, and the function merges and writes.


---
## Docstring for `python_exec_make_input`.

Here’s a drop-in docstring you can use for `python_exec_make_input` that mirrors the style of your original `make_input` docstring and includes three worked examples (QE, VASP with a 3×3×3 Si supercell, and LAMMPS with a different setup):

````python
def python_exec_make_input(
    code: str,
    work_dir: str,
    base_path: str,
    software: str,
    templates: dict | None = None,
    context: dict | None = None,
    dry_run: bool = False,
    strict: bool = True
) -> ResultEnvelope:
    """
    Execute LLM-provided Python code that renders precise numeric/string fragments,
    merge those fragments into LLM-provided templates, validate, and (optionally) write
    the final input files to disk. This function remains software-agnostic and does not
    encode any tool-specific parameters or syntax; it simply merges text.

    EXECUTION MODEL
    - The 'code' runs in a sandbox with `pymatgen`, `numpy`, and `scipy` available.
    - The 'context' dictionary (assembled by upstream tools) is injected into the
      execution environment for deterministic, code-generated blocks (e.g., atomic
      positions, cell matrices, species lists, k-point lines, velocities).
    - The executed code MUST return either:
        1) `files: Dict[str, str]`     # fully rendered files (skip templating), or
        2) `fragments: Dict[str, str]` # named string fragments for placeholder injection
    - If 'files' are returned, they are used as-is. Otherwise, the provided 'templates'
      are rendered by replacing `${NAME}` placeholders with `fragments["NAME"]`.

    REQUIRED OUTPUT CONTRACT (from executed 'code')
        - One of:
            - files: Dict[str, str]
            - fragments: Dict[str, str]
        - If 'fragments' are returned, all placeholders referenced in 'templates'
          should be resolvable. In `strict=True` mode, unresolved placeholders
          cause an error.

    VALIDATION (software-agnostic)
    - Placeholder coverage and empties detection.
    - Normalization of line endings and trailing whitespace trimming.
    - Optional structure checks if 'structure' is present in `context`:
        * Count matching (e.g., number of atomic positions equals len(structure))
        * Minimum interatomic distance threshold (reusing configured validators)

    Args:
        code: Python source code (LLM-generated) that produces either 'files' or 'fragments'.
        work_dir: Working directory to execute the code (sandbox root).
        base_path: Target directory to write the final files.
        software: Free-form label of the target engine (e.g., "QuantumESPRESSO", "VASP", "LAMMPS").
        templates: Optional dict of {filename: template_text} with ${PLACEHOLDER} markers.
        context: Optional dict that carries upstream structured data (e.g., structure, pseudo_map,
                 kmesh, coord_type, cell_unit, velocities) for code to consume.
        dry_run: If True, returns rendered strings without writing to disk.
        strict: If True, error on any unresolved placeholders; otherwise warn and continue.

    Returns:
        ResultEnvelope with:
          - data["files"]: {filename: content} (rendered strings)
          - data["file_paths"]: paths of written files (if dry_run=False)
          - data["render_report"]: placeholder coverage and warnings
          - data["summary"]: short human-readable summary
        On failure, ok=False with errors and partial diagnostics.

    ---
    ### Example 1: Quantum ESPRESSO (Single File via Template+Fragments)

    In this example, the LLM:
      - Provides a QE `pw.in` template with placeholders for large numeric blocks.
      - Provides short scalar parameters directly in `templates` (as `${...}` placeholders).
      - Provides 'code' that generates fragments from `context` (e.g., ATOMIC_POSITIONS, CELL_PARAMETERS).

    **Call:**
    ```python
    python_exec_make_input(
        code=\"\"\"\
from pymatgen.core import Structure

def _fmt(x): return f\"{x: .9f}\".replace(\"+\", \"\").strip()

s = context[\"structure\"]  # provided by upstream (e.g., loaded earlier)

# Species & counts
nat = len(s)
species = [site.specie.symbol for site in s.sites]
ntyp = len(sorted(set(species)))

# ATOMIC_SPECIES from pseudo_map (fallback names if missing)
pseudo_map = context.get(\"pseudo_map\", {})
lines_species = []
for el in sorted(set(species)):
    mass = float(s.composition.element_composition[el].atomic_mass)
    pp = pseudo_map.get(el, f\"{el}.UPF\")
    lines_species.append(f\"{el:2s}  {_fmt(mass)}  {pp}\")
atomic_species = \"\\n\".join(lines_species)

# Positions (fractional or cartesian based on context)
coord_type = context.get(\"coord_type\", \"crystal\")
if coord_type.lower().startswith(\"crys\"):
    coords = s.frac_coords
else:
    coords = s.cart_coords
pos_lines = [f\"{s[i].specie.symbol:2s}  {_fmt(coords[i,0])}  {_fmt(coords[i,1])}  {_fmt(coords[i,2])}\"
             for i in range(nat)]
atomic_positions = \"\\n\".join(pos_lines)

# Cell parameters (Angstrom)
a = s.lattice.matrix
cell_parameters = \"\\n\".join(\" \".join(_fmt(x) for x in row) for row in a)

# K-points (automatic)
kx, ky, kz = context.get(\"kmesh\", [12,12,12])
kpoints_auto = f\"{int(kx)} {int(ky)} {int(kz)} 0 0 0\"

fragments = {
    \"NAT\": str(nat),
    \"NTYP\": str(ntyp),
    \"ATOMIC_SPECIES\": atomic_species,
    \"ATOMIC_POSITIONS\": atomic_positions,
    \"CELL_PARAMETERS\": cell_parameters,
    \"KPOINTS_AUTOMATIC\": kpoints_auto,
    \"coord_type\": coord_type,
    \"cell_unit\": context.get(\"cell_unit\", \"angstrom\"),
}
\"\"\",
        work_dir=\"tasks/qe-si\",
        base_path=\"tasks/qe-si\",
        software=\"QuantumESPRESSO\",
        templates={
            \"pw.in\": \"\"\"&CONTROL
  calculation = '${calculation}'
  prefix      = '${prefix}'
  outdir      = '${outdir}'
/
&SYSTEM
  ibrav = 0
  nat   = ${NAT}
  ntyp  = ${NTYP}
  ecutwfc = ${ecutwfc}
  occupations = '${occupations}'
/
&ELECTRONS
  conv_thr = ${conv_thr}
/
ATOMIC_SPECIES
${ATOMIC_SPECIES}

ATOMIC_POSITIONS ${coord_type}
${ATOMIC_POSITIONS}

CELL_PARAMETERS ${cell_unit}
${CELL_PARAMETERS}

K_POINTS automatic
${KPOINTS_AUTOMATIC}
\"\"\"
        },
        context={
            # Upstream provided structure & simple scalars; long blocks come from code
            \"structure\": Structure.from_file(\"./Si.cif\"),  # upstream placed CIF into work_dir
            \"pseudo_map\": {\"Si\": \"Si.pbe-n-kjpaw_psl.1.0.0.UPF\"},
            \"kmesh\": [12, 12, 12],
            # Template scalars for the LLM to set:
            \"calculation\": \"scf\",
            \"prefix\": \"si\",
            \"outdir\": \"./tmp\",
            \"ecutwfc\": 40,
            \"occupations\": \"smearing\",
            \"conv_thr\": 1e-8,
            \"coord_type\": \"crystal\",
            \"cell_unit\": \"angstrom\"
        }
    )
    ```

    ---
    ### Example 2: VASP (Multiple Files; POSCAR from Si.cif → 3×3×3 Supercell)

    In this example, the LLM:
      - Uses `code` to read `Si.cif` with pymatgen and build a 3×3×3 supercell.
      - Returns fragments for long numeric sections (lattice + coordinates) for POSCAR.
      - Supplies small scalars and lightweight text directly in templates for INCAR/KPOINTS.
      - A simple shell script is provided to concatenate POTCARs (paths are project-specific).

    **Call:**
    ```python
    python_exec_make_input(
        code=\"\"\"\
from pymatgen.core import Structure

def _fmt(x): return f\"{x: .9f}\".replace(\"+\", \"\").strip()

# Read base structure and build supercell 3x3x3
s = Structure.from_file(\"./Si.cif\")
s = s * [[3,0,0],[0,3,0],[0,0,3]]

# Lattice lines (POSCAR format)
lat = s.lattice.matrix
lattice_block = \"\\n\".join(\" \".join(_fmt(x) for x in row) for row in lat)

# Species counts (POSCAR-style ordering by species name)
species = [site.specie.symbol for site in s.sites]
unique = sorted(set(species))
counts = [species.count(el) for el in unique]
species_line = \" \".join(unique)
counts_line  = \" \".join(str(c) for c in counts)

# Direct (fractional) coordinates
frac = s.frac_coords
coord_lines = [f\"{_fmt(frac[i,0])}  {_fmt(frac[i,1])}  {_fmt(frac[i,2])}\" for i in range(len(s))]
positions_block = \"\\n\".join(coord_lines)

fragments = {
    \"LATTICE\": lattice_block,
    \"SPECIES_LINE\": species_line,
    \"COUNTS_LINE\": counts_line,
    \"POSITIONS_DIRECT\": positions_block
}
\"\"\",
        work_dir=\"tasks/vasp-si-supercell\",
        base_path=\"tasks/vasp-si-supercell\",
        software=\"VASP\",
        templates={
            \"INCAR\": \"\"\"SYSTEM = Si 3x3x3 Supercell
# (LLM provides short scalars; numeric heavy blocks are code-generated into POSCAR)
ENCUT = 400
ISMEAR = 0
SIGMA = 0.05
\"\"\",
            \"KPOINTS\": \"\"\"Automatic mesh
0
Monkhorst-Pack
6 6 6
0 0 0
\"\"\",
            \"POSCAR\": \"\"\"Si 3x3x3 Supercell
1.0
${LATTICE}
${SPECIES_LINE}
${COUNTS_LINE}
Direct
${POSITIONS_DIRECT}
\"\"\",
            \"POTCAR.sh\": \"\"\"#!/bin/bash
# Concatenate element POTCARs (example paths only)
# zcat /path/to/pp/Si/POTCAR.Z > POTCAR
# OR
# cat  /path/to/pp/Si/POTCAR   > POTCAR
\"\"\"
        },
        context={
            # No need to pass structure in context: code reads and expands Si.cif itself
        }
    )
    ```

    ---
    ### Example 3: LAMMPS (Single Script; Code Generates a DATA file block)

    Scenario:
      - The LLM uses a simple `in.run` template that references an external `data.si` file.
      - The executed code produces the `data.si` content (atoms, cell, masses) from `context`.
      - This pattern keeps the long atom lists/code-generated and the input script readable.

    **Call:**
    ```python
    python_exec_make_input(
        code=\"\"\"\
from pymatgen.core import Structure

def _fmt(x): return f\"{x: .9f}\".replace(\"+\", \"\").strip()

s = context[\"structure\"]  # upstream provided
# Build a simple LAMMPS 'data' content (atoms, box, masses) for a single element
lat = s.lattice
a,b,c = lat.abc
alpha,beta,gamma = lat.angles

# Orthogonalize cell for demo (production code should map triclinic properly)
# Here we just take the lattice matrix and extract bounds approximately
m = lat.matrix
xhi = m[0,0]; yhi = m[1,1]; zhi = m[2,2]

species = sorted(set([site.specie.symbol for site in s.sites]))
assert len(species) == 1, \"Example expects a single-element structure\"
el = species[0]

masses = {el: float(s.composition.element_composition[el].atomic_mass)}

# Atom lines: id mol type x y z (type=1)
atom_lines = []
for i,site in enumerate(s.sites, start=1):
    x,y,z = site.frac_coords @ lat.matrix  # cartesian
    atom_lines.append(f\"{i} 1 1 {_fmt(x)} {_fmt(y)} {_fmt(z)}\")

data_text = f\"\"\"LAMMPS data file via python_exec_make_input

{len(s.sites)} atoms
1 atom types

0.0 {_fmt(xhi)} xlo xhi
0.0 {_fmt(yhi)} ylo yhi
0.0 {_fmt(zhi)} zlo zhi

Masses

1 {_fmt(masses[el])}

Atoms # atomic
\"\"\" + \"\\n\".join(atom_lines)

files = {
    \"data.si\": data_text
}
\"\"\",
        work_dir=\"tasks/lammps-si\",
        base_path=\"tasks/lammps-si\",
        software=\"LAMMPS\",
        templates={
            \"in.run\": \"\"\"# Minimal LAMMPS script using an external data file
units           metal
atom_style      atomic
read_data       data.si

# (LLM may set pair_style/coeff, thermo, time step, etc.)
pair_style      lj/cut 2.5
pair_coeff      * * 0.01034 2.0951

neighbor        2.0 bin
neigh_modify    delay 10

timestep        0.001
thermo          100

run             1000
\"\"\"
        },
        context={
            # Upstream provides the structure; the code generates 'data.si'
            \"structure\": Structure.from_file(\"./Si.cif\")
        }
    )
    ```

    ---
    NOTES
    - The function itself remains generic and contains no VASP/QE/LAMMPS semantics.
    - The LLM picks short scalar parameters and overall layout via `templates`.
    - The heavy, precision-sensitive blocks are produced by `code` from structured `context`.
    - Use `dry_run=True` to preview rendered strings without writing.
    - In `strict=True`, any unresolved `${...}` raises an error to catch template/fragment drift.
    """
````
