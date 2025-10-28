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
## Docstring for `python_exec_make_input`

Here’s a drop‑in docstring you can use for `python_exec_make_input` (no `context` parameter, and with QE/VASP/LAMMPS examples as requested):

````python
def python_exec_make_input(
    code: str,
    work_dir: str,
    base_path: str,
    software: str,
    templates: dict | None = None,
    dry_run: bool = False,
    strict: bool = True,
) -> ResultEnvelope:
    """
    Execute LLM‑provided Python to generate *deterministic string fragments* or complete files
    for simulation inputs, then (optionally) merge those fragments into LLM‑provided templates
    and write the results to disk.

    This function is **software‑agnostic**: it has no built‑in knowledge of VASP, Quantum ESPRESSO,
    LAMMPS, or any other engine. It simply (1) runs user/LLM code in a sandbox, (2) collects either
    `fragments` (named string blocks) and/or `files` (fully rendered file texts), (3) substitutes
    `${NAME}` placeholders in `templates` with `fragments`, and (4) writes the final strings.

    Use this when you want the LLM to decide *what* to include (parameters, layout, filenames) but
    rely on short, deterministic Python to produce *long, precise, and validated* blocks such as
    coordinates, lattice matrices, species counts, K‑point grids, velocity tables, etc.

    ---
    EXECUTION MODEL
    - Code executes in a sandboxed environment rooted at `work_dir`.
    - Internet access is disabled; local file IO must be relative to `work_dir`.
    - `pymatgen`, `numpy`, and `scipy` are pre‑imported and available.
    - The executed code must define *at least one* of the following top‑level variables:
        • `fragments: Dict[str, str]`  # e.g., {"NAT": "54", "ATOMIC_POSITIONS": "..."}
        • `files: Dict[str, str]`      # e.g., {"pw.in": "... full text ..."}
      Returning both is allowed. `files` are used as‑is; `templates` (if provided) are rendered
      with `fragments`.

    MERGE & RENDERING
    - If `files` is present: those files are included directly in the output set.
    - If `templates` is provided and `fragments` is present: each template value is processed with
      `${NAME}` substitution using the `fragments` dictionary (single‑pass).
    - Unknown placeholders: raise an error in `strict=True` mode; otherwise they are left as‑is and
      a warning is recorded.

    VALIDATION (generic and software‑agnostic)
    - Placeholder coverage (no unresolved `${...}` in strict mode).
    - Line ending normalization and trailing whitespace trimming.
    - Filesystem safety (no path escapes outside `base_path`).
    - If numeric blocks are generated (e.g., positions), your code should ensure consistency
      (e.g., number of position lines matches atom count). You may also enforce minimal
      interatomic distance checks inside your code before returning the fragments.

    Args:
        code: Python code to execute inside the sandbox. It must define `fragments` and/or `files`.
              The code is responsible for loading any local structures (e.g., './Si.cif') and for
              all formatting/precision choices of generated blocks.
        work_dir: Working directory (sandbox root) where your code runs and reads/writes auxiliary files.
        base_path: Destination directory for the final rendered input files.
        software: Free‑form label of the intended engine (e.g., "QuantumESPRESSO", "VASP", "LAMMPS",
                  or any in‑house code). Used only for metadata; no behavior changes.
        templates: Optional dict mapping `filename -> template_string` containing `${PLACEHOLDER}` tokens.
                   These are rendered using the `fragments` returned by your code.
        dry_run: If True, perform execution and rendering but do not write files; return the rendered texts.
        strict: If True, error on unresolved placeholders. If False, leave them as‑is and record warnings.

    Returns:
        ResultEnvelope with:
          - ok: bool
          - data: {
                "files": Dict[str, str],          # final rendered filename->content mapping
                "file_paths": List[str],          # paths of written files (omitted in dry_run)
                "render_report": { "warnings": [...] },
                "summary": str
            }
          - errors: List[str] on failure

    ---
    ### Example 1: QuantumESPRESSO (Single File)

    - The LLM supplies a `pw.in` *template* with placeholders for short scalars and named blocks.
    - The Python code reads a local `Si.cif` and generates the long numeric blocks.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        work_dir="tasks/1-scf-qe-si",
        base_path="tasks/1-scf-qe-si",
        software="QuantumESPRESSO",
        templates={
            "pw.in": """&CONTROL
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

ATOMIC_POSITIONS crystal
${ATOMIC_POSITIONS}

CELL_PARAMETERS angstrom
${CELL_PARAMETERS}

K_POINTS automatic
${KPOINTS_AUTOMATIC}
"""
        }
    )
    ```

    Code to execute (produces `fragments`):
    ```python
    # Deterministic fragments from a local structure (Si.cif)
    from pymatgen.core import Structure, Element

    s = Structure.from_file("./Si.cif")  # read from work_dir
    nat = len(s)
    els = sorted({sp.symbol for sp in s.species})
    ntyp = len(els)

    def fmt(x): return f"{x: .9f}".replace("+", "").strip()

    # Positions (crystal) and cell (angstrom)
    pos = "\n".join(
        f"{s[i].species_string:2s}  {fmt(c[0])}  {fmt(c[1])}  {fmt(c[2])}"
        for i, c in enumerate(s.frac_coords)
    )
    cell = "\n".join(" ".join(fmt(v) for v in row) for row in s.lattice.matrix)

    # Species with masses; PP filenames kept generic (can be refined by the LLM in template choices)
    species_lines = []
    for el in els:
        mass = float(Element(el).atomic_mass)
        species_lines.append(f"{el:2s}  {mass:.2f}  {el}.UPF")
    atomic_species = "\n".join(species_lines)

    # K-points: either compute here or leave to the template as a scalar
    kpts = "8 8 8  0 0 0"  # example; can be changed by the LLM in the template

    fragments = {
        "NAT": str(nat),
        "NTYP": str(ntyp),
        "ATOMIC_SPECIES": atomic_species,
        "ATOMIC_POSITIONS": pos,
        "CELL_PARAMETERS": cell,
        "KPOINTS_AUTOMATIC": kpts,
    }
    ```

    ---
    ### Example 2: VASP (Multiple Files)

    - The LLM supplies templates for `INCAR`, `KPOINTS`, and `POSCAR`.
    - The Python code reads `Si.cif`, builds a **3×3×3** supercell, and generates the heavy POSCAR blocks.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        work_dir="tasks/2-scf-vasp-si",
        base_path="tasks/2-scf-vasp-si",
        software="VASP",
        templates={
            "INCAR": """SYSTEM = ${system_name}
ENCUT  = ${ENCUT}
ISMEAR = ${ISMEAR}
SIGMA  = ${SIGMA}
""",
            "KPOINTS": """Automatic mesh
0
Monkhorst-Pack
${KX} ${KY} ${KZ}
0 0 0
""",
            "POSCAR": """${system_name}
1.0
${LATTICE}
Si
${COUNTS}
Direct
${POSITIONS}
""",
            "POTCAR.sh": """#!/bin/bash
# Concatenate per-element POTCAR files into POTCAR
# Example (adjust paths as needed):
# cat /path/to/pp/Si/POTCAR > POTCAR
"""
        }
    )
    ```

    Code to execute (produces `fragments` for POSCAR and scalars):
    ```python
    from pymatgen.core import Structure

    # Load Si and build a 3x3x3 supercell
    s = Structure.from_file("./Si.cif")
    s = s * [[3, 0, 0], [0, 3, 0], [0, 0, 3]]  # 3×3×3

    def fmt(x): return f"{x: .9f}".replace("+", "").strip()

    # POSCAR lattice (3 lines), counts, and fractional positions
    lattice = "\n".join(" ".join(fmt(v) for v in row) for row in s.lattice.matrix)
    counts = str(len(s))  # single-species Si
    positions = "\n".join(
        f"{fmt(c[0])}  {fmt(c[1])}  {fmt(c[2])}"
        for c in s.frac_coords
    )

    fragments = {
        "system_name": "Si_3x3x3_supercell",
        "LATTICE": lattice,
        "COUNTS": counts,
        "POSITIONS": positions,
        # Small scalar choices for INCAR/KPOINTS can come from the LLM in the templates:
        "ENCUT": "450",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "KX": "6", "KY": "6", "KZ": "6",
    }
    ```

    ---
    ### Example 3: LAMMPS (Single Script File)

    - Different from the earlier EAM example: here we use a *templated* `in.run` and let code produce
      the repetitive system setup block (e.g., lattice/region/create commands) as a fragment.
    - You can also have the code produce a separate `data.*` file by returning it via `files`.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        work_dir="tasks/3-md-lammps-argon",
        base_path="tasks/3-md-lammps-argon",
        software="LAMMPS",
        templates={
            "in.run": """# LAMMPS (generic)
units           ${units}
atom_style      atomic
boundary        p p p

${SYSTEM_SETUP}

pair_style      ${pair_style}
pair_coeff      ${pair_coeff}

timestep        ${timestep}
thermo          ${thermo}
run             ${nsteps}
"""
        }
    )
    ```

    Code to execute (produces `fragments`, optionally `files`):
    ```python
    # Example: build a small simple-cubic Ar box via a generated SYSTEM_SETUP block.
    # (No external files required; parameters stay generic via placeholders.)
    import math

    a = 5.26  # lattice parameter (can be changed)
    nx = ny = nz = 4

    lines = [
        "lattice        sc %.3f" % a,
        "region         box block 0 %d 0 %d 0 %d" % (nx, ny, nz),
        "create_box     1 box",
        "create_atoms   1 box",
        "mass           1 39.948",
        "velocity       all create ${temp} 4928459 rot yes dist gaussian"
    ]
    fragments = {
        "units": "metal",
        "pair_style": "lj/cut 10.0",
        "pair_coeff": "1 1 0.0103 3.40",
        "timestep": "0.001",
        "thermo": "100",
        "nsteps": "10000",
        "SYSTEM_SETUP": "\n".join(lines),
    }

    # If you prefer a separate data file, you could also set:
    # files = {"data.cube": "<LAMMPS data format content here>"}
    ```

    ---
    NOTES & BEST PRACTICES
    - Keep templates focused on human-readable scaffolding and short scalars.
    - Use code to generate long, precision-sensitive sections (coordinates, cells, k-meshes, tables).
    - Favor stable formatting (fixed decimals, aligned columns) in code so diffs are meaningful.
    - In `strict=True` mode, ensure every `${...}` in your templates has a corresponding entry in `fragments`.
    - Avoid nested placeholders inside fragment strings (substitution is single-pass on templates).

    """
````
