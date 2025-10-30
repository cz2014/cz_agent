# This file shows final tests for production purpose

Each example could include following fields:
- Query: user input for agent
- RAG references: what references the agent have access (e.g., QE pw.x documents, VASP wiki)
- RAG retrieval: what the agent learned and summarized from the references 
- File examples: what the agent generated for calculation (e.g., pw.in, INCAR, KPOINTS, POSCAR)
- References: reference input files produced by human

## Performance of different models

| Model | Alignment | Latency | Reasoning | Knowledge |
|-------|-----------|---------|-----------|-----------|
| `Gemini-2.5-flash` | low | 1 | low | low |
| `Gemini-2.5-flash-preview-09-2025` | medium | 1 | low | medium |
| `Gemini-2.5-pro` | medium | 3 | medium | low |
| `GPT-5-mini` | high | 5 | medium | high |
| `GPT-5` | high | 8 | high | high |

**Metric Explanations:**
- **Alignment**: How well the model follows human instructions and produces outputs that match user intent and requirements
- **Latency**: Relative time consumed to complete the same computational task (lower numbers indicate faster response times)
- **Reasoning**: The model's ability to learn from failures, adapt problem-solving strategies, and improve through iterative refinement cycles
- **Knowledge**: Domain expertise in computational chemistry software and scientific libraries (VASP, Quantum ESPRESSO, LAMMPS, pymatgen)

**Overall Comment**
- Use `Gemini-2.5-flash-preview-09-2025` for simple tasks like example 1-3
- Use at least `GPT-5-mini` for more complex tasks, or `GPT-5` for higher successful rate. 
- `Gemini-3.0` is coming soon, we will see...

## Table of Contents

- [Example 1: (QE) single scf calculation of MoS2](#example-1-qe-single-scf-calculation-of-mos2)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025)
- [Example 2: (VASP) single scf calculation of MoS2 with high precision](#example-2-vasp-single-scf-calculation-of-mos2-with-high-precision)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-1)
- [Example 3: (VASP) Relaxation of Sulfur vacancy in MoS2 supercell](#example-3-vasp-relaxation-of-sulfur-vacancy-in-mos2-supercell)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-2)
- [Example 4: (VASP) DFT+U for UTe2 with structure from Materials Project](#example-4-vasp-dftu-for-ute2-with-structure-from-materials-project)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-3)
  - [Reference from human](#reference-from-human)
- [Example 5: (VASP) Slow-growth of FeTe with FeTe4Cl molecule](#example-5-vasp-slow-growth-of-fete-with-fete4cl-molecule)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-4)
  - [Reference from human](#reference-from-human-1)
  - [Model: gemini-2.5-pro](#model-gemini-25-pro)
  - [Model: GPT-5-mini](#model-gpt-5-mini)
  - [Model: GPT-5](#model-gpt-5)
- [Example 6: (VASP) O2 molecule hitting SiC surface](#example-6-vasp-o2-molecule-hitting-sic-surface)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-5)
  - [Model: gemini-2.5-pro](#model-gemini-25-pro-1)
  - [GPT-5-mini](#gpt-5-mini)
  - [GPT-5](#gpt-5)
  - [Reference from human](#reference-from-human-2)
- [Example 7: (LAMMPS) Bullet Collision on Buckballs](#example-7-lammps-bullet-collision-on-buckballs)
  - [Model: gemini-2.5-flash-preview-09-2025](#model-gemini-25-flash-preview-09-2025-6)
  - [Model: GPT-5-mini](#model-gpt-5-mini-1)
  - [Reference from human](#reference-from-human-3)

## Example 1: (QE) single scf calculation of MoS2

### Model: gemini-2.5-flash-preview-09-2025

**Query**: "I want to carry out a scf calculation for MoS2 monolayer with QE (use the structure file './MoS2.cif', use PPs in ./)"

**RAG references**
```
https://www.quantum-espresso.org/Doc/INPUT_PW.html
```

**RAG retrieval**: 
For the SCF calculation of a MoS2 monolayer, the retrieved documentation provides definitions and guidelines for the energy cutoffs and vacuum size, but no specific numerical values for MoS2 or k-point sampling. The kinetic energy cutoff for wavefunctions, `ecutwfc`, is a required parameter, and the cutoff for charge density, `ecutrho`, defaults to four times `ecutwfc` when using standard (norm-conserving) pseudopotentials. For the vacuum size, when using the '2D' Coulomb truncation method for a monolayer, the unit-cell length along the z-direction should be larger than twice the material's thickness, with a safe estimate being the atomic thickness plus 10 bohr, and a lower limit of 20 bohr imposed by the pseudopotential cutoff radius.

**pw.in**:
```
&CONTROL
  calculation = 'scf'
  prefix = 'mos2'
  restart_mode = 'from_scratch'
  outdir = './tmp'
  pseudo_dir = '.'
  tprnfor = .true.
  tstress = .true.
/
&SYSTEM
  ibrav = 0
  nat = 3
  ntyp = 2
  ecutwfc = 70.0
  ecutrho = 280.0
  occupations = 'smearing'
  smearing = 'gaussian'
  degauss = 0.01
  assume_isolated = '2D'
/
&ELECTRONS
  conv_thr = 1.0e-8
  mixing_beta = 0.7
/
ATOMIC_SPECIES
Mo  95.96  Mo_ONCV_PBE-1.2.upf
S   32.06  S_ONCV_PBE-1.2.upf
ATOMIC_POSITIONS crystal
Mo   0.000000000   0.000000000   0.500000000
S    0.333333333   0.666666667   0.578000000
S    0.333333333   0.666666667   0.422000000
CELL_PARAMETERS angstrom
 3.180000000   0.000000000   0.000000000
-1.590000000   2.753960784   0.000000000
 0.000000000   0.000000000  20.000000000
K_POINTS automatic
12 12 1 0 0 0
```

## Example 2: (VASP) single scf calculation of MoS2 with high precision

**Query**: 
"I want to carry out a scf calculation for MoS2 monolayer with VASP (use the structure file './MoS2.cif', use PPs in ./pp/), use parameters that lead to high precision calculations."

**RAG references**
All INCAR-related htmls from web crawler. 


### Model: gemini-2.5-flash-preview-09-2025

**RAG retrieval**: 
The documentation does not provide specific recommended values for ENCUT, EDIFF, or KPOINTS mesh density for a MoS2 monolayer. For general high-precision VASP calculations, it is recommended to manually specify ENCUT and perform convergence tests using values larger than the default (largest ENMAX in the POTCAR). High-quality calculations should use `PREC=Accurate`, which sets the FFT grid points (NGX, NGY, NGZ) to $2 \times G_{\rm cut}$. For highly accurate final energies, the tetrahedron method (`ISMEAR = -5`) should be used for a single-point calculation (`NSW = 0`). The parameter EDIFF is not mentioned in the retrieved documentation.

**INCAR**:
```
SYSTEM = MoS2 Monolayer SCF
PREC = Accurate
ENCUT = 520
ISMEAR = -5
NSW = 0
EDIFF = 1E-08
LREAL = .FALSE.
```

## Example 3: (VASP) Relaxation of Sulfur vacancy in MoS2 supercell

**Query**: 
"I want to obtain the relaxed structure of a Sulfur vacancy in a 3x3 supercell of MoS2. (MoS2 unit cell structure is in file './MoS2.cif', use PPs in ./pp/), also add a random displacement ~ 0.1 Ang on each atom to lower the symmetry for better geometry optimization."

**RAG references**
All INCAR-related htmls from web crawler. 

### Model: gemini-2.5-flash-preview-09-2025

**RAG retrieval**: 
For VASP geometry optimization (structural relaxation), the standard INCAR settings often include setting the relaxation algorithm to `IBRION = 2` (quasi-Newton or conjugate gradient). The electronic convergence criterion is typically set to a small value, such as `EDIFF = 1e-6`. The step size for ionic movement, `POTIM`, is commonly set to values like `0.5` or `1.0`. For structural relaxation that includes cell volume changes, `ISIF = 7` is used, while other examples of standard relaxation do not explicitly specify `ISIF`.

**INCAR**:
```
SYSTEM = MoS2 3x3 Supercell with S vacancy (Relaxation)
# Electronic Relaxation
ENCUT = 400
ISMEAR = 0
SIGMA = 0.05
EDIFF = 1E-6

# Ionic Relaxation
IBRION = 2       ! Conjugate-gradient or quasi-Newton algorithm
ISIF = 2         ! Relax ions, keep cell shape/volume fixed
NSW = 100        ! Maximum number of ionic steps
EDIFFG = -0.01   ! Stop when forces are less than 0.01 eV/A
POTIM = 0.5      ! Initial step size for ions
```

**POSCAR**:
```
MoS2 3x3 Supercell with S vacancy (Relaxation)
1.0
 9.540000000000001   0.000000000000000   0.000000000000000
-4.769999999999999   8.261882352103546   0.000000000000000
 0.000000000000000   0.000000000000000  20.000000000000000
Mo S
9 17
Direct
 0.0009129163128501418   0.00646978449499531   0.5040780277446356
 0.9997775027127006   0.3354027075819056   0.4951102530441858
 0.9929579635647638   0.6588974223808476   0.49647419968358075
 0.32135666713763217   0.9955264565665917   0.500015935694951
 0.34139526354746674   0.3323795809104678   0.4971267864011732
 0.3234805895214118   0.6595022473047985   0.4972991593276867
 0.6568289247636325   0.9972271464196256   0.49727295971879226
 0.6623711070744401   0.3299113876614717   0.504634852939505
 0.6702808124673829   0.6734317197243281   0.4958553668161167
 0.11423783569256248   0.2308878896134938   0.5745569632139496
 0.10803419502494396   0.5633387153870443   0.5799010101446456
 0.1006727529552977   0.8840696210474253   0.5754761027147983
 0.4552163957133951   0.22408233697059746   0.5764603752166582
 0.4329016611929588   0.881203430045503   0.5791958882305165
 0.7779838736799105   0.21621168390529658   0.5820606209017776
 0.7744127488885444   0.559580944478558   0.5740433898527648
 0.770835586516948   0.8928691246049676   0.5800354127271178
 0.11077222568941128   0.23064561211397408   0.4191398609418891
 0.10936886710008295   0.5637567904809013   0.41960111759420393
 0.1200932679973516   0.8991065632514552   0.4200581444162765
 0.4408816917482753   0.22958777460244553   0.4200512992097273
 0.438915772123528   0.5606840105473417   0.4243685001780739
 0.4524690365127869   0.8995065226506604   0.4199790697855916
 0.7821542065341628   0.22779500457756485   0.42637323310595354
 0.7656909383856015   0.5493874192015579   0.4217423384849834
 0.7835820933845072   0.8944433876282541   0.4177987798432347
```

## Example 4: (VASP) DFT+U for UTe2 with structure from Materials Project

**Query**:
"I want to obtain the relaxed structure of UTe2 using DFT+U in VASP (Obtain the structure from Materials Project with id 'mp-666'), Pleae find out how to carry out DFT+U calculation if you do not know, and find the realistic U values from the reference paper."

**RAG references**
- All INCAR-related htmls from web crawler. 
- Paper: `Topological band and superconductivity in UTe2` from https://arxiv.org/abs/2008.04250, including realistic value of U values. 

### Model: gemini-2.5-flash-preview-09-2025

**RAG retrieval**:
For DFT+U calculations in VASP, the essential INCAR parameters include setting LDAU = .TRUE., specifying the method with LDAUTYPE (e.g., 1 for Liechtenstein or 2 for Dudarev), and defining the on-site Coulomb and exchange interactions using LDAUU and LDAUJ, respectively, for each atom and orbital specified by LDAUL. For band structure calculations, LMAXMIX must be increased to 4 (d elements) or 6 (f elements). Regarding UTe2, the reference paper suggests that a range of moderate U values, specifically 1.1 eV ≤ U ≤ 2.0 eV, is required to reproduce experimental ARPES results, with U = 1.2 eV being mentioned as a realistic value.

**INCAR**:
```
SYSTEM = UTe2 structural relaxation (DFT+U)
ISTART = 0
ICHARG = 2
ISMEAR = 0
SIGMA = 0.05
ENCUT = 520

# Relaxation parameters
IBRION = 2
ISIF = 3
POTIM = 0.5
EDIFF = 1E-6
EDIFFG = -0.01

# DFT+U parameters
LDAU = .TRUE.
LDAUTYPE = 2
LDAUL = -1 3
LDAUU = 0.0 1.2
LDAUJ = 0.0 0.0
LMAXMIX = 6

# Magnetism
ISPIN = 2
MAGMOM = 2*5.0 4*0.0
```

**POSCAR**
```
UTe2 mp-666
1.0
 8.10244801   0.00000000   0.00000000
-4.05122401  -6.99999999   0.00000000
-4.05122401  -6.99999999  -8.10244801
U Te
2 4
Direct
 0.13660530  0.13660530  0.00000000
 0.86339470  0.86339470  0.00000000
 0.75161655  0.50000000  0.25161655
 0.24838345  0.50000000  0.74838345
 0.70505778  0.20505778  0.50000000
 0.29494222  0.79494222  0.50000000
```

### Reference from human:

**INCAR**:
```
#INCAR is the central input file of VASP. It determines ’what to do and how to do it
SYSTEM = VASP5.4.4 
#====================Initialisation===============================================#
ISTART = 0  # 0: begin from scratch, Initialize orbitals by INIWAV 
ICHARG = 2  # 0: calculate charge density from initial orbitals
#===================calculation speed and precision===============================#
PREC    = accurate 
ALGO    = Normal           #  SCF minimisation algorithm; 38/48 combo
#====================Electronic Relaxation=========================================#
 LREAL   = .FALSE.       # Accurate forces for phonon calculations 
ENCUT     = 550       
NELM      = 120            # Max SCF steps,default value 40
NELMIN    = 5             # Min SCF steps,default value 2, suggest value 4-8
NELMDL    = -5            
EDIFF     = 1E-05         # SCF energy convergence; eV 
LASPH     = .TRUE.        # Non-spherical elements; d/f convergence 
#=====================Ionic Relaxation=============================================#
EDIFFG = -1E-02           #  Ionic convergence; eV/AA 
NSW    =  400              #  Max ionic steps 
IBRION =  2               #  Algorithm: 0-MD; 1-Quasi-New; 2-CG 
ISIF   =  2               #  Stress/relaxation: 2-Ions, 3-Shape/Ions/V, 7-Vol 
ISYM   =  2               #  Symmetry: 0=none; 2=GGA; 3=hybrids 
ISMEAR =  1               #  Gaussian smearing; metals:1 
SIGMA  =  0.2             #  Smearing value in eV; metals:0.2 
#---------------------------- +U (Dudarev)------------------
LDAU      = .TRUE.
LDAUTYPE  = 2
LDAUL     = 3 -1          # U: f; Te: none (order must match POSCAR/POTCAR)
LDAUU     = 1.5 0         # start at U_eff=1.5 eV; test 1.0–2.0 eV
LDAUJ     = 0 0
LMAXMIX   = 6
GGA_COMPAT= .FALSE.
#=================Magnetic Calculations======================================#
ISPIN   = 2             # Spin polarised DFT
LNONCOLLINEAR = .TRUE.
 LSORBIT = .TRUE.        # Spin-orbit coupling 
 MAGMOM = 0 0 3  0 0 3  0 0 3  0 0 3  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0   0 0 0  0 0 0
 SAXIS  = 0 0 1
#===================electronic structure, e.g. DOS, ELF, work function, local potential 
LWAVE     = .FALSE.        # determine whether the orbitals--file WAVECAR 
LCHARG    = .FALSE.        # and the charge densities--file CHGCAR and CHG--are written
```

**POSCAR**:
```
U4 Te8                                  
    1.000000000000000     
     4.2208437920000001    0.0000000000000000    0.0000000000000000
     0.0000000000000000    6.1907858849000004    0.0000000000000000
     0.0000000000000000    0.0000000000000000   13.8235816955999997
   U    Te
     4     8
Direct
 -0.0000000000000000  0.0000000000000000  0.1361176363038117
  0.0000000000000000  0.0000000000000000  0.8638823986961877
  0.5000000000000000  0.5000000000000000  0.6361176013038123
  0.5000000000000000  0.5000000000000000  0.3638823636961883
 -0.0000000000000000  0.2508604651043603  0.5000000000000000
  0.0000000000000000  0.7491395538956447  0.5000000000000000
  0.5000000000000000  0.7508604851043550  0.0000000000000000
  0.5000000000000000  0.2491395148956451  0.0000000000000000
  0.0000000000000000  0.5000000000000000  0.2012011502485911
 -0.0000000000000000  0.5000000000000000  0.7987988667514138
  0.5000000000000000  0.0000000000000000  0.7012011332485862
  0.5000000000000000  0.0000000000000000  0.2987988667514139
```

## Example 5: (VASP) Slow-growth of FeTe with FeTe4Cl molecule

### Model: gemini-2.5-flash-preview-09-2025

**Query**:
```
I want to use slow-growth calculation to simulate the growth process of 2D FeTe with VASP. So you will need to do following tasks:
1. obtain the structure of primitive 3D FeTe (Materials Project id: mp-21273). Also, generate a chemically reasonable 3D structure for a single FeTe4Cl molecule (e.g., a square pyramidal geometry with Fe at the center).
2. Construct a 4×4 supercell of the 2D FeTe (001) slab with thickness = 1 layer, ensuring an interlayer vacuum of at least 15 Ang. Cleave this supercell along the (010) plane to expose a new edge (i.e., remove half atoms on one side). On this exposed edge, create a kink by removing a 2-unit-cell-wide segment to serve as the reaction center.
3. Position the FeTe4Cl molecule over this kink site. This combined system will be the initial structure for the scan, starting at a non-bonded Fe-Fe separation distance (e.g., ~3.5 Ang).
4. Generate all input files necessary for slow-growth calculation. 
5. For slow-growth calculation, we constrain the distance between Fe atom of the molecule and the Fe atom around the kink site, and gradually descrease the length of this bond length. 

Note, this is a single task calculation, directly genereate the input files for this slow-growth calculation.
And the PPs are in './pp/'
```


**RAG retrieval**
```
For a VASP slow-growth calculation that constrains the distance between two specific atoms, the recommended INCAR parameters are based on constrained molecular dynamics (MD). You must set the standard MD-related tags: IBRION=0, TEBEG, POTIM, and NSW. Crucially, you must also specify the transformation velocity-related INCREM tag for each geometric parameter defined with STATUS=0 in the ICONST file. For the thermostat, choose either MDALGO=1 (Anderson thermostat, requiring ANDERSEN_PROB) or MDALGO=2 (Nose-Hoover thermostat, requiring SMASS). If the free-energy gradient is to be computed, set LBLUEOUT=.TRUE. The ICONST file is used to define geometric parameters. To constrain the distance (bond length) between two atoms, a primitive coordinate must be defined using the following syntax: flag item(1) item(2) status. For a bond length constraint, the flag is R, and the status must be 0 for a constrained coordinate. For example, to constrain the distance between atom $i$ and atom $j$ (indexed starting at 1 from the POSCAR file), the line in ICONST would be: R i j 0.
```


**INCAR**:
```
SYSTEM = FeTe-kink-FeTe4Cl-slow-growth
# Slow-Growth MD Parameters (Directive 4)
IBRION = 0      ; Molecular Dynamics
NSW = 5000      ; Number of MD steps
POTIM = 1.0     ; Time step (fs)
TEBEG = 300     ; Starting temperature (K)
MDALGO = 2      ; Nose-Hoover thermostat
SMASS = 3       ; Thermostat mass (standard value)
INCREM = -0.0002 ; Transformation velocity for constrained coordinate (Directive 6)
LBLUEOUT = .TRUE. ; Write free-energy gradient to BLUECAR (from RAG)

# Electronic Parameters
ENCUT = 400     ; Standard cutoff (assuming standard PBE potentials)
ISMEAR = 0      ; Gaussian smearing
SIGMA = 0.05    ; Smearing width
EDIFF = 1E-5    ; Convergence criterion for electronic loop

# General Settings
ISIF = 2        ; Relax ions, keep cell fixed (appropriate for slab MD)
PREC = Normal
LREAL = Auto
LWAVE = .FALSE.
LCHARG = .FALSE.
```

**ICONST**:
```
R 14 38 0
```

**POSCAR**
```
Fe20 Te22 Cl1
1.0
  14.6240400000000008    0.0000000000000000    0.0000000000000009
  -0.0000000000000009   14.6240400000000008    0.0000000000000009
   0.0000000000000000    0.0000000000000000   26.0580320000000007
Fe Te Cl
20 22 1
direct
   0.1250000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.1250000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.3750000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.3750000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.6250000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.6250000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.8750000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.8750000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.0000000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.0000000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.0000000000000000    0.5000000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.5000000000000000    0.5000000000000000 Fe
   0.5000000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.5000000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.7500000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.7500000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.7500000000000000    0.5000000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.5000000000000000    0.6343155900000000 Fe
   0.0000000000000000    0.1250000000000000    0.4300772500000000 Te
   0.0000000000000000    0.3750000000000000    0.4300772500000000 Te
   0.2500000000000000    0.1250000000000000    0.4300772500000000 Te
   0.2500000000000000    0.3750000000000000    0.4300772500000000 Te
   0.5000000000000000    0.1250000000000000    0.4300772500000000 Te
   0.5000000000000000    0.3750000000000000    0.4300772500000000 Te
   0.7500000000000000    0.1250000000000000    0.4300772500000000 Te
   0.7500000000000000    0.3750000000000000    0.4300772500000000 Te
   0.1250000000000000    0.0000000000000000    0.5699227500000000 Te
   0.1250000000000000    0.2500000000000000    0.5699227500000000 Te
   0.1250000000000000    0.5000000000000000    0.5699227500000000 Te
   0.3750000000000000    0.0000000000000000    0.5699227500000000 Te
   0.3750000000000000    0.2500000000000000    0.5699227500000000 Te
   0.6250000000000000    0.0000000000000000    0.5699227500000000 Te
   0.6250000000000000    0.2500000000000000    0.5699227500000000 Te
   0.8750000000000000    0.0000000000000000    0.5699227500000000 Te
   0.8750000000000000    0.2500000000000000    0.5699227500000000 Te
   0.8750000000000000    0.5000000000000000    0.5699227500000000 Te
   0.4243704200000000    0.5000000000000000    0.6151276500000000 Te
   0.0756295800000000    0.5000000000000000    0.6151276500000000 Te
   0.2500000000000000    0.6743704200000000    0.6151276500000000 Te
   0.2500000000000000    0.3256295800000000    0.6151276500000000 Te
   0.2500000000000000    0.5000000000000000    0.7225801200000000 Cl
```

Reasonably good, largely due to accurate prompt. Main issue is atoms are not fixed. 

**ICONST (test 2)**
```
R 14 29 0
```

**POSCAR (test 2)**
```
FeTe slow-growth initial structure
1.0
  14.6240400000000008    0.0000000000000000    0.0000000000000009
  -0.0000000000000009   14.6240400000000008    0.0000000000000009
   0.0000000000000000    0.0000000000000000   26.0580320000000007
Fe Te Cl
15 18 1
direct
   0.1250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.3750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.4893319500000000    0.7020746900000000 Fe
   0.0000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.0000000000000000    0.3750000000000000    0.5170242900000001 Te
   0.2500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.5000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.7500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.7500000000000000    0.3750000000000000    0.5170242900000001 Te
   0.1250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.1250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.3750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.3750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.6250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.6250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.8750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.8750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.4277894500000000    0.4893319500000000    0.6636988100000000 Te
   0.0722105500000000    0.4893319500000000    0.6636988100000000 Te
   0.2500000000000000    0.6671214000000000    0.6636988100000000 Te
   0.2500000000000000    0.3115425000000000    0.6636988100000000 Te
   0.2500000000000000    0.4893319500000000    0.7865016400000000 Cl
```

Wrong FeTe layer, but the kink and molecule is visible. 

**ICONST (test 3)**
```
R 6 15 0
```

**POSCAR (test 3)**
```
FeTe kink + FeTe4Cl molecule (Slow-Growth MD initial)
1.0
  14.6240400000000008    0.0000000000000000    0.0000000000000009
  -0.0000000000000009   14.6240400000000008    0.0000000000000009
   0.0000000000000000    0.0000000000000000   26.0580320000000007
Fe Te Cl
15 19 1
direct
   0.1250000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.1250000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.3750000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.6250000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.8750000000000000    0.1250000000000000    0.5000000000000000 Fe
   0.8750000000000000    0.3750000000000000    0.5000000000000000 Fe
   0.0000000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.0000000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.2500000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.5000000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.5000000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.7500000000000000    0.0000000000000000    0.5000000000000000 Fe
   0.7500000000000000    0.2500000000000000    0.5000000000000000 Fe
   0.8750000000000000    0.3750000000000000    0.6343155900000000 Fe
   0.0000000000000000    0.1250000000000000    0.4300772500000000 Te
   0.0000000000000000    0.3750000000000000    0.4300772500000000 Te
   0.2500000000000000    0.1250000000000000    0.4300772500000000 Te
   0.2500000000000000    0.3750000000000000    0.4300772500000000 Te
   0.5000000000000000    0.1250000000000000    0.4300772500000000 Te
   0.7500000000000000    0.1250000000000000    0.4300772500000000 Te
   0.7500000000000000    0.3750000000000000    0.4300772500000000 Te
   0.1250000000000000    0.0000000000000000    0.5699227500000000 Te
   0.1250000000000000    0.2500000000000000    0.5699227500000000 Te
   0.3750000000000000    0.0000000000000000    0.5699227500000000 Te
   0.3750000000000000    0.2500000000000000    0.5699227500000000 Te
   0.6250000000000000    0.0000000000000000    0.5699227500000000 Te
   0.6250000000000000    0.2500000000000000    0.5699227500000000 Te
   0.8750000000000000    0.0000000000000000    0.5699227500000000 Te
   0.8750000000000000    0.2500000000000000    0.5699227500000000 Te
   0.0527894499999999    0.3750000000000000    0.6343155900000000 Te
   0.6972105500000000    0.3750000000000000    0.6343155900000000 Te
   0.8750000000000000    0.5527894500000000    0.6343155900000000 Te
   0.8750000000000000    0.1972105500000000    0.6343155900000000 Te
   0.8750000000000000    0.3750000000000000    0.7187425400000000 Cl
```

Another reasonable case, but not identical to test 1.


**Overall**
This model is not sufficient to handle such complex structure. It works for 50% cases. The RAG retrieval is mostly workable. 


### Reference from human:

**INCAR**:
```
ISTART = 0  # 0: begin from scratch, Initialize orbitals by INIWAV 
ICHARG = 2  # 0: calculate charge density from initial orbitals
#===================calculation speed and precision===============================#
PREC    = Normal 
ALGO    = FAST           #  SCF minimisation algorithm; 38/48 combo
#====================Electronic Relaxation=========================================#
LREAL     = Auto          # Projection operators: automatic 
ENCUT     = 520       
NELM      = 200            # Max SCF steps,default value 40
NELMIN    = 5             # Min SCF steps,default value 2, suggest value 4-8
NELMDL    = -5            
EDIFF     = 1E-05         # SCF energy convergence; eV 
#=====================Ionic Relaxation=============================================#
EDIFFG = -1E-02           #  Ionic convergence; eV/AA 
NSW    =  50000              #  Max ionic steps 
IBRION =  0               #  Algorithm: 0-MD; 1-Quasi-New; 2-CG 
ISIF   =  2               #  Stress/relaxation: 2-Ions, 3-Shape/Ions/V, 7-Vol 
ISYM   =  0               #  Symmetry: 0=none; 2=GGA; 3=hybrids 
ISMEAR =  0               #  Gaussian smearing; metals:1 
SIGMA  =  0.1             #  Smearing value in eV; metals:0.2 
POTIM  =  1.0            
#-------------------------addtional correction for higher accuracy----------------------#
IVDW    = 11             # 1, or 10 DFT-D2                                                                                                             
#===================electronic structure, e.g. DOS, ELF, work function, local potential 
LWAVE     = .FALSE.        # determine whether the orbitals--file WAVECAR 
LCHARG    = .FALSE.        # and the charge densities--file CHGCAR and CHG--are written
#================Molecular Dynamics---------------------------------------#
TEBEG   = 1500            # Start temp K
TEEND   = 1500            # End temp K
NBLOCK =  1           # (inner block)
#=====Parrinello-Rahman NpT molecular dynamics with Langevin thermostat===#
MDALGO  =  2               # invoke the Langvin thermostat
SMASS   =  1.0 
LBLUEOUT=.TRUE.           # write the BM stuff on the output
INCREM=2e-4               # rate at which CV increases each step
```

**ICONST**:
```
R 21 31 0 
S -1  0
```

**POSCAR**
```
Fe Te Cl
 1.0000000000000000
    21.9360008240000006    0.0000000000000000    0.0000000000000000
     0.0000000000000000   20.0000000000000000    0.0000000000000000
     0.0000000000000000    0.0000000000000000   29.1399993895999998
 Fe  Te  Cl 
  21  36   1
Selective dynamics
Cartesian
 21.8028488164063035  9.7320003600000007 24.3292770360709341   F   F   F
  0.0000000000000000 10.0000000000000000 20.5279655435575847   F   F   F
  1.8279268828559176 10.0000000000000000 22.3559150826672450   F   F   F
  1.7077176641484002 10.1789999000000009 18.5951080436054426   F   F   F
  3.7438173264400825  9.7522001199999995 24.3202419170001924   F   F   F
  3.6560731037840739 10.0000000000000000 20.5279655435575847   F   F   F
  5.4840002060000002 10.0000000000000000 22.3559150826672450   F   F   F
  5.5669183768587231 10.2559995599999993 18.5377025653479244   F   F   F
  7.2430481998205627  9.7197999999999993 24.3514232607670351   F   F   F
  7.3018369671968948  9.8596000600000000 20.4484119465040060   T   T   T
  9.1400737704400914 10.0000000000000000 22.3559150826672450   F   F   F
 11.1581850126800592  9.7217998600000008 24.3450126648813168   F   F   F
 10.8148870385044766  9.5866003000000006 20.3971252561783132   T   T   T
 12.7959270535599074 10.0000000000000000 22.3559150826672450   F   F   F
 14.4477081349671188  9.7376003200000003 24.3339405141532481   F   F   F
 14.7317800475899450  9.8079996200000004 20.4070320109107968   F   F   F
 16.4519996747519635 10.0000000000000000 22.3559150826672450   F   F   F
 18.3663558925024972  9.7403993600000014 24.3371448650461240   F   F   F
 18.1849441566319818  9.8769998599999997 20.4288883217529680   F   F   F
 20.1080741824400917 10.0000000000000000 22.3559150826672450   F   F   F
  9.8404111871293534 10.9694004000000049 15.4473484154190395   T   T   T
  0.0000000000000000  8.2510004000000006 22.3559150826672450   F   F   F
 21.6139793447836439  8.8428001399999996 18.4330902006592545   F   F   F
  1.7991907656484791 11.2016000800000004 24.4720630622199735   F   F   F
  1.8279268828559176 11.7490005400000008 20.5279655435575847   F   F   F
  3.6560731037840739  8.2510004000000006 22.3559150826672450   F   F   F
  3.6611185155895991  8.7462005600000001 18.4374599475477190   F   F   F
  5.5098843579323074 11.4022006999999999 24.3890152004195890   F   F   F
  5.4840002060000002 11.7490005400000008 20.5279655435575847   F   F   F
  7.3119273082159255  8.2510004000000006 22.3559150826672450   F   F   F
  7.8344426065475972  9.4616003000000006 18.0032749182626617   T   T   T
  9.1984233790799266 11.1608009399999997 24.5009117198956758   F   F   F
  9.0889625594801604 11.3823995599999996 20.3749790314822157   T   T   T
 10.9680004120000003  8.2510004000000006 22.3559150826672450   F   F   F
 12.7954883554794296 11.5191993799999999 24.2817802357858561   F   F   F
 12.7029190023381702 11.2883996999999994 20.1578865022696831   T   T   T
 14.6240739764400924  8.2510004000000006 22.3559150826672450   F   F   F
 16.4092254602652048 11.1728000600000001 24.4907112048293492   F   F   F
 16.4217281252308496 11.5431995399999998 20.4524917503985435   F   F   F
 18.2799262943758727  8.2510004000000006 22.3559150826672450   F   F   F
 20.0824089079240053 11.4465999599999986 24.3557949017554591   F   F   F
 20.0284461923449584 11.4681997200000012 20.4178161710248993   F   F   F
 11.5359230126773440  8.1176004400000004 18.2614555459745134   T   T   T
 14.1969795139327903  8.6960000999999991 18.3418808078298312   F   F   F
 18.5453529353383111  8.9927997600000005 18.2448463582624285   F   F   F
  4.9092769624751993 11.5167999200000004 16.6121311142831622   F   F   F
  2.1183595557016783 11.3355999000000001 16.5206317784598156   F   F   F
  0.4433265547170392  8.4614000400000009 26.2804908706785589   F   F   F
 17.8475685078308608  8.5069999599999999 26.3326511490459509   F   F   F
 15.0105857844949533  8.4594001799999994 26.2895259897493005   F   F   F
 10.5779781418612728  8.4451999600000001 26.2912731075527013   F   F   F
  7.7449436135056731  8.5354004000000003 26.3862686022228168   F   F   F
  3.2767996714731149  8.5692005199999990 26.3588791008765497   F   F   F
  7.7540788726467405  9.5536003200000064 15.4100482837203678   T   T   T
  8.4457206715234481 11.3232002200000057 13.3157575474897971   T   T   T
 11.8767309113813031  9.5687999800000050 15.2556074234154675   T   T   T
 11.5371618379857903 11.4574003200000067 13.5360553600751850   T   T   T
 10.4432125117088734 12.1536007000000037 16.9197910401555482   T   T   T
```

### Model: gemini-2.5-pro

**RAG retrieval**
```
For a slow-growth calculation in VASP constraining a bond distance, the INCAR and ICONST files must be set up as follows:

**INCAR settings:**
*   Set standard molecular dynamics tags: `IBRION=0`, `TEBEG`, `POTIM`, and `NSW`.
*   Choose a thermostat by setting `MDALGO=1` for the Anderson thermostat or `MDALGO=2` for the Nose-Hoover thermostat.
*   For each constrained coordinate defined in the ICONST file with `STATUS=0`, you must specify a corresponding transformation velocity with the `INCREM` tag. The value of the constrained parameter will be increased by the `INCREM` value in every simulation step.
*   Set `LBLUEOUT=.TRUE.` if the free-energy gradient is to be computed.

**ICONST settings:**
*   The ICONST file is used to define the geometric constraint. To constrain the distance between two atoms, the syntax is: `R atom1 atom2 status`.
*   `R` is the flag for a bond length.
*   `atom1` and `atom2` are the indices of the atoms as they appear in the POSCAR file (starting from 1).
*   For a slow-growth calculation, the `status` must be set to `0` to indicate that the coordinate is constrained.
```

**INCAR**:
```
SYSTEM = FeTe slow growth
ENCUT = 450
ISPIN = 2
IBRION = 0
NSW = 1000
POTIM = 1.0
TEBEG = 300
MDALGO = 2
SMASS = 0.5
INCREM = -0.01
LBLUEOUT = .TRUE.
ISMEAR = 0
SIGMA = 0.05
PREC = Normal
LREAL = Auto
LWAVE = .FALSE.
LCHARG = .FALSE.
```

**ICONST**:
```
R 31 15 0
```

**POSCAR**:
```
FeTe layer growth
1.0
        15.2000000000         0.0000000000         0.0000000000
        -0.0000000000        15.2000000000         0.0000000000
         0.0000000000         0.0000000000        31.0000000000
   Fe   Te   Cl
   45   32    1
Direct
     0.0000000000      0.0000000000      0.1500000000
     0.0000000000      0.2500000000      0.1500000000
     0.0000000000      0.5000000000      0.1500000000
     0.0000000000      0.7500000000      0.1500000000
     0.2500000000      0.0000000000      0.1500000000
     0.2500000000      0.2500000000      0.1500000000
     0.2500000000      0.5000000000      0.1500000000
     0.2500000000      0.7500000000      0.1500000000
     0.5000000000      0.0000000000      0.1500000000
     0.5000000000      0.2500000000      0.1500000000
     0.5000000000      0.5000000000      0.1500000000
     0.5000000000      0.7500000000      0.1500000000
     0.7500000000      0.0000000000      0.1500000000
     0.7500000000      0.2500000000      0.1500000000
     0.7500000000      0.5000000000      0.1500000000
     0.0000000000      0.0000000000      0.3500000000
     0.0000000000      0.2500000000      0.3500000000
     0.0000000000      0.5000000000      0.3500000000
     0.0000000000      0.7500000000      0.3500000000
     0.2500000000      0.0000000000      0.3500000000
     0.2500000000      0.2500000000      0.3500000000
     0.2500000000      0.5000000000      0.3500000000
     0.2500000000      0.7500000000      0.3500000000
     0.5000000000      0.0000000000      0.3500000000
     0.5000000000      0.2500000000      0.3500000000
     0.5000000000      0.5000000000      0.3500000000
     0.5000000000      0.7500000000      0.3500000000
     0.7500000000      0.0000000000      0.3500000000
     0.7500000000      0.2500000000      0.3500000000
     0.7500000000      0.5000000000      0.3500000000
     0.6315789474      0.6315789474      0.2790322581
     0.1250000000      0.1250000000      0.0500000000
     0.1250000000      0.3750000000      0.0500000000
     0.1250000000      0.6250000000      0.0500000000
     0.1250000000      0.8750000000      0.0500000000
     0.3750000000      0.1250000000      0.0500000000
     0.3750000000      0.3750000000      0.0500000000
     0.3750000000      0.6250000000      0.0500000000
     0.3750000000      0.8750000000      0.0500000000
     0.6250000000      0.1250000000      0.0500000000
     0.6250000000      0.3750000000      0.0500000000
     0.8750000000      0.1250000000      0.0500000000
     0.8750000000      0.3750000000      0.0500000000
     0.1250000000      0.1250000000      0.2500000000
     0.1250000000      0.3750000000      0.2500000000
     0.1250000000      0.6250000000      0.2500000000
     0.1250000000      0.8750000000      0.2500000000
     0.3750000000      0.1250000000      0.2500000000
     0.3750000000      0.3750000000      0.2500000000
     0.3750000000      0.6250000000      0.2500000000
     0.3750000000      0.8750000000      0.2500000000
     0.6250000000      0.1250000000      0.2500000000
     0.6250000000      0.3750000000      0.2500000000
     0.8750000000      0.1250000000      0.2500000000
     0.8750000000      0.3750000000      0.2500000000
     0.7191907895      0.7191907895      0.3219903226
     0.5439671053      0.5439671053      0.3219903226
     0.7191907895      0.5439671053      0.2360741935
     0.5439671053      0.7191907895      0.2360741935
     0.6315789474      0.6315789474      0.3596774194
```

Failed too many times. 

**Overall**:
This model make comparable errors as 2.5-flash-preview-09-2025, but consumes more time. 

### Model: GPT-5-mini


**RAG retrieval**
```
For slow-growth VASP runs, the INCAR must be set up as an MD run with IBRION=0 and the standard MD tags: TEBEG (initial temperature), POTIM (MD time step, POTIM units = fs), and NSW (number of MD steps). Choose MDALGO according to thermostat: MDALGO=1 for Andersen thermostat (also set ANDERSEN_PROB) or MDALGO=2 for Nose–Hoover thermostat (also set SMASS). For each geometric parameter to be driven in the slow-growth approach, set an INCREM entry in the INCAR (INCREM = real array; default INCREM = 0); INCREM controls the transformation velocity and must have one value per controlled geometric parameter (those parameters in ICONST with STATUS=0). When the free-energy gradient is desired, set LBLUEOUT = .TRUE..

The ICONST file defines the geometric parameters (distances, linear combinations, lattice constraints, etc.) that are monitored or controlled. To constrain/drive a distance between two Fe atoms you must define the corresponding geometric parameter in ICONST and set its STATUS = 0; ICONST entries use keywords/lines such as LA, LR and S (examples in the wiki show lines like “S 1 0 0 0 0 0 0”) and ICONST may only be used with IBRION = 0. For each STATUS=0 entry in ICONST supply a matching INCREM value in INCAR to specify the per-step change of that parameter.

Additional control/monitoring tags: VALUE_MIN and VALUE_MAX (real arrays) provide lower/upper termination limits for monitored parameters (STATUS=7) in MDALGO=1|2 runs. If many constraints are used and SHAKE becomes unstable, loosen SHAKETOL and/or increase SHAKEMAXITER. The wiki examples and references (e.g., Iannuzzi et al., Branduardi et al.) illustrate use of ICONST + INCREM with MDALGO=1/2, but the retrieved pages do not provide numeric defaults for INCREM, POTIM, NSW, or thermostat parameters (ANDERSEN_PROB, SMASS) — those must be chosen by the user or taken from specific published setups.
```

```
The ICONST file defines geometric parameters (primitive and complex) used for monitoring or driving degrees of freedom in VASP MD slow‑growth runs. Syntax: each line is "flag item(1) ... item(N) status" where flag is the primitive/coordinate type (e.g., R for a pair distance, LA/LR/LV for lattice constraints, W for coordination numbers, S for a linear combination of previously defined primitive coords), item(i) are integers that refer to atoms or lattice vectors as they appear in the POSCAR file (atom indexing starts at 1), and status is an integer code controlling how VASP treats that coordinate. Primitive coordinates must be listed first; any complex coordinates (linear combinations) must appear after all primitive definitions. STATUS codes (relevant ones): 0 = constrained / driven (used for slow‑growth; must supply an INCREM value in INCAR), 4 = Fermi‑type step function, 5 = collective variable for metadynamics, 7 = monitored (not constrained; optional VALUE_MIN / VALUE_MAX termination), 8 = harmonic potential. The INCREM INCAR tag is a real array (default 0) that sets the per‑MD‑step change of each controlled geometric parameter (i.e., each ICONST entry with STATUS=0); one INCREM value must be supplied for each STATUS=0 parameter. ICONST can only be used with molecular dynamics (IBRION = 0). MDALGO = 1 (Andersen) or MDALGO = 2 (Nosé–Hoover) are the commonly used thermostats for slow‑growth; INCAR should therefore also include MD tags such as POTIM and NSW. VALUE_MIN and VALUE_MAX are INCAR real arrays to set lower/upper termination limits for monitored coordinates (STATUS=7). Notes: the special W flag accepts additional numeric items (reference distance and integer exponents) to define coordination‑number style primitives; if complex coordinates are present the primitive statuses are ignored (they only serve as basis vectors).
```

**INCAR**
```
IBRION = 0
MDALGO = 2
SMASS = 3.0
POTIM = 1.0
NSW = 2000
TEBEG = 300
TEEND = 300
PREC = Accurate
ENCUT = 520
ISPIN = 2
MAGMOM = 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6
ISMEAR = 1
SIGMA = 0.2
LREAL = Auto
ISYM = 0
LBLUEOUT = .TRUE.
LWAVE = .FALSE.
LCHARG = .TRUE.
INCREM = -6.0E-4
```

**ICONST**
```
R  18  15  0
```


**POSCAR (test 1)**
```
FeTe4Cl_on_kinked_4x4_slab
1.0
  14.6240400000000008    0.0000000000000000    0.0000000000000009
  -0.0000000000000009   14.6240400000000008    0.0000000000000009
   0.0000000000000000    0.0000000000000000   26.0580320000000007
Fe Te Cl
18 22 1
direct
   0.1250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.1250000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.3750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.3750000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.5000000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.5000000000000000    0.7212626300000000 Fe
   0.0000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.0000000000000000    0.3750000000000000    0.5170242900000001 Te
   0.2500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.2500000000000000    0.3750000000000000    0.5170242900000001 Te
   0.5000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.5000000000000000    0.3750000000000000    0.5170242900000001 Te
   0.7500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.7500000000000000    0.3750000000000000    0.5170242900000001 Te
   0.1250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.1250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.3750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.3750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.3750000000000000    0.5000000000000000    0.4068697900000000 Te
   0.6250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.6250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.6250000000000000    0.5000000000000000    0.4068697900000000 Te
   0.8750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.8750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.6257161200000000    0.6257161200000000    0.7212626300000000 Te
   0.3742838800000000    0.6257161200000000    0.7212626300000000 Te
   0.6257161200000000    0.3742838800000000    0.7212626300000000 Te
   0.3742838800000000    0.3742838800000000    0.7212626300000000 Te
   0.5000000000000000    0.5000000000000000    0.8095271700000000 Cl
```

Wrong FeTe structure, bad kind, good molecule.

**Overall**
Reasonable results, only issue is the model mistake the unit cell of 2D FeTe, since we pass a 3D system. This model has better knowledge of pymatgen usage.


### Model: GPT-5

**RAG retrieval**
```
For VASP slow-growth calculations, the required and recommended INCAR tags are:
- Core MD setup to enable slow-growth with constraints: IBRION=0 (MD run), choose a thermostat via MDALGO and set its control tags:
  - MDALGO=1 (Andersen thermostat) with ANDERSEN_PROB set
  - MDALGO=2 (Nosé–Hoover thermostat) with SMASS set
  - Note: MDALGO ≥ 0 (and INCREM) require VASP compiled with -Dtbdyn
- Standard MD tags: TEBEG (initial temperature), POTIM (time step), NSW (number of MD steps). TEEND sets the final temperature (default TEEND = TEBEG).
- Constraints and slow-growth coupling to ICONST: Define geometric constraints in the ICONST file and set STATUS=0 for each controlled geometric parameter. In INCAR, specify INCREM (real array) with one value for each parameter having STATUS=0; these values control the transformation velocity applied each MD step. VASP can handle multiple constraints; if stability issues arise with the SHAKE algorithm, relax SHAKETOL and/or increase SHAKEMAXITER. Constraint information is written to REPORT (see lines after "Const_coord").
- Optional analysis/output: Set LBLUEOUT = .TRUE. to compute the free-energy gradient during slow-growth.
- Other general MD-related tags you may set as needed: ISIF (lattice dof handling during MD), RANDOM_SEED (reproducibility).

Not found in the retrieved documentation: any use of a LAMBDA tag for slow-growth; the slow-growth control is via ICONST (STATUS=0) and INCREM in INCAR.
```

```
For VASP slow-growth ICONST setup, the file defines geometric parameters to be monitored or constrained during MD. Format: each line is either a primitive coordinate or a complex (linear-combination) coordinate. Primitive line syntax: "flag item(1) ... item(N) status"; complex line syntax: "flag c1 ... cM status", where M is the number of previously defined primitive coordinates. Atom/lattice indexing starts at 1 in the order of POSCAR. Distances reference values in examples are in Å; coefficients c_i are dimensionless. ICONST is only honored for molecular dynamics (IBRION=0).
Supported coordinate types evidenced in the documentation: R (bond distance between two atoms), W (primitive form used to build coordination-number-like quantities; items include atom indices followed by a reference distance and two integer exponents), D (complex coordinate for a coordination-number definition using fixed exponents), S (complex linear combination of previously defined primitive coordinates), LV/LA/LR (constraints on cell volume, lattice angles between lattice vectors, and lattice-vector lengths, respectively). The text notes that bond angles can be defined (three atoms required), but a specific angle/dihedral flag name is not shown in the retrieved content. 
Status field meanings: 0 = constrained; 4 = affected by a Fermi-type step function; 5 = defines the collective variable in metadynamics; 7 = monitored (optionally with VALUE_MAX/ VALUE_MIN limits); 8 = affected by a harmonic potential. When any complex coordinates are present, primitive coordinates serve only as a basis and their individual status is ignored; to constrain both a primitive and a complex combination simultaneously, add separate complex S lines accordingly.
Coupling to INCAR INCREM/slow-growth schedule: not specified in the retrieved ICONST content. 
Complete example for constraining a bond length between two atoms (IDs 1 and 5) and optionally a second bond (1–6):
- R 1 5 0
- R 1 6 0
This fixes the 1–5 and 1–6 distances during MD. Example of defining a complex difference of two bonds (constraining the difference only):
- R 1 6 0
- R 1 5 0
- S 1 -1 0
If both the 1–6 bond and the difference should be constrained, add another complex S line: 
- R 1 6 0
- R 1 5 0
- S 1 -1 0
- S 1 0 0
Examples for coordination-number constraints: 
- Using D (fixed exponents 9 and 14):
  R 1 6 0
  R 1 5 0
  D 1.1 1.5 0
- Using W + S (reference distances and explicit exponents per bond):
  W 1 6 1.1 9 14 0
  W 1 5 1.5 9 14 0
  S 1 1 0
```

**INCAR**
```
SYSTEM = FeTe_kink_plus_FeTe4Cl_slowgrowth
# Electronic
ISPIN  = 2
MAGMOM = Fe:3.0 Te:0.0 Cl:0.0
ENCUT  = 520
PREC   = Accurate
ALGO   = Normal
NELM   = 80
EDIFF  = 1E-5
ISMEAR = 1
SIGMA  = 0.20
IVDW   = 12
# MD / slow-growth
IBRION = 0
NSW    = 1000
POTIM  = 1.0
MDALGO = 2
SMASS  = 0.5
TEBEG  = 300
TEEND  = 300
INCREM = -0.001
LBLUEOUT = .TRUE.
SHAKETOL = 1E-5
SHAKEMAXITER = 200
# Slab settings
ISYM   = 0
LDIPOL = .TRUE.
IDIPOL = 3
# I/O
LWAVE  = .FALSE.
LCHARG = .FALSE.
```

**ICONST**
```
R 18 4 0
```

**POSCAR**
```
FeTe(001) 4x4 slab with edge+kink + FeTe4Cl molecule (slow-growth start)
1.0
  14.6240400000000008    0.0000000000000000    0.0000000000000009
  -0.0000000000000009   14.6240400000000008    0.0000000000000009
   0.0000000000000000    0.0000000000000000   26.0580320000000007
Fe Te Cl
18 22 1
direct
   0.1250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.1250000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.3750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.3750000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.1250000000000000    0.5869470400000000 Fe
   0.8750000000000000    0.3750000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.0000000000000000    0.5000000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.2500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.5000000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.0000000000000000    0.5869470400000000 Fe
   0.7500000000000000    0.2500000000000000    0.5869470400000000 Fe
   0.6250000000000000    0.3750000000000000    0.7212626300000000 Fe
   0.0000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.0000000000000000    0.3750000000000000    0.5170242900000001 Te
   0.2500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.2500000000000000    0.3750000000000000    0.5170242900000001 Te
   0.5000000000000000    0.1250000000000000    0.5170242900000001 Te
   0.5000000000000000    0.3750000000000000    0.5170242900000001 Te
   0.7500000000000000    0.1250000000000000    0.5170242900000001 Te
   0.7500000000000000    0.3750000000000000    0.5170242900000001 Te
   0.1250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.1250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.1250000000000000    0.5000000000000000    0.4068697900000000 Te
   0.3750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.3750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.6250000000000000    0.0000000000000000    0.4068697900000000 Te
   0.6250000000000000    0.2500000000000000    0.4068697900000000 Te
   0.8750000000000000    0.0000000000000000    0.4068697900000000 Te
   0.8750000000000000    0.2500000000000000    0.4068697900000000 Te
   0.8750000000000000    0.5000000000000000    0.4068697900000000 Te
   0.7993704200000000    0.3750000000000000    0.7212626300000000 Te
   0.4506295800000000    0.3750000000000000    0.7212626300000000 Te
   0.6250000000000000    0.5493704200000000    0.7212626300000000 Te
   0.6250000000000000    0.2006295800000000    0.7212626300000000 Te
   0.6250000000000000    0.3750000000000000    0.8095271700000000 Cl
```

Same FeTe unit cell issue, others are good.



## Example 6: (VASP) O2 molecule hitting SiC surface

**Query**
```
Use VASP to carry out a MD simulation simulating O2 molecule hitting SiC surface. Below are requirements:
1. Initial structure: The initial structure consists of a hexogonal SiC slab (3x3 supercell and thickness = 1 unit cell, with 001 upper surface terminated by C atoms, interlayer vacuum >= 20 Ang), and the center of O2 molecule aligned with one of surface C atom 10 Ang above surface of SiC. The bond of O2 is parallel with x axis. 
2. Initial velocity: All Si and C atoms are static, two O atoms have a initial velocity -1 km/s along z axis, aiming at C atom. 
3. MD simulation: This is a constant energy MD simulation. Choose reasonable parameters from given user requirements. 
4. Other notes: use PPs in ./pp/; download primitive SiC unit cell structure from Materials project with id: mp-11714; determine the O2 structure by yourself.

This is a single task calculation, please generate the necessry input files for me.
```

**RAG references**
- All INCAR-related htmls from web crawler. 
- ICONST file introduction from `https://vasp.at/wiki/ICONST`


### Model: gemini-2.5-flash-preview-09-2025

**RAG retrieval**
```
For a constant energy (NVE) Molecular Dynamics simulation in VASP, the key INCAR parameters derived from the chunks are setting the simulation type and the ensemble. Molecular Dynamics runs are specified by setting IBRION = 0. To ensure the NVE ensemble (constant energy), the NHC_PERIOD tag must be set to 0, as this setting corresponds to generating the NVE ensemble. The time step for the ionic motion is controlled by POTIM (in fs), and the total number of steps is set by NSW. The retrieved chunks do not contain the primitive SiC unit cell structure for Materials Project ID mp-11714 or the standard bond length for a gas-phase O2 molecule.
```

**INCAR**
```
SYSTEM = SiC_O2_MD_NVE
ENCUT  = 400
IBRION = 0
NSW    = 1000
POTIM  = 1.0
ISMEAR = 0
SIGMA  = 0.05
LREAL  = Auto
ISIF   = 2
NHC_PERIOD = 0
```

**POSCAR**
```
Si36 C36 O2
1.0
   9.2270828100000006    0.0000000000000000    0.0000000000000006
  -4.6135399208935404    7.9908881417474733    0.0000000000000006
   0.0000000000000000    0.0000000000000000   30.2119394399999983
Si C O
36 36 2
direct
   0.2222222200000000    0.1111111100000000    0.6187743500000000 Si
   0.2222222200000000    0.4444444400000000    0.6187743500000000 Si
   0.2222222200000000    0.7777777800000000    0.6187743500000000 Si
   0.5555555599999999    0.1111111100000000    0.6187743500000000 Si
   0.5555555599999999    0.4444444400000000    0.6187743500000000 Si
   0.5555555599999999    0.7777777800000000    0.6187743500000000 Si
   0.8888888900000000    0.1111111100000000    0.6187743500000000 Si
   0.8888888900000000    0.4444444400000000    0.6187743500000000 Si
   0.8888888900000000    0.7777777800000000    0.6187743500000000 Si
   0.1111111100000000    0.2222222200000000    0.4521076900000000 Si
   0.1111111100000000    0.5555555599999999    0.4521076900000000 Si
   0.1111111100000000    0.8888888900000000    0.4521076900000000 Si
   0.4444444400000000    0.2222222200000000    0.4521076900000000 Si
   0.4444444400000000    0.5555555599999999    0.4521076900000000 Si
   0.4444444400000000    0.8888888900000000    0.4521076900000000 Si
   0.7777777800000000    0.2222222200000000    0.4521076900000000 Si
   0.7777777800000000    0.5555555599999999    0.4521076900000000 Si
   0.7777777800000000    0.8888888900000000    0.4521076900000000 Si
   0.0000000000000000    0.0000000000000000    0.5354584900000000 Si
   0.0000000000000000    0.3333333333333333    0.5354584900000000 Si
   0.0000000000000000    0.6666666666666666    0.5354584900000000 Si
   0.3333333333333333    0.0000000000000000    0.5354584900000000 Si
   0.3333333333333333    0.3333333333333333    0.5354584900000000 Si
   0.3333333333333333    0.6666666666666666    0.5354584900000000 Si
   0.6666666666666666    0.0000000000000000    0.5354584900000000 Si
   0.6666666666666666    0.3333333333333333    0.5354584900000000 Si
   0.6666666666666666    0.6666666666666666    0.5354584900000000 Si
   0.0000000000000000    0.0000000000000000    0.3687918200000000 Si
   0.0000000000000000    0.3333333333333333    0.3687918200000000 Si
   0.0000000000000000    0.6666666666666666    0.3687918200000000 Si
   0.3333333333333333    0.0000000000000000    0.3687918200000000 Si
   0.3333333333333333    0.3333333333333333    0.3687918200000000 Si
   0.3333333333333333    0.6666666666666666    0.3687918200000000 Si
   0.6666666666666666    0.0000000000000000    0.3687918200000000 Si
   0.6666666666666666    0.3333333333333333    0.3687918200000000 Si
   0.6666666666666666    0.6666666666666666    0.3687918200000000 Si
   0.2222222200000000    0.1111111100000000    0.5560945600000000 C
   0.2222222200000000    0.4444444400000000    0.5560945600000000 C
   0.2222222200000000    0.7777777800000000    0.5560945600000000 C
   0.5555555599999999    0.1111111100000000    0.5560945600000000 C
   0.5555555599999999    0.4444444400000000    0.5560945600000000 C
   0.5555555599999999    0.7777777800000000    0.5560945600000000 C
   0.8888888900000000    0.1111111100000000    0.5560945600000000 C
   0.8888888900000000    0.4444444400000000    0.5560945600000000 C
   0.8888888900000000    0.7777777800000000    0.5560945600000000 C
   0.1111111100000000    0.2222222200000000    0.3894278900000000 C
   0.1111111100000000    0.5555555599999999    0.3894278900000000 C
   0.1111111100000000    0.8888888900000000    0.3894278900000000 C
   0.4444444400000000    0.2222222200000000    0.3894278900000000 C
   0.4444444400000000    0.5555555599999999    0.3894278900000000 C
   0.4444444400000000    0.8888888900000000    0.3894278900000000 C
   0.7777777800000000    0.2222222200000000    0.3894278900000000 C
   0.7777777800000000    0.5555555599999999    0.3894278900000000 C
   0.7777777800000000    0.8888888900000000    0.3894278900000000 C
   0.0000000000000000    0.0000000000000000    0.4729803800000000 C
   0.0000000000000000    0.3333333333333333    0.4729803800000000 C
   0.0000000000000000    0.6666666666666666    0.4729803800000000 C
   0.3333333333333333    0.0000000000000000    0.4729803800000000 C
   0.3333333333333333    0.3333333333333333    0.4729803800000000 C
   0.3333333333333333    0.6666666666666666    0.4729803800000000 C
   0.6666666666666666    0.0000000000000000    0.4729803800000000 C
   0.6666666666666666    0.3333333333333333    0.4729803800000000 C
   0.6666666666666666    0.6666666666666666    0.4729803800000000 C
   0.0000000000000000    0.0000000000000000    0.6396470399999999 C
   0.0000000000000000    0.3333333333333333    0.6396470399999999 C
   0.0000000000000000    0.6666666666666666    0.6396470399999999 C
   0.3333333333333333    0.0000000000000000    0.6396470399999999 C
   0.3333333333333333    0.3333333333333333    0.6396470399999999 C
   0.3333333333333333    0.6666666666666666    0.6396470399999999 C
   0.6666666666666666    0.0000000000000000    0.6396470399999999 C
   0.6666666666666666    0.3333333333333333    0.6396470399999999 C
   0.6666666666666666    0.6666666666666666    0.6396470399999999 C
   0.6012071900000000    0.6666666666666666    0.9706420100000001 O
   0.7321261400000000    0.6666666666666666    0.9706420100000001 O
```

Correct structure, only issue is that the structure has no velocity. It seems this model has no knowledge base on how to add velociy into the pymatgen object Poscar. After 2-4 tries, it gave up. 


**POSCAR (test 2)**
```
SiC(001) 3x3 slab + O2 molecule (NVE MD)
1.0
   9.2270828100000006    0.0000000000000000    0.0000000000000006
  -4.6135399208935404    7.9908881417474733    0.0000000000000006
   0.0000000000000000    0.0000000000000000   30.2119394399999983
Si C O
36 36 2
direct
   0.2222222200000000    0.1111111100000000    0.6187743500000000 Si
   0.2222222200000000    0.4444444400000000    0.6187743500000000 Si
   0.2222222200000000    0.7777777800000000    0.6187743500000000 Si
   0.5555555599999999    0.1111111100000000    0.6187743500000000 Si
   0.5555555599999999    0.4444444400000000    0.6187743500000000 Si
   0.5555555599999999    0.7777777800000000    0.6187743500000000 Si
   0.8888888900000000    0.1111111100000000    0.6187743500000000 Si
   0.8888888900000000    0.4444444400000000    0.6187743500000000 Si
   0.8888888900000000    0.7777777800000000    0.6187743500000000 Si
   0.1111111100000000    0.2222222200000000    0.4521076900000000 Si
   0.1111111100000000    0.5555555599999999    0.4521076900000000 Si
   0.1111111100000000    0.8888888900000000    0.4521076900000000 Si
   0.4444444400000000    0.2222222200000000    0.4521076900000000 Si
   0.4444444400000000    0.5555555599999999    0.4521076900000000 Si
   0.4444444400000000    0.8888888900000000    0.4521076900000000 Si
   0.7777777800000000    0.2222222200000000    0.4521076900000000 Si
   0.7777777800000000    0.5555555599999999    0.4521076900000000 Si
   0.7777777800000000    0.8888888900000000    0.4521076900000000 Si
   0.0000000000000000    0.0000000000000000    0.5354584900000000 Si
   0.0000000000000000    0.3333333333333333    0.5354584900000000 Si
   0.0000000000000000    0.6666666666666666    0.5354584900000000 Si
   0.3333333333333333    0.0000000000000000    0.5354584900000000 Si
   0.3333333333333333    0.3333333333333333    0.5354584900000000 Si
   0.3333333333333333    0.6666666666666666    0.5354584900000000 Si
   0.6666666666666666    0.0000000000000000    0.5354584900000000 Si
   0.6666666666666666    0.3333333333333333    0.5354584900000000 Si
   0.6666666666666666    0.6666666666666666    0.5354584900000000 Si
   0.0000000000000000    0.0000000000000000    0.3687918200000000 Si
   0.0000000000000000    0.3333333333333333    0.3687918200000000 Si
   0.0000000000000000    0.6666666666666666    0.3687918200000000 Si
   0.3333333333333333    0.0000000000000000    0.3687918200000000 Si
   0.3333333333333333    0.3333333333333333    0.3687918200000000 Si
   0.3333333333333333    0.6666666666666666    0.3687918200000000 Si
   0.6666666666666666    0.0000000000000000    0.3687918200000000 Si
   0.6666666666666666    0.3333333333333333    0.3687918200000000 Si
   0.6666666666666666    0.6666666666666666    0.3687918200000000 Si
   0.2222222200000000    0.1111111100000000    0.5560945600000000 C
   0.2222222200000000    0.4444444400000000    0.5560945600000000 C
   0.2222222200000000    0.7777777800000000    0.5560945600000000 C
   0.5555555599999999    0.1111111100000000    0.5560945600000000 C
   0.5555555599999999    0.4444444400000000    0.5560945600000000 C
   0.5555555599999999    0.7777777800000000    0.5560945600000000 C
   0.8888888900000000    0.1111111100000000    0.5560945600000000 C
   0.8888888900000000    0.4444444400000000    0.5560945600000000 C
   0.8888888900000000    0.7777777800000000    0.5560945600000000 C
   0.1111111100000000    0.2222222200000000    0.3894278900000000 C
   0.1111111100000000    0.5555555599999999    0.3894278900000000 C
   0.1111111100000000    0.8888888900000000    0.3894278900000000 C
   0.4444444400000000    0.2222222200000000    0.3894278900000000 C
   0.4444444400000000    0.5555555599999999    0.3894278900000000 C
   0.4444444400000000    0.8888888900000000    0.3894278900000000 C
   0.7777777800000000    0.2222222200000000    0.3894278900000000 C
   0.7777777800000000    0.5555555599999999    0.3894278900000000 C
   0.7777777800000000    0.8888888900000000    0.3894278900000000 C
   0.0000000000000000    0.0000000000000000    0.4729803800000000 C
   0.0000000000000000    0.3333333333333333    0.4729803800000000 C
   0.0000000000000000    0.6666666666666666    0.4729803800000000 C
   0.3333333333333333    0.0000000000000000    0.4729803800000000 C
   0.3333333333333333    0.3333333333333333    0.4729803800000000 C
   0.3333333333333333    0.6666666666666666    0.4729803800000000 C
   0.6666666666666666    0.0000000000000000    0.4729803800000000 C
   0.6666666666666666    0.3333333333333333    0.4729803800000000 C
   0.6666666666666666    0.6666666666666666    0.4729803800000000 C
   0.0000000000000000    0.0000000000000000    0.6396470399999999 C
   0.0000000000000000    0.3333333333333333    0.6396470399999999 C
   0.0000000000000000    0.6666666666666666    0.6396470399999999 C
   0.3333333333333333    0.0000000000000000    0.6396470399999999 C
   0.3333333333333333    0.3333333333333333    0.6396470399999999 C
   0.3333333333333333    0.6666666666666666    0.6396470399999999 C
   0.6666666666666666    0.0000000000000000    0.6396470399999999 C
   0.6666666666666666    0.3333333333333333    0.6396470399999999 C
   0.6666666666666666    0.6666666666666666    0.6396470399999999 C
   0.6010988100000000    0.6666666666666666    0.9706420100000001 O
   0.7322345200000000    0.6666666666666666    0.9706420100000001 O
```
Wrong layer thinkness of SiC, no velocity, O2 is not above C atom.

**Overall**:
This model is not capability of creating such complicated structure or write input files (Runable: ~80% <= 5 tries, essentially guessing the correct methods; Accurate: < 20%)

### Model: gemini-2.5-pro

**RAG retrieval**
```
For a constant energy (NVE) molecular dynamics simulation in VASP, the key is to select the appropriate ensemble. This can be achieved in several ways: setting SMASS = -3, using MDALGO = 1 with ANDERSEN_PROB = 0.0, or setting CSVR_PERIOD = 0.

To set specific initial velocities for the atoms, they must be supplied directly in the POSCAR file. If no initial velocities are provided in the POSCAR, VASP will randomly generate them according to a Maxwell-Boltzmann distribution based on the TEBEG temperature setting.

Other important parameters for the simulation include:
*   **IBRION**: Must be set to 0 for molecular dynamics.
*   **NSW**: Sets the total number of molecular dynamics steps to be performed.
*   **POTIM**: Defines the time step for the simulation in femtoseconds.
*   **ENCUT**: Specifies the plane-wave energy cutoff. While it has a default from the POTCAR files, it is wise to set it explicitly in the INCAR.
```

**INCAR**
```
SYSTEM = SiC_O2_Collision
PREC = Accurate
ENCUT = 500
ISMEAR = 0
SIGMA = 0.05
IALGO = 38
LREAL = .FALSE.
ISIF = 2
NSW = 2000
POTIM = 1.0
IBRION = 0
MDALGO = 1
SMASS = 0
```

**POSCAR**
```
Si4 C5 O2
1.0
   3.0756945199999999    0.0000000000000000    0.0000000000000002
  -1.5378470224382563    2.6636291599536581    0.0000000000000002
   0.0000000000000000    0.0000000000000000   30.2119394399999983
Si C O
4 5 2
direct
   0.3333333333333333    0.6666666666666666    0.3812256500000000 Si
   0.6666666666666666    0.3333333333333333    0.5478923100000000 Si
   0.0000000000000000    0.0000000000000000    0.4645415100000000 Si
   0.0000000000000000    0.0000000000000000    0.6312081800000000 Si
   0.3333333333333333    0.6666666666666666    0.4439054400000000 C
   0.6666666666666666    0.3333333333333333    0.6105721100000000 C
   0.0000000000000000    0.0000000000000000    0.5270196200000000 C
   0.0000000000000000    0.0000000000000000    0.3603529600000000 C
   0.0000000000000000    0.0000000000000000    0.6808574300000000 C
   0.2842627799999999    0.0000000000000000    0.1886748600000000 O
   0.6776698600000000    0.0000000000000000    0.1886748600000000 O

0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 -1.0
0.0 0.0 -1.0
```

Good structure but without 3x3 supercell, again O2 is aligned with top C atom, wrong O2 velocity.


**POSCAR (test 2)**
```
Si36 C36 O2
1.0
   9.2270828100000006    0.0000000000000000    0.0000000000000006
  -4.6135399208935404    7.9908881417474733    0.0000000000000006
   0.0000000000000000    0.0000000000000000   30.2119394399999983
Si C O
36 36 2
cartesian
   1.5378472845222448    0.8878764513153991   18.6943731892253631 Si
   0.0000006596028643    3.5515058052615962   18.6943731892253631 Si
  -1.5378460114519150    6.2151352391166750   18.6943731892253631 Si
   4.6135416160361293    0.8878764513153991   18.6943731892253631 Si
   3.0756949911167490    3.5515058052615962   18.6943731892253631 Si
   1.5378483200619697    6.2151352391166750   18.6943731892253631 Si
   7.6892358552791888    0.8878764513153991   18.6943731892253631 Si
   6.1513892303598086    3.5515058052615962   18.6943731892253631 Si
   4.6135425593050297    6.2151352391166750   18.6943731892253631 Si
   0.0000003298014322    1.7757529026307981   13.6590501506382935 Si
  -1.5378463412533472    4.4393823364858767   13.6590501506382935 Si
  -3.0756929661727286    7.1030116904320746   13.6590501506382935 Si
   3.0756945690444897    1.7757529026307981   13.6590501506382935 Si
   1.5378478979897103    4.4393823364858767   13.6590501506382935 Si
   0.0000012730703292    7.1030116904320746   13.6590501506382935 Si
   6.1513889005583753    1.7757529026307981   13.6590501506382935 Si
   4.6135422295035955    4.4393823364858767   13.6590501506382935 Si
   3.0756956045842143    7.1030116904320746   13.6590501506382935 Si
   0.0000000000000000    0.0000000000000000   16.1772394725138433 Si
  -1.5378466402978468    2.6636293805824911   16.1772394725138433 Si
  -3.0756932805956936    5.3272587611649822   16.1772394725138433 Si
   3.0756942700000001    0.0000000000000000   16.1772394725138469 Si
   1.5378476297021533    2.6636293805824911   16.1772394725138469 Si
   0.0000009894043065    5.3272587611649822   16.1772394725138469 Si
   6.1513885400000001    0.0000000000000000   16.1772394725138469 Si
   4.6135418997021533    2.6636293805824911   16.1772394725138469 Si
   3.0756952594043065    5.3272587611649822   16.1772394725138469 Si
   0.0000000000000000    0.0000000000000000   11.1419161318073794 Si
  -1.5378466402978468    2.6636293805824911   11.1419161318073794 Si
  -3.0756932805956936    5.3272587611649822   11.1419161318073794 Si
   3.0756942700000001    0.0000000000000000   11.1419161318073794 Si
   1.5378476297021533    2.6636293805824911   11.1419161318073794 Si
   0.0000009894043065    5.3272587611649822   11.1419161318073794 Si
   6.1513885400000001    0.0000000000000000   11.1419161318073812 Si
   4.6135418997021533    2.6636293805824911   11.1419161318073812 Si
   3.0756952594043065    5.3272587611649822   11.1419161318073812 Si
   1.5378472845222448    0.8878764513153991   16.8006951696334461 C
   0.0000006596028643    3.5515058052615962   16.8006951696334461 C
  -1.5378460114519150    6.2151352391166750   16.8006951696334461 C
   4.6135416160361293    0.8878764513153991   16.8006951696334461 C
   3.0756949911167490    3.5515058052615962   16.8006951696334461 C
   1.5378483200619697    6.2151352391166750   16.8006951696334461 C
   7.6892358552791888    0.8878764513153991   16.8006951696334461 C
   6.1513892303598086    3.5515058052615962   16.8006951696334461 C
   4.6135425593050297    6.2151352391166750   16.8006951696334461 C
   0.0000003298014322    1.7757529026307981   11.7653718289269804 C
  -1.5378463412533472    4.4393823364858767   11.7653718289269804 C
  -3.0756929661727286    7.1030116904320746   11.7653718289269804 C
   3.0756945690444897    1.7757529026307981   11.7653718289269804 C
   1.5378478979897103    4.4393823364858767   11.7653718289269804 C
   0.0000012730703292    7.1030116904320746   11.7653718289269804 C
   6.1513889005583753    1.7757529026307981   11.7653718289269822 C
   4.6135422295035955    4.4393823364858767   11.7653718289269822 C
   3.0756956045842143    7.1030116904320746   11.7653718289269822 C
   0.0000000000000000    0.0000000000000000   14.2896545968681856 C
  -1.5378466402978468    2.6636293805824911   14.2896545968681856 C
  -3.0756932805956936    5.3272587611649822   14.2896545968681856 C
   3.0756942700000001    0.0000000000000000   14.2896545968681856 C
   1.5378476297021533    2.6636293805824911   14.2896545968681856 C
   0.0000009894043065    5.3272587611649822   14.2896545968681856 C
   6.1513885400000001    0.0000000000000000   14.2896545968681856 C
   4.6135418997021533    2.6636293805824911   14.2896545968681856 C
   3.0756952594043065    5.3272587611649822   14.2896545968681856 C
   0.0000000000000000    0.0000000000000000   19.3249776354552552 C
  -1.5378466402978468    2.6636293805824911   19.3249776354552552 C
  -3.0756932805956936    5.3272587611649822   19.3249776354552552 C
   3.0756942700000001    0.0000000000000000   19.3249776354552552 C
   1.5378476297021533    2.6636293805824911   19.3249776354552552 C
   0.0000009894043065    5.3272587611649822   19.3249776354552552 C
   6.1513885400000001    0.0000000000000000   19.3249776354552552 C
   4.6135418997021533    2.6636293805824911   19.3249776354552552 C
   3.0756952594043065    5.3272587611649822   19.3249776354552552 C
   3.9500000119466407    0.0000000000000000    3.2497771756836458 O
   5.1599999751939576    0.0000000000000000    3.2497771756836458 O

 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
 0.00000000 0.00000000 0.00000000
```
Just 1 layer, no O2 velocity.

**Overall** Better leanrning from failure, still not aware how to use pymatgen. 

### GPT-5-mini

**RAG retrieval**
```
For specifying initial ionic velocities and freezing atoms in a VASP NVE (IBRION=0, SMASS=-3) MD run, the key inputs are in the POSCAR file and the INCAR MD tags. Initial velocities: POSCAR can include an optional “Ion velocities” block immediately after the atomic positions. The first line of that block selects mode (“Direct” or “Cartesian”; an empty first line also selects Cartesian). You must supply one velocity vector per ion in the same order as the positions; VASP expects velocities for all ions (so to give a subset, supply zeros for the other ions). Units: in “Direct” mode velocities are in units of “direct lattice vector / timestep”; in “Cartesian” mode velocities are in Å/fs. Special case SMASS=-2: velocities are treated as fixed displacement vectors (no scaling) and are given in direct coordinates or Å (for Direct/Cartesian modes respectively); POTIM controls the step length in that mode (set POTIM=1 to avoid ambiguity). Freezing atoms: the POSCAR Selective Dynamics (T/F) flags apply to ionic degrees of freedom (flags are tied to the direct-coordinate positions) and are used by VASP to constrain motion during MD — i.e., an F in a coordinate freezes that coordinate during ionic steps/MD.
```

**INCAR**
```
SYSTEM = O2_on_SiC_3x3
ISTART = 0
ICHARG = 2
ENCUT = 520.0
PREC = Accurate
EDIFF = 1E-5
ISMEAR = 0
SIGMA = 0.05
IBRION = 0
SMASS = -3
POTIM = 1.0
NSW = 2000
ISIF = 2
NELMIN = 4
NELM = 60
LREAL = Auto
LWAVE = .FALSE.
LCHARG = .FALSE.
```

**POSCAR**
```
SiC_3x3_Cterm_O2_impact
1.0
   9.2270828100000006    0.0000000000000000    0.0000000000000006
  -4.6135399208935404    7.9908881417474733    0.0000000000000006
   0.0000000000000000    0.0000000000000000   40.1830616000000020
Si C O
36 36 2
Selective dynamics
direct
   0.2222222200000000    0.1111111100000000    0.4616984500000000 F F F Si
   0.2222222200000000    0.4444444400000000    0.4616984500000000 F F F Si
   0.2222222200000000    0.7777777800000000    0.4616984500000000 F F F Si
   0.5555555599999999    0.1111111100000000    0.4616984500000000 F F F Si
   0.5555555599999999    0.4444444400000000    0.4616984500000000 F F F Si
   0.5555555599999999    0.7777777800000000    0.4616984500000000 F F F Si
   0.8888888900000000    0.1111111100000000    0.4616984500000000 F F F Si
   0.8888888900000000    0.4444444400000000    0.4616984500000000 F F F Si
   0.8888888900000000    0.7777777800000000    0.4616984500000000 F F F Si
   0.1111111100000000    0.2222222200000000    0.3363888500000000 F F F Si
   0.1111111100000000    0.5555555599999999    0.3363888500000000 F F F Si
   0.1111111100000000    0.8888888900000000    0.3363888500000000 F F F Si
   0.4444444400000000    0.2222222200000000    0.3363888500000000 F F F Si
   0.4444444400000000    0.5555555599999999    0.3363888500000000 F F F Si
   0.4444444400000000    0.8888888900000000    0.3363888500000000 F F F Si
   0.7777777800000000    0.2222222200000000    0.3363888500000000 F F F Si
   0.7777777800000000    0.5555555599999999    0.3363888500000000 F F F Si
   0.7777777800000000    0.8888888900000000    0.3363888500000000 F F F Si
   0.0000000000000000    0.0000000000000000    0.3990567800000000 F F F Si
   0.0000000000000000    0.3333333333333333    0.3990567800000000 F F F Si
   0.0000000000000000    0.6666666666666666    0.3990567800000000 F F F Si
   0.3333333333333333    0.0000000000000000    0.3990567800000000 F F F Si
   0.3333333333333333    0.3333333333333333    0.3990567800000000 F F F Si
   0.3333333333333333    0.6666666666666666    0.3990567800000000 F F F Si
   0.6666666666666666    0.0000000000000000    0.3990567800000000 F F F Si
   0.6666666666666666    0.3333333333333333    0.3990567800000000 F F F Si
   0.6666666666666666    0.6666666666666666    0.3990567800000000 F F F Si
   0.0000000000000000    0.0000000000000000    0.2737471900000000 F F F Si
   0.0000000000000000    0.3333333333333333    0.2737471900000000 F F F Si
   0.0000000000000000    0.6666666666666666    0.2737471900000000 F F F Si
   0.3333333333333333    0.0000000000000000    0.2737471900000000 F F F Si
   0.3333333333333333    0.3333333333333333    0.2737471900000000 F F F Si
   0.3333333333333333    0.6666666666666666    0.2737471900000000 F F F Si
   0.6666666666666666    0.0000000000000000    0.2737471900000000 F F F Si
   0.6666666666666666    0.3333333333333333    0.2737471900000000 F F F Si
   0.6666666666666666    0.6666666666666666    0.2737471900000000 F F F Si
   0.2222222200000000    0.1111111100000000    0.4145721700000000 F F F C
   0.2222222200000000    0.4444444400000000    0.4145721700000000 F F F C
   0.2222222200000000    0.7777777800000000    0.4145721700000000 F F F C
   0.5555555599999999    0.1111111100000000    0.4145721700000000 F F F C
   0.5555555599999999    0.4444444400000000    0.4145721700000000 F F F C
   0.5555555599999999    0.7777777800000000    0.4145721700000000 F F F C
   0.8888888900000000    0.1111111100000000    0.4145721700000000 F F F C
   0.8888888900000000    0.4444444400000000    0.4145721700000000 F F F C
   0.8888888900000000    0.7777777800000000    0.4145721700000000 F F F C
   0.1111111100000000    0.2222222200000000    0.2892625700000000 F F F C
   0.1111111100000000    0.5555555599999999    0.2892625700000000 F F F C
   0.1111111100000000    0.8888888900000000    0.2892625700000000 F F F C
   0.4444444400000000    0.2222222200000000    0.2892625700000000 F F F C
   0.4444444400000000    0.5555555599999999    0.2892625700000000 F F F C
   0.4444444400000000    0.8888888900000000    0.2892625700000000 F F F C
   0.7777777800000000    0.2222222200000000    0.2892625700000000 F F F C
   0.7777777800000000    0.5555555599999999    0.2892625700000000 F F F C
   0.7777777800000000    0.8888888900000000    0.2892625700000000 F F F C
   0.0000000000000000    0.0000000000000000    0.3520821400000000 F F F C
   0.0000000000000000    0.3333333333333333    0.3520821400000000 F F F C
   0.0000000000000000    0.6666666666666666    0.3520821400000000 F F F C
   0.3333333333333333    0.0000000000000000    0.3520821400000000 F F F C
   0.3333333333333333    0.3333333333333333    0.3520821400000000 F F F C
   0.3333333333333333    0.6666666666666666    0.3520821400000000 F F F C
   0.6666666666666666    0.0000000000000000    0.3520821400000000 F F F C
   0.6666666666666666    0.3333333333333333    0.3520821400000000 F F F C
   0.6666666666666666    0.6666666666666666    0.3520821400000000 F F F C
   0.0000000000000000    0.0000000000000000    0.4773917400000000 F F F C
   0.0000000000000000    0.3333333333333333    0.4773917400000000 F F F C
   0.0000000000000000    0.6666666666666666    0.4773917400000000 F F F C
   0.3333333333333333    0.0000000000000000    0.4773917400000000 F F F C
   0.3333333333333333    0.3333333333333333    0.4773917400000000 F F F C
   0.3333333333333333    0.6666666666666666    0.4773917400000000 F F F C
   0.6666666666666666    0.0000000000000000    0.4773917400000000 F F F C
   0.6666666666666666    0.3333333333333333    0.4773917400000000 F F F C
   0.6666666666666666    0.6666666666666666    0.4773917400000000 F F F C
   0.0655678500000000    0.0000000000000000    0.7262528100000000 T T T O
   0.9344321500000000    0.0000000000000000    0.7262528100000000 T T T O
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0000000000 0.0000000000 -0.0100000000
0.0000000000 0.0000000000 -0.0100000000
```

All good.

**POSCAR (test 2)**
```
SiC_3x3_O2_impact
1.0
9.2270828100 0.0000000000 0.0000000000
-4.6135399209 7.9908881417 0.0000000000
0.0000000000 0.0000000000 34.4400420300
Si C O
36 36 2
Selective dynamics
Cartesian
1.5378472845 0.8878764513 0.0000000000 F F F
0.0000006596 3.5515058053 0.0000000000 F F F
-1.5378460115 6.2151352391 0.0000000000 F F F
4.6135416160 0.8878764513 0.0000000000 F F F
3.0756949911 3.5515058053 0.0000000000 F F F
1.5378483201 6.2151352391 0.0000000000 F F F
7.6892358553 0.8878764513 0.0000000000 F F F
6.1513892304 3.5515058053 0.0000000000 F F F
4.6135425593 6.2151352391 0.0000000000 F F F
0.0000003298 1.7757529026 5.0353232206 F F F
-1.5378463413 4.4393823365 5.0353232206 F F F
-3.0756929662 7.1030116904 5.0353232206 F F F
3.0756945690 1.7757529026 5.0353232206 F F F
1.5378478980 4.4393823365 5.0353232206 F F F
0.0000012731 7.1030116904 5.0353232206 F F F
6.1513889006 1.7757529026 5.0353232206 F F F
4.6135422295 4.4393823365 5.0353232206 F F F
3.0756956046 7.1030116904 5.0353232206 F F F
0.0000000000 0.0000000000 2.5171338167 F F F
-1.5378466403 2.6636293806 2.5171338167 F F F
-3.0756932806 5.3272587612 2.5171338167 F F F
3.0756942700 0.0000000000 2.5171338167 F F F
1.5378476297 2.6636293806 2.5171338167 F F F
0.0000009894 5.3272587612 2.5171338167 F F F
6.1513885400 0.0000000000 2.5171338167 F F F
4.6135418997 2.6636293806 2.5171338167 F F F
3.0756952594 5.3272587612 2.5171338167 F F F
0.0000000000 0.0000000000 7.5524570373 F F F
-1.5378466403 2.6636293806 7.5524570373 F F F
-3.0756932806 5.3272587612 7.5524570373 F F F
3.0756942700 0.0000000000 7.5524570373 F F F
1.5378476297 2.6636293806 7.5524570373 F F F
0.0000009894 5.3272587612 7.5524570373 F F F
6.1513885400 0.0000000000 7.5524570373 F F F
4.6135418997 2.6636293806 7.5524570373 F F F
3.0756952594 5.3272587612 7.5524570373 F F F
1.5378472845 0.8878764513 1.8936781342 F F F
0.0000006596 3.5515058053 1.8936781342 F F F
-1.5378460115 6.2151352391 1.8936781342 F F F
4.6135416160 0.8878764513 1.8936781342 F F F
3.0756949911 3.5515058053 1.8936781342 F F F
1.5378483201 6.2151352391 1.8936781342 F F F
7.6892358553 0.8878764513 1.8936781342 F F F
6.1513892304 3.5515058053 1.8936781342 F F F
4.6135425593 6.2151352391 1.8936781342 F F F
0.0000003298 1.7757529026 6.9290013548 F F F
-1.5378463413 4.4393823365 6.9290013548 F F F
-3.0756929662 7.1030116904 6.9290013548 F F F
3.0756945690 1.7757529026 6.9290013548 F F F
1.5378478980 4.4393823365 6.9290013548 F F F
0.0000012731 7.1030116904 6.9290013548 F F F
6.1513889006 1.7757529026 6.9290013548 F F F
4.6135422295 4.4393823365 6.9290013548 F F F
3.0756956046 7.1030116904 6.9290013548 F F F
0.0000000000 0.0000000000 4.4047188186 F F F
-1.5378466403 2.6636293806 4.4047188186 F F F
-3.0756932806 5.3272587612 4.4047188186 F F F
3.0756942700 0.0000000000 4.4047188186 F F F
1.5378476297 2.6636293806 4.4047188186 F F F
0.0000009894 5.3272587612 4.4047188186 F F F
6.1513885400 0.0000000000 4.4047188186 F F F
4.6135418997 2.6636293806 4.4047188186 F F F
3.0756952594 5.3272587612 4.4047188186 F F F
0.0000000000 0.0000000000 9.4400420393 F F F
-1.5378466403 2.6636293806 9.4400420393 F F F
-3.0756932806 5.3272587612 9.4400420393 F F F
3.0756942700 0.0000000000 9.4400420393 F F F
1.5378476297 2.6636293806 9.4400420393 F F F
0.0000009894 5.3272587612 9.4400420393 F F F
6.1513885400 0.0000000000 9.4400420393 F F F
4.6135418997 2.6636293806 9.4400420393 F F F
3.0756952594 5.3272587612 9.4400420393 F F F
0.6049999816 0.0000000000 19.4400419667 T T T
8.6220828284 0.0000000000 19.4400419667 T T T
Cartesian
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 -0.01
0.0 0.0 -0.01
```

All good.


**Overall**
This model know how to use pymatgen, and show strong learning from failure ability. Only issue is too talkative (i.e., 300 lines of summary). Cost estimation: 150k input token ($0.04), 31k output token ($0.06), overall ~ $0.1


### GPT-5

**RAG retrieval**
No RAG. The model says: "User provided concrete requirements for structure, velocities, ensemble, and PP location; we can script POSCAR generation and supply INCAR/KPOINTS.","Reasonable VASP defaults for NVE MD are standard and do not require external references."

**INCAR**
```
SYSTEM = O2 -> C-terminated hex-SiC impact, 3x3x1, NVE
PREC   = Accurate
ENCUT  = 520
EDIFF  = 1E-5
ALGO   = Normal
NELM   = 120
LREAL  = Auto
ISYM   = 0

# Occupations / smearing
ISMEAR = 0
SIGMA  = 0.10

# Spin polarization (triplet O2)
ISPIN  = 2
MAGMOM = 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0

# Molecular dynamics (NVE)
NSW    = 2000
IBRION = 0
MDALGO = 1
POTIM  = 1.0
SMASS  = 0

# Slab/vacuum electrostatics
LDIPOL = .TRUE.
IDIPOL = 3

# I/O control
LWAVE  = .FALSE.
LCHARG = .FALSE.
```

Very intelligent, even used a triplet O2. Very close to the reference.

**POSCAR**
```
O2 -> C-terminated hex-SiC impact, 3x3x1, NVE
1.0
9.2270828100 0.0000000000 0.0000000000
-4.6135399209 7.9908881417 0.0000000000
0.0000000000 0.0000000000 30.2119394400
Si C O
36 36 2
Selective dynamics
Cartesian
1.5378472845  0.8878764513  18.6943731892  F F F
0.0000006596  3.5515058053  18.6943731892  F F F
-1.5378460115  6.2151352391  18.6943731892  F F F
4.6135416160  0.8878764513  18.6943731892  F F F
3.0756949911  3.5515058053  18.6943731892  F F F
1.5378483201  6.2151352391  18.6943731892  F F F
7.6892358553  0.8878764513  18.6943731892  F F F
6.1513892304  3.5515058053  18.6943731892  F F F
4.6135425593  6.2151352391  18.6943731892  F F F
0.0000003298  1.7757529026  13.6590501506  F F F
-1.5378463413  4.4393823365  13.6590501506  F F F
-3.0756929662  7.1030116904  13.6590501506  F F F
3.0756945690  1.7757529026  13.6590501506  F F F
1.5378478980  4.4393823365  13.6590501506  F F F
0.0000012731  7.1030116904  13.6590501506  F F F
6.1513889006  1.7757529026  13.6590501506  F F F
4.6135422295  4.4393823365  13.6590501506  F F F
3.0756956046  7.1030116904  13.6590501506  F F F
0.0000000000  0.0000000000  16.1772394725  F F F
-1.5378466403  2.6636293806  16.1772394725  F F F
-3.0756932806  5.3272587612  16.1772394725  F F F
3.0756942700  0.0000000000  16.1772394725  F F F
1.5378476297  2.6636293806  16.1772394725  F F F
0.0000009894  5.3272587612  16.1772394725  F F F
6.1513885400  0.0000000000  16.1772394725  F F F
4.6135418997  2.6636293806  16.1772394725  F F F
3.0756952594  5.3272587612  16.1772394725  F F F
0.0000000000  0.0000000000  11.1419161318  F F F
-1.5378466403  2.6636293806  11.1419161318  F F F
-3.0756932806  5.3272587612  11.1419161318  F F F
3.0756942700  0.0000000000  11.1419161318  F F F
1.5378476297  2.6636293806  11.1419161318  F F F
0.0000009894  5.3272587612  11.1419161318  F F F
6.1513885400  0.0000000000  11.1419161318  F F F
4.6135418997  2.6636293806  11.1419161318  F F F
3.0756952594  5.3272587612  11.1419161318  F F F
1.5378472845  0.8878764513  16.8006951696  F F F
0.0000006596  3.5515058053  16.8006951696  F F F
-1.5378460115  6.2151352391  16.8006951696  F F F
4.6135416160  0.8878764513  16.8006951696  F F F
3.0756949911  3.5515058053  16.8006951696  F F F
1.5378483201  6.2151352391  16.8006951696  F F F
7.6892358553  0.8878764513  16.8006951696  F F F
6.1513892304  3.5515058053  16.8006951696  F F F
4.6135425593  6.2151352391  16.8006951696  F F F
0.0000003298  1.7757529026  11.7653718289  F F F
-1.5378463413  4.4393823365  11.7653718289  F F F
-3.0756929662  7.1030116904  11.7653718289  F F F
3.0756945690  1.7757529026  11.7653718289  F F F
1.5378478980  4.4393823365  11.7653718289  F F F
0.0000012731  7.1030116904  11.7653718289  F F F
6.1513889006  1.7757529026  11.7653718289  F F F
4.6135422295  4.4393823365  11.7653718289  F F F
3.0756956046  7.1030116904  11.7653718289  F F F
0.0000000000  0.0000000000  14.2896545969  F F F
-1.5378466403  2.6636293806  14.2896545969  F F F
-3.0756932806  5.3272587612  14.2896545969  F F F
3.0756942700  0.0000000000  14.2896545969  F F F
1.5378476297  2.6636293806  14.2896545969  F F F
0.0000009894  5.3272587612  14.2896545969  F F F
6.1513885400  0.0000000000  14.2896545969  F F F
4.6135418997  2.6636293806  14.2896545969  F F F
3.0756952594  5.3272587612  14.2896545969  F F F
0.0000000000  0.0000000000  19.3249776355  F F F
-1.5378466403  2.6636293806  19.3249776355  F F F
-3.0756932806  5.3272587612  19.3249776355  F F F
3.0756942700  0.0000000000  19.3249776355  F F F
1.5378476297  2.6636293806  19.3249776355  F F F
0.0000009894  5.3272587612  19.3249776355  F F F
6.1513885400  0.0000000000  19.3249776355  F F F
4.6135418997  2.6636293806  19.3249776355  F F F
3.0756952594  5.3272587612  19.3249776355  F F F
3.6806952718  5.3272587612  29.3249776240  T T T
2.4706952163  5.3272587612  29.3249776240  T T T
Velocities
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  0.0000000000
0.0000000000  0.0000000000  -10.0000000000
0.0000000000  0.0000000000  -10.0000000000
```

Velocity unit conversion seems wrong. 

**Overall**
This model is SOTA, has strong physics/chemistry background, and didn't generate flawed codes. 


### Reference from human:

**INCAR**
```
General
  SYSTEM  = 3C-SiC-O2
  PREC    = Med
  #ISPIN   = 1
  ISTART  = 0
  ICHARG  = 1

Electronic relaxation
  NPAR    = 4
  ISMEAR  = 0
  SIGMA   = 0.05
  ALGO    = Fast
  NELMIN  = 4
  NELM    = 200
  EDIFF   = 1E-6
  ENCUT = 400
  #NBANDS = 640

Molecular Dynamics
  ISYM    = 0     # turn off symmetry in MD
  IBRION  = 0     # MD flag
  NSW     = 500  # NSW*POTIM fs
  POTIM   = 0.2   # time step 1.0 fs
  SMASS   = -3    # Microcanonical
  #SMASS   = -1    # Velocity rescaling
  NBLOCK  = 1     # XDATCAR contains
                  # positions of each step
  #TEBEG   = 300   # start temperature
  #TEEND   = 300   # end temperature

Writing Flag
  NWRITE  = 2     # make OUTCAR small
  LWAVE   = .FALSE.
  LCHARG  = .TRUE.

  ISPIN = 2
  MAGMOM = 96*0.6 2*1.0

  LDIPOL = True
  IDIPOL = 3
  DIPOL = 0.5 0.5 0.5
```

**POSCAR**
```
Si C  O
 1.0000000000000000
    12.3629307004293914    0.0000000000000000    0.0000000000000000
    -6.1814644275798019   10.7066120250713865    0.0000000000000000
     0.0000000000000000    0.0000000000000000   20.6780385599602212
 Si  C   O
  48  48   2
Cartesian
  3.0906829657738135  1.7844520803546398 12.6341976457186522
  6.1814144700440492  7.1377608425444983 12.6341998780507510
  7.7267840402362475  4.4611082940057969 12.6342018878423978
  9.2721529098595230  1.7844549598343842 12.6342004371934813
  1.5453120317022906  9.8144174340416583 12.6342012938484540
  3.0906873227328284  7.1377547773333934 12.6342008156747507
  4.6360436935064646  4.4611077554435603 12.6341982877752734
  6.1814126388322936  1.7844461808402519 12.6341996337540401
 -1.5454134766985539  9.8144061417104744 12.6342007031399302
  4.6360428260193878  9.8144087698905800 12.6341989110411976
 -0.0000619214552494  1.7844610901477818 12.6341992218238222
 -1.5454159813752215  4.4611018301698540 12.6342037930699753
 -0.0000627975175532  7.1377555685153240 12.6342047937958828
 -4.6361461193972513  9.8144051645695409 12.6341987152485302
  1.5453119813798093  4.4611118199766002 12.6342009170475809
 -3.0907794120719529  7.1377617127446751 12.6342033594380094
 10.8175639342458147  2.6766489654225243  7.5460804898606790
  9.2722004537015454  3.5688702493882296 10.0641070078933090
  9.2721875980538542  5.3533031179446295  7.5460478362268493
  7.7268268470006269  8.0299607431258870  7.5460540208419156
  0.0000129173324969  0.0000031302788848  7.5460146445258376
  1.5453752486053753  2.6766385739709135  7.5460196503414920
  0.0000085280892871  5.3533083328676705  7.5460686947928215
 -1.5453630857866054  8.0299628044222295  7.5460766166146600
  3.0907196270123700  0.0000124554610182  7.5460307577281478
  4.6361005149209813  2.6766565245281368  7.5460297401164409
  3.0907311875450021  5.3533012261225101  7.5460585218921166
  1.5453716769242614  8.0299601259787270  7.5460188884066746
  6.1814663936673320  0.0000033792341186  7.5460637552660526
  7.7268229337510563  2.6766589933828113  7.5460250685753092
  6.1814708651324732  5.3532960512572449  7.5460345963263009
  7.7268321049985138  6.2455255785477508 10.0641054907553933
  4.6360983694784048  8.0299653868965173  7.5460575899969191
  1.5453653954877602  0.8922176418238076 10.0640976497981178
 -0.0000019720815923  3.5688713998676960 10.0641090832302478
 -1.5453662459683279  6.2455238714647718 10.0641108873797283
 -3.0907319579731172  8.9221759131607286 10.0641085951781015
  4.6360992046125453  0.8922166364780475 10.0641052599052312
  3.0907322769767092  3.5688723462476819 10.0641037099450070
  1.5453662638474697  6.2455226104818777 10.0641056699583160
 -0.0000012531030292  8.9221774863383008 10.0641071582588619
  7.7268321670851048  0.8922170679276739 10.0641060298999836
  6.1814645486859554  3.5688713481206080 10.0641011429231693
  4.6360988585147114  6.2455247551742046 10.0641077271113630
  3.0907346202539805  8.9221775691125238 10.0641037366498907
 10.8175630349051879  0.8922190316633886 10.0641062987167871
  3.0907329306376812 10.7066067247127119  7.5460515724508710
  6.1814651653733694  8.9221759680376973 10.0641045607806703
  3.0907852148369526 10.7065955517023603 13.0300667460533788
  4.6361018061197772  6.2455225828431260  8.1178977718397256
  3.0907363732130460  8.9221767085505999  8.1179239553934721
 10.8175649231314637  0.8922159072945473  8.1179050636370302
  9.2722001528684945  3.5688667092937902  8.1179073064564360
  7.7268290694478932  6.2455270943644265  8.1179162671500702
  6.1814677296148650  7.1377387754136477 10.6417836053621659
  4.6361494415577917  8.0299415545635533 13.0300695627176939
  0.0000026642364319  1.7844350043846884 10.6417879866355509
 -1.5453627434798167  4.4610877552351065 10.6417769995756597
 -3.0907289287678719  7.1377405570548200 10.6417787622787028
 -4.6360941886172178  9.8143923096125487 10.6417910596010437
  3.0907382692841465  1.7844349530357000 10.6417929786717238
  1.5453698487987075  4.4610855444958624 10.6417834697831299
  0.0000041496684280  7.1377408705649108 10.6417814209130555
 -1.5453636283830370  9.8143949933347461 10.6417801013902800
  6.1814678558547032  1.7844339138996830 10.6417872025966975
  4.6361024182952741  4.4610880318261250 10.6417872611644597
  3.0907368405241389  7.1377395073252003 10.6417851294163430
  1.5453694959891935  9.8143935340508879 10.6417859624858249
  9.2721999761720486  1.7844339320617661 10.6417817443638132
  7.7268348416881798  4.4610868466248634 10.6417895524976061
  6.1814613101858988  3.5688686132125276  8.1179390859691338
  7.7268327882182843  0.8922200004723553  8.1179091715236193
  6.1814647907157401  8.9221760896910656  8.1179180884433535
  1.5453711606978306  6.2455219897299017  8.1179145949647964
  6.1815141661289044  5.3532909748293722 13.0300625155807435
  7.7268832719213298  2.6766337749889901 13.0300612668473530
  0.0000493828718930 10.7065953486423684 13.0300699697756883
  1.5454190648082182  8.0299423226315998 13.0300575826782925
  3.0907834453731944  5.3532886706203611 13.0300699692179567
  4.6361511021862958  2.6766383360868820 13.0300648908105696
 -3.0906793735255764 10.7065947750132597 13.0300625260445404
 -1.5453153613715787  8.0299431113144664 13.0300722447879682
  0.0000519512818933  5.3532883202395078 13.0300681189873906
  1.5454175495070848  2.6766368346771476 13.0300614088545608
 -6.1814144174780425 10.7065956800263695 13.0300586064259356
 -4.6360479648769584  8.0299395942957954 13.0300677587671512
 -3.0906797163254867  5.3532901561406030 13.0300641995386339
 -1.5453160749694188  2.6766372590690630 13.0300747798220389
 -0.0000002420957144  8.9221803782066385  8.1179062350107856
  4.6361037051676854  9.8143945558002557 10.6417867797849723
  3.0907348293073706  3.5688704715966919  8.1179234441153625
  4.6360994053583768  0.8922173634692930  8.1179111145875105
 -3.0907308552072927  8.9221794812053723  8.1178967783371547
 -1.5453674637742927  6.2455215431891906  8.1178870152776703
  0.0000026024020063  3.5688686505399692  8.1178931061364175
  1.5453663319738917  0.8922180642907201  8.1179569690059949
  5.1712614529012875  4.7701158729052295 16.6341982877752734
  4.1008259341116418  4.1520996379818911 16.6341982877752734

 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 0.0000000000000000  0.0000000000000000  0.0000000000000000
 -0.0000000000000000  -0.0000000000000000  -0.1200000000000000
 -0.0000000000000000  -0.0000000000000000  -0.1200000000000000
 ```

## Example 7: (LAMMPS) Bullet Collision on Buckballs


**Query**
```
1. Simulation target: 
* We want a simple “ballistic impact” test: a single, heavy van‑der‑Waals bead (“bullet”) hits a carbon buckyball block at 100 K. The box is non‑periodic in all directions (think of a sample in air). We only need atoms and velocities/positions; fancy outputs are not required.
2. Structures:
* Make two atom types. Type 1 = carbon matrix (buckyballs); simply stack buckyballs into a ~6 nm cube is fine. Mass 12 amu per atom. Type 2 = one bead placed outside the block on +y, a few Ang away from the top surface. Give it a very large mass (~3.6864x10^4 amu) to mimic a solid sphere. Save as a LAMMPS data file with atom_style atomic. 
* You will need to download the 3D buckyball structure from Materials project using id = mp-1196583. You will need to extract the single buckyball (origin at (0,0,0)) from this bulk structure, then duplicate to construct the 6 nm cube in our simulation.
3. How to set up the run (in.lammps)
* Use `units metal` (common: Ang, ps, eV) and make the simulated system to be non‑periodic. Timestep is 0.0005 ps.
* **Forces:** Use this potential file `./CH.airebo` for Carbon–carbon interaction potential. The bullet interacts via **Lennard‑Jones**; set **epsilon=1.0 eV, sigma=7.5 Ang, cutoff=7.5 Ang** (**Note**: here we used a very large sigma to represent a vdW sphere).
* **Groups:** target = type 1; bullet = type 2.
* **Equilibration:** Thermalize the **target only** at **100 K** with NVT for ~100 ps. While doing this, **temporarily turn off target–bullet interactions** (exclude 1–2) so the bullet doesn’t disturb the target.
* **Impact stage:** Re‑enable interactions. Freeze a thin **bottom slab ~3 Ang** of the target (set forces to zero) and add a **reflecting wall just below y‑min** so nothing escapes. Give the bullet an initial velocity **vy = −25 A/ps** toward the target. Integrate the **moving atoms** with NVE for ~10 ps.
* Minimal thermo output is fine; no custom prints needed.
```

**RAG references**
The command manual for LAMMPS is about 2000 pages with 3 million tokens. The only way to build a index vector is to use embedding model with multiple retrievals. This is not implemented yet in current version. So **no** references in below tests. 

### Model: gemini-2.5-flash-preview-09-2025

**Overall** This model failed too many times for generating the structure. 

### Model: gemini-2.5-flash-preview-09-2025

**Overall** This model failed too many times for generating the structure. 

### Model: GPT-5-mini

**in.lammps**
```
# LAMMPS input script for buckyball block + bullet ballistic impact
units metal
atom_style atomic
boundary s s s
timestep 0.0005

# Read data file
read_data data.bucky_bullet.data

# Groups
group target type 1
group bullet type 2

# Pair styles: hybrid airebo (for C-C) + lj/cut (for bead-bead and bead-C)
# Ensure ./CH.airebo is present in working directory and compatible with this LAMMPS build
pair_style hybrid airebo 3.0 lj/cut 7.5
# AIREBO for C-C
pair_coeff 1 1 airebo ./CH.airebo C
# Bead-bead LJ: epsilon=1.0 eV, sigma=7.5 Å, cutoff=7.5 Å
pair_coeff 2 2 lj/cut 1.0 7.5 7.5
# C - bead interaction: start disabled (epsilon=0.0) for equilibration
pair_coeff 1 2 lj/cut 0.0 7.5 7.5

# --- Equilibration stage: target-only NVT at 100 K, bullet interactions disabled ---
# Seeded velocities for target atoms only; reproducible seed 123456
velocity target create 100.0 123456 dist gaussian mom yes
# Ensure bullet remains stationary
velocity bullet set 0.0 0.0 0.0
fix 1 target nvt 100.0 100.0 0.1
thermo 1000
run 200000
unfix 1

# --- Impact stage: re-enable interactions, freeze bottom slab, reflecting wall, NVE for movable atoms ---
pair_coeff 1 2 lj/cut 1.0 7.5 7.5
variable ylo equal -40.0
variable wallpos equal ${ylo}-0.1
region freeze_bottom block INF INF ${ylo} ${ylo}+3.0 INF INF
group frozen region freeze_bottom
fix freeze setforce 0.0 0.0 0.0 frozen
velocity frozen set 0.0 0.0 0.0 sum yes
fix reflect_all all wall/reflect ylo ${wallpos}
group movable union target bullet
group movable subtract movable frozen
# Integrate movable atoms with NVE
fix 2 movable nve
velocity bullet set 0.0 -25.0 0.0
thermo 1000
run 20000

# Cleanup: remove fixes
unfix 2
unfix reflect_all
unfix freeze
```

**in.lammps (test 2)**
```
# LAMMPS input script for MD ballistic impact test
# Units and atom style
units metal
atom_style atomic

# Read data
read_data data.bucky_block_bead

# Neighbor settings
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes

# Pair styles: airebo for C-C, lj/cut for bullet interactions (hybrid)
pair_style hybrid airebo 3.0 ./CH.airebo lj/cut 7.5

# Initial pair_coeffs (equilibration stage):
# Type 1-1: airebo (CH.airebo)
pair_coeff 1 1 airebo CH.airebo
# Type 2-2: bullet self-interaction (lj/cut epsilon sigma cutoff)
pair_coeff 2 2 lj/cut 1.0 7.5 7.5
# Disable 1-2 interactions during equilibration (epsilon=0.0)
pair_coeff 1 2 lj/cut 0.0 7.5 7.5

# Groups
group target type 1
group bullet type 2

# Initialize velocities for target only (100 K), seed 54321
velocity target create 100.0 54321 mom yes rot yes dist gaussian

# Optional short minimization of target to remove overlaps (recommended)
# Uncomment if desired:
# fix 1 target box/relax 0.0 vmax 0.01
# minimize 1e-6 1e-8 1000 1000

# Equilibration stage: NVT on target only
fix nvt_target target nvt temp 100.0 100.0 0.1

# Thermo and dump
thermo 1000
dump 1 all custom 1000 dump.atom id type x y z vx vy vz

# Run equilibration: 200000 steps (100 ps / dt=0.0005 ps)
timestep 0.0005
run 200000

# End equilibration
unfix nvt_target

# --- Impact stage setup ---
# Enable 1-2 LJ interactions (epsilon=1.0 eV, sigma=7.5 Å, cutoff=7.5 Å)
pair_coeff 1 2 lj/cut 1.0 7.5 7.5

# Rebuild neighbor list
run 0

# Define frozen group: target atoms with y <= -26.8 Å
region frozen slab block INF INF -99999.0 -26.8 INF INF units box
group frozen region frozen
# Zero velocities of frozen atoms to ensure immobility
velocity frozen set 0.0 0.0 0.0 units box
# Apply zero force to frozen atoms
fix freeze frozen setforce 0.0 0.0 0.0

# Place reflecting wall at y = -30.8 Å (reflect atoms crossing that plane)
region wall_reflect block INF INF -99999.0 -30.8 INF INF units box
fix wall_reflect all wall/region wall_reflect reflect

# Set bullet velocity vy = -25.0 Å/ps (do not randomize)
velocity bullet set 0.0 -25.0 0.0 units box

# Integration: NVE for all atoms (frozen group has setforce applied)
fix integrate all nve

# Run impact for 20000 steps (10 ps / dt=0.0005 ps)
run 20000

# Clean up
unfix integrate
unfix freeze
```

cannot judge. 

**structure**

Good, real 6x6x6 buckyball matrix with bullet. Successful rate: 1/2. 


### Reference from human:

**in.lammps**
```
# LAMMPS input script for ballistic impact of a van der Waals sphere on a schwarzite structure

##########################################################################
############################# INITIALIZATION #############################
##########################################################################

units                   metal
dimension               3
boundary                f f f
atom_style	            atomic

##########################################################################
############################ SYSTEM DEFINITION ###########################
##########################################################################

read_data	            system.atomic 

##########################################################################
############################## FORCE FIELDS ##############################
##########################################################################

pair_style              hybrid  airebo 3.0 1 1 lj/cut 6.0
pair_coeff	            * * airebo CH.airebo C NULL
pair_coeff              1 2 lj/cut 1.0 7.5 7.5
pair_coeff              2 2 lj/cut 1.0 7.5 7.5

##########################################################################
########################## VARIABLE DEFINITIONS ##########################
##########################################################################

variable                Temp equal 100 # Temperature
variable                Time_Step equal 0.0005 # Timestep of the simulation (picoseconds)
variable                Thermo_Rate equal 20
variable                Dump_Rate equal 20
variable                Temp_Damp equal 100*${Time_Step}
variable                Press_Damp equal 1000*${Time_Step}
variable                Run_NVT_Steps equal 200000 # 100 ps
variable                Run_NVE_Steps equal 100000 # 10 ps
variable                VelBullet equal -25 # in Angstroms/picoseconds

##########################################################################
########################## SIMULATION SETTINGS ###########################
##########################################################################  

timestep                ${Time_Step}
neighbor	            0.5 bin
neigh_modify	        delay 5 every 1

# Group definitions
group                   target type 1
group                   bullet type 2

# Set thermo output
thermo	                ${Thermo_Rate}
thermo_style            custom step etotal temp press
thermo_modify           lost ignore flush yes

##########################################################################
############################# EQUILIBRATION ##############################
##########################################################################

reset_timestep	        0

variable                tx equal bound(target,xmax)-bound(target,xmin)
variable                ty equal bound(target,ymax)-bound(target,ymin)
variable                tz equal bound(target,zmax)-bound(target,zmin)
variable                ytop equal bound(target,ymax)

compute                 str all stress/atom NULL
variable                vonmises2 atom (c_str[1]-c_str[2])^2+(c_str[2]-c_str[3])^2+(c_str[1]-c_str[3])^2+6*(c_str[4]^2+c_str[5]^2+c_str[6]^2)
variable                vonmises atom sqrt(0.5*v_vonmises2)
velocity                target create ${Temp} 245789 rot yes mom yes 
neigh_modify            exclude type 1 2 # Exclude interaction between the bullet and the target during equilibration
fix                     NVT target nvt temp ${Temp} ${Temp} ${Temp_Damp}
fix 			1 target momentum 1 linear 1 1 1 angular
fix                     TargetInfo target print 20 "${tx} ${ty} ${tz} ${ytop}" file TargetInfo.dat screen no
dump                    1  all custom   ${Dump_Rate} equilibration.lammpstrj id  type  x y z v_vonmises
dump_modify             1  sort id flush yes
run                     ${Run_NVT_Steps} # Thermalize
undump                  1
unfix                   TargetInfo
unfix                   NVT
neigh_modify            exclude none
write_data              equlibrated.data

##########################################################################
################################ IMPACT ##################################
##########################################################################

reset_timestep          0

variable                ground_wall equal bound(all,ymin)-0.2
variable                fixed_top equal bound(all,ymin)+3.0
region                  fixed_region block EDGE EDGE EDGE ${fixed_top} EDGE EDGE units box
group                   fixed_atoms region fixed_region
group                   int_sys subtract all fixed_atoms # Exclude fixed atoms from the NVE integration

#set                     group fixed_atoms type 3

velocity                bullet set 0.0 ${VelBullet} 0.0 units box
fix                     wallhi all wall/reflect ylo ${ground_wall} units box # Create a reflecting van der Waals wall (ground)
fix                     freeze fixed_atoms setforce 0.0 0.0 0.0 # Fix atoms at the bottom (ground)
fix                     NVE int_sys nve
dump                    1  all custom ${Dump_Rate} impact.lammpstrj id type x y z v_vonmises
dump_modify             1  sort id flush yes
reset_timestep          0
#####################################################

compute                 bulletProp bullet property/atom x y z vx vy vz fx fy fz
compute                 bulletPropRed  bullet reduce sum c_bulletProp[1] c_bulletProp[2] c_bulletProp[3] c_bulletProp[4] c_bulletProp[5] c_bulletProp[6] c_bulletProp[7] c_bulletProp[8] c_bulletProp[9]

variable                bx  equal c_bulletPropRed[1]
variable                by  equal c_bulletPropRed[2]
variable                bz  equal c_bulletPropRed[3]
variable                bvx equal c_bulletPropRed[4]
variable                bvy equal c_bulletPropRed[5]
variable                bvz equal c_bulletPropRed[6]
variable                bfx equal c_bulletPropRed[7]
variable                bfy equal c_bulletPropRed[8]
variable                bfz equal c_bulletPropRed[9]

fix                     BulletInfo all print 20 "${bx} ${by} ${bz} ${bvx} ${bvy} ${bvz} ${bfx} ${bfy} ${bfz}" file BulletInfo.dat screen no

run                     ${Run_NVE_Steps}
```


