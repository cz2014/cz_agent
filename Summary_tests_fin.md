# This file shows final tests for production purpose

Each example could include following fields:
- Query: user input for agent
- RAG retrieval: what the agent learned and summarized from the references (e.g., QE pw.x documents, VASP wiki)
- File examples: what the agent generated for calculation (e.g., pw.in, INCAR, KPOINTS, POSCAR)
- References: reference input files produced by human

## Example 1: (QE) single scf calculation of MoS2

### Model: gemini-2.5-flash-preview-09-2025

**Query**: "I want to carry out a scf calculation for MoS2 monolayer with QE (use the structure file './MoS2.cif', use PPs in ./)"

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

### Model: gemini-2.5-flash-preview-09-2025

**Query**: 
"I want to carry out a scf calculation for MoS2 monolayer with VASP (use the structure file './MoS2.cif', use PPs in ./pp/), use parameters that lead to high precision calculations."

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

### Model: gemini-2.5-flash-preview-09-2025

**Query**: 
"I want to obtain the relaxed structure of a Sulfur vacancy in a 3x3 supercell of MoS2. (MoS2 unit cell structure is in file './MoS2.cif', use PPs in ./pp/), also add a random displacement ~ 0.1 Ang on each atom to lower the symmetry for better geometry optimization."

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

### Model: gemini-2.5-flash-preview-09-2025

**Query**:
"I want to obtain the relaxed structure of UTe2 using DFT+U in VASP (Obtain the structure from Materials Project with id 'mp-666'), Pleae find out how to carry out DFT+U calculation if you do not know, and find the realistic U values from the reference paper."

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

## Example 4: (VASP) Slow-growth of FeTe with FeTe4Cl molecule

### Model: gemini-2.5-flash-preview-09-2025

**Query**:
"""
I want to use slow-growth calculation to simulate the growth process of 2D FeTe with VASP. So you will need to do following tasks:
1. obtain the structure of primitive 3D FeTe from Materials Project with id mp-21273, and the structure of a FeTe4Cl molecule (you determine the structure, it is a molecule with a Fe center connecting 4 Te and 1 Cl atoms)
2. Construct the 2D FeTe supercell layer (4x4) with large interlayer vacuum along (001) direction, then cut this 2D layer along (010) direction, remove half plane of FeTe atoms to expose the edge of FeTe layer, in addition, remove two adjacent 2 unit cell on the edge to form a kink, which should be the reaction center. Eventually, there should be 4 + 2 unit cells in such supercell.  
3. Put the FeTe4Cl molecule above this kink of FeTe layer. This is our slow-growth calculaton initial structure.
4. Generate all input files necessary for slow-growth calculation. 
5. For slow-growth calculation, we constrain the distance between Fe atom of the molecule and the Fe atom around the kink site, and gradually descrease the length of this bond length. 

Note, this is a single task calculation, directly genereate the input files for this slow-growth calculation.
And the PPs are in './pp/'
"""

"USE ASK_REFERENCES TO UNDERSTAND WHAT PARAMETERS IN INCAR ARE NEEDED FOR SLOW-GROWTH CALCULATIONS"

"USE ASK_REFERENCES TO UNDERSTAND HOW TO WRITE ICONST FOR SLOW-GROWTH CALCULATIONS"

> **Note**:
> One large issue of LLM-generated input is frequent hallucinations of materials structure geometry. Even the best LLM cannot understand what is the reasonable geometry, e.g., simple MoS2 monolayer or reasonable distance between atoms. So it is the user's responsibility to accurately describe how to manipulate the structure with precise language. For example, instead of say "place molecule above substrate", say "place molecule 5 Ang above substrate". Above query is a bad example.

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
# ICONST file for slow-growth calculation
# Constraint: Distance (D) between Fe(layer) and Fe(molecule)
# D I J status INCREM
# I=10 (Layer Fe), J=49 (Molecule Fe)
# status=0 (constrained, value changed by INCREM)
# INCREM=-0.0002 (1.0 Å decrease over 5000 steps)
D 10 49 0 -0.0002
```

**POSCAR**
```
FeTe-kink-FeTe4Cl (Fe: 24, Te: 24, Cl: 1)
1.0
 14.6240400000000000   0.0000000000000000   0.0000000000000000
  0.0000000000000000  14.6240400000000000   0.0000000000000000
  0.0000000000000000   0.0000000000000000  26.5145080000000000
Fe Te Cl
24 24 1
Direct
 0.125000000   0.625000000   0.000000000
 0.000000000   0.500000000   0.000000000
 0.000000000   0.625000000   0.176977025
 0.125000000   0.500000000   0.068718954
 0.125000000   0.875000000   0.000000000
 0.000000000   0.750000000   0.000000000
 0.000000000   0.875000000   0.176977025
 0.125000000   0.750000000   0.068718954
 0.375000000   0.625000000   0.000000000
 0.250000000   0.500000000   0.000000000
 0.250000000   0.625000000   0.176977025
 0.375000000   0.500000000   0.068718954
 0.375000000   0.875000000   0.000000000
 0.250000000   0.750000000   0.000000000
 0.250000000   0.875000000   0.176977025
 0.375000000   0.750000000   0.068718954
 0.625000000   0.125000000   0.000000000
 0.500000000   0.000000000   0.000000000
 0.500000000   0.125000000   0.176977025
 0.625000000   0.000000000   0.068718954
 0.625000000   0.375000000   0.000000000
 0.500000000   0.250000000   0.000000000
 0.500000000   0.375000000   0.176977025
 0.625000000   0.250000000   0.068718954
 0.625000000   0.625000000   0.000000000
 0.500000000   0.500000000   0.000000000
 0.500000000   0.625000000   0.176977025
 0.625000000   0.500000000   0.068718954
 0.625000000   0.875000000   0.000000000
 0.500000000   0.750000000   0.000000000
 0.500000000   0.875000000   0.176977025
 0.625000000   0.750000000   0.068718954
 0.875000000   0.125000000   0.000000000
 0.750000000   0.000000000   0.000000000
 0.750000000   0.125000000   0.176977025
 0.875000000   0.000000000   0.068718954
 0.875000000   0.375000000   0.000000000
 0.750000000   0.250000000   0.000000000
 0.750000000   0.375000000   0.176977025
 0.875000000   0.250000000   0.068718954
 0.875000000   0.625000000   0.000000000
 0.750000000   0.500000000   0.000000000
 0.750000000   0.625000000   0.176977025
 0.875000000   0.500000000   0.068718954
 0.875000000   0.875000000   0.000000000
 0.750000000   0.750000000   0.000000000
 0.750000000   0.875000000   0.176977025
 0.875000000   0.750000000   0.068718954
 0.250000000   0.500000000   0.188576005
 0.414113337   0.500000000   0.150860804
 0.085886663   0.500000000   0.150860804
 0.250000000   0.664113337   0.150860804
 0.250000000   0.335886663   0.150860804
 0.250000000   0.500000000   0.275320968
```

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
For a slow-growth calculation in VASP, the following INCAR parameters and settings are required:

**General Molecular Dynamics (MD) Settings:**
*   **IBRION = 0**: This selects the molecular dynamics algorithm.
*   **NSW**: Sets the number of MD steps.
*   **TEBEG**: Specifies the initial temperature for the simulation.
*   **POTIM**: Defines the time step for the MD simulation.

**Thermostat Selection:**
You must choose a thermostat by setting the `MDALGO` tag:
*   For an Anderson thermostat, set **MDALGO = 1** and configure **ANDERSEN_PROB**.
*   For a Nose-Hoover thermostat, set **MDALGO = 2** and configure **SMASS**.

**Constraint and Slow-Growth Settings:**
*   An **ICONST** file must be created to define the geometric constraints.
*   In the ICONST file, the **STATUS** parameter for the constrained coordinate(s) must be set to **0**.
*   **INCREM**: This tag specifies the transformation velocity for each constrained geometric parameter (where STATUS=0). Its value increases the parameter in every simulation step.

**Optional Output:**
*   **LBLUEOUT = .TRUE.**: Set this to compute and output the free-energy gradient.
```

```
For a slow-growth calculation, the ICONST file is used to define the geometric parameter that will be changed during the simulation. The syntax for each line in the ICONST file is: `flag item(1) ... item(N) status`.

To set up a slow-growth constraint, you must:
1.  Define the specific geometric coordinate to be constrained (e.g., a bond distance using the `R` flag and the indices of the two atoms).
2.  Set the `status` for that coordinate to `0`.

This `status=0` setting designates the coordinate as constrained and links it to the `INCREM` tag in the INCAR file. The `INCREM` value specifies how much this constrained coordinate will change at each molecular dynamics step.

For example, to constrain the bond length between atom 1 and atom 5, the ICONST file would contain the line:
`R 1 5 0`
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
Wrong FeTe, has kink, Cl atom missing

### Model: GPT-5-mini


**RAG retrieval**
> For VASP slow-growth calculations, the key INCAR tags and ICONST file conventions are: INCAR settings (recommended): set IBRION = 0 (required for ICONST/slow-growth MD); specify MD MD control: POTIM, TEBEG and NSW (standard MD tags); choose MDALGO = 1 for Andersen thermostat or MDALGO = 2 for Nose–Hoover thermostat. For MDALGO = 1 supply ANDERSEN_PROB; for MDALGO = 2 supply SMASS. Specify the transformation-velocity array INCREM (real array, default 0) — one INCREM entry must be given for each geometric parameter marked with STATUS=0 in ICONST; each controlled parameter with STATUS=0 is changed by INCREM every MD step. If the free-energy gradient is required set LBLUEOUT = .TRUE. If many/strong constraints destabilize SHAKE, relax the SHAKE convergence or iterations (use SHAKETOL looser and increase SHAKEMAXITER). Note: INCREM requires the VASP build with -Dtbdyn. ICONST format and recommended usage: the ICONST file defines the geometric parameters to be monitored/controlled in MD and uses a STATUS field where STATUS = 0 marks a controlled parameter (i.e., acted on by INCREM). ICONST is only usable for MD (IBRION = 0). The file supports entries such as LA i j 0 and LR i 0 (examples shown on the wiki) and constraint lines beginning with S followed by seven numeric fields — example lines from the reference: "LA 1 2 0", "LR 1 0", and "S  1  0  0  0  0  0 0" or more complex combinations like "S  0  0  0  1.5 -1.0  0.0 0" (used to fix ratios of lattice-vector lengths). The last number on S lines corresponds to STATUS (0 = controlled). VASP will write constraint info to the REPORT file (look for lines after the string "Const_coord"). Practical recommendations from the pages: supply one INCREM value per STATUS=0 parameter; pick MDALGO and associated thermostat parameter (ANDERSEN_PROB or SMASS); set POTIM/NSW/TEBEG as for MD; use LBLUEOUT=.TRUE. when computing free-energy gradients; and be prepared to loosen SHAKETOL or increase SHAKEMAXITER if many constraints cause SHAKE instability. Immediate task (next step): prepare an INCAR that includes IBRION=0, MDALGO (1 or 2), POTIM, NSW, TEBEG, the INCREM array with one value per constrained parameter, and thermostat-specific tag (ANDERSEN_PROB or SMASS); include LBLUEOUT=.TRUE. if needed and adjust SHAKETOL/SHAKEMAXITER if many constraints expected. Deferred tasks (blueprint): (1) enumerate the geometric parameters you will constrain in ICONST (e.g., the Fe–Fe intersite distance at the kink) and assign their indices/order; (2) write ICONST lines for those parameters using S / LA / LR lines and set STATUS=0 for controlled coordinates; (3) choose appropriate INCREM step sizes (transformation velocity) for each controlled coordinate and put them into INCREM in the INCAR; (4) test short MD runs to verify SHAKE stability and REPORT output, then adjust SHAKETOL/SHAKEMAXITER and INCREM if necessary.



> ICONST defines primitive and complex geometric parameters line-by-line with the syntax: flag item(1) ... item(N) status (for primitives) and flag c_1 ... c_M status (for complex coordinates). item(i) are integers referring to atom or lattice-vector positions in the POSCAR (enumeration starts at 1); two atom indices define a bond (R), three indices an angle, etc. Primitive flags and examples: R i j status (bond length between atoms i and j); W i j Rref M N status (coordination-style primitive with reference distance Rref and integer exponents M,N); D can be used for a coordination-number style primitive with implicit exponents (example uses D 1.1 1.5 0). Lattice/cell flags: LV 0 (constant cell volume, variable shape), LA i j status (lattice-angle relations between lattice vectors i and j), LR i status (lattice-length parameter i). S lines define complex coordinates as linear combinations of previously defined primitives; S lines typically have seven numeric fields (coefficients for primitives or lattice-lengths) with the final number being STATUS (e.g., S 1 -1 0 makes a complex coordinate equal to primitive1 - primitive2). STATUS field semantics (allowed values found on the page): 0 = constrained (controlled), 4 = affected by a Fermi-type step function, 5 = defines a collective variable for metadynamics, 7 = monitored (not controlled) — VALUE_MIN and VALUE_MAX may be supplied for monitored coordinates to auto-terminate if limits are crossed, 8 = affected by a harmonic potential. Important behavior notes: complex coordinates must be defined after all primitive coordinates; when complex coordinates are present, the primitive lines serve only as basis functions and their STATUS is effectively ignored (i.e., primitives will not be constrained even if written with status=0) — to constrain both a primitive and a complex coordinate simultaneously, include an explicit extra S line (example: to constrain primitive1 and the complex difference of primitive1 and primitive2 use R 1 6 0; R 1 5 0; S 1 -1 0; S 1 0 0). Examples given on the page: single-bond constraint: R 1 5 0; two constraints: R 1 5 0 and R 1 6 0; complex coordinate (difference of two bonds): R 1 6 0; R 1 5 0; S 1 -1 0; W-examples for coordination numbers: W 1 6 1.1 9 14 0 and W 1 5 1.5 9 14 0 followed by S 1 1 0. Units for distances in examples are Å (Angstrom). ICONST is only usable in MD simulations (VASP IBRION = 0), and VASP will report constraint information in the REPORT file (look for “Const_coord”). The ICONST page does not document how these STATUS=0 controlled parameters map to INCAR INCREM entries; mapping to INCREM and thermostat/MD INCAR settings is covered in the slow-growth/INCAR documentation (see INCAR slow-growth references). Immediate task: write an ICONST that defines the primitive R (molecular-Fe to kink-Fe bond) using the POSCAR atom indices (1-based) and set its STATUS=0 (e.g., R i j 0) or, if needed, define primitive(s) plus a complex S line to control a linear combination. Deferred tasks (next steps to finalize slow‑growth setup): (1) enumerate exact POSCAR ordering and atom indices so the ICONST lines reference correct atom numbers; (2) decide whether to use a primitive R or a complex S (or W/D) to represent the controlled distance and whether additional primitives must be constrained simultaneously; (3) from the INCAR slow-growth docs, choose appropriate INCREM entries (one per STATUS=0 controlled coordinate), MDALGO and thermostat parameter so ICONST-controlled parameters are acted on; (4) set VALUE_MIN/VALUE_MAX if monitoring/auto-termination is desired and test short MD runs to verify REPORT output and SHAKE stability.


**INCAR**
```
SYSTEM = FeTe_slowgrowth_slab_with_FeTe4Cl
ISTART = 0
ICHARG = 2
ENCUT = 520
EDIFF = 1E-05
ISPIN = 2
# Initial magnetic moments: 13 Fe atoms ~2.0 muB; Te and Cl zero
MAGMOM = 13*2.0 16*0.0 1*0.0
PREC = Accurate
ALGO = Normal
NELM = 60
IBRION = 0
MDALGO = 1
ANDERSEN_PROB = 0.02
POTIM = 0.5
NSW = 7000
TEBEG = 300
# Slow-growth increments: single controlled coordinate (ICONST line 1)
INCREM = -1.0E-04
LBLUEOUT = .TRUE.
ISMEAR = 0
SIGMA = 0.05
# SHAKE (tweak if SHAKE failures observed)
SHAKETOL = 1.0E-04
SHAKEMAXITER = 500
LWAVE = .FALSE.
LCHARG = .TRUE.
```

**ICONST**
```
# ICONST: control the Fe(molecule) -- Fe(kink) distance
# Format: R <molFe_index> <kinkFe_index> <STATUS>
# Using POSCAR indices discovered in pre-processing: molecular Fe = 25, kink Fe = 5
R 25 5 0
```


**POSCAR (test 1)**
```
FeTe_slab_with_FeTe4Cl_above_kink
1.0
14.62404000 0.00000000 0.00000000
0.00000000 14.62404000 0.00000000
0.00000000 0.00000000 26.51450800
Fe Te Cl
13 16 1
Direct
# Fe (13)
0.1250000000 0.1250000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.1250000000 0.3750000000 0.0000000000
0.0000000000 0.2500000000 0.0000000000
0.3750000000 0.1250000000 0.0000000000
0.2500000000 0.0000000000 0.0000000000
0.6250000000 0.1250000000 0.0000000000
0.5000000000 0.0000000000 0.0000000000
0.8750000000 0.1250000000 0.0000000000
0.7500000000 0.0000000000 0.0000000000
0.8750000000 0.3750000000 0.0000000000
0.7500000000 0.2500000000 0.0000000000
0.1250000000 0.3750000000 0.1131456032
# Te (16)
0.0000000000 0.1250000000 0.1769770249
0.1250000000 0.0000000000 0.0687189541
0.0000000000 0.3750000000 0.1769770249
0.1250000000 0.2500000000 0.0687189541
0.2500000000 0.1250000000 0.1769770249
0.3750000000 0.0000000000 0.0687189541
0.5000000000 0.1250000000 0.1769770249
0.6250000000 0.0000000000 0.0687189541
0.7500000000 0.1250000000 0.1769770249
0.8750000000 0.0000000000 0.0687189541
0.7500000000 0.3750000000 0.1769770249
0.8750000000 0.2500000000 0.0687189541
0.3027894481 0.3750000000 0.1131456032
0.9472105519 0.3750000000 0.1131456032
0.1250000000 0.5527894481 0.1131456032
0.1250000000 0.1972105519 0.1131456032
# Cl (1)
0.1250000000 0.3750000000 0.1961190455
```

Reasonable structure, with kink and molecule, FeTe layer seems strange.


**POSCAR (test 2)**
```
FeTe_edge_slowgrowth - slab (Fe+Te) followed by FeTe4Cl molecule (Fe then Te then Cl grouping in file)
1.0
21.936060000000000 0.000000000000000 0.000000000000000
0.000000000000000 14.624040000000000 0.000000000000000
0.000000000000000 0.000000000000000 26.514508000000000
Fe Te Cl
17 20 1
Direct
# ----- Fe atoms (17) -----
0.0833333333 0.1250000000 0.0000000000
0.0000000000 0.0000000000 0.0000000000
0.0833333333 0.3750000000 0.0000000000
0.0000000000 0.2500000000 0.0000000000
0.2500000000 0.1250000000 0.0000000000
0.1666666667 0.0000000000 0.0000000000
0.2500000000 0.3750000000 0.0000000000
0.1666666667 0.2500000000 0.0000000000
0.4166666667 0.1250000000 0.0000000000
0.3333333333 0.0000000000 0.0000000000
0.4166666667 0.3750000000 0.0000000000
0.3333333333 0.2500000000 0.0000000000
0.5833333333 0.1250000000 0.0000000000
0.5000000000 0.0000000000 0.0000000000
0.5833333333 0.3750000000 0.0000000000
0.5000000000 0.2500000000 0.0000000000
0.8333333333 0.5000000000 0.8334546032
# ----- Te atoms (20) -----
0.0000000000 0.1250000000 0.7203090000
0.0833333333 0.0000000000 0.2796910000
0.0000000000 0.3750000000 0.7203090000
0.0833333333 0.2500000000 0.2796910000
0.1666666667 0.1250000000 0.7203090000
0.2500000000 0.0000000000 0.2796910000
0.1666666667 0.3750000000 0.7203090000
0.2500000000 0.2500000000 0.2796910000
0.3333333333 0.1250000000 0.7203090000
0.4166666667 0.0000000000 0.2796910000
0.3333333333 0.3750000000 0.7203090000
0.4166666667 0.2500000000 0.2796910000
0.5000000000 0.1250000000 0.7203090000
0.5833333333 0.0000000000 0.2796910000
0.5000000000 0.3750000000 0.7203090000
0.5833333333 0.2500000000 0.2796910000
0.9518596320 0.5000000000 0.8334546032
0.7148070346 0.5000000000 0.8334546032
0.8333333333 0.6777894481 0.8334546032
0.8333333333 0.3222105519 0.8334546032
# ----- Cl atom (1) -----
0.8333333333 0.5000000000 0.9201995656
```


Wrong Fe-Te distance in FeTe layer, has molecule, too much FeTe cut on kink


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
SYSTEM = FeTe(001) kinked slab + FeTe4Cl slow-growth MD
ISTART = 0
ICHARG = 2
ISYM = 0
PREC = Accurate
ENCUT = 520
EDIFF = 1E-5
ALGO = Normal
LREAL = Auto
ISPIN = 2
MAGMOM = 13*3.0 16*0.0 1*0.0
ISMEAR = 1
SIGMA = 0.20
# MD and slow-growth settings
IBRION = 0
MDALGO = 2
SMASS = 0.5
TEBEG = 300
TEEND = 300
POTIM = 1.0
NSW = 1000
ISIF = 2
# Constraint/slow-growth control (requires VASP built with -Dtbdyn)
LBLUEOUT = .TRUE.
SHAKETOL = 1E-5
SHAKEMAXITER = 200
INCREM = -0.005
# I/O
LWAVE = .FALSE.
LCHARG = .FALSE.
NWRITE = 2
```

**ICONST**
```
# Distance constraint between Fe(molecule) and Fe(kink)
# POSCAR indexing (1-based) with species-grouped ordering: Fe(mol)=13, Fe(kink)=1
R 13 1 0
```

**POSCAR**
```
FeTe slab (001) 4x2 kink edge + FeTe4Cl; slow-growth MD
1.0
14.624040000 0.000000000 0.000000000
0.000000000 14.624040000 0.000000000
0.000000000 0.000000000 26.514508000
Fe Te Cl
13 16 1
Selective dynamics
Direct
0.125000000 0.125000000 0.411511488 F F F
0.000000000 0.000000000 0.411511488 F F F
0.125000000 0.375000000 0.411511488 F F F
0.000000000 0.250000000 0.411511488 F F F
0.375000000 0.125000000 0.411511488 F F F
0.250000000 0.000000000 0.411511488 F F F
0.625000000 0.125000000 0.411511488 F F F
0.500000000 0.000000000 0.411511488 F F F
0.875000000 0.125000000 0.411511488 F F F
0.750000000 0.000000000 0.411511488 F F F
0.875000000 0.375000000 0.411511488 F F F
0.750000000 0.250000000 0.411511488 F F F
0.125000000 0.125000000 0.539743171 T T T
0.000000000 0.125000000 0.588488512 T T T
0.125000000 0.000000000 0.480230442 F F F
0.000000000 0.375000000 0.588488512 T T T
0.125000000 0.250000000 0.480230442 F F F
0.250000000 0.125000000 0.588488512 T T T
0.375000000 0.000000000 0.480230442 F F F
0.500000000 0.125000000 0.588488512 T T T
0.625000000 0.000000000 0.480230442 F F F
0.750000000 0.125000000 0.588488512 T T T
0.875000000 0.000000000 0.480230442 F F F
0.750000000 0.375000000 0.588488512 T T T
0.875000000 0.250000000 0.480230442 F F F
0.306208476 0.125000000 0.539743171 T T T
0.034395762 0.281931144 0.539743171 T T T
0.034395762 0.968068856 0.539743171 T T T
0.125000000 0.125000000 0.639688454 T T T
0.125000000 0.125000000 0.452998209 T T T
```

Best structure, has kink, molecule. Issue is molecule too close to the kink. 

## Example 5: (VASP) O2 molecule hitting SiC surface

### Model: gemini-2.5-flash-preview-09-2025

**Query**
```
Use VASP to carry out a MD simulation simulating O2 molecule hitting SiC surface. Below are requirements:
1. Initial structure: The initial structure consists of a hexogonal SiC slab (3x3 supercell and thickness = 2 unit cell, with 001 upper surface terminated by C atoms, interlayer vacuum >= 20 Ang), and a O2 molecule aligned with one of C atom perpendicular to the upper surface located 10 Ang above surface of SiC. The bond of O2 is parallel with x axis. 
2. Initial velocity: All Si and C atoms are static, two O atoms have a initial velocity -1 km/s along z axis, aiming at C atom. 
3. MD simulation: This is a constant energy MD simulation. Choose reasonable parameters from given user requirements. 
4. Other notes: use PPs in ./pp/; primitive SiC unit cell is in Materials project with id: mp-11714; determine the O2 structure by yourself.
```

**RAG retrieval**
```
For a constant energy (NVE) molecular dynamics simulation in VASP, the key INCAR parameters are set as follows:
1.  **IBRION**: Must be set to **0** for molecular dynamics runs.
2.  **SMASS**: To simulate a microcanonical ensemble (NVE ensemble), set **SMASS = -3**. This conserves the total free energy (electronic free energy + Madelung energy + ionic kinetic energy). Alternatively, an NVE ensemble can be sampled using MDALGO = 1 and ANDERSEN_PROB = 0.0.
3.  **POTIM**: This tag sets the time step (in **fs**) for the MD run and must be supplied when IBRION = 0. A common value for ionic relaxation is 0.5 fs, but the MD time step must be chosen appropriately for the system.
4.  **NSW**: This parameter sets the total number of steps for the ionic motion.
5.  **TEBEG**: Sets the starting temperature (in K). If no initial velocities are supplied in the POSCAR file, velocities are set randomly according to a Maxwell-Boltzmann distribution at TEBEG. If initial velocities are supplied, TEBEG is less critical.
6.  **ISIF**: This tag, in combination with MDALGO, determines the ensemble sampled during the MD run by controlling the lattice degrees of freedom.
```

**INCAR**
```
SYSTEM = O2 on SiC(001) NVE MD
PREC = Accurate
ENCUT = 520
EDIFF = 1E-5

# MD Parameters (NVE)
IBRION = 0
NSW = 5000
POTIM = 1.0
SMASS = -3
ISIF = 2

# Electronic Relaxation
ISMEAR = 0
SIGMA = 0.05
ALGO = Fast
LREAL = Auto
```

**POSCAR**
```
Si72 C72 O2
1.0
   9.2270828100000006    0.0000000000000000    0.0000000000000006
  -4.6135399208935413    7.9908881417474742    0.0000000000000006
   0.0000000000000000    0.0000000000000000   40.2825859200000025
Si C Si C O
36 36 36 36 2
direct
   0.2222222222222222    0.1111111111111111    0.4640807644113532 Si
   0.2222222222222222    0.4444444444444445    0.4640807644113532 Si
   0.2222222222222222    0.7777777777777778    0.4640807644113532 Si
   0.5555555555555555    0.1111111111111111    0.4640807644113532 Si
   0.5555555555555555    0.4444444444444445    0.4640807644113532 Si
   0.5555555555555555    0.7777777777777778    0.4640807644113532 Si
   0.8888888888888888    0.1111111111111111    0.4640807644113532 Si
   0.8888888888888888    0.4444444444444445    0.4640807644113532 Si
   0.8888888888888888    0.7777777777777778    0.4640807644113532 Si
   0.1111111111111111    0.2222222222222222    0.3390807644113532 Si
   0.1111111111111110    0.5555555555555555    0.3390807644113532 Si
   0.1111111111111110    0.8888888888888890    0.3390807644113532 Si
   0.4444444444444444    0.2222222222222222    0.3390807644113532 Si
   0.4444444444444444    0.5555555555555555    0.3390807644113532 Si
   0.4444444444444444    0.8888888888888890    0.3390807644113532 Si
   0.7777777777777777    0.2222222222222222    0.3390807644113532 Si
   0.7777777777777777    0.5555555555555555    0.3390807644113532 Si
   0.7777777777777777    0.8888888888888890    0.3390807644113532 Si
   0.0000000000000000    0.0000000000000000    0.4015938644113532 Si
   1.0000000000000000    0.3333333333333333    0.4015938644113532 Si
   1.0000000000000000    0.6666666666666666    0.4015938644113532 Si
   0.3333333333333333    0.0000000000000000    0.4015938644113532 Si
   0.3333333333333333    0.3333333333333333    0.4015938644113532 Si
   0.3333333333333333    0.6666666666666666    0.4015938644113532 Si
   0.6666666666666666    0.0000000000000000    0.4015938644113532 Si
   0.6666666666666666    0.3333333333333333    0.4015938644113532 Si
   0.6666666666666665    0.6666666666666666    0.4015938644113532 Si
   0.0000000000000000    0.0000000000000000    0.2765938644113532 Si
   1.0000000000000000    0.3333333333333333    0.2765938644113532 Si
   1.0000000000000000    0.6666666666666666    0.2765938644113532 Si
   0.3333333333333333    0.0000000000000000    0.2765938644113532 Si
   0.3333333333333333    0.3333333333333333    0.2765938644113532 Si
   0.3333333333333333    0.6666666666666666    0.2765938644113532 Si
   0.6666666666666666    0.0000000000000000    0.2765938644113532 Si
   0.6666666666666666    0.3333333333333333    0.2765938644113532 Si
   0.6666666666666665    0.6666666666666666    0.2765938644113532 Si
   0.2222222222222222    0.1111111111111111    0.4170709169113532 C
   0.2222222222222222    0.4444444444444445    0.4170709169113532 C
   0.2222222222222222    0.7777777777777778    0.4170709169113532 C
   0.5555555555555555    0.1111111111111111    0.4170709169113532 C
   0.5555555555555555    0.4444444444444445    0.4170709169113532 C
   0.5555555555555555    0.7777777777777778    0.4170709169113532 C
   0.8888888888888888    0.1111111111111111    0.4170709169113532 C
   0.8888888888888888    0.4444444444444445    0.4170709169113532 C
   0.8888888888888888    0.7777777777777778    0.4170709169113532 C
   0.1111111111111111    0.2222222222222222    0.2920709169113532 C
   0.1111111111111110    0.5555555555555555    0.2920709169113532 C
   0.1111111111111110    0.8888888888888890    0.2920709169113532 C
   0.4444444444444444    0.2222222222222222    0.2920709169113532 C
   0.4444444444444444    0.5555555555555555    0.2920709169113532 C
   0.4444444444444444    0.8888888888888890    0.2920709169113532 C
   0.7777777777777777    0.2222222222222222    0.2920709169113532 C
   0.7777777777777777    0.5555555555555555    0.2920709169113532 C
   0.7777777777777777    0.8888888888888890    0.2920709169113532 C
   0.0000000000000000    0.0000000000000000    0.3547352819113532 C
   1.0000000000000000    0.3333333333333333    0.3547352819113532 C
   1.0000000000000000    0.6666666666666666    0.3547352819113532 C
   0.3333333333333333    0.0000000000000000    0.3547352819113532 C
   0.3333333333333333    0.3333333333333333    0.3547352819113532 C
   0.3333333333333333    0.6666666666666666    0.3547352819113532 C
   0.6666666666666666    0.0000000000000000    0.3547352819113532 C
   0.6666666666666666    0.3333333333333333    0.3547352819113532 C
   0.6666666666666665    0.6666666666666666    0.3547352819113532 C
   0.0000000000000000    0.0000000000000000    0.4797352819113532 C
   1.0000000000000000    0.3333333333333333    0.4797352819113532 C
   1.0000000000000000    0.6666666666666666    0.4797352819113532 C
   0.3333333333333333    0.0000000000000000    0.4797352819113532 C
   0.3333333333333333    0.3333333333333333    0.4797352819113532 C
   0.3333333333333333    0.6666666666666666    0.4797352819113532 C
   0.6666666666666666    0.0000000000000000    0.4797352819113532 C
   0.6666666666666666    0.3333333333333333    0.4797352819113532 C
   0.6666666666666665    0.6666666666666666    0.4797352819113532 C
   0.2222222222222222    0.1111111111111111    0.7140807644113532 Si
   0.2222222222222222    0.4444444444444445    0.7140807644113532 Si
   0.2222222222222222    0.7777777777777778    0.7140807644113532 Si
   0.5555555555555555    0.1111111111111111    0.7140807644113532 Si
   0.5555555555555555    0.4444444444444445    0.7140807644113532 Si
   0.5555555555555555    0.7777777777777778    0.7140807644113532 Si
   0.8888888888888888    0.1111111111111111    0.7140807644113532 Si
   0.8888888888888888    0.4444444444444445    0.7140807644113532 Si
   0.8888888888888888    0.7777777777777778    0.7140807644113532 Si
   0.1111111111111111    0.2222222222222222    0.5890807644113532 Si
   0.1111111111111110    0.5555555555555555    0.5890807644113532 Si
   0.1111111111111110    0.8888888888888890    0.5890807644113532 Si
   0.4444444444444444    0.2222222222222222    0.5890807644113532 Si
   0.4444444444444444    0.5555555555555555    0.5890807644113532 Si
   0.4444444444444444    0.8888888888888890    0.5890807644113532 Si
   0.7777777777777777    0.2222222222222222    0.5890807644113532 Si
   0.7777777777777777    0.5555555555555555    0.5890807644113532 Si
   0.7777777777777777    0.8888888888888890    0.5890807644113532 Si
   0.0000000000000000    0.0000000000000000    0.6515938644113533 Si
   1.0000000000000000    0.3333333333333333    0.6515938644113533 Si
   1.0000000000000000    0.6666666666666666    0.6515938644113533 Si
   0.3333333333333333    0.0000000000000000    0.6515938644113531 Si
   0.3333333333333333    0.3333333333333333    0.6515938644113531 Si
   0.3333333333333333    0.6666666666666666    0.6515938644113533 Si
   0.6666666666666666    0.0000000000000000    0.6515938644113531 Si
   0.6666666666666666    0.3333333333333333    0.6515938644113531 Si
   0.6666666666666665    0.6666666666666666    0.6515938644113531 Si
   0.0000000000000000    0.0000000000000000    0.5265938644113533 Si
   1.0000000000000000    0.3333333333333333    0.5265938644113533 Si
   1.0000000000000000    0.6666666666666666    0.5265938644113533 Si
   0.3333333333333333    0.0000000000000000    0.5265938644113531 Si
   0.3333333333333333    0.3333333333333333    0.5265938644113533 Si
   0.3333333333333333    0.6666666666666666    0.5265938644113533 Si
   0.6666666666666666    0.0000000000000000    0.5265938644113531 Si
   0.6666666666666666    0.3333333333333333    0.5265938644113531 Si
   0.6666666666666665    0.6666666666666666    0.5265938644113531 Si
   0.2222222222222222    0.1111111111111111    0.6670709169113532 C
   0.2222222222222222    0.4444444444444445    0.6670709169113532 C
   0.2222222222222222    0.7777777777777778    0.6670709169113532 C
   0.5555555555555555    0.1111111111111111    0.6670709169113532 C
   0.5555555555555555    0.4444444444444445    0.6670709169113532 C
   0.5555555555555555    0.7777777777777778    0.6670709169113532 C
   0.8888888888888888    0.1111111111111111    0.6670709169113532 C
   0.8888888888888888    0.4444444444444445    0.6670709169113532 C
   0.8888888888888888    0.7777777777777778    0.6670709169113532 C
   0.1111111111111111    0.2222222222222222    0.5420709169113532 C
   0.1111111111111110    0.5555555555555555    0.5420709169113532 C
   0.1111111111111110    0.8888888888888890    0.5420709169113532 C
   0.4444444444444444    0.2222222222222222    0.5420709169113532 C
   0.4444444444444444    0.5555555555555555    0.5420709169113532 C
   0.4444444444444444    0.8888888888888890    0.5420709169113532 C
   0.7777777777777777    0.2222222222222222    0.5420709169113532 C
   0.7777777777777777    0.5555555555555555    0.5420709169113532 C
   0.7777777777777777    0.8888888888888890    0.5420709169113532 C
   0.0000000000000000    0.0000000000000000    0.6047352819113532 C
   1.0000000000000000    0.3333333333333333    0.6047352819113532 C
   1.0000000000000000    0.6666666666666666    0.6047352819113532 C
   0.3333333333333333    0.0000000000000000    0.6047352819113532 C
   0.3333333333333333    0.3333333333333333    0.6047352819113532 C
   0.3333333333333333    0.6666666666666666    0.6047352819113532 C
   0.6666666666666666    0.0000000000000000    0.6047352819113532 C
   0.6666666666666666    0.3333333333333333    0.6047352819113532 C
   0.6666666666666665    0.6666666666666666    0.6047352819113532 C
   0.0000000000000000    0.0000000000000000    0.7297352819113532 C
   1.0000000000000000    0.3333333333333333    0.7297352819113532 C
   1.0000000000000000    0.6666666666666666    0.7297352819113532 C
   0.3333333333333333    0.0000000000000000    0.7297352819113532 C
   0.3333333333333333    0.3333333333333333    0.7297352819113532 C
   0.3333333333333333    0.6666666666666666    0.7297352819113532 C
   0.6666666666666666    0.0000000000000000    0.7297352819113532 C
   0.6666666666666666    0.3333333333333333    0.7297352819113532 C
   0.6666666666666665    0.6666666666666666    0.7297352819113532 C
   0.7231071662952473    0.5773502222984560    0.9779815096947356 O
   0.8542428702783785    0.5773502222984560    0.9779815096947356 O

   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000  -10.0000000000000000
   0.0000000000000000    0.0000000000000000  -10.0000000000000000
```

Correct structure and unit of velocity, issues: 1. atom species do not fit POTCAR 2. O2 is not hitting C surface atom


**POSCAR (test 2)**
```
SiC_O2_Impact_NVE
1.0
 9.2400000000   0.0000000000   0.0000000000
 0.0000000000   9.2400000000   0.0000000000
 0.0000000000   0.0000000000  25.0400000000
Si C O
9 27 2
Direct
 0.1111111111   0.2222222222   0.0000000000
 0.1111111111   0.5555555556   0.0000000000
 0.1111111111   0.8888888889   0.0000000000
 0.4444444444   0.2222222222   0.0000000000
 0.4444444444   0.5555555556   0.0000000000
 0.4444444444   0.8888888889   0.0000000000
 0.7777777778   0.2222222222   0.0000000000
 0.7777777778   0.5555555556   0.0000000000
 0.7777777778   0.8888888889   0.0000000000
 0.1111111111   0.2222222222   0.3750000000
 0.1111111111   0.5555555556   0.3750000000
 0.1111111111   0.8888888889   0.3750000000
 0.4444444444   0.2222222222   0.3750000000
 0.4444444444   0.5555555556   0.3750000000
 0.4444444444   0.8888888889   0.3750000000
 0.7777777778   0.2222222222   0.3750000000
 0.7777777778   0.5555555556   0.3750000000
 0.7777777778   0.8888888889   0.3750000000
 0.2222222222   0.1111111111   0.5000000000
 0.2222222222   0.4444444444   0.5000000000
 0.2222222222   0.7777777778   0.5000000000
 0.5555555556   0.1111111111   0.5000000000
 0.5555555556   0.4444444444   0.5000000000
 0.5555555556   0.7777777778   0.5000000000
 0.8888888889   0.1111111111   0.5000000000
 0.8888888889   0.4444444444   0.5000000000
 0.8888888889   0.7777777778   0.5000000000
 0.2222222222   0.1111111111   0.8750000000
 0.2222222222   0.4444444444   0.8750000000
 0.2222222222   0.7777777778   0.8750000000
 0.5555555556   0.1111111111   0.8750000000
 0.5555555556   0.4444444444   0.8750000000
 0.5555555556   0.7777777778   0.8750000000
 0.8888888889   0.1111111111   0.8750000000
 0.8888888889   0.4444444444   0.8750000000
 0.8888888889   0.7777777778   0.8750000000
 0.2876984127   0.1111111111   0.2743610224
 0.1567460317   0.1111111111   0.2743610224
Cartesian
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000   0.0000000000
 0.0000000000   0.0000000000 -10.0000000000
 0.0000000000   0.0000000000 -10.0000000000
```

Wrong lattice parameters, wrong structure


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
SYSTEM = SiC-O2 Collision
PREC = Normal
ENCUT = 400
EDIFF = 1E-4
ISMEAR = 0
SIGMA = 0.05
IALGO = 38
LREAL = .FALSE.
IBRION = 0
SMASS = -3
NSW = 1000
POTIM = 1.0
TEBEG = 300
```

**POSCAR**
```
SiC slab with O2 impactor
1.0
     3.0756945247         0.0000000000         0.0000000000
    -1.5378470224         2.6636291600         0.0000000000
     0.0000000000         0.0000000000        30.2119394400
   C   Si   O
   4    4    2
Direct
     0.3333333333         0.6666666667         0.5022765200
     0.6666666667         0.3333333333         0.6689431867
     0.0000000000         0.0000000000         0.5853907000
     0.0000000000         0.0000000000         0.4187240333
     0.3333333333         0.6666666667         0.4395967233
     0.6666666667         0.3333333333         0.6062633900
     0.0000000000         0.0000000000         0.5229125900
     0.0000000000         0.0000000000         0.3562459233
     0.4699631270         0.3333333333         0.9999381571
     0.8633702064         0.3333333333         0.9999381571
Selective dynamics
Direct
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000         0.0000000000
     0.0000000000         0.0000000000       -10.0000000000
     0.0000000000         0.0000000000       -10.0000000000

```

Good structure but without 3x3 supercell, again O2 is aligned with top C atom.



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

