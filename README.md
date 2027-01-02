# Overview

Each script makes one set of parameters of the polarizable force field of the X23 molecules: partial
charges, polarizabilities, and dispersion coefficients. The last two are fitted to CamCASP responses.
The steps in order; each has its own section below:

    micromamba env create -f environment.yml                      # once
    export CAMCASP=/path/to/camcasp                               # see Setup
    micromamba run -n cle-mbis python partial_charges.py          # partial_charges.csv
    micromamba run -n cle-mbis python grac_shifts.py              # grac_shifts.csv
    micromamba run -n cle-mbis python p2p_responses_allfreq.py    # p2p/ (or the cluster job below)
    micromamba run -n cle-mbis python family.py                   # polarizabilities_x23.csv
    micromamba run -n cle-mbis python force_field_xml.py          # force_fields/
    micromamba run -n cle-mbis python dispersion_types.py reduce  # p2p_reduced/
    micromamba run -n cle-mbis python dispersion_types.py         # dispersion_x23.csv, dispersion_x23/

The CamCASP responses are by far the longest step (minutes to days per molecule, see "On a cluster").
The CSV files, `force_fields/`, `p2p_reduced/` and `dispersion_x23/` of this work are in the
repository, so `force_field_xml.py` and `dispersion_types.py` also run on their own.

# Setup

The Python environment (Psi4 included):

    micromamba env create -f environment.yml

CamCASP, for the responses: version 6.1 (https://gitlab.com/anthonyjs/camcasp) with `$CAMCASP` set to
its install; keep that path under 80 characters, since CamCASP truncates longer ones. Its Psi4 reader,
`interfaces/psi4/readfchk.py`, is Python 2: port its `print` statements to Python 3 first.

On macOS use the `CamCASP-6.1-macos` branch. Its binaries are x86_64 (they run under
Rosetta) and take their linear algebra from Apple's Accelerate, whose LU solver gives a
wrong density fit: formamide's response comes out 4% off. Supply the gcc runtime and
relink the binaries against OpenBLAS:

    cd $CAMCASP
    CONDA_SUBDIR=osx-64 micromamba create -y -p /tmp/x86 -c conda-forge libgfortran5 libopenblas=0.3.34
    mkdir runtime_libs
    cp -L /tmp/x86/lib/lib{gfortran.5,gomp.1,quadmath.0,gcc_s.1,gcc_s.1.1,omp,openblas.0}.dylib runtime_libs/
    for b in camcasp cluster process casimir pfit; do
      install_name_tool -change /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate \
          /usr/local/opt/openblas/lib/libopenblas.0.dylib osx/gfortran/$b
      codesign -f -s - osx/gfortran/$b
      ln -s ../osx/gfortran/$b bin/$b
    done
    rm bin/no_psi4

# Partial charges

Partial atomic charges of the 23 X23 molecules by five methods: MBIS, RESP, MPFIT (on GDMA
multipoles), AM1-BCC, and MPFIT_MBIS (MPFIT on MBIS multipoles; used in this work). All but
AM1-BCC use HF/aug-cc-pVDZ on the geometries in `geometries/`; AM1-BCC relaxes the geometry first.

Run:

    micromamba run -n cle-mbis python partial_charges.py

Prints one column of charges per method, writes `partial_charges.csv`, and checks
imidazole's MBIS N00 against the reference value.

Charges are computed on the PDB coordinates directly; the SMILES only set bond orders
and formal charges, so don't swap in a SMILES-generated geometry.

# GRAC shifts

GRAC shift = IP + HOMO (PBE0/aug-cc-pVTZ), from a neutral and a cation SCF on the
same geometries. CamCASP needs it for the PBE0 response that the polarizabilities
are fitted to.

Run:

    micromamba run -n cle-mbis python grac_shifts.py

Prints IP, HOMO and the shift (hartree), writes `grac_shifts.csv`, and checks each
shift against the reference SAPT(DFT) value to 1e-5.

The geometries are the crystal monomers (first dimer, monomer A, of each crystal's
SAPT dimer set), the same ones used for the charges and the CamCASP runs.

# CamCASP responses

The point-to-point (p2p) response of each monomer (PBE0/d-aug-cc-pVTZ, ALDA+CHF kernel,
GRAC shift from `grac_shifts.csv`) on 2000 random grid points: the change in potential at one
point when a charge sits at another. The polarizabilities and the dispersion coefficients are
fitted to these. Needs CamCASP (see Setup).

The static response is enough for the polarizabilities. Run:

    CAMCASP=/path/to/camcasp micromamba run -n cle-mbis python p2p_responses.py

Add molecule names (e.g. `formamide`) to run only those; without names, the four published
molecules. Writes `p2p/<molecule>_000.p2p` (with the CamCASP input and Psi4 log). About 30 min
for all four on a laptop.

The dispersion coefficients need the response at all eleven frequencies (static and ten imaginary).
Run:

    CAMCASP=/path/to/camcasp micromamba run -n cle-mbis python p2p_responses_allfreq.py formamide

It is the same calculation, but what CamCASP wrote for every frequency is kept in `p2p/<molecule>/`
(0.7 GB): one response file per frequency, and the distributed polarizabilities that `localize.py`
starts from. The static file is left in `p2p/` as above. Without names, all 23 molecules.

## On a cluster

`submit_x23_p2p.sbatch` runs `p2p_responses_allfreq.py` as a Slurm array job, one task per molecule,
each with 16 cores, 64 GB and 8 hours (written for PACE Phoenix). In it, change the account (`-A`),
the queue (`-q`) and the three lines that activate an environment with Psi4. Then, in a copy of
this repository on the cluster:

    export CAMCASP=/path/to/camcasp
    mkdir -p slurm_logs
    sbatch submit_x23_p2p.sbatch

17 of the 23 molecules finish within these limits, from 3 minutes (ammonia) to 6.5 hours (uracil).
The six largest need more memory and time; they were rerun one job each, on 8 cores:

| molecule | memory used (GB) | time |
|---|---|---|
| succinic acid | 56 | 6 h 42 min |
| 1,4-cyclohexanedione | 69 | 8 h 24 min |
| naphthalene | 109 | 15 h 33 min |
| hexamine | 170 | 1 d 7 h |
| adamantane | 228 | 1 d 21 h |
| anthracene | 480 requested | not finished after 2 d 5 h |

For these, raise `--mem`, `-t` and `CAMCASP_MEMORY_GB` (4 GB below `--mem`) in the script and pick
the task with `--array`: a molecule's number is its place in the sorted list of `geometries/`,
counted from 0.

# Polarizabilities

Drude polarizabilities fitted to the p2p responses (run `p2p_responses.py` first). Atoms of one
polarizable atom type share a polarizability. `polarizabilities.py` holds the model and the fit; on its
own, `SCHEME` at the top of the script picks fixed types:

- `"sapt2013"` (default): the four monomers, predefined types (one C and one N shared by imidazole
  and pyrazole, acetic acid's two O shared, every other heavy atom its own).
- `"unconstrained"`: all 23 X23 molecules, every heavy atom its own type, each molecule fitted alone.
- `"element"`: all 23 X23 molecules, one type per element (C, N, O).

The fitting equations are in McDaniel's thesis (2014, Appendix A) and in McDaniel and Schmidt,
J. Phys. Chem. A 2013; the docstring of `polarizabilities.py` lists them. Run:

    micromamba run -n cle-mbis python polarizabilities.py

Prints each type's polarizability and the atoms in it, and writes `polarizabilities.csv`.
About a minute for `"sapt2013"`.

## All 23 X23 molecules: `family.py`

The production atom types for the 23 molecules come from the progressive, family-based greedy search
of Algorithm S1 (SI Section S2). The molecules are split into five families (other small molecules,
N-heteroaromatics, acids and ketones, hydrocarbons, amides and ureas). `family_order` orders them from
their SMILES: the family whose molecules are least alike first, then each time the family least like the
molecules already explored (Morgan fingerprints, Tanimoto similarity). The atom types of the families
explored so far form the library, whose values stay fixed. For each family:

1. every heavy atom is a new type of its own, and each molecule is fitted alone;
2. atoms are assigned a library type of their element, symmetry-equivalent atoms together;
3. the remaining new types are merged in pairs of the same element.

A change of step 2 or 3 is kept only if, upon refitting, no molecule's fit error (RMSE over the grid)
rises by more than 10%; the changes are tried in order of their estimated rise. The new types left then
join the library. The search fits with exact gradients (`polarizabilities_jax.py`, the same physics in
JAX); the final values are fitted on the atom types found by `polarizabilities.py`'s own fit. Run:

    micromamba run -n cle-mbis python family.py

Writes `polarizabilities_x23.csv` (15 types for the 146 heavy atoms). It needs the static response
of all 23 molecules in `p2p/`, and about 1.5 hours on 24 cores.

# Dispersion coefficients

C6 coefficients of atom pairs, C6_ab = (3/pi) x the integral over w of alpha_a(iw) alpha_b(iw), from
atomic polarizabilities at imaginary frequency fitted to the all-frequency responses (run
`p2p_responses_allfreq.py` first). Every atom, hydrogens included, carries isotropic polarizabilities
of rank 1 to 3, and atoms of one type share them. Heavy atoms keep the 15 atom types of `family.py`,
numbered as in the SI (C 1-7, N 8-11, O 12-15); hydrogens are typed by the element they are bonded to
(H on C, H on N, H on O). All molecules are fitted together. The equations are in the docstring of
`dispersion_types.py`. Run:

    micromamba run -n cle-mbis python dispersion_types.py

Prints the C6 of each type with itself, and writes

- `dispersion_x23.csv`: the C6 of every pair of types (atomic units);
- `dispersion_x23_polarizabilities.csv`: the fitted polarizabilities of each type;
- `dispersion_x23/<molecule>.json`: for each molecule its atoms (`numbers`, `positions_bohr`, `labels`,
  `types`) and the C6 of every pair of them (`c6_au`).

It takes a second, because it reads `p2p_reduced/`: one small file per molecule with all that a
linear fit needs from its 176 MB of responses. Those of the 22 finished molecules (all but anthracene)
are in the repository. After a new CamCASP run, make them with

    micromamba run -n cle-mbis python dispersion_types.py reduce

## Optional: CamCASP's `localize.py`

The fit above follows CamCASP's own procedure, `localize.py`, which treats one molecule at a time:
Orient moves the polarizabilities onto the atoms, Pfit refines them against the responses, and
Casimir integrates them over frequency. `dispersion_localize.py` runs it with `--limit 3 --isotropic
--weight 0` and every atom as its own type. It needs CamCASP, and Orient, whose repository comes with
compiled programs for Linux (nothing to build; the one ending in `-ng`, no graphics, is enough):

    git clone https://gitlab.com/anthonyjs/orient.git ../orient
    export ORIENT=$PWD/../orient/x86-64/gfortran/exe/orient-5.0.11-ng
    micromamba run -n cle-mbis python dispersion_localize.py formamide

Writes `dispersion_localize/formamide/`: `formamide_c6.csv` (C6 of every atom pair, atomic units) and
the two files it comes from, `formamide.clt` and `formamide_ref_wt0_L3iso_casimir.out`. Half a minute
for formamide, two minutes for adamantane; run on Linux. With every atom as its own type, the fit above
gives the same C6 (to 2 parts in 10^7 for ammonia and formamide). Fitted this way, one molecule at a
time and every atom on its own, 10 of the 22 molecules get a negative C6 for some atom pairs (the
script prints how many); with the atom types none is negative.

# Force field XMLs

OpenMM Drude force fields from the partial charges and the polarizabilities (run
`partial_charges.py` and `family.py` first). Run:

    micromamba run -n cle-mbis python force_field_xml.py

Writes `force_fields/<method>/<molecule>.xml` for all 23 molecules (one force field per charge method;
MPFIT_MBIS is the one used in this work) from the templates in `templates/`; only the charges and
polarizabilities change. A polarizability fitted to (near) zero is raised to 0.001 A^3 and reported.
Check them with:

    micromamba run -n cle-mbis python -m pytest test_force_field_xml.py

# Legacy Fortran fitter

The original Fortran fitter, kept for reference. Run:

    micromamba run -n cle-mbis bash legacy_fortran/run_fortran.sh formamide

Prints one polarizability per heavy atom. Needs gfortran.
