"""Dispersion coefficients (C6) of every atom of a molecule with CamCASP's own procedure, localize.py
(run p2p_responses_allfreq.py first).

localize.py (CamCASP User's Guide, Sections 8.2 and 8.3) works on two files that CamCASP wrote for the
eleven frequencies, the distributed polarizabilities (.pol) and the point-to-point responses (.p2p):
  1. Orient moves the polarizabilities onto the atoms (localization);
  2. Pfit refines the atomic polarizabilities against the responses, one frequency at a time;
  3. Casimir integrates them over imaginary frequency,
     C6_ab = (3/pi) integral_0^inf alpha_a(iw) alpha_b(iw) dw.
Options used here: --limit 3 --isotropic --weight 0, that is isotropic polarizabilities of rank 1 to 3 on
every atom, hydrogens included, refined by plain least squares (no penalty functions). Every atom is its
own type, so each molecule is fitted alone and each atom gets its own values. dispersion_types.py, which
gives the dispersion coefficients of this work, fits the same model with atom types shared between molecules.

Needs CamCASP 6.1 with $CAMCASP set, and Orient with $ORIENT set to its executable (or `orient` on the
PATH); see README. Run on Linux.
Env: environment.yml.  Run: python dispersion_localize.py [molecule ...]   (default: every molecule whose
                                  all-frequency files are in p2p/; half a minute for formamide)
Writes dispersion_localize/<molecule>/: <molecule>_c6.csv (C6 of every atom pair, au) and the two files it
comes from, <molecule>.clt (CamCASP's input) and <molecule>_ref_wt0_L3iso_casimir.out (Casimir's output).
"""
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import p2p_responses as base   # camcasp_env, CAMCASP, HERE

HERE = base.HERE
P2P = HERE / "p2p"
OUT = HERE / "dispersion_localize"
OPTIONS = ["--limit", "3", "--isotropic", "--weight", "0"]   # isotropic, ranks 1 to 3, no penalties
ORIENT = os.environ.get("ORIENT")                            # the Orient executable localize.py calls


def own_types(clt):
    """The CamCASP input with every atom as its own type (`Type <element>` -> `Type <site name>`);
    atoms of one type would share their polarizabilities."""
    return re.sub(r"^(\S+)(\s+\d+\.\d+(?:\s+-?\d+\.\d+){3}\s+Type\s+)\S+", r"\1\2\1", clt, flags=re.M)


def camcasp_files(name):
    """What p2p_responses_allfreq.py kept for localize.py: two .pol files and the .p2p of all frequencies."""
    return [*(P2P / name).glob("*_NL4_fmt?.pol"), *(P2P / name).glob("*_lim*_f*.p2p")]


def localize(name, camcasp, env):
    """Run CamCASP's `cluster` setup and localize.py; return the folder with the Casimir output."""
    run_dir = HERE / "camcasp_work" / f"localize_{name}"
    shutil.rmtree(run_dir, ignore_errors=True)
    (run_dir / "scratch").mkdir(parents=True)
    inputs = camcasp_files(name)
    if len(inputs) != 3:
        raise RuntimeError(f"{name}: p2p/{name}/ lacks the .pol and .p2p files of all frequencies; "
                           f"run p2p_responses_allfreq.py {name} first")
    clt = run_dir / f"{name}.clt"
    clt.write_text(own_types((P2P / name / f"{name}.clt").read_text()))
    # setup only (no SCF): `cluster` writes the Orient, Process and site files localize.py starts from
    with open(run_dir / "setup.log", "w") as log:
        subprocess.run([sys.executable, camcasp / "bin/runcamcasp.py", name, "--clt", clt,
                        "-d", run_dir / name, "--setup", "--scfcode", "psi4"],
                       cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (run_dir / name / "OUT").mkdir(exist_ok=True)
    for f in inputs:
        os.symlink(f, run_dir / name / "OUT" / f.name)
    with open(run_dir / "localize.log", "w") as log:
        subprocess.run([sys.executable, camcasp / "bin/localize.py", name, *OPTIONS],
                       cwd=run_dir / name, env=env, stdout=log, stderr=subprocess.STDOUT)
    casimir = list((run_dir / name).glob(f"{name}_*_casimir.out"))
    if len(casimir) != 1 or "Dispersion coefficients for" not in casimir[0].read_text():
        raise RuntimeError(f"{name}: localize.py gave no dispersion coefficients; see {run_dir}/localize.log")
    return run_dir


def read_c6(casimir_out, sites):
    """C6 (au) of every atom pair from a Casimir output: the first number of the isotropic line
    (`00 00 0`) of each pair of sites."""
    text = Path(casimir_out).read_text()
    text = text[text.index("Dispersion coefficients for"):]
    c6 = {}
    for a, b, terms in re.findall(r"^\s+(\S+)\s+(\S+)\s+C6.*?\n(.*?)^\s+End", text, re.S | re.M):
        c6[a, b] = c6[b, a] = float(re.search(r"^\s+00\s+00\s+0\s+(\S+)", terms, re.M).group(1))
    return [[c6[a, b] for b in sites] for a in sites]


def main():
    # Casimir truncates a long path to its data files, so CamCASP is reached through a short link;
    # localize.py looks for a program named `orient` on the PATH
    tmp = Path(tempfile.mkdtemp(prefix="cc", dir="/tmp"))
    link = tmp / "camcasp"
    os.symlink(base.CAMCASP, link)
    if ORIENT:
        os.symlink(ORIENT, tmp / "orient")
    OUT.mkdir(exist_ok=True)
    try:
        for name in sys.argv[1:] or sorted(p.name for p in P2P.glob("*") if len(camcasp_files(p.name)) == 3):
            env = base.camcasp_env(HERE / "camcasp_work" / f"localize_{name}" / "scratch")
            env.update(CAMCASP=str(link), PATH=f"{tmp}:{link / 'bin'}:{env['PATH']}")
            if shutil.which("orient", path=env["PATH"]) is None:
                sys.exit("Orient not found: set ORIENT to its executable (see README)")
            run_dir = localize(name, link, env)
            keep = OUT / name
            keep.mkdir(exist_ok=True)
            casimir = next((run_dir / name).glob(f"{name}_*_casimir.out"))
            shutil.copy(casimir, keep)
            shutil.copy(run_dir / f"{name}.clt", keep)
            sites = re.findall(r"^(\S+)\s+\d+\.\d+(?:\s+-?\d+\.\d+){3}\s+Type",
                               (keep / f"{name}.clt").read_text(), re.M)
            c6 = read_c6(casimir, sites)
            with open(keep / f"{name}_c6.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["C6_au"] + sites)
                w.writerows([a] + row for a, row in zip(sites, c6))
            shutil.rmtree(run_dir)
            n = len(sites)
            negative = sum(c6[i][j] < 0 for i in range(n) for j in range(i + 1))
            print(f"{name:20s} -> dispersion_localize/{name}/  ({n} atoms, molecular C6 "
                  f"{sum(map(sum, c6)):.1f} au, {negative} of {n * (n + 1) // 2} atom pairs negative)")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
