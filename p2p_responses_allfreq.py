#!/usr/bin/env python
"""Minimal variant of p2p_responses.py that RETAINS the full frequency response.

The only difference from p2p_responses.py is the retention step: instead of
keeping the static _000.p2p and `shutil.rmtree`-ing the rest, this keeps the
whole per-frequency response (all _0NN.p2p, the combined _f*.p2p, and every
distributed .pol CamCASP wrote) under p2p/<name>/. The level of theory, the .clt
template, the CamCASP invocation, and the GRAC handling are the original's --
imported verbatim from p2p_responses, nothing re-implemented.

So this is the same production p2p calculation (PBE0 / d-aug-cc-pVTZ / ALDA+CHF /
GRAC / 2000-point grid), just without throwing the dispersion (imaginary-freq)
data away.

Run:  python p2p_responses_allfreq.py [molecule ...]   (default: all 23 in geometries/)
"""
import shutil
import sys
from pathlib import Path

import p2p_responses as base   # reuse write_clt / camcasp_env / run_camcasp / split_static / CLT / env

HERE = base.HERE
ALL23 = sorted(p.stem for p in (HERE / "geometries").glob("*.pdb"))


def main():
    out = HERE / "p2p"
    out.mkdir(exist_ok=True)
    names = sys.argv[1:] or ALL23
    print(f"molecules ({len(names)}): {' '.join(names)}")
    for name in names:
        run_dir = HERE / "camcasp_work" / name
        shutil.rmtree(run_dir, ignore_errors=True)
        (run_dir / "scratch").mkdir(parents=True)
        env = base.camcasp_env(run_dir / "scratch")

        # identical calculation to p2p_responses.py:
        combined = base.run_camcasp(name, run_dir, env)      # *_lim*_f<n>.p2p (static + imaginary)
        static = base.split_static(name, combined, env)      # splits into _000.._0NN.p2p

        # --- RETENTION (the one change): copy the full frequency response out, then clean ---
        keep = out / name
        keep.mkdir(parents=True, exist_ok=True)
        src = combined.parent                                # <run_dir>/<name>/OUT
        for pattern in ("*.p2p", "*.pol"):                   # all freqs + distributed polarizabilities
            for f in src.glob(pattern):
                shutil.copy(f, keep)
        shutil.copy(run_dir / f"{name}.clt", keep)
        a_out = src / f"{name}_A.out"
        if a_out.exists():
            shutil.copy(a_out, keep)
        shutil.copy(static, out)                             # flat _000 too, for the existing fitter

        shutil.rmtree(run_dir)                               # safe: everything is now under p2p/<name>/
        n_p2p = len(list(keep.glob("*.p2p")))
        n_pol = len(list(keep.glob("*.pol")))
        print(f"{name:16s} -> p2p/{name}/  ({n_p2p} p2p + {n_pol} pol retained)")


if __name__ == "__main__":
    main()
