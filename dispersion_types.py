"""Fit the dispersion coefficients (C6) of the X23 atom types to the CamCASP responses at imaginary
frequency (run p2p_responses_allfreq.py first, or use the reduced responses in p2p_reduced/).

Every atom carries isotropic point polarizabilities of rank 1 to 3 at each of the eleven frequencies of
the responses (static and ten imaginary). Atoms of one type share them, and all molecules are fitted
together, one frequency at a time. Heavy atoms keep the 15 atom types of family.py
(polarizabilities_x23.csv; numbered as in the SI: C 1-7, N 8-11, O 12-15, each element by falling
polarizability). Hydrogens, which carry nothing in polarizabilities.py, are typed by the element they are
bonded to (H on C, H on N, H on O). Unlike the Drude oscillators of polarizabilities.py, these point
polarizabilities do not polarize each other, so the fit is linear. The fit follows CamCASP's own
procedure (localize.py, see dispersion_localize.py): with every atom as its own type, the two give the
same C6 (to 2 parts in 10^7 for ammonia and formamide).

Equations (McDaniel PhD thesis 2014, Appendix A; Williams and Stone, J. Chem. Phys. 2003, 119, 4620;
molecule m, atoms a, grid points P, Q, frequency w):
  model response  R~_PQ(iw) = sum_a sum_{l=1,2,3} alpha_l^a(iw) P_l(cos g) / (r_Pa r_Qa)^(l+1)          (A.2)
                  g: angle at atom a between P and Q; P_l: Legendre polynomial
  fit error       chi2_m(iw) = sum over P >= Q of (R_PQ - R~_PQ)^2                                      (A.3)
  like atoms      atoms of one type share alpha_l(iw)                                                   (A.10)
  objective       sum over molecules of ln chi2_m, as in polarizabilities.py. It is minimized by
                  repeating a least-squares fit in which molecule m has the weight 1 / chi2_m.
  C6              C6_ab = (3/pi) integral_0^inf alpha_1^a(iw) alpha_1^b(iw) dw   (Casimir-Polder integral)
                  summed over CamCASP's ten frequencies, w = W0 (1 + t) / (1 - t), t: Gauss-Legendre points
The probe charge is -1, as in CamCASP (thesis p. 276), so the stored response has the sign of the model.

The responses of one molecule are 11 files of 2,001,000 values (176 MB). A linear fit needs only the
small matrices A^T A, A^T Y and Y^T Y (A: model columns, one per atom and rank; Y: the 11 responses).
They follow from the triangular factor R of [A | Y], with blocks R = [[Ra, Rz], [0, S]]:
  A^T A = Ra^T Ra,   A^T Y = Ra^T Rz,   Y^T Y = Rz^T Rz + S^T S
`reduce` stores R in p2p_reduced/<molecule>.npz (under 70 kB). The repository holds those of the 22
molecules whose responses are finished (all but anthracene), so the fit runs without CamCASP.

Run: python dispersion_types.py                         (the fit; a second)
     python dispersion_types.py reduce [molecule ...]   (after p2p_responses_allfreq.py; default: every
                                                         folder in p2p/ with all eleven responses)
Writes dispersion_x23.csv (C6 of every pair of types, au), dispersion_x23_polarizabilities.csv (the fitted
polarizabilities) and dispersion_x23/<molecule>.json (the atoms of a molecule and the C6 of its atom pairs).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from drude_fit.inputs import read_geometry
from polarizabilities import read_p2p

HERE = Path(__file__).resolve().parent
P2P = HERE / "p2p"
REDUCED = HERE / "p2p_reduced"
N_FREQ = 11                                  # static + 10 imaginary
W0 = 0.5                                     # CamCASP's frequency grid (au): w = W0 (1 + t) / (1 - t)
T, WT = np.polynomial.legendre.leggauss(N_FREQ - 1)
FREQ = W0 * (1 + T) / (1 - T)                # the ten imaginary frequencies (au)
DW = WT * 2 * W0 / (1 - T) ** 2              # their integration weights
BLOCK = 125_000                              # point pairs per step of the reduction
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def model_columns(grid, atoms, iP, iQ):
    """Model response of unit polarizabilities for the point pairs (iP, iQ): three columns per atom
    (rank 1, 2, 3). Eq. A.2; the sum over components gives the Legendre polynomial P_l(cos g)."""
    A = np.empty((len(iP), 3 * len(atoms)))
    for a, atom in enumerate(atoms):
        d = grid - atom
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        c = np.einsum("ij,ij->i", u[iP], u[iQ])          # cos g
        rr = r[iP] * r[iQ]
        A[:, 3 * a] = c / rr ** 2
        A[:, 3 * a + 1] = (1.5 * c ** 2 - 0.5) / rr ** 3
        A[:, 3 * a + 2] = (2.5 * c ** 3 - 1.5 * c) / rr ** 4
    return A


def reduce(name):
    """Write the triangular factor R of [A | Y] of one molecule to p2p_reduced/<name>.npz."""
    labels, elements, xyz = read_geometry(HERE / "geometries" / f"{name}.pdb")
    grid, _ = read_p2p(P2P / name / f"{name}_000.p2p")
    iP, iQ = np.tril_indices(len(grid))
    Y = np.array([read_p2p(P2P / name / f"{name}_{k:03d}.p2p")[1][iP, iQ] for k in range(N_FREQ)])
    R = None
    for lo in range(0, len(iP), BLOCK):                  # QR of the rows so far, one block at a time
        rows = slice(lo, lo + BLOCK)
        M = np.hstack([model_columns(grid, xyz, iP[rows], iQ[rows]), Y[:, rows].T])
        R = np.linalg.qr(M if R is None else np.vstack([R, M]), mode="r")
    REDUCED.mkdir(exist_ok=True)
    np.savez(REDUCED / f"{name}.npz", R=R, labels=np.array(labels), Z=np.array([Z[e] for e in elements]),
             xyz_bohr=xyz, n_points=len(grid), span=Y.max(1) - Y.min(1), n_pairs=Y.shape[1])
    return R.shape


def heavy_atom_types():
    """(molecule, label) -> atom type of every heavy atom, named by element and SI number (C-1 ... O-15)."""
    with open(HERE / "polarizabilities_x23.csv") as f:
        rows = list(csv.DictReader(f))
    ordered = sorted({(r["atom_type"][0], -round(float(r["alpha_A3"]), 6), r["atom_type"]) for r in rows})
    name = {t: f"{element}-{i + 1}" for i, (element, _, t) in enumerate(ordered)}
    return {(r["molecule"], r["label"]): name[r["atom_type"]] for r in rows}


def load():
    """Per molecule: A^T A, A^T Y, Y^T Y from p2p_reduced/, and the type of every atom."""
    heavy_type = heavy_atom_types()
    data = {}
    for path in sorted(REDUCED.glob("*.npz")):
        name = path.stem
        labels, elements, xyz = read_geometry(HERE / "geometries" / f"{name}.pdb")
        stored = np.load(path)
        assert np.allclose(stored["xyz_bohr"], xyz), f"{name}: p2p_reduced/ and geometries/ differ"
        R, nc = stored["R"], 3 * len(labels)
        Ra, Rz, S = R[:nc, :nc], R[:nc, nc:], R[nc:, nc:]
        heavy = [i for i, e in enumerate(elements) if e != "H"]
        types = []
        for i, (lab, el) in enumerate(zip(labels, elements)):
            if el == "H":                                # typed by the nearest heavy atom
                bonded = heavy[int(np.argmin(np.linalg.norm(xyz[heavy] - xyz[i], axis=1)))]
                types.append(f"H on {elements[bonded]}")
            else:
                types.append(heavy_type[(name, lab)])
        data[name] = dict(labels=labels, elements=elements, xyz=xyz, types=types,
                          AtA=Ra.T @ Ra, AtY=Ra.T @ Rz, YtY=(Rz ** 2).sum(0) + (S ** 2).sum(0),
                          n_pairs=int(stored["n_pairs"]), span=stored["span"])
    return data


def type_order(t):
    """C-1 ... O-15 by number, then the hydrogen types."""
    return (1, 0, t) if t.startswith("H on") else (0, int(t.split("-")[1]), t)


def fit(data):
    """One set of polarizabilities per atom type at each frequency, all molecules together.
    Returns (types, alpha[type, rank, frequency], chi2[molecule][frequency])."""
    types = sorted({t for d in data.values() for t in d["types"]}, key=type_order)
    column = {t: i for i, t in enumerate(types)}
    G, F = {}, {}                                        # A^T A and A^T Y in the columns of the types
    for m, d in data.items():
        P = np.zeros((3 * len(d["types"]), 3 * len(types)))
        for a, t in enumerate(d["types"]):
            P[3 * a:3 * a + 3, 3 * column[t]:3 * column[t] + 3] = np.eye(3)
        G[m], F[m] = P.T @ d["AtA"] @ P, P.T @ d["AtY"]

    def chi2(m, x, k):
        return data[m]["YtY"][k] - 2 * x @ F[m][:, k] + x @ G[m] @ x

    alpha = np.zeros((3 * len(types), N_FREQ))
    for k in range(N_FREQ):
        weight = {m: 1.0 / data[m]["YtY"][k] for m in data}
        for _ in range(40):                              # weights 1 / chi2_m until they stop changing
            x = np.linalg.lstsq(sum(weight[m] * G[m] for m in data),
                                sum(weight[m] * F[m][:, k] for m in data), rcond=None)[0]
            new = {m: 1.0 / chi2(m, x, k) for m in data}
            converged = max(abs(new[m] / weight[m] - 1) for m in data) < 1e-10
            weight = new
            if converged:
                break
        alpha[:, k] = x
    error = {m: np.array([chi2(m, alpha[:, k], k) for k in range(N_FREQ)]) for m in data}
    return types, alpha.reshape(len(types), 3, N_FREQ), error


def c6_pairs(alpha1):
    """C6 (au) of every pair of types from their rank-1 polarizabilities, alpha1[type, frequency]."""
    return (3 / np.pi) * np.einsum("ak,bk,k->ab", alpha1[:, 1:], alpha1[:, 1:], DW)


def write_results(data, types, alpha, c6):
    """dispersion_x23.csv: C6 of every pair of types. dispersion_x23_polarizabilities.csv: the fitted
    polarizabilities. dispersion_x23/<molecule>.json: atomic numbers, positions (bohr), labels and types
    of the atoms of a molecule, and the C6 of every pair of them (each atom has the C6 of its type)."""
    with open(HERE / "dispersion_x23.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["C6_au"] + types)
        w.writerows([t] + [repr(float(v)) for v in row] for t, row in zip(types, c6))
    with open(HERE / "dispersion_x23_polarizabilities.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["atom_type", "rank", "w=0"] + [f"w={x:.6g}i" for x in FREQ])
        w.writerows([t, l + 1] + [repr(float(v)) for v in alpha[i, l]]
                    for i, t in enumerate(types) for l in range(3))
    (HERE / "dispersion_x23").mkdir(exist_ok=True)
    for m, d in data.items():
        index = [types.index(t) for t in d["types"]]
        molecule = dict(numbers=[Z[e] for e in d["elements"]], positions_bohr=d["xyz"].tolist(),
                        labels=d["labels"], types=d["types"], c6_au=c6[np.ix_(index, index)].tolist())
        lines = ",\n".join(f' "{key}": {json.dumps(value)}' for key, value in molecule.items())
        (HERE / "dispersion_x23" / f"{m}.json").write_text("{\n" + lines + "\n}\n")


def main():
    if sys.argv[1:2] == ["reduce"]:
        done = sorted(p.name for p in P2P.glob("*") if (p / f"{p.name}_{N_FREQ - 1:03d}.p2p").exists())
        if not (sys.argv[2:] or done):
            sys.exit("no molecule with all eleven responses in p2p/: run p2p_responses_allfreq.py first")
        for name in sys.argv[2:] or done:
            print(f"{name:20s} -> p2p_reduced/{name}.npz  R {reduce(name)}")
        return
    data = load()
    types, alpha, error = fit(data)
    c6 = c6_pairs(alpha[:, 0])
    print(f"\n{len(types)} atom types, {len(data)} molecules")
    print("  type      C6 of the like pair (au)   static dipole polarizability (bohr^3)")
    for i, t in enumerate(types):
        print(f"  {t:8s} {c6[i, i]:16.2f} {alpha[i, 0, 0]:28.3f}")
    print(f"  negative rank-1 polarizabilities: {int((alpha[:, 0] < 0).sum())}")
    print("  RMS error, percent of the range of the response (mean of the ten imaginary frequencies)")
    for m, d in data.items():
        rms = 100 * np.sqrt(error[m] / d["n_pairs"]) / d["span"]
        print(f"  {m:20s} {rms[1:].mean():.2f}")
    write_results(data, types, alpha, c6)


if __name__ == "__main__":
    main()
