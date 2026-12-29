"""Production polarizabilities for the 23 X23 molecules: one set of atom types, built family by family
(McDaniel and Schmidt 2013). The molecules are split into five chemical families (FAMILIES) and typed one
family at a time, in the order of family_order. The types of the families done so far form a library whose
values stay fixed. For each family:
  1. every heavy atom is its own type, and each molecule is fitted alone: its best possible error
  2. around that fit, a quadratic model of each molecule's error ranks trial changes cheaply
  3. a group of symmetry-equivalent atoms may take a library type of its element; kept if the molecule's
     error rises less than LAMBDA (10%)
  4. the atoms left combine in pairs of types of the same element, by the same 10% rule, the atoms of
     step 3 held at their library values
The search fits with exact gradients (polarizabilities_jax.py). The final values are then fitted on the
types found by polarizabilities.fit, as for every scheme in polarizabilities.py, from four starts (final_fit).

Env: environment.yml.  Run: python family.py   (search ~1.5 h on 24 cores, then the final fit)
"""
import itertools
import os
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import networkx as nx
import numpy as np

import polarizabilities as P            # the fit, the 10% rule and the helpers of the paper's schemes
import polarizabilities_jax as J        # the same fit with exact gradients, fast enough for the search

FAMILIES = {
    "HC": ["benzene", "naphthalene", "anthracene", "adamantane"],
    "Acids": ["acetic_acid", "oxalic_acid_alpha", "oxalic_acid_beta", "succinic_acid", "14-cyclohexanedione"],
    "Amides": ["formamide", "urea", "ethyl_carbamate", "cytosine", "uracil"],
    "Het": ["imidazole", "pyrazole", "pyrazine", "triazine"],
    "Rest": ["ammonia", "carbon_dioxide", "cyanamide", "hexamine", "trioxane"],
}
PROCESSES = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))   # molecules fitted in parallel
Candidate = namedtuple("Candidate", "predicted key label atom_types inherited_types names start")   # one trial change
ZERO = 0.01          # bohr^3: a value below this may be stuck at zero, which a fit over ln alpha cannot leave


def family_order(families):
    """The family whose molecules are least alike goes first; then, each time, the family least like the
    molecules explored so far. Distance between two molecules: 1 - Tanimoto similarity of their Morgan
    fingerprints (radius 2, 2048 bits), averaged over all pairs: within the family for the first one, then
    between the family's molecules and those already explored."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from typed_pdb import MOLECULES as SMILES
    fp = {m: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(SMILES[m]), 2, 2048)
          for mols in families.values() for m in mols}
    dist = lambda a, b: 1 - DataStructs.TanimotoSimilarity(fp[a], fp[b])
    within = {f: np.mean([dist(a, b) for a, b in itertools.combinations(mols, 2)]) for f, mols in families.items()}
    order = [max(within, key=within.get)]
    while len(order) < len(families):
        explored = [m for f in order for m in families[f]]
        far = {f: np.mean([dist(m, e) for m in mols for e in explored])
               for f, mols in families.items() if f not in order}
        order.append(max(far, key=far.get))
    return order


def symmetry_groups(labels, elements, xyz):
    """Groups of heavy atoms the bond graph cannot tell apart. Bonded = closer than 1.2x the summed covalent radii."""
    r = np.array([P.COVALENT_RADII[e] for e in elements]) * P.ANG_TO_BOHR
    bonded = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) < 1.2 * (r[:, None] + r)
    g = nx.Graph()
    g.add_nodes_from((i, {"element": e}) for i, e in enumerate(elements))
    g.add_edges_from((int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(bonded, 1))))
    orbit = {i: {i} for i in g}                      # atom -> the atoms some symmetry maps it onto
    same = nx.algorithms.isomorphism.GraphMatcher(g, g, node_match=lambda a, b: a["element"] == b["element"])
    for iso in same.isomorphisms_iter():
        for i, j in iso.items():
            orbit[i].add(j)
    return sorted({tuple(sorted(labels[j] for j in orbit[i])) for i, e in enumerate(elements) if e != "H"})


def predict_frozen(atom_types, frozen_alpha, names, model):
    """Summed ln RMS of `names` from the quadratic models, with the atoms in `frozen_alpha` (atom -> alpha)
    kept at those values, and the best alpha per atom type. The minimum of a sum of quadratics is one
    linear solve."""
    names = sorted(names)
    keys = sorted({t for (m, _), t in atom_types.items() if m in names})
    a, b, parts = np.zeros((len(keys), len(keys))), np.zeros(len(keys)), {}
    for m in names:
        labels, x0, _, hess = model[m]
        free = np.array([[atom_types.get((m, lab)) == t for t in keys] for lab in labels],
                        dtype=float).reshape(len(labels), len(keys))
        frozen = np.array([np.log(frozen_alpha.get((m, lab), 1.0)) for lab in labels])   # 0 for free atoms
        a += free.T @ hess @ free
        b += free.T @ hess @ (x0 - frozen)
        parts[m] = (free, frozen)
    y = np.linalg.solve(a, b) if keys else np.zeros(0)
    total = 0.0
    for m in names:
        _, x0, f0, hess = model[m]
        d = parts[m][0] @ y + parts[m][1] - x0       # each atom's ln alpha minus its own best
        total += f0 + d @ hess @ d / 2
    return total, dict(zip(keys, np.exp(y)))


def current_value(t, current, merged, default):
    """Atom type t's last fitted alpha (`current`), else the mean of the two it was combined from (`merged`),
    else `default`."""
    if t in current:
        return current[t]
    if t in merged and all(p in current for p in merged[t]):
        return np.mean([current[p] for p in merged[t]])
    return default


def lift_zeros(fit, start, loss, alpha):
    """A fit can leave an atom type stuck at zero: below ZERO at the end although above it at the `start`. Refit
    once, by `fit` (start -> (ln RMS, alpha)), from `alpha` with those atom types at their element's START, and
    keep the lower summed ln RMS. Returns (ln RMS, alpha)."""
    low = sorted(t for t, a in alpha.items() if a < ZERO < start[t])
    if not low:
        return loss, alpha
    try:
        again, a = fit({t: P.START[t[0]] if t in low else v for t, v in alpha.items()})
    except AssertionError as e:
        print(f"  {len(low)} atom types near zero; refit from START failed: {e}", flush=True)
        return loss, alpha
    lower = sum(again.values()) < sum(loss.values())
    print(f"  {len(low)} atom types near zero; refit from START: summed ln RMS {sum(loss.values()):.8f} -> "
          f"{sum(again.values()):.8f}, {'refit kept' if lower else 'fit kept'}", flush=True)
    return (again, a) if lower else (loss, alpha)


def fit_or_restart(atom_types, names, data, start, frozen_alpha, current, merged):
    """Fit `names`. A predicted start can be absurd (1e61 A^3 for one 1,4-cyclohexanedione merge: an atom at
    zero makes its molecule's quadratic model meaningless), so a start outside 0.1-40 A^3 is replaced by the
    current value (`current`: atom type -> last fitted alpha; `merged`: atom type -> the two it was combined
    from) if that is inside, else by START. If the fit fails, restart once from the current values, then fall
    back to polarizabilities_jax's fallbacks. Last, lift_zeros."""
    sensible = lambda a: 0.1 <= a * P.BOHR3_TO_A3 <= 40
    out = [t for t, a in start.items() if not sensible(a)]
    if out:
        print(f"  start outside 0.1-40 A^3 for {len(out)} atom types; replaced by current values or START", flush=True)
    start = dict(start)
    for t in out:
        value = current_value(t, current, merged, P.START[t[0]])
        start[t] = value if sensible(value) else P.START[t[0]]
    try:
        loss, alpha = J.fit(atom_types, names, data, start, frozen=frozen_alpha, fallbacks=False)
    except AssertionError as e:
        again = {t: current_value(t, current, merged, start[t])
                 for t in sorted({t for (m, _), t in atom_types.items() if m in names})}
        print(f"fit: {e}; restarting from current values", flush=True)
        try:
            loss, alpha = J.fit(atom_types, names, data, again, frozen=frozen_alpha, fallbacks=False)
        except AssertionError as e2:
            print(f"  restart failed: {e2}; trying fallbacks from the original start", flush=True)
            loss, alpha = J.fit(atom_types, names, data, start, frozen=frozen_alpha)
    loss, alpha = lift_zeros(lambda s: J.fit(atom_types, names, data, s, frozen=frozen_alpha, fallbacks=False),
                             start, loss, alpha)
    current.update(alpha)
    return loss, alpha


def first_accepted(candidates, tried, now, model, data, library, current, merged, words):
    """Refit the candidates from the smallest predicted rise up; return the first that raises no molecule's
    error by LAMBDA, as (candidate, ln RMS, alpha), or None. A candidate predicted to rise more than 1.5 LAMBDA
    is skipped, unless one of its molecules has an atom near zero in its own fit (step 1): its quadratic model,
    and so the prediction, then means nothing. `words`: what to print if accepted, if not."""
    limit = np.log1p(P.LAMBDA)                       # LAMBDA as a rise in ln RMS
    for c in sorted(candidates, key=lambda c: c.predicted):
        if c.predicted > 1.5 * limit and min(model[m][1].min() for m in c.names) >= np.log(ZERO):
            continue                                 # predictions are good to about limit / 2
        tried.add(c.key)
        frozen_alpha = {atom: library[t] for atom, t in c.inherited_types.items()}
        loss, alpha = fit_or_restart(c.atom_types, c.names, data, c.start, frozen_alpha, current, merged)
        rise = max(loss[m] - now[m] for m in c.names)
        print(f"{words[0] if rise < limit else words[1]}  error {100 * np.expm1(rise):+6.2f}%  {c.label}", flush=True)
        if rise < limit:
            return c, loss, alpha
    return None


def inherit_atom_types(atom_types, alpha, now, model, data, library, current, merged):
    """Step 3, molecule by molecule (library values do not move, so molecules are independent).
    Returns (atom types of the free atoms, their alphas, atom -> inherited library type, {molecule: ln RMS})."""
    inherited_types = {}
    for m in sorted(data):
        labels, elements, xyz, *_ = data[m]
        element, groups, tried = dict(zip(labels, elements)), symmetry_groups(labels, elements, xyz), set()
        while True:
            frozen_alpha = {atom: library[t] for atom, t in inherited_types.items()}
            before, _ = predict_frozen(atom_types, frozen_alpha, [m], model)
            candidates = []
            for group in groups:
                for t in sorted(t for t in library if t.split(":")[0] == element[group[0]]):
                    if (m, group[0]) in inherited_types or (group, t) in tried:
                        continue
                    free = {atom: u for atom, u in atom_types.items() if not (atom[0] == m and atom[1] in group)}
                    inherited = {**inherited_types, **{(m, lab): t for lab in group}}
                    after, start = predict_frozen(free, {atom: library[u] for atom, u in inherited.items()}, [m], model)
                    candidates.append(Candidate(after - before, (group, t), f"{m} {', '.join(group)}  ->  {t}",
                                                free, inherited, [m], start))
            accepted = first_accepted(candidates, tried, now, model, data, library, current, merged,
                                      ("inherited ", "not taken "))
            if accepted is None:
                break
            c, loss, a = accepted
            atom_types, inherited_types = c.atom_types, c.inherited_types
            now.update(loss)
            alpha = {t: v for t, v in alpha.items() if t in atom_types.values()} | a
    return atom_types, alpha, inherited_types, now


def combine_atom_types(atom_types, alpha, now, model, data, inherited_types, library, current, merged):
    """Step 4: pairs of types of the same element combine while one passes the 10% rule, the inherited
    atoms kept at their library values. Returns (atom types of the free atoms, their alphas, {molecule: ln RMS})."""
    frozen_alpha, tried = {atom: library[t] for atom, t in inherited_types.items()}, set()
    while True:
        candidates = []
        for t1, t2 in itertools.combinations(sorted(set(atom_types.values())), 2):
            if t1.split(":")[0] != t2.split(":")[0] or (t1, t2) in tried:
                continue
            combined, new = P.combine(atom_types, t1, t2)
            merged[new] = (t1, t2)
            gaining = {m for (m, _), t in atom_types.items() if t in (t1, t2)}
            names = P.linked(combined, gaining)
            after, start = predict_frozen(combined, frozen_alpha, names, model)
            before, _ = predict_frozen(atom_types, frozen_alpha, names, model)
            candidates.append(Candidate((after - before) / len(gaining), (t1, t2), new,
                                        combined, inherited_types, names, start))
        accepted = first_accepted(candidates, tried, now, model, data, library, current, merged,
                                  ("combined  ", "kept apart"))
        if accepted is None:
            return atom_types, alpha, now
        c, loss, a = accepted
        atom_types = c.atom_types
        now.update(loss)
        alpha = {t: v for t, v in alpha.items() if t in atom_types.values()} | a


def family_atom_types(data, library):
    """Steps 1-4 for one family (`data`), given the library ({atom type: alpha}).
    Returns (atom types of the free atoms, their alphas, atom -> inherited library type)."""
    current, merged = {}, {}                         # for fit_or_restart: this family's trial fits only
    atom_types, alpha, now = P.one_type_per_atom(data), {}, {}
    for m in data:                                   # step 1
        loss, a = J.fit(atom_types, [m], data, {t: P.START[t[0]] for t in atom_types.values()})
        alpha.update(a)
        now.update(loss)
    model = {m: J.curvature(m, {lab: alpha[t] for (mm, lab), t in atom_types.items() if mm == m}, data)
             for m in data}                          # step 2
    atom_types, alpha, inherited_types, now = inherit_atom_types(atom_types, alpha, now, model, data, library,
                                                                 current, merged)
    print(f"\n{len(inherited_types)} atoms inherited a library atom type\n", flush=True)
    atom_types, alpha, now = combine_atom_types(atom_types, alpha, now, model, data, inherited_types, library,
                                                current, merged)
    return atom_types, alpha, inherited_types


def library_atom_types(data, order):
    """The families in `order`, each typed with the library of those before it.
    Returns (atom -> atom type, the library: atom type -> alpha at the end of the search)."""
    J.start_pool(PROCESSES, data)
    library, atom_types = {}, {}                     # atom type -> alpha; atom -> atom type
    for family in order:
        print(f"\n=== {family}: {', '.join(FAMILIES[family])}; library has {len(library)} atom types ===", flush=True)
        free, alpha, inherited_types = family_atom_types({m: data[m] for m in FAMILIES[family]}, library)
        library.update(alpha)
        atom_types.update(free | inherited_types)
    J.stop_pool()
    return atom_types, library


def _fit_types_from(job):
    """polarizabilities.fit_types from one start, in a process of its own; None if a fit fails."""
    p2p, here, atom_types, start = job
    P.P2P, P.HERE = Path(p2p), Path(here)
    try:
        return P.fit_types(atom_types, P.load(sorted({m for m, _ in atom_types})), start)
    except AssertionError as e:
        print(f"final fit: {e}", flush=True)
        return None


def final_fit(atom_types, library):
    """The final values: polarizabilities.fit_types on the atom types found, from four starts at once (one process
    each): the search's own values (`library`); those with every value below ZERO lifted to 1 bohr^3; half of
    them, lifted alike; START. From START alone a value can stay at zero (ethyl carbamate C02). Each group of
    linked molecules keeps its lowest summed ln RMS. Returns ({atom type: alpha}, {molecule: ln RMS})."""
    starts = {"search": library,
              "lift": {t: a if a > ZERO else 1.0 for t, a in library.items()},
              "half": {t: a / 2 if a > ZERO else 1.0 for t, a in library.items()},
              "START": {t: P.START[t[0]] for t in library}}
    with ProcessPoolExecutor(len(starts), mp_context=get_context("spawn")) as pool:
        fits = dict(zip(starts, pool.map(_fit_types_from, [(str(P.P2P), str(P.HERE), atom_types, s)
                                                            for s in starts.values()])))
    fits = {which: f for which, f in fits.items() if f is not None}
    alpha, now, left = {}, {}, {m for m, _ in atom_types}
    while left:
        names = P.linked(atom_types, {left.pop()})
        left -= set(names)
        which = min(fits, key=lambda w: sum(fits[w][1][m] for m in names))
        print(f"final fit, {len(names)} molecules from {names[0]}: summed ln RMS "
              f"{', '.join(f'{w} {sum(f[1][m] for m in names):.8f}' for w, f in fits.items())}; kept {which}", flush=True)
        alpha.update({t: fits[which][0][t] for (m, _), t in atom_types.items() if m in names})
        now.update({m: fits[which][1][m] for m in names})
    return alpha, now


def test(order, atom_types):
    """The order and the number of atom types are those of the production run."""
    assert order == ["Rest", "Het", "Acids", "HC", "Amides"], order
    assert len(set(atom_types.values())) == 15, f"{len(set(atom_types.values()))} atom types, not 15"


def main():
    order = family_order(FAMILIES)
    data = P.load([m for f in order for m in FAMILIES[f]])
    atom_types, library = library_atom_types(data, order)
    alpha, now = final_fit(atom_types, library)      # final values: the paper's own fit on the atom types found
    print(f"\n{len(alpha)} polarizable atom types (family)")
    for t, a in sorted(alpha.items()):
        print(f"  {a:8.4f} bohr^3  {a * P.BOHR3_TO_A3:.4f} A^3   {t}")
    for m in data:
        print(f"  {m:20s} RMS {np.exp(now[m]):.4e}")
    P.write2csv(atom_types, alpha, "polarizabilities_x23.csv")
    test(order, atom_types)


if __name__ == "__main__":
    main()
