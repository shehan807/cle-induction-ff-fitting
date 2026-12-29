"""Production polarizabilities for the 23 X23 molecules: one set of atom types, found by the progressive,
family-based greedy search of Algorithm S1 (SI Section S2). The molecules are split into five chemical
families (FAMILIES), explored one at a time in the order of family_order. The atom types of the families
explored so far form the library; their polarizabilities stay fixed until the final fit. For each family:
  1. every heavy atom is a new type of its own, and each molecule is fitted alone
  2. around that fit, a quadratic model of each molecule's ln RMSE (Equation S5) estimates the rise of
     a trial change without a refit
  3. atoms are assigned a library type of their element, symmetry-equivalent atoms together
  4. the remaining new types are merged in pairs of the same element
  A change of step 3 or 4 is kept only if, upon refitting, no molecule's RMSE rises by more than
  LAMBDA (10%; Equation S4) over its RMSE just before the change. The changes are tried in order of
  their estimated rise.
The new types left then join the library. The search fits with exact gradients (polarizabilities_jax.py).
The final values come from polarizabilities.fit_types on the atom types found, from four starts (final_fit).

Atom types are named "<element>: <its atoms>", e.g. "N: cyanamide N01, cyanamide N02"; element() reads it.

Line numbers "S1 line n" refer to Algorithm S1.

Env: environment.yml.  Run: python family.py   (search ~1.5 h on 24 cores, then the final fit)
"""
import itertools
import os
from collections import namedtuple
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import networkx as nx
import numpy as np

import polarizabilities as P            # the model, the fit, and the final fit of the atom types found
import polarizabilities_jax as J        # the same fit with exact gradients, fast enough for the search

FAMILIES = {
    "HC": ["benzene", "naphthalene", "anthracene", "adamantane"],
    "Acids": ["acetic_acid", "oxalic_acid_alpha", "oxalic_acid_beta", "succinic_acid", "14-cyclohexanedione"],
    "Amides": ["formamide", "urea", "ethyl_carbamate", "cytosine", "uracil"],
    "Het": ["imidazole", "pyrazole", "pyrazine", "triazine"],
    "Rest": ["ammonia", "carbon_dioxide", "cyanamide", "hexamine", "trioxane"],
}
LAMBDA = 0.10        # a change is kept only if no molecule's RMSE rises by more than 10% (Equation S4)
PROCESSES = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))   # molecules fitted in parallel
COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}   # angstrom; Cordero et al. 2008
ZERO = 0.01          # bohr^3: a value below this may be stuck at zero, which a fit over ln alpha cannot leave

# One trial change: an assignment of a library type (step 3) or a merge of two new types (step 4).
#   estimated_rise  of ln RMSE, from the quadratic models; for a merge, divided by the number of
#                   molecules whose atoms change type
#   key             what was tried, so that it is not tried again
#   label           printed after the refit
#   atom_types      atom -> new type, for the atoms not assigned a library type, after the change
#   assigned        atom -> library type, after the change
#   names           the molecules to refit
#   start           alpha per new type at the minimum of the quadratic models: the refit starts there
Change = namedtuple("Change", "estimated_rise key label atom_types assigned names start")


@dataclass
class FamilySearch:
    """What the steps of one family share."""
    data: dict       # molecule -> (labels, elements, xyz, grid, response), the family's molecules only
    library: dict    # library type -> alpha, held fixed
    model: dict      # molecule -> quadratic model: (labels, ln alpha at its own fit, ln RMSE there, H_ij)
    ln_rmse: dict    # molecule -> ln RMSE of the last kept fit: RMSE_before of Equation S4 for the next change
    # for the retries of fit_or_restart only:
    last_fitted: dict = field(default_factory=dict)   # atom type -> alpha of its last trial fit
    merged_from: dict = field(default_factory=dict)   # merged type -> the two types it was made from


def element(atom_type):
    """The element of an atom type: its name up to the colon."""
    return atom_type.split(":")[0]


def can_share_type(type_1, type_2):
    """May the atoms of these two atom types share one type? The one rule of steps 3 and 4: same element."""
    return element(type_1) == element(type_2)


def family_order(families):
    """S1 line 3, worked out once before the search: it needs only the molecules. The family whose
    molecules are least alike goes first; then, each time, the family least like the molecules explored
    so far. Distance between two molecules: 1 - Tanimoto similarity of their Morgan fingerprints
    (radius 2, 2048 bits), averaged over all pairs: within the family for the first one, then between
    the family's molecules and those already explored."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from typed_pdb import MOLECULES as SMILES
    fingerprint = {m: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(SMILES[m]), 2, 2048)
                   for molecules in families.values() for m in molecules}

    def distance(a, b):
        return 1 - DataStructs.TanimotoSimilarity(fingerprint[a], fingerprint[b])

    within = {f: np.mean([distance(a, b) for a, b in itertools.combinations(molecules, 2)])
              for f, molecules in families.items()}
    order = [max(within, key=within.get)]
    while len(order) < len(families):
        explored = [m for f in order for m in families[f]]
        to_explored = {f: np.mean([distance(m, e) for m in molecules for e in explored])
                       for f, molecules in families.items() if f not in order}
        order.append(max(to_explored, key=to_explored.get))
    return order


def symmetry_groups(labels, elements, xyz):
    """Groups of heavy atoms the bond graph cannot tell apart. Bonded = closer than 1.2x the summed covalent radii."""
    r = np.array([COVALENT_RADII[e] for e in elements]) * P.ANG_TO_BOHR
    bonded = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) < 1.2 * (r[:, None] + r)
    g = nx.Graph()
    g.add_nodes_from((i, {"element": e}) for i, e in enumerate(elements))
    g.add_edges_from((int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(bonded, 1))))
    orbit = {i: {i} for i in g}                      # atom -> the atoms some symmetry maps it onto
    same = nx.algorithms.isomorphism.GraphMatcher(g, g, node_match=lambda a, b: a["element"] == b["element"])
    for iso in same.isomorphisms_iter():
        for i, j in iso.items():
            orbit[i].add(j)
    groups = {tuple(sorted(labels[j] for j in orbit[i])) for i, e in enumerate(elements) if e != "H"}
    return sorted(groups)


def estimate(atom_types, fixed_alpha, names, model):
    """Equation S5: the summed ln RMSE of `names` at the minimum of their quadratic models, with the atoms
    in `fixed_alpha` (atom -> alpha) held at those values, and alpha per new type at that minimum. The
    minimum of a sum of quadratics is one linear solve."""
    names = sorted(names)
    keys = sorted({t for (m, _), t in atom_types.items() if m in names})
    # Each atom's ln alpha is  free @ y + fixed:  y holds ln alpha of each new type (keys); a row of `free`
    # is 1 at the atom's new type, all 0 for a fixed atom; `fixed` is the fixed atom's ln alpha, 0 otherwise.
    # Setting the gradient of the summed quadratics to zero gives  lhs @ y = rhs.
    lhs, rhs, parts = np.zeros((len(keys), len(keys))), np.zeros(len(keys)), {}
    for m in names:
        labels, x0, _, hess = model[m]
        free = np.array([[atom_types.get((m, lab)) == t for t in keys] for lab in labels],
                        dtype=float).reshape(len(labels), len(keys))
        fixed = np.array([np.log(fixed_alpha.get((m, lab), 1.0)) for lab in labels])
        lhs += free.T @ hess @ free
        rhs += free.T @ hess @ (x0 - fixed)
        parts[m] = (free, fixed)
    y = np.linalg.solve(lhs, rhs) if keys else np.zeros(0)
    total = 0.0
    for m in names:
        _, x0, f0, hess = model[m]
        free, fixed = parts[m]
        d = free @ y + fixed - x0                    # each atom's ln alpha minus its value in its own fit
        total += f0 + d @ hess @ d / 2
    return total, dict(zip(keys, np.exp(y)))


def merge(atom_types, t1, t2):
    """`atom_types` with t1 and t2 made one type, and its name (element and the atoms in it)."""
    members = sorted(atom for atom, t in atom_types.items() if t in (t1, t2))
    new = element(t1) + ": " + ", ".join(f"{m} {lab}" for m, lab in members)
    return {atom: new if t in (t1, t2) else t for atom, t in atom_types.items()}, new


def current_value(search, t, default):
    """Atom type t's last fitted alpha, else the mean of those of the two it was merged from, else `default`."""
    if t in search.last_fitted:
        return search.last_fitted[t]
    if t in search.merged_from and all(p in search.last_fitted for p in search.merged_from[t]):
        return np.mean([search.last_fitted[p] for p in search.merged_from[t]])
    return default


def lift_zeros(fit, start, loss, alpha):
    """A fit can leave an atom type stuck at zero: below ZERO at the end although above it at the `start`. Refit
    once, by `fit` (start -> (ln RMSE, alpha)), from `alpha` with those atom types at their element's START, and
    keep the lower summed ln RMSE. Returns (ln RMSE, alpha)."""
    low = sorted(t for t, a in alpha.items() if a < ZERO < start[t])
    if not low:
        return loss, alpha
    try:
        again, a = fit({t: P.START[element(t)] if t in low else v for t, v in alpha.items()})
    except AssertionError as e:
        print(f"  {len(low)} atom types near zero; refit from START failed: {e}", flush=True)
        return loss, alpha
    lower = sum(again.values()) < sum(loss.values())
    print(f"  {len(low)} atom types near zero; refit from START: summed ln RMS {sum(loss.values()):.8f} -> "
          f"{sum(again.values()):.8f}, {'refit kept' if lower else 'fit kept'}", flush=True)
    return (again, a) if lower else (loss, alpha)


def fit_or_restart(search, atom_types, names, start, fixed_alpha):
    """Fit `names`. A start from the quadratic models can be absurd (1e61 A^3 for one 1,4-cyclohexanedione
    merge: an atom at zero makes its molecule's quadratic model meaningless), so a start outside 0.1-40 A^3
    is replaced by the current value (current_value) if that is inside, else by START. If the fit fails,
    restart once from the current values, then fall back to polarizabilities_jax's fallbacks. Last,
    lift_zeros."""
    data = search.data
    sensible = lambda a: 0.1 <= a * P.BOHR3_TO_A3 <= 40
    out = [t for t, a in start.items() if not sensible(a)]
    if out:
        print(f"  start outside 0.1-40 A^3 for {len(out)} atom types; replaced by current values or START", flush=True)
    start = dict(start)
    for t in out:
        value = current_value(search, t, P.START[element(t)])
        start[t] = value if sensible(value) else P.START[element(t)]
    try:
        loss, alpha = J.fit(atom_types, names, data, start, frozen=fixed_alpha, fallbacks=False)
    except AssertionError as e:
        again = {t: current_value(search, t, start[t])
                 for t in sorted({t for (m, _), t in atom_types.items() if m in names})}
        print(f"fit: {e}; restarting from current values", flush=True)
        try:
            loss, alpha = J.fit(atom_types, names, data, again, frozen=fixed_alpha, fallbacks=False)
        except AssertionError as e2:
            print(f"  restart failed: {e2}; trying fallbacks from the original start", flush=True)
            loss, alpha = J.fit(atom_types, names, data, start, frozen=fixed_alpha)
    loss, alpha = lift_zeros(lambda s: J.fit(atom_types, names, data, s, frozen=fixed_alpha, fallbacks=False),
                             start, loss, alpha)
    search.last_fitted.update(alpha)
    return loss, alpha


def first_kept_change(search, changes, tried, words):
    """S1 lines 8-9: refit the changes from the smallest estimated rise up and return the first that raises
    no molecule's RMSE by more than LAMBDA (Equation S4), as (change, ln RMSE, alpha), or None.
    A change with an estimated rise above 1.5 ln(1 + LAMBDA) is skipped without a refit, unless one of its
    molecules has an atom near zero in its own fit (step 1): its quadratic model, and so the estimate, then
    means nothing. `tried`: what was refit, updated here. `words`: what to print if kept, if not."""
    limit = np.log1p(LAMBDA)                         # LAMBDA as a rise in ln RMSE
    for c in sorted(changes, key=lambda c: c.estimated_rise):
        lowest_ln_alpha = min(search.model[m][1].min() for m in c.names)   # [1]: ln alpha in its own fit
        estimate_trusted = lowest_ln_alpha >= np.log(ZERO)
        if c.estimated_rise > 1.5 * limit and estimate_trusted:
            continue                                 # estimates are good to about limit / 2
        tried.add(c.key)
        fixed_alpha = {atom: search.library[t] for atom, t in c.assigned.items()}
        loss, alpha = fit_or_restart(search, c.atom_types, c.names, c.start, fixed_alpha)
        rise = max(loss[m] - search.ln_rmse[m] for m in c.names)
        print(f"{words[0] if rise < limit else words[1]}  error {100 * np.expm1(rise):+6.2f}%  {c.label}", flush=True)
        if rise < limit:
            return c, loss, alpha
    return None


def assign_library_types(search, atom_types, alpha):
    """Step 3 (S1 line 6, first part): atoms take a library type, whose alpha stays fixed. Symmetry-equivalent
    atoms are assigned together. Molecule by molecule: library values do not move, so the molecules are
    independent. Returns (new types of the atoms not assigned, their alphas, atom -> library type)."""
    library, model = search.library, search.model
    assigned = {}
    for m in sorted(search.data):
        labels, elements, xyz, *_ = search.data[m]
        groups, tried = symmetry_groups(labels, elements, xyz), set()
        while True:                                  # S1 line 7: until no change is kept
            fixed_alpha = {atom: library[t] for atom, t in assigned.items()}
            estimated_before, _ = estimate(atom_types, fixed_alpha, [m], model)
            changes = []
            for group in groups:
                if (m, group[0]) in assigned:            # groups are assigned whole
                    continue
                own_type = atom_types[(m, group[0])]
                for t in sorted(library):
                    if not can_share_type(own_type, t) or (group, t) in tried:
                        continue
                    after_types = {atom: u for atom, u in atom_types.items()
                                   if not (atom[0] == m and atom[1] in group)}
                    after_assigned = {**assigned, **{(m, lab): t for lab in group}}
                    after_fixed = {atom: library[u] for atom, u in after_assigned.items()}
                    estimated_after, start = estimate(after_types, after_fixed, [m], model)
                    changes.append(Change(estimated_after - estimated_before, (group, t), f"{m} {', '.join(group)}  ->  {t}",
                                          after_types, after_assigned, [m], start))
            kept = first_kept_change(search, changes, tried, ("assigned  ", "not taken "))
            if kept is None:
                break
            c, loss, a = kept
            atom_types, assigned = c.atom_types, c.assigned
            search.ln_rmse.update(loss)
            alpha = {t: v for t, v in alpha.items() if t in atom_types.values()} | a
    return atom_types, alpha, assigned


def merge_new_types(search, atom_types, alpha, assigned):
    """Step 4 (S1 line 6, second part): pairs of new types merge, the assigned atoms held at their library
    values. The estimated rise of a merge is divided by the number of molecules whose atoms change type.
    Returns (new types, their alphas)."""
    fixed_alpha, tried = {atom: search.library[t] for atom, t in assigned.items()}, set()
    while True:                                      # S1 line 7: until no change is kept
        changes = []
        for t1, t2 in itertools.combinations(sorted(set(atom_types.values())), 2):
            if not can_share_type(t1, t2) or (t1, t2) in tried:
                continue
            merged_types, new = merge(atom_types, t1, t2)
            search.merged_from[new] = (t1, t2)
            changing = {m for (m, _), t in atom_types.items() if t in (t1, t2)}
            names = P.linked(merged_types, changing)     # to refit: these and the molecules sharing a type
            estimated_after, start = estimate(merged_types, fixed_alpha, names, search.model)
            estimated_before, _ = estimate(atom_types, fixed_alpha, names, search.model)
            changes.append(Change((estimated_after - estimated_before) / len(changing), (t1, t2), new,
                                  merged_types, assigned, names, start))
        kept = first_kept_change(search, changes, tried, ("merged    ", "kept apart"))
        if kept is None:
            return atom_types, alpha
        c, loss, a = kept
        atom_types = c.atom_types
        search.ln_rmse.update(loss)
        alpha = {t: v for t, v in alpha.items() if t in atom_types.values()} | a


def family_atom_types(data, library):
    """Steps 1-4 for one family (`data`), given the library ({atom type: alpha}).
    Returns (new types, their alphas, atom -> library type)."""
    atom_types, alpha, ln_rmse = P.one_type_per_atom(data), {}, {}
    for m in data:                                   # S1 line 4: each molecule alone, every heavy atom a new type
        loss, a = J.fit(atom_types, [m], data, {t: P.START[element(t)] for t in atom_types.values()})
        alpha.update(a)
        ln_rmse.update(loss)
    model = {m: J.curvature(m, {lab: alpha[t] for (mm, lab), t in atom_types.items() if mm == m}, data)
             for m in data}                          # S1 line 5: H_ij, the quadratic model of each molecule
    search = FamilySearch(data, library, model, ln_rmse)
    atom_types, alpha, assigned = assign_library_types(search, atom_types, alpha)
    print(f"\n{len(assigned)} atoms assigned a library atom type\n", flush=True)
    atom_types, alpha = merge_new_types(search, atom_types, alpha, assigned)
    return atom_types, alpha, assigned


def library_atom_types(data, order):
    """Algorithm S1 up to line 10: the families in `order`, each typed with the library of those before it.
    Returns (atom -> atom type, the library: atom type -> alpha at the end of the search)."""
    J.start_pool(PROCESSES, data)
    library, atom_types = {}, {}                     # S1 line 1. atom type -> alpha; atom -> atom type
    for family in order:                             # S1 lines 2-3
        print(f"\n=== {family}: {', '.join(FAMILIES[family])}; library has {len(library)} atom types ===", flush=True)
        new_types, alpha, assigned = family_atom_types({m: data[m] for m in FAMILIES[family]}, library)
        library.update(alpha)                        # S1 line 10: the remaining new types join the library
        atom_types.update(new_types | assigned)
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
    """S1 line 11, the final values: polarizabilities.fit_types on the atom types found, from four starts at
    once (one process each): the search's own values (`library`); those with every value below ZERO lifted
    to 1 bohr^3; half of them, lifted alike; START. From START alone a value can stay at zero (ethyl
    carbamate C02). Each group of linked molecules keeps its lowest summed ln RMSE.
    Returns ({atom type: alpha}, {molecule: ln RMSE})."""
    starts = {"search": library,
              "lift": {t: a if a > ZERO else 1.0 for t, a in library.items()},
              "half": {t: a / 2 if a > ZERO else 1.0 for t, a in library.items()},
              "START": {t: P.START[element(t)] for t in library}}
    with ProcessPoolExecutor(len(starts), mp_context=get_context("spawn")) as pool:
        fits = dict(zip(starts, pool.map(_fit_types_from, [(str(P.P2P), str(P.HERE), atom_types, s)
                                                            for s in starts.values()])))
    fits = {which: f for which, f in fits.items() if f is not None}
    alpha, ln_rmse, left = {}, {}, {m for m, _ in atom_types}
    while left:
        names = P.linked(atom_types, {left.pop()})
        left -= set(names)
        which = min(fits, key=lambda w: sum(fits[w][1][m] for m in names))
        print(f"final fit, {len(names)} molecules from {names[0]}: summed ln RMS "
              f"{', '.join(f'{w} {sum(f[1][m] for m in names):.8f}' for w, f in fits.items())}; kept {which}", flush=True)
        alpha.update({t: fits[which][0][t] for (m, _), t in atom_types.items() if m in names})
        ln_rmse.update({m: fits[which][1][m] for m in names})
    return alpha, ln_rmse


def test(order, atom_types):
    """The order and the number of atom types are those of the production run."""
    assert order == ["Rest", "Het", "Acids", "HC", "Amides"], order
    assert len(set(atom_types.values())) == 15, f"{len(set(atom_types.values()))} atom types, not 15"


def main():
    order = family_order(FAMILIES)
    data = P.load([m for f in order for m in FAMILIES[f]])
    atom_types, library = library_atom_types(data, order)
    alpha, ln_rmse = final_fit(atom_types, library)  # final values: the paper's own fit on the atom types found
    print(f"\n{len(alpha)} polarizable atom types (family)")
    for t, a in sorted(alpha.items()):
        print(f"  {a:8.4f} bohr^3  {a * P.BOHR3_TO_A3:.4f} A^3   {t}")
    for m in data:
        print(f"  {m:20s} RMS {np.exp(ln_rmse[m]):.4e}")
    P.write2csv(atom_types, alpha, "polarizabilities_x23.csv")
    test(order, atom_types)


if __name__ == "__main__":
    main()
