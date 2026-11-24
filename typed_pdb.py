"""Put crystal coordinates onto LigParGen-labeled atoms: the typed PDB for a crystal.

LigParGen names every atom but on its own coordinates; the crystal gives the real
coordinates but no names. This lays the two bond graphs over each other (same molecule,
identical connectivity), reads off which crystal atom is which named atom, and writes the
named atoms carrying the crystal coordinates, plus the label -> crystal-index map. Atoms
that are interchangeable by symmetry take the geometrically closest assignment.

An existing file is never overwritten: the script rebuilds it, checks the rebuild matches,
and stops if it does not. Only missing files are written. Env: environment.yml.

    python typed_pdb.py        # check the existing molecules, write any missing files
"""
import csv
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from openff.toolkit import Molecule

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "SAPT-FF-CLE-dev"        # read-only: the reference maps
XTAL = HERE / "crystal_monomers"             # one molecule per crystal, one xyz per crystal
GEOM = HERE / "geometries"                   # typed PDBs, one per molecule
MAPS = HERE / "atom_maps"                    # label -> crystal atom, one csv per molecule
PICS = HERE / "labeled_structures"           # pictures with the atom labels drawn on, to look at
RADIUS = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}     # covalent radii, Angstrom

LPG = HERE / "ligpargen"                     # LigParGen PDBs: atom names on LigParGen's own coordinates
BOND_FACTOR = 1.2

# crystal -> smiles (bonds and formal charges; the geometry comes from the crystal)
MOLECULES = {
    "14-cyclohexanedione": "O=C1CCC(=O)CC1", "acetic_acid": "CC(=O)O",
    "adamantane": "C1C2CC3CC1CC(C2)C3", "ammonia": "N",
    "anthracene": "c1ccc2cc3ccccc3cc2c1", "benzene": "c1ccccc1",
    "carbon_dioxide": "O=C=O", "cyanamide": "NC#N",
    "cytosine": "Nc1cc[nH]c(=O)n1", "ethyl_carbamate": "CCOC(N)=O",
    "formamide": "NC=O", "hexamine": "C1N2CN3CN1CN(C2)C3",
    "imidazole": "c1cnc[nH]1", "naphthalene": "c1ccc2ccccc2c1",
    "oxalic_acid_alpha": "OC(=O)C(=O)O", "oxalic_acid_beta": "OC(=O)C(=O)O",
    "pyrazine": "c1cnccn1", "pyrazole": "c1cc[nH]n1",
    "succinic_acid": "OC(=O)CCC(=O)O", "triazine": "c1ncncn1",
    "trioxane": "C1OCOCO1", "uracil": "O=c1cc[nH]c(=O)[nH]1", "urea": "NC(N)=O",
}
TEMPLATE = {"oxalic_acid_alpha": "oxalic_acid", "oxalic_acid_beta": "oxalic_acid"}   # one molecule, two crystals


def bond_graph(symbols, xyz):
    """Element-labeled graph; an edge where distance < BOND_FACTOR * (r_i + r_j)."""
    g = nx.Graph()
    for i, s in enumerate(symbols):
        g.add_node(i, element=s)
    for i, j in combinations(range(len(symbols)), 2):
        if np.linalg.norm(xyz[i] - xyz[j]) < BOND_FACTOR * (RADIUS[symbols[i]] + RADIUS[symbols[j]]):
            g.add_edge(i, j)
    return g


def read_template(pdb):
    """LigParGen template: labels, element symbols, coordinates, and the CONECT graph
    (edgeless when the PDB carries no CONECT, as formamide's does not)."""
    labels, symbols, xyz, serial, edges = [], [], [], {}, []
    for ln in pdb.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            serial[int(ln[6:11])] = len(labels)
            labels.append(ln[12:16].strip())
            symbols.append(ln[76:78].strip() or ln[12:16].strip()[0])
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        elif ln.startswith("CONECT"):
            a, *bs = (int(t) for t in ln.split()[1:])
            edges += [(a, b) for b in bs]
    g = nx.Graph()
    for i, s in enumerate(symbols):
        g.add_node(i, element=s)
    g.add_edges_from((serial[a], serial[b]) for a, b in edges)
    return labels, symbols, np.array(xyz), g


def read_monomer(mol):
    """One molecule of <mol>'s crystal, in CrystaLattE atom order: symbols and xyz (Angstrom)."""
    rows = [ln.split() for ln in (XTAL / f"{mol}.xyz").read_text().splitlines()[2:]]
    return [r[0] for r in rows], np.array([r[1:] for r in rows], float)


def rmsd(a, b):
    """RMSD (Angstrom) between two point sets after optimal superposition."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return np.sqrt(((a @ r - b) ** 2).sum(1).mean())


def isomorphisms(t_graph, c_graph):
    """Every element-respecting isomorphism template -> crystal; several only by symmetry."""
    gm = nx.algorithms.isomorphism.GraphMatcher(
        t_graph, c_graph, node_match=lambda a, b: a["element"] == b["element"])
    if not gm.is_isomorphic():
        raise ValueError("template and crystal connectivity disagree")
    return list(gm.isomorphisms_iter())


def best_match(isos, t_xyz, c_xyz):
    """The isomorphism of least coordinate RMSD; exact ties broken deterministically."""
    def key(m):
        order = [m[k] for k in range(len(t_xyz))]
        return rmsd(t_xyz, c_xyz[order]), tuple(sorted(m.items()))
    return min(isos, key=key)


def typed_pdb_text(template_pdb, c_xyz, amap):
    """Template PDB with each atom's coordinates swapped for its matched crystal xyz."""
    lines, k = [], 0
    for ln in template_pdb.read_text().splitlines(keepends=True):
        if ln.startswith(("ATOM", "HETATM")):
            x, y, z = c_xyz[amap[k]]
            ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
            k += 1
        lines.append(ln)
    return "".join(lines)


def map_text(labels, c_symbols, amap):
    """One 'label,<element><crystal_index>' line per atom."""
    return "".join(f"{lab},{c_symbols[amap[k]]}{amap[k]}\n" for k, lab in enumerate(labels))


def save(text, path):
    """Write `path` if it is missing; if it exists it must already equal `text`."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return "written"
    if path.read_text() != text:
        raise SystemExit(f"STOP: the rebuilt {path.parent.name}/{path.name} differs from the "
                         f"existing file; nothing was overwritten")
    return "unchanged"


def labeled(pdb, smiles):
    """2D RDKit molecule of the typed PDB with each atom's label attached."""
    from rdkit.Chem import AllChem
    rd = Molecule.from_pdb_and_smiles(str(pdb), smiles, allow_undefined_stereo=True).to_rdkit()
    labels = [ln[12:16].strip() for ln in pdb.read_text().splitlines()
              if ln.startswith(("ATOM", "HETATM"))]
    for atom, lab in zip(rd.GetAtoms(), labels):
        atom.SetProp("atomNote", lab)
    AllChem.Compute2DCoords(rd)
    return rd


def draw(mols, names, out, per_row=4):
    """One SVG with a panel per molecule, atom labels drawn on."""
    from rdkit.Chem.Draw import rdMolDraw2D
    cols, rows = min(per_row, len(mols)), -(-len(mols) // per_row)
    d = rdMolDraw2D.MolDraw2DSVG(480 * cols, 410 * rows, 480, 410)
    d.DrawMolecules(mols, legends=names)
    d.FinishDrawing()
    out.write_text(d.GetDrawingText())


def check(mol, labels, c_symbols, isos):
    """Where the paper repo holds a hand-made map, it must be one of the equivalent matches."""
    ref = DEV / f"data/ff/{mol}/{mol}_map.csv"
    if ref.exists():
        maps = [{lab: f"{c_symbols[m[k]]}{m[k]}" for k, lab in enumerate(labels)} for m in isos]
        assert dict(csv.reader(ref.open())) in maps, f"{mol}: the reference map is not a valid match"


def main():
    PICS.mkdir(exist_ok=True)
    pictures = {}
    print(f"{'molecule':20s} {'atoms':>5s} {'isos':>4s} {'rmsd/A':>8s}  {'pdb':9s}  map")
    for mol, smiles in MOLECULES.items():
        tpdb = LPG / f"{TEMPLATE.get(mol, mol)}.pdb"  # LigParGen's PDB; the published four start
        if not tpdb.exists():                         # from their typed PDB (hand-named atoms)
            tpdb = GEOM / f"{mol}.pdb"
        labels, t_sym, t_xyz, t_conect = read_template(tpdb)
        t_graph = bond_graph(t_sym, t_xyz)            # perceive template bonds, as for the crystal
        if t_conect.number_of_edges():                # cross-check CONECT only when the PDB has it
            assert {frozenset(e) for e in t_graph.edges} == {frozenset(e) for e in t_conect.edges}, \
                f"{mol}: template CONECT disagrees with its geometry"
        c_sym, c_xyz = read_monomer(mol)
        isos = isomorphisms(t_graph, bond_graph(c_sym, c_xyz))
        amap = best_match(isos, t_xyz, c_xyz)

        check(mol, labels, c_sym, isos)
        pdb = save(typed_pdb_text(tpdb, c_xyz, amap), GEOM / f"{mol}.pdb")
        amap_csv = save(map_text(labels, c_sym, amap), MAPS / f"{mol}.csv")
        pictures[mol] = labeled(GEOM / f"{mol}.pdb", smiles)   # also proves OpenFF reads the typed PDB
        draw([pictures[mol]], [mol], PICS / f"{mol}.svg")

        order = [amap[k] for k in range(len(t_xyz))]
        print(f"{mol:20s} {len(labels):5d} {len(isos):4d} {rmsd(t_xyz, c_xyz[order]):8.3f}"
              f"  {pdb:9s}  {amap_csv}")
    draw(list(pictures.values()), list(pictures), PICS / "all_molecules.svg")


if __name__ == "__main__":
    main()
