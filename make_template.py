"""Write a blank OpenMM Drude force field template (templates/<mol>.xml) from each typed PDB
(geometries/<mol>.pdb, see typed_pdb.py) and its SMILES, for force_field_xml.py to fill with
charges and polarizabilities.

One atom type per atom, named <residue>-<label>; a Drude particle (<residue>-D<label>, class Sh)
on every heavy atom with thole = THOLE / 2 (OpenMM screens a Drude pair with the sum of the two);
bonds from the SMILES graph; sigma = 1 and epsilon = 0 (charges and induction only).

An existing template is kept as it is (the four published ones are hand-made).

    python make_template.py        # writes any missing templates/<mol>.xml
"""
from pathlib import Path

from openff.toolkit import Molecule

from typed_pdb import GEOM, MOLECULES

HERE = Path(__file__).resolve().parent

THOLE = 2.0                                   # Thole parameter of the polarizability fit
MASS = {"H": "1.008", "C": "12.011", "N": "14.007", "O": "15.999", "S": "32.06", "F": "18.998",
        "Cl": "35.45"}


def read_pdb(pdb):
    """Residue name, atom labels and elements, in PDB order."""
    atoms = [ln for ln in Path(pdb).read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    return atoms[0][17:20].strip(), [a[12:16].strip() for a in atoms], [a[76:78].strip() for a in atoms]


def template(pdb, smiles):
    res, labels, elements = read_pdb(pdb)
    mol = Molecule.from_pdb_and_smiles(str(pdb), smiles)
    assert [a.symbol for a in mol.atoms] == elements, "PDB and SMILES atom order differ"
    heavy = [lab for lab, el in zip(labels, elements) if el != "H"]
    t = lambda lab: f"{res}-{lab}"
    w = max(len(t("D" + lab)) for lab in labels) + 2          # column width for aligned attributes

    lines = ["<ForceField>", "<AtomTypes>"]
    lines += [f'<Type name={chr(34) + t(lab) + chr(34):<{w}} class="{lab}" element="{el}" mass="{MASS[el]}" />'
              for lab, el in zip(labels, elements)]
    lines += [f'<Type name={chr(34) + t("D" + lab) + chr(34):<{w}} class="Sh" mass="0" />' for lab in heavy]
    lines += ["</AtomTypes>", "<Residues>", f'<Residue name="{res}">']
    lines += [f'<Atom name={chr(34) + lab + chr(34):<7} type="{t(lab)}" />' for lab in labels]
    lines += [f'<Atom name={chr(34) + "D" + lab + chr(34):<7} type="{t("D" + lab)}" />' for lab in heavy]
    lines += [f'<Bond from="{b.atom1_index}" to="{b.atom2_index}" />' for b in mol.bonds]
    lines += ["</Residue>", "</Residues>", '<NonbondedForce coulomb14scale="0" lj14scale="0">']
    for lab in labels:
        lines.append(f'<Atom type={chr(34) + t(lab) + chr(34):<{w}} charge="0" sigma="1.000000" epsilon="0.000000" />')
        if lab in heavy:
            lines.append(f'<Atom type={chr(34) + t("D" + lab) + chr(34):<{w}} charge="0" sigma="1.000000" epsilon="0.000000" />')
    lines += ["</NonbondedForce>", " <DrudeForce>"]
    lines += [f'  <Particle type1="{t("D" + lab)}" type2="{t(lab)}" charge="0" polarizability="0" thole="{THOLE / 2:g}"/>'
              for lab in heavy]
    lines += [" </DrudeForce>", "</ForceField>", ""]
    return "\n".join(lines)


def main():
    for mol, smiles in MOLECULES.items():
        out = HERE / "templates" / f"{mol}.xml"
        if out.exists():
            print(f"kept  {out.relative_to(HERE)}")
            continue
        out.write_text(template(GEOM / f"{mol}.pdb", smiles))
        print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
