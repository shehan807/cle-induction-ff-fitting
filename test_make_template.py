"""A generated template must describe the same force field as the one in templates/ (hand-made
for the four published molecules): same atom labels and elements, same bonds, Drudes on the same
atoms with the same Thole, and sigma = 1 / epsilon = 0 everywhere. (Comments, classes, masses and
line order may differ.)  Run make_template.py first.  Run: python -m pytest test_make_template.py"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import make_template as T

from typed_pdb import GEOM, MOLECULES

HERE = Path(__file__).resolve().parent


def topology(xml_text):
    r = ET.fromstring(xml_text)
    element = {t.get("name"): t.get("element") for t in r.find("AtomTypes")}
    res = r.find("Residues/Residue")
    atoms = [(a.get("name"), a.get("type")) for a in res.findall("Atom")]
    label_of = {typ: lab for lab, typ in atoms}
    drude = {label_of[p.get("type2")]: float(p.get("thole")) for p in r.find("DrudeForce")}
    core = [(lab, typ) for lab, typ in atoms if typ not in {p.get("type1") for p in r.find("DrudeForce")}]
    bonds = {frozenset((atoms[int(b.get("from"))][0], atoms[int(b.get("to"))][0])) for b in res.findall("Bond")}
    lj = {(float(a.get("sigma")), float(a.get("epsilon"))) for a in r.find("NonbondedForce")}
    return {"atoms": {lab: element[typ] for lab, typ in core}, "bonds": bonds, "drude_thole": drude, "lj": lj,
            "nonbonded_types": {a.get("type") for a in r.find("NonbondedForce")} == {typ for _, typ in atoms}}


@pytest.mark.parametrize("mol", sorted(MOLECULES))
def test_matches_template_on_disk(mol):
    made = T.template(GEOM / f"{mol}.pdb", MOLECULES[mol])
    assert topology(made) == topology((HERE / "templates" / f"{mol}.xml").read_text())
