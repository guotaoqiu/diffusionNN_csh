"""Mineral structures from CIF files: symmetry, supercell, partly occupied sites, oxygen labels."""
import os
import subprocess
import sys

import numpy as np
import pytest

import mineral_cifs as C
from cshdiff import SYMBOLS
from cshdiff.heavy import oxygen_labels
from cshdiff.io import read_poscar
from cshdiff.minerals import (build, cell_matrix, choose_occupied, element_of, expand, parse_symop, read_cif, supercell)
from cshdiff.reference import count_connectivity

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def connectivity(res):
    species = np.array([SYMBOLS.index(s) for s in res["symbols"]])
    return count_connectivity(res["pos"], res["cell"], species, SYMBOLS)


def test_symmetry_operations_and_elements():
    rot, tr = parse_symop("1/2+x,-y,z-1/4")
    assert np.allclose(rot, np.diag([1.0, -1.0, 1.0])) and np.allclose(tr, [0.5, 0.0, -0.25])
    rot, tr = parse_symop("x-y, x, z+1/6")
    assert np.allclose(rot, [[1, -1, 0], [1, 0, 0], [0, 0, 1]]) and np.allclose(tr, [0, 0, 1 / 6])
    with pytest.raises(ValueError):
        parse_symop("x,y")
    for label, typ, want in (("Cal", "Ca", "Ca"), ("Sil", None, "Si"), ("O-H6", None, "O"), ("Wat3", None, "O"), ("Ob2", None, "O"),
                             ("Hw1", None, "H"), ("D1", None, "H"), ("Ca2", "Ca2+", "Ca"), ("O1", "O2-", "O"), ("Na1", None, "Na"),
                             ("Al1", "Al3+", "Al")):
        assert element_of(label, typ) == want
    cell = cell_matrix(3.0, 4.0, 5.0, 80.0, 95.0, 110.0)
    ang = lambda u, v: np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    assert np.allclose([np.linalg.norm(v) for v in cell], [3.0, 4.0, 5.0])
    assert np.allclose([ang(cell[1], cell[2]), ang(cell[0], cell[2]), ang(cell[0], cell[1])], [80.0, 95.0, 110.0])


@pytest.mark.parametrize("text,source", [(C.PORTLANDITE_COLUMN, "file"), (C.PORTLANDITE_H, "H sites"), (C.PORTLANDITE_BARE, "bond valence")])
def test_portlandite_is_all_hydroxyl_whatever_the_file_says_about_hydrogen(text, source):
    cif = read_cif(text)
    assert len(cif["ops"]) == 12 and len(expand(cif)) == (5 if source == "H sites" else 3)      # Ca once, O twice
    res = build(text)
    rep = res["report"]
    assert rep["source"] == source and rep["charge"] == 0 and rep["clashes"] == 0 and rep["n_partial"] == 0
    assert min(np.linalg.norm(v) for v in res["cell"]) >= 10.0 and rep["n_heavy"] >= 100
    n_ca = rep["count"]["Ca"]
    assert rep["count"]["O"] == 2 * n_ca and rep["o_labels"] == [0, 2 * n_ca, 0] and rep["n_h"] == 2 * n_ca
    assert rep["bv_agree"] == rep["n_o"]                       # bond valences say hydroxyl too
    assert abs(rep["density"] - 2.245) < 0.01
    assert abs(connectivity(res)["cn_ca"] - 6.0) < 1e-9


def test_hydrogen_that_a_file_gives_twice_is_set_right_by_bond_valences():
    """A file that calls every O of portlandite water would leave the cell charged. With labels="auto" its labels
    are corrected by bond valences, with labels="file" they are taken as they are; a column of zeros says nothing."""
    line = "O-H1 0.33333 0.66667 0.23410 O 1"
    assert line in C.PORTLANDITE_COLUMN
    text = C.PORTLANDITE_COLUMN.replace(line, "O1 0.33333 0.66667 0.23410 O 2")
    rep = build(text)["report"]
    n_ca = rep["count"]["Ca"]
    assert rep["source"] == "file+bv" and rep["charge"] == 0 and rep["o_labels"] == [0, 2 * n_ca, 0]
    assert rep["n_completed"] == 2 * n_ca and rep["charge_source"] == 2 * n_ca
    asked = build(text, labels="file")["report"]
    assert asked["source"] == "file" and asked["charge"] == 2 * n_ca and asked["n_completed"] == 0
    nothing = build(C.PORTLANDITE_COLUMN.replace(line, "O1 0.33333 0.66667 0.23410 O 0"))["report"]
    assert nothing["source"] == "bond valence" and nothing["charge"] == 0 and nothing["o_labels"] == [0, 2 * n_ca, 0]


def test_hydroxyl_groups_that_a_file_does_not_name_are_found_by_bond_valences():
    """Tobermorite 14 A with the label of its hydroxyl site taken away, as in the files that name only the water:
    the completed labels are those of the full file, and no water of the file is touched."""
    line = "O-H6 0.18200 0.88800 0.11750 1.00000 0.06200 O 1"
    assert line in C.TOBERMORITE_14
    text = C.TOBERMORITE_14.replace(line, line[:-1] + "0")
    full, cut = build(C.TOBERMORITE_14, n=(1, 1, 1), seed=3), build(text, n=(1, 1, 1), seed=3)
    assert full["report"]["source"] == "file" and cut["report"]["source"] == "file+bv"
    assert cut["report"]["charge_source"] == -4 and cut["report"]["n_completed"] == 4 and cut["report"]["charge"] == 0
    assert np.array_equal(full["pos"], cut["pos"]) and np.array_equal(full["labels"], cut["labels"])


def test_a_half_occupied_site_next_to_a_centre_of_symmetry_keeps_one_of_its_two_positions():
    cif = read_cif(C.SPLIT)
    unit = expand(cif)
    assert [p["element"] for p in unit] == ["Ca", "Ca", "O", "O", "Si"]
    el, xyz, occ, site, n_h, cell = supercell(unit, cif["cell"], (1, 1, 1))
    seen = set()
    for seed in range(8):
        keep, info = choose_occupied(el, xyz, cell, occ, site, seed=seed)
        assert info == dict(n_partial=4, n_kept=2, clashes=0, rounding=0.0, exact=True)
        assert keep[el == "Ca"].sum() == 1 and keep[el == "O"].sum() == 1 and keep[el == "Si"].all()
        seen.add(tuple(keep.tolist()))
    assert len(seen) >= 3                                      # different seeds, different arrangements
    # in a doubled cell every pair still keeps exactly one of its two positions
    el, xyz, occ, site, n_h, cell = supercell(unit, cif["cell"], (2, 1, 1))
    keep, info = choose_occupied(el, xyz, cell, occ, site, seed=1)
    ca = xyz[(el == "Ca") & keep]
    assert info["clashes"] == 0 and len(ca) == 2 and abs(abs(ca[0, 0] - ca[1, 0]) - 10.0) < 0.9
    # an atom that is too close to both positions leaves no arrangement without a short contact
    blocked = C.SPLIT + "O2 O2- 0.50 0.50 0.50 1.0\n"
    unit = expand(read_cif(blocked))
    el, xyz, occ, site, n_h, cell = supercell(unit, cif["cell"], (1, 1, 1))
    keep, info = choose_occupied(el, xyz, cell, occ, site, seed=0)
    assert not info["exact"] and info["clashes"] == 1 and keep[el == "Ca"].sum() == 1


def test_jennite():
    res = build(C.JENNITE, n=(1, 1, 1))
    rep = res["report"]
    assert rep["count"] == dict(Ca=9, Si=6, Al=0, O=32) and rep["o_labels"] == [18, 6, 8] and rep["n_h"] == 22
    assert rep["source"] == "file" and rep["charge"] == 0 and rep["clashes"] == 0 and rep["n_partial"] == 0
    assert abs(rep["density"] - 2.325) < 0.003                # the density given with the structure
    conn = connectivity(res)
    assert abs(conn["q"][2] - 1.0) < 1e-9 and abs(conn["cn_si"] - 4.0) < 1e-9 and 6.0 <= conn["cn_ca"] <= 7.0
    assert rep["bv_agree"] == 28                               # bond valences differ on one O of the bridging Si and one water
    assert build(C.JENNITE)["report"]["supercell"] == (2, 2, 1)
    alt = build(C.JENNITE, n=(1, 1, 1), labels="bond valence")["report"]
    assert alt["source"] == "bond valence" and alt["charge"] == 0 and alt["n_h"] == 22


def test_tobermorite_14_with_its_half_occupied_interlayer():
    seen = set()
    for seed in range(6):
        res = build(C.TOBERMORITE_14, n=(1, 1, 1), seed=seed)
        rep = res["report"]
        assert rep["count"] == dict(Ca=10, Si=12, Al=0, O=50) and rep["o_labels"] == [32, 4, 14] and rep["charge"] == 0
        assert (rep["n_partial"], rep["n_kept"], rep["clashes"], rep["exact"]) == (16, 8, 0, True)
        assert abs(rep["density"] - 2.227) < 0.003            # Ca5Si6O16(OH)2.7H2O, two formula units in the cell
        conn = connectivity(res)
        assert abs(conn["q"][2] - 1.0) < 1e-9 and abs(conn["cn_si"] - 4.0) < 1e-9
        seen.add(tuple(np.round(res["pos"][res["symbols"] == "Ca"], 3).ravel().tolist()))
    assert len(seen) >= 2
    big = build(C.TOBERMORITE_14, seed=0)["report"]
    assert big["supercell"] == (2, 2, 1) and big["clashes"] == 0 and big["charge"] == 0 and big["n_heavy"] == 288


def test_the_tool_writes_structures_that_the_hydrogen_step_reads(tmp_path):
    cif = tmp_path / "jennite.cif"
    cif.write_text(C.JENNITE)
    bad = tmp_path / "other.cif"
    bad.write_text(C.SPLIT.replace("Ca1 Ca2+", "Na1 Na+"))
    out = tmp_path / "out"
    run = subprocess.run([sys.executable, os.path.join(CODE, "tools", "minerals.py"), str(out), str(cif), str(bad)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 structures written" in run.stdout and "left out: elements outside Ca, Si, Al, O, H: Na" in run.stdout
    rows = (out / "minerals.csv").read_text().strip().split("\n")
    assert len(rows) == 2 and rows[1].startswith("jennite,Jennite,P-1,2x2x1,")
    run = subprocess.run([sys.executable, os.path.join(CODE, "tools", "protonate.py"), str(out / "h"), str(out / "jennite.vasp")],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    symbols, pos, cell = read_poscar(str(out / "h" / "jennite.vasp"))
    assert symbols.count("H") == 88 and len(symbols) == 188 + 88
    lab, free, h3 = oxygen_labels(symbols, pos, cell)
    assert free == 0 and h3 == 0 and [int((lab == k).sum()) for k in range(3)] == [72, 24, 32]
