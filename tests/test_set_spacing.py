"""The layer-to-layer distance of a structure is set (tools/set_spacing.py): the main layers move as rigid bodies and
are found again by the rule, the chains outside them follow their layer, every H stays with its O, the atoms
between the layers are scaled into the new gap, and the affine way keeps the fractional coordinates of the heavy atoms."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

import mineral_cifs as C
from builders import portlandite
from cshdiff.connectivity import R0
from cshdiff.heavy import HEAVY, oxygen_labels
from cshdiff.minerals import build
from cshdiff.parts import layer_parts
from cshdiff.protonate import protonate

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "set_spacing.py")
RULE = (2, 1, 4)
IMAGES = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])


def tool():
    spec = importlib.util.spec_from_file_location("a11_set_spacing", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tobermorite():
    """Tobermorite 14 A, 2 x 2 x 1 cells with H by rule: two layers in the cell, 14 A apart."""
    res = build(C.TOBERMORITE_14, n=(2, 2, 1), seed=3)
    sym, pos, info = protonate(res["symbols"], res["pos"], res["cell"], res["labels"], seed=1)
    return np.array(sym), np.array(pos), np.array(res["cell"])


def lengths(pos, cell, i, j):
    """Shortest distance between the atoms i and j over the neighbouring images."""
    v = pos[j] - pos[i]
    return np.linalg.norm(v[:, None, :] + (IMAGES @ cell)[None, :, :], axis=2).min(1)


def parts(mod, sym, pos, cell):
    """Per atom: in a main layer, the layer nearest to it, its height above the middle of that layer; the middles,
    the height of the cell and the gaps."""
    hv = sym != "H"
    keep = np.zeros(len(sym), bool)
    keep[hv] = layer_parts(torch.tensor([HEAVY.index(s) for s in sym[hv]]), torch.tensor(pos[hv]), torch.tensor(cell), RULE)["keep"].numpy()
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    h = abs(cell[2] @ normal)
    f = pos @ np.linalg.inv(cell)
    z = (f[:, 2] - np.floor(f[:, 2])) * h
    mids, thick = mod.sheets(z[keep & (sym == "Ca")], h)
    d = z[:, None] - mids[None, :]
    d -= h * np.round(d / h)
    lay = np.abs(d).argmin(1)
    return keep, lay, d[np.arange(len(sym)), lay], mids, h, np.diff(np.concatenate([mids, mids[:1] + h]))


def test_sheets_of_the_layer_calcium():
    mod = tool()
    mids, thick = mod.sheets([0.5, 1.9, 12.0, 13.4, 13.0], 24.0)
    assert np.allclose(mids, [1.2, 12.8]) and abs(thick - 1.4) < 1e-12
    mids, thick = mod.sheets([23.5, 0.9, 11.0, 12.4], 24.0)                    # a sheet that lies across the border of the cell
    assert np.allclose(mids, [0.2, 11.7]) and abs(thick - 1.4) < 1e-12
    mids, _ = mod.sheets([3.0, 4.4], 12.0)                                     # one layer in the cell
    assert np.allclose(mids, [3.7])
    with pytest.raises(ValueError):
        mod.sheets(np.arange(0.0, 24.0, 2.0), 24.0)                            # Ca at every height: no sheets


def test_layers_move_as_rigid_bodies_and_chains_and_hydrogen_follow():
    mod = tool()
    sym, pos, cell = tobermorite()
    keep, lay, delta, mids, h, gaps = parts(mod, sym, pos, cell)
    assert len(mids) == 2 and abs(h / 2 - 14.0) < 0.2
    new, cell_new, info = mod.set_spacing(sym, pos, cell, 11.3)
    assert info["layers"] == 2 and abs(info["before"] - h / 2) < 1e-9 and info["kept"] == int(keep.sum()) == info["kept_same"] == info["kept_after"]
    assert info["o_changed"] == 0 and info["n_h"] == int((sym == "H").sum()) and info["kept"] + info["chain"] + info["free"] + info["n_h"] == len(sym)
    # the cell: the first two vectors and the part of the third along the layers stay, its height is two times 11.3 A
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    assert np.allclose(cell_new[:2], cell[:2]) and abs(abs(cell_new[2] @ normal) - 22.6) < 1e-9
    assert np.allclose(cell_new[2] - (cell_new[2] @ normal) * normal, cell[2] - (cell[2] @ normal) * normal)
    f = new @ np.linalg.inv(cell_new)
    assert f.min() > -1e-9 and f.max() < 1 + 1e-9
    # the rule finds the same main layers, each layer has moved as a whole and only along the normal
    keep2, lay2, delta2, mids2, h2, gaps2 = parts(mod, sym, new, cell_new)
    assert (keep2 == keep).all() and np.allclose(gaps2, gaps * 22.6 / h)
    i, j = np.nonzero(np.triu(np.ones((len(sym), len(sym)), bool), 1))
    same = keep[i] & keep[j] & (lay[i] == lay[j])
    i, j = i[same], j[same]
    near = lengths(pos, cell, i, j) < 4.0
    assert near.sum() > 500 and np.allclose(lengths(new, cell_new, i[near], j[near]), lengths(pos, cell, i[near], j[near]), atol=1e-9)
    # the chains outside the main layers: every Si-O bond keeps its length, so the bridging tetrahedra went with their layer
    i, j = np.nonzero((sym[:, None] == "Si") & (sym[None, :] == "O"))
    bond = lengths(pos, cell, i, j) < R0["SiO"]
    assert np.allclose(lengths(new, cell_new, i[bond], j[bond]), lengths(pos, cell, i[bond], j[bond]), atol=1e-9)
    assert (~keep[i[bond]]).sum() > 0 and info["chain"] > 0
    # every O is counted with the H it had, and every H lies 0.3 A from its O, in the old direction
    assert (oxygen_labels(sym, new, cell_new)[0] == oxygen_labels(sym, pos, cell)[0]).all()
    hs, os_ = np.flatnonzero(sym == "H"), np.flatnonzero(sym == "O")
    d_old = np.array([lengths(pos, cell, np.full(len(os_), k), os_) for k in hs])
    d_new = np.array([lengths(new, cell_new, np.full(len(os_), k), os_) for k in hs])
    assert (d_old.argmin(1) == d_new.argmin(1)).all() and np.allclose(d_new.min(1), 0.3, atol=1e-9)


def test_atoms_between_the_layers_are_scaled_into_the_new_gap():
    mod = tool()
    sym, pos, cell = tobermorite()
    keep, lay, delta, mids, h, gaps = parts(mod, sym, pos, cell)
    new, cell_new, info = mod.set_spacing(sym, pos, cell, 11.3, core=3.0)
    keep2, lay2, delta2, mids2, h2, gaps2 = parts(mod, sym, new, cell_new)
    chain = np.zeros(len(sym), bool)                                           # Si outside the main layers and O bonded to any Si
    i, j = np.nonzero((sym[:, None] == "Si") & (sym[None, :] == "O"))
    chain[j[lengths(pos, cell, i, j) < R0["SiO"]]] = True
    chain = (chain | (sym == "Si")) & ~keep
    free = (sym != "H") & ~keep & ~chain
    assert info["free"] == int(free.sum()) > 0 and info["chain"] == int(chain.sum())
    a, half = np.abs(delta[free]), 0.5 * np.where(delta[free] >= 0, gaps[lay[free]], gaps[lay[free] - 1])
    half_new = half * 22.6 / h
    expect = np.where(a <= 3.0, a, 3.0 + (a - 3.0) * (half_new - 3.0) / (half - 3.0))
    assert (a > 3.0).any() and np.allclose(np.abs(delta2[free]), expect, atol=1e-8) and (np.abs(delta2[free]) <= half_new + 1e-8).all()
    off = a < half - 0.01                                                      # an atom in the middle of a gap has two nearest layers
    assert off.sum() > 10 and np.allclose(np.sign(delta2[free][off]), np.sign(delta[free][off]))
    # the kept atoms and the chains keep their height above their layer
    rigid = keep | chain
    assert np.allclose(delta2[rigid], delta[rigid], atol=1e-8)
    # a larger distance works the same way: the atoms beyond the core move out
    new3, cell3, info3 = mod.set_spacing(sym, pos, cell, 15.0)
    keep3, lay3, delta3, mids3, h3, gaps3 = parts(mod, sym, new3, cell3)
    assert abs(h3 - 30.0) < 1e-9 and (keep3 == keep).all() and (np.abs(delta3[free]) >= np.abs(delta[free]) - 1e-8).all()


def test_the_affine_way_keeps_the_fractional_coordinates_of_the_heavy_atoms():
    mod = tool()
    sym, pos, cell = tobermorite()
    new, cell_new, info = mod.set_spacing(sym, pos, cell, 11.3, mode="affine")
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    assert abs(abs(cell_new[2] @ normal) - 22.6) < 1e-9 and np.allclose(cell_new[:2], cell[:2])
    d = (new @ np.linalg.inv(cell_new) - pos @ np.linalg.inv(cell))[sym != "H"]
    assert np.abs(d - np.round(d)).max() < 1e-9
    assert info["layers"] == 2 and info["kept_same"] == info["kept"]
    # every O is counted with the H it had, and every H lies 0.3 A from its O
    assert info["o_changed"] == 0 and (oxygen_labels(sym, new, cell_new)[0] == oxygen_labels(sym, pos, cell)[0]).all()
    hs, os_ = np.flatnonzero(sym == "H"), np.flatnonzero(sym == "O")
    d_new = np.array([lengths(new, cell_new, np.full(len(os_), k), os_) for k in hs])
    assert np.allclose(d_new.min(1), 0.3, atol=1e-9)


def test_the_tool_writes_the_files_and_skips_what_has_no_layers(tmp_path, monkeypatch, capsys):
    mod = tool()
    sym, pos, cell = tobermorite()
    mod.write_poscar(str(tmp_path / "tob.vasp"), "tobermorite 14 A", sym, pos, cell)
    at = portlandite().repeat((3, 3, 3))
    mod.write_poscar(str(tmp_path / "port.vasp"), "portlandite", np.array(at.get_chemical_symbols()), at.get_positions(), np.array(at.cell))
    monkeypatch.setattr(sys, "argv", [TOOL, str(tmp_path / "out"), "--distance", "11.3", "t14=" + str(tmp_path / "tob.vasp"), str(tmp_path / "port.vasp")])
    assert mod.main() == 0
    said = capsys.readouterr().out
    assert "SKIPPED" in said and "port.vasp" in said and "done: 1 of 2 structures" in said
    line = [ln for ln in said.split("\n") if ln.startswith("t14 ")][0]
    assert "2 layers, 13.99 -> 11.30 A (layers)" in line and "O counted with another number of H: 0" in line
    from cshdiff.io import read_poscar
    s2, p2, c2 = read_poscar(str(tmp_path / "out" / "t14.vasp"))
    new, cell_new, _ = mod.set_spacing(sym, pos, cell, 11.3)
    order = np.concatenate([np.flatnonzero(sym == e) for e in mod.ORDER])
    d = (p2 - new[order]) @ np.linalg.inv(cell_new)                            # the same places, up to a cell vector
    assert s2 == list(sym[order]) and np.allclose(c2, cell_new) and np.abs(d - np.round(d)).max() < 1e-7
    assert not os.path.exists(str(tmp_path / "out" / "port.vasp"))
    monkeypatch.setattr(sys, "argv", [TOOL, str(tmp_path / "out2"), "--distance", "11.3", "--mode", "affine", str(tmp_path / "port.vasp")])
    assert mod.main() == 1
