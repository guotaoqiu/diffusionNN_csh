import numpy as np

from cshdiff.heavy import oxygen_labels
from cshdiff.protonate import assign_labels, charge_balance, neutral_h, protonate, sphere_points

from builders import chains, portlandite


def strip(atoms):
    """Heavy atoms, their labels and the H positions of an all-atom structure."""
    sym = np.array(atoms.get_chemical_symbols())
    pos, cell = atoms.get_positions(), np.array(atoms.cell)
    lab, free, h3 = oxygen_labels(sym, pos, cell)
    assert free == 0 and h3 == 0
    keep = sym != "H"
    return sym[keep], pos[keep], cell, lab[keep], pos[~keep]


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def test_sphere_points_are_even():
    p = sphere_points(200)
    assert np.allclose(np.linalg.norm(p, axis=1), 1.0) and np.abs(p.mean(0)).max() < 0.01
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + 10 * np.eye(200)
    assert 0.15 < d.min(1).min() and d.min(1).max() < 0.30


def test_portlandite_hydroxyls_point_away_from_the_calcium_layer():
    atoms = portlandite().repeat((3, 3, 2))
    sym, pos, cell, lab, h_true = strip(atoms)
    out_sym, out_pos, info = protonate(sym, pos, cell, lab)
    n = len(sym)
    assert info["n_h"] == len(h_true) == (lab == 1).sum() and info["charge"] == 0
    assert out_sym[:n] == list(sym) and np.allclose(out_pos[:n], pos) and set(out_sym[n:]) == {"H"}
    for k, o in enumerate(info["owner"]):
        v = out_pos[n + k] - pos[o]
        assert abs(np.linalg.norm(v) - 0.98) < 1e-9
        f = (h_true - pos[o]) @ np.linalg.inv(cell)
        true = ((f - np.round(f)) @ cell)
        true = true[np.argmin(np.linalg.norm(true, axis=1))]         # the H this O has in the crystal
        assert angle(v, true) < 15.0
    assert info["d_hh"] > 1.7 and info["d_hcat"] > 2.3
    # the structure with its new H gives the labels back
    lab2, free, h3 = oxygen_labels(out_sym, out_pos, cell)
    assert free == 0 and h3 == 0 and (lab2[:n] == lab).all()


def test_chains_with_silanol_water_and_calcium_hydroxide():
    atoms, truth = chains([5, 8], silanol_every=2, n_water=10, n_caoh=1)   # one Ca(OH)2 unit: more of them overlap
    sym, pos, cell, lab, h_true = strip(atoms)
    out_sym, out_pos, info = protonate(sym, pos, cell, lab, seed=3)
    n = len(sym)
    assert info["n_h"] == len(h_true) == 7 + 20 + 2 and info["charge"] == charge_balance(sym, lab)
    assert info["d_hh"] > 1.4 and info["d_hcat"] > 2.1 and not info["d_ho"] < 1.5
    ca = pos[sym == "Ca"][0]
    for k in np.nonzero(np.linalg.norm(pos[info["owner"]] - ca, axis=1) < 2.5)[0]:    # the two hydroxyls on the Ca point away
        assert np.linalg.norm(out_pos[n + k] - ca) > 3.2
    lab2, free, h3 = oxygen_labels(out_sym, out_pos, cell)
    assert free == 0 and h3 == 0 and (lab2[:n] == lab).all()
    owner = info["owner"]
    for o in np.unique(owner):
        v = out_pos[n:][owner == o] - pos[o]
        assert np.allclose(np.linalg.norm(v, axis=1), 0.98)
        if len(v) == 2:
            assert abs(angle(v[0], v[1]) - 104.5) < 4.0
        d = np.linalg.norm(pos[sym == "Si"] - pos[o], axis=1)
        if lab[o] == 1 and d.min() < 1.8:                             # silanol: Si-O-H angle
            assert 100.0 < angle(v[0], pos[sym == "Si"][d.argmin()] - pos[o]) < 150.0
    # the same call gives the same answer; no label, no H
    again = protonate(sym, pos, cell, lab, seed=3)[1]
    assert np.array_equal(again, out_pos)
    none = protonate(sym, pos, cell, np.where(lab > 0, 0, lab))
    assert none[2]["n_h"] == 0 and len(none[1]) == n and np.isnan(none[2]["d_hh"])


def test_labels_under_a_fixed_number_of_hydrogen():
    rng = np.random.default_rng(0)
    logp = np.log(rng.dirichlet([1.0, 1.0, 1.0], size=9))
    free = logp.argmax(1)
    assert (assign_labels(logp, free.sum()) == free).all()               # the most likely labels when their count is asked for
    for n_h in (0, 3, 7, 12, 18, 40):
        lab = assign_labels(logp, n_h)
        assert lab.sum() == min(n_h, 18) and lab.min() >= 0 and lab.max() <= 2
        # no other assignment with the same count is more likely: all 3^9 assignments
        grid = np.stack(np.meshgrid(*[np.arange(3)] * 9, indexing="ij"), -1).reshape(-1, 9)
        total = logp[np.arange(9)[None, :], grid].sum(1)
        ok = grid.sum(1) == lab.sum()
        assert abs(total[ok].max() - logp[np.arange(9), lab].sum()) < 1e-12
    # an O that is either bare or water, never hydroxyl: one step at a time would not find this
    logp = np.log(np.array([[0.50, 0.01, 0.49], [0.90, 0.09, 0.01], [0.90, 0.09, 0.01]]))
    assert assign_labels(logp, 2).tolist() == [2, 0, 0]
    assert neutral_h(["Ca"] * 3 + ["Si"] * 2 + ["O"] * 9) == 4 and neutral_h(["Si", "O"]) == 0
    assert charge_balance(["Ca"] * 3 + ["Si"] * 2 + ["O"] * 9, [-1] * 5 + [0, 0, 0, 0, 0, 1, 1, 2, 0]) == 0
