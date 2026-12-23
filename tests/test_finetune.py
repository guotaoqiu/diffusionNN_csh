"""Training that goes on from a saved model on other structures: tools/train_denoiser.py --load MODEL --steps N."""
import csv
import hashlib
import os

import numpy as np
import torch

from builders import quartz
from test_train_tool import run_tool, write_cells


def write_strained_cells(folder, n, seed, strain):
    """n quartz cells, every length scaled by 1 + strain and every atom moved a little: a second set of structures."""
    rng = np.random.default_rng(seed)
    atoms = quartz()
    sym = np.array(atoms.get_chemical_symbols())
    cell = np.array(atoms.get_cell()) * (1.0 + strain)
    os.makedirs(folder, exist_ok=True)
    for k in range(n):
        pos = atoms.get_positions() * (1.0 + strain) + rng.normal(0, 0.08, (len(sym), 3))
        with open(os.path.join(folder, "s%02d.vasp" % k), "w") as f:
            f.write("strained quartz %d\n1.0\n" % k + "".join("%.8f %.8f %.8f\n" % tuple(v) for v in cell))
            f.write("Si O\n%d %d\nCartesian\n" % ((sym == "Si").sum(), (sym == "O").sum()))
            for e in ("Si", "O"):
                f.write("".join("%.8f %.8f %.8f\n" % tuple(v) for v in pos[sym == e]))


def test_a_saved_model_is_trained_further_on_other_structures(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    os.makedirs(str(first))
    write_cells(str(first), 12)
    write_strained_cells(str(second), 12, seed=7, strain=0.02)
    small = ["--batch", "2", "--eval-every", "3", "--eval-n", "2"]
    base, tuned, again = (str(tmp_path / k) for k in ("base", "tuned", "again"))
    run_tool(monkeypatch, ["--poscar", str(first / "q*.vasp"), "--hidden", "8x0e+4x1o", "--blocks", "1", "--steps", "6", "--seed", "3",
                           "--out", base] + small)
    capsys.readouterr()
    before = hashlib.sha256(open(os.path.join(base, "model.pt"), "rb").read()).hexdigest()
    # the size of the network comes from the model file: other values in the call do not count
    run_tool(monkeypatch, ["--poscar", str(second / "s*.vasp"), "--load", os.path.join(base, "model.pt"), "--hidden", "16x0e", "--blocks", "2",
                           "--steps", "6", "--lr", "1e-3", "--seed", "4", "--out", tuned] + small)
    assert "model.pt (step 6)" in capsys.readouterr().out
    one, two = (torch.load(os.path.join(d, "model.pt"), map_location="cpu") for d in (base, tuned))
    assert one["step"] == 6 and two["step"] == 12                              # the steps of the model it started from count on
    assert two["config"] == one["config"] and set(two["model"]) == set(one["model"])
    assert any(not torch.equal(one["model"][k], two["model"][k]) for k in one["model"])
    assert hashlib.sha256(open(os.path.join(base, "model.pt"), "rb").read()).hexdigest() == before     # the first model is left as it was
    rows = list(csv.reader(open(os.path.join(tuned, "train_log.csv"))))
    assert [r[0] for r in rows] == ["step", "3", "6"]                          # the log counts the steps of this training
    assert all(np.isfinite([float(v) for v in r[2:]]).all() for r in rows[1:])
    # a second round from the tuned model, and structures from the result
    run_tool(monkeypatch, ["--poscar", str(second / "s*.vasp"), "--load", os.path.join(tuned, "model.pt"), "--steps", "3", "--seed", "5",
                           "--out", again] + small + ["--sample", "1", "--sample-steps", "5"])
    assert torch.load(os.path.join(again, "model.pt"), map_location="cpu")["step"] == 15
    assert len(list(csv.reader(open(os.path.join(again, "samples.csv"))))) > 1
    assert [f for f in os.listdir(os.path.join(again, "samples")) if f.endswith(".vasp")]
