"""The training tool on a toy: a training that is stopped and continued takes the same steps as one that runs through,
the saved model generates structures and restores noised ones, also structures given as files and against the G(r)
of another structure or a measured curve, and the same holds on a GPU where there is one."""
import csv
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

from builders import quartz

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "train_denoiser.py")


def run_tool(monkeypatch, args, expect=0):
    """Run tools/train_denoiser.py in this process; the global settings of torch are put back afterwards."""
    spec = importlib.util.spec_from_file_location("a11_train_denoiser", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", [TOOL] + [str(a) for a in args])
    dtype, state, threads = torch.get_default_dtype(), torch.get_rng_state(), torch.get_num_threads()
    try:
        assert mod.main() == expect
    finally:
        torch.set_default_dtype(dtype)
        torch.set_rng_state(state)
        torch.set_num_threads(threads)


def write_cells(folder, n):
    """n quartz cells with every atom moved a little, as POSCAR-type files."""
    rng = np.random.default_rng(0)
    atoms = quartz()
    sym = np.array(atoms.get_chemical_symbols())
    cell = np.array(atoms.get_cell())
    for k in range(n):
        pos = atoms.get_positions() + rng.normal(0, 0.05, (len(sym), 3))
        with open(os.path.join(folder, "q%02d.vasp" % k), "w") as f:
            f.write("quartz %d\n1.0\n" % k + "".join("%.8f %.8f %.8f\n" % tuple(v) for v in cell))
            f.write("Si O\n%d %d\nCartesian\n" % ((sym == "Si").sum(), (sym == "O").sum()))
            for e in ("Si", "O"):
                f.write("".join("%.8f %.8f %.8f\n" % tuple(v) for v in pos[sym == e]))


def test_training_stopped_and_continued_equals_one_run(tmp_path, monkeypatch):
    write_cells(str(tmp_path), 12)
    common = ["--poscar", str(tmp_path / "q*.vasp"), "--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2",
              "--eval-every", "3", "--eval-n", "2", "--steps", "12", "--seed", "3"]
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    run_tool(monkeypatch, common + ["--out", a])                               # one run of 12 steps
    run_tool(monkeypatch, common + ["--out", b, "--job-steps", "6"])           # the same training in two jobs
    first = torch.load(os.path.join(b, "model.pt"), map_location="cpu")
    assert first["step"] == 6 and "opt" in first
    rows_first = list(csv.reader(open(os.path.join(b, "train_log.csv"))))
    assert [r[0] for r in rows_first] == ["step", "3", "6"]
    run_tool(monkeypatch, common + ["--out", b, "--resume"])
    one, two = torch.load(os.path.join(a, "model.pt"), map_location="cpu"), torch.load(os.path.join(b, "model.pt"), map_location="cpu")
    assert one["step"] == two["step"] == 12
    assert any(not torch.equal(first["model"][k], two["model"][k]) for k in first["model"])     # the second job did train
    for part in ("model", "ema"):
        for k in one[part]:
            assert torch.allclose(one[part][k], two[part][k], rtol=1e-4, atol=1e-6), (part, k)
    rows_one, rows_two = (list(csv.reader(open(os.path.join(d, "train_log.csv")))) for d in (a, b))
    assert [r[0] for r in rows_two] == ["step", "3", "6", "9", "12"] and rows_two[:3] == rows_first
    for r1, r2 in zip(rows_one[1:], rows_two[1:]):                             # same losses on the held-out cells; the times differ
        assert np.allclose([float(v) for v in r1[2:]], [float(v) for v in r2[2:]], atol=2e-4)
    run_tool(monkeypatch, common + ["--out", b, "--resume"])                   # nothing left: the model stays as it is
    assert torch.load(os.path.join(b, "model.pt"), map_location="cpu")["step"] == 12
    assert len(list(csv.reader(open(os.path.join(b, "train_log.csv"))))) == 5


def test_time_limit_of_a_job_does_not_end_the_training(tmp_path, monkeypatch):
    """--minutes ends one job: the same call with --resume goes on, and the training ends like one that ran through.
    --total-minutes is the time of the whole training: when it is used up, nothing is left for --resume."""
    write_cells(str(tmp_path), 12)
    common = ["--poscar", str(tmp_path / "q*.vasp"), "--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2",
              "--eval-every", "3", "--eval-n", "2", "--steps", "12", "--seed", "3"]
    a, b, c = str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c")
    steps = lambda d: torch.load(os.path.join(d, "model.pt"), map_location="cpu")["step"]
    run_tool(monkeypatch, common + ["--out", a])                               # one run of 12 steps
    limit = ["--minutes", "1e-7"]                                              # every step takes longer than this
    run_tool(monkeypatch, common + ["--out", b, "--resume"] + limit)
    assert steps(b) == 1
    run_tool(monkeypatch, common + ["--out", b, "--resume"] + limit)           # the same call again: one more step
    assert steps(b) == 2
    run_tool(monkeypatch, common + ["--out", b, "--resume"])                   # without the limit: to the end
    one, two = (torch.load(os.path.join(d, "model.pt"), map_location="cpu") for d in (a, b))
    assert one["step"] == two["step"] == 12
    for part in ("model", "ema"):
        for k in one[part]:
            assert torch.allclose(one[part][k], two[part][k], rtol=1e-4, atol=1e-6), (part, k)
    whole = ["--total-minutes", "1e-7"]
    run_tool(monkeypatch, common + ["--out", c, "--resume"] + whole)
    assert steps(c) == 1
    run_tool(monkeypatch, common + ["--out", c, "--resume"] + whole)           # the time of the training is used up
    assert steps(c) == 1


def test_saved_model_generates_structures(tmp_path, monkeypatch):
    write_cells(str(tmp_path), 8)
    data = ["--poscar", str(tmp_path / "q*.vasp"), "--seed", "3"]
    run = str(tmp_path / "run")
    run_tool(monkeypatch, data + ["--out", run, "--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2", "--eval-every", "2",
                                  "--eval-n", "2", "--steps", "2"])
    out = str(tmp_path / "gen")
    run_tool(monkeypatch, data + ["--out", out, "--load", os.path.join(run, "model.pt"), "--steps", "0", "--sample", "1", "--guide", "1",
                                  "--sample-steps", "6"])
    assert sorted(os.listdir(os.path.join(out, "samples"))) == ["gen_00.vasp", "gui_00.vasp", "ref_00.vasp"]
    rows = list(csv.DictReader(open(os.path.join(out, "samples.csv"))))
    assert [r["kind"] for r in rows] == ["held out", "rattled", "generated", "guided"]
    lines = open(os.path.join(out, "samples", "gen_00.vasp")).read().split("\n")
    assert lines[5].split()[0] == "Si" and sum(int(c) for c in lines[6].split()) == 9          # all atoms of the quartz cell
    assert not os.path.exists(os.path.join(out, "model.pt"))                   # generating does not write a model


def test_distance_between_structures_pairs_like_atoms():
    """Atoms of one element that changed places, and whole cell vectors added, do not count as a move."""
    spec = importlib.util.spec_from_file_location("a11_train_denoiser_d", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    atoms = quartz()
    sym = np.array(atoms.get_chemical_symbols())
    species = torch.tensor([0 if s == "Si" else 1 for s in sym])
    cell = torch.tensor(np.array(atoms.get_cell()), dtype=torch.float64)
    x = torch.tensor(atoms.get_positions(), dtype=torch.float64)
    order = np.arange(len(sym))
    si, ox = np.where(sym == "Si")[0], np.where(sym == "O")[0]
    order[si], order[ox] = np.roll(si, 1), np.roll(ox, 2)                    # every atom takes the place of another of its element
    y = x[order] + torch.tensor([[1.0, -1.0, 2.0]], dtype=torch.float64) @ cell
    assert mod.matched_distance(species, y, x, cell) < 1e-6
    y[0, 0] += 0.3                                                             # one atom moved by 0.3 A
    assert abs(mod.matched_distance(species, y, x, cell) - 0.3 / np.sqrt(3 * len(sym))) < 1e-6
    assert abs(mod.matched_distance(species, x.float() + 0.2, x.float(), cell.float()) - 0.2) < 1e-5      # all atoms by the same vector
    assert mod.matched_distance(species[order], x[order], x, cell, species) < 1e-6                         # the atoms in another order


def test_structures_are_restored_from_noised_ones(tmp_path, monkeypatch, capsys):
    """--start-sigma: every held-out structure is also restored from itself with noise, without and with guidance,
    next to the noised start and another held-out structure of the same composition; the lines of before stay."""
    write_cells(str(tmp_path), 20)                                             # two cells are held out
    data = ["--poscar", str(tmp_path / "q*.vasp"), "--seed", "3"]
    run = str(tmp_path / "run")
    run_tool(monkeypatch, data + ["--out", run, "--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2", "--eval-every", "2",
                                  "--eval-n", "2", "--steps", "2"])
    gen = ["--load", os.path.join(run, "model.pt"), "--steps", "0", "--sample", "2", "--guide", "1", "--sample-steps", "12"]
    plain, out = str(tmp_path / "plain"), str(tmp_path / "gen")
    run_tool(monkeypatch, data + gen + ["--out", plain])
    capsys.readouterr()
    run_tool(monkeypatch, data + gen + ["--out", out, "--start-sigma", "0.5", "0.1", "0.5"])
    said = capsys.readouterr().out
    assert "0.1 A: 2 steps from 0.076 A; 0.5 A: 6 steps from 0.490 A" in said     # 12 steps from 8 to 0.03 A: the levels below
    assert "restored from 0.1 A of noise (2 structures)" in said and "the 1 structures with both" in said
    rows = list(csv.DictReader(open(os.path.join(out, "samples.csv"))))
    kinds = ["held out", "rattled", "other frame", "generated", "guided", "noised 0.1", "from 0.1", "guided from 0.1",
             "noised 0.5", "from 0.5", "guided from 0.5"]
    assert [r["kind"] for r in rows] == kinds + [k for k in kinds if "guided" not in k]
    before = list(csv.DictReader(open(os.path.join(plain, "samples.csv"))))
    assert [r["kind"] for r in before] == ["held out", "rattled", "generated", "guided", "held out", "rattled", "generated"]
    now = [r for r in rows if r["kind"] in ("held out", "rattled", "generated", "guided")]
    for r1, r2 in zip(before, now):                                            # the lines of a run without the option are the same
        assert all(r1[k] == r2[k] for k in r1 if k != "note"), (r1, r2)
    assert sorted(os.listdir(os.path.join(out, "samples"))) == sorted(
        ["%s_%02d.vasp" % (t, n) for n in (0, 1) for t in ("ref", "gen", "from0.1", "from0.5")]
        + ["%s_00.vasp" % t for t in ("gui", "gfrom0.1", "gfrom0.5")])
    dist = lambda kind: [float(r["dist"]) for r in rows if r["kind"] == kind]
    assert dist("held out") == [0.0, 0.0] and all(0.04 < d < 0.16 for d in dist("rattled"))
    assert all(0.03 < d < 0.12 for d in dist("noised 0.1")) and all(0.1 < d < 0.9 for d in dist("noised 0.5"))
    assert all(0.02 < d < 0.12 for d in dist("other frame"))                 # the same quartz, its atoms moved by 0.05 A in both
    assert all(float(r["rw"]) > 0 for r in rows if r["kind"] == "other frame")            # another cell, not the same one
    assert all(d == d and d > 0 for k in kinds[3:] for d in dist(k))
    run_tool(monkeypatch, data + gen + ["--out", str(tmp_path / "bad"), "--start-sigma", "0.01"], expect=1)
    assert "nothing was done" in capsys.readouterr().out and not os.path.exists(str(tmp_path / "bad"))
    # --restore: the two held-out cells given as files are restored as they were restored as held-out structures
    held = [str(tmp_path / r["structure"]) for r in rows if r["kind"] == "held out"]
    run_tool(monkeypatch, gen + ["--out", str(tmp_path / "ext"), "--restore"] + held + ["--start-sigma", "0.5", "0.1"])
    said = capsys.readouterr().out
    assert "2 structures read in" in said and "nothing is generated from pure noise" in said
    ext = list(csv.DictReader(open(str(tmp_path / "ext" / "samples.csv"))))
    same = [r for r in rows if r["kind"] not in ("other frame", "generated", "guided")]
    assert [r["kind"] for r in ext] == [r["kind"].replace("held out", "reference") for r in same]
    for r1, r2 in zip(same, ext):
        assert all(r1[k] == r2[k] for k in r1 if k not in ("kind", "note")), (r1, r2)
    assert sorted(os.listdir(str(tmp_path / "ext" / "samples"))) == sorted(
        ["%s_%02d.vasp" % (t, n) for n in (0, 1) for t in ("ref", "from0.1", "from0.5")] + ["gfrom0.1_00.vasp", "gfrom0.5_00.vasp"])
    assert not os.path.exists(str(tmp_path / "ext" / "model.pt"))
    for wrong in (["--restore"] + held, data + ["--restore"] + held + ["--start-sigma", "0.5"]):  # no noise level; with a set
        run_tool(monkeypatch, gen + ["--out", str(tmp_path / "bad2")] + wrong, expect=1)
        assert "nothing was done" in capsys.readouterr().out and not os.path.exists(str(tmp_path / "bad2"))
    # --target: a cell refined against its own G(r) gives the lines of the run above, against the G(r) of the other cell not
    pair = ["--restore", held[0], held[0], "--target", held[0], held[1]]
    run_tool(monkeypatch, gen + ["--out", str(tmp_path / "x")] + pair + ["--guided-only", "--guide", "2", "--start-sigma", "0.5", "0.1"])
    said = capsys.readouterr().out
    assert "--guided-only: no runs without the guidance" in said and "with the guidance (2 structures)" in said
    x = list(csv.DictReader(open(str(tmp_path / "x" / "samples.csv"))))
    assert [r["kind"] for r in x] == ["reference", "rattled", "guided from 0.1", "guided from 0.5"] * 2
    for r1 in x[:4]:
        r2 = [r for r in ext[:8] if r["kind"] == r1["kind"]][0]
        assert all(r1[k] == r2[k] for k in r1 if k != "note"), (r1, r2)
    names = [os.path.basename(h) for h in held]
    assert "target " + names[0] in x[0]["note"] and "target " + names[1] in x[4]["note"] and float(x[4]["rw"]) > 0
    assert any(x[4 + i]["rw"] != x[i]["rw"] for i in (2, 3))
    for wrong in (["--target", held[0]], ["--restore"] + held + ["--target"] + held + held[:1] + ["--start-sigma", "0.5"]):
        run_tool(monkeypatch, gen + ["--out", str(tmp_path / "bad3")] + wrong, expect=1)
        assert "nothing was done" in capsys.readouterr().out and not os.path.exists(str(tmp_path / "bad3"))
    # --target-gr: a measured curve; here the G(r) of the first cell as an instrument gives it (Q_max, damping, broadening,
    # a domain of 40 A), on a scale of its own and with every distance 1 % longer
    from cshdiff import SYMBOLS
    from cshdiff.heavy import heavy_item
    from cshdiff.io import read_poscar
    from cshdiff.pdf import PDF
    spec = importlib.util.spec_from_file_location("a11_train_denoiser", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    item = heavy_item(*read_poscar(held[0]))
    op = PDF(SYMBOLS, r_max=10.0, dr=0.02, sigma=0.10, radiation="xray", qmax=16.0, mode="qspace", qdamp=0.04, qbroad=0.05, sp_diameter=40.0)
    r = np.arange(0.9, 9.9001, 0.05)
    values = 0.8 * mod.spline(op.r.numpy(), op(item["x"].double(), item["cell"].double(), item["species"]).numpy(), r / 1.01)
    curve = str(tmp_path / "m.gr")
    with open(curve, "w") as f:
        f.write("# made for this test: not a measurement\n# name: made\n# ca_si: 0\n# qmax: 16\n# qdamp: 0.04\n# qbroad: 0.05\n")
        f.write("# start: 0.9\n# step: 0.05\n" + " ".join("%.4f" % v for v in values) + "\n")
    tried = ["--pdf-rmin", "1", "--gr-width", "0.07", "0.1", "--gr-delta2", "0", "2", "--gr-domain", "0", "40", "--gr-stretch", "1", "1.01"]
    run_tool(monkeypatch, gen + ["--out", str(tmp_path / "m"), "--restore"] + held + ["--target-gr", curve, "--guided-only", "--guide", "1",
                                                                                     "--start-sigma", "0.1"] + tried)
    said = capsys.readouterr().out
    assert "--target-gr: Rw and the guidance compare with the measured G(r)" in said and "no runs without the guidance" in said
    m = list(csv.DictReader(open(str(tmp_path / "m" / "samples.csv"))))
    assert [row["kind"] for row in m] == ["reference", "rattled", "guided from 0.1", "reference", "rattled"]
    assert "measured target made: Ca/Si 0, Qmax 16; fitted: width 0.10 A, delta2 0 A2, domain 40 A, length scale 1.010, scale 0.8" in m[0]["note"]
    assert float(m[0]["rw"]) < 0.01 < float(m[3]["rw"]) and "fitted: width" in m[2]["note"] and float(m[2]["rw"]) > 0
    two = str(tmp_path / "two.gr")                                            # the same curve as two columns under a line of titles
    with open(two, "w") as f:
        f.write("# qmax: 16\nr G\n" + "".join("%.2f %.4f\n" % pair for pair in zip(r, values)))
    c = mod.read_gr(two)
    assert c["name"] == "two.gr" and c["qdamp"] == 0 and len(c["r"]) == len(r) and abs(c["g"] - np.round(values, 4)).max() < 1e-9
    for wrong in (["--target-gr", curve], ["--restore"] + held + ["--target", held[0], "--target-gr", curve, "--start-sigma", "0.5"],
                  ["--restore"] + held + ["--target-gr", str(tmp_path / "none.gr"), "--start-sigma", "0.5"],
                  ["--restore"] + held + ["--target-gr", curve, "--start-sigma", "0.5", "--pdf-rmin", "9.5"]):
        run_tool(monkeypatch, gen + ["--out", str(tmp_path / "bad4")] + wrong, expect=1)
        assert "nothing was done" in capsys.readouterr().out and not os.path.exists(str(tmp_path / "bad4"))


def test_structures_travel_as_one_file(tmp_path, monkeypatch, capsys):
    """--save-frames writes what was read; a training from that file takes the same steps as one from the files."""
    write_cells(str(tmp_path), 12)
    small = ["--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2", "--eval-every", "3", "--eval-n", "2", "--steps", "6", "--seed", "3"]
    bundle = str(tmp_path / "set" / "frames.npz")
    run_tool(monkeypatch, ["--poscar", str(tmp_path / "q*.vasp"), "--out", str(tmp_path / "none"), "--save-frames", bundle])
    assert os.path.isfile(bundle) and not os.path.exists(str(tmp_path / "none" / "model.pt"))
    z = np.load(bundle, allow_pickle=False)
    assert z["names"].tolist() == ["q%02d.vasp" % k for k in range(12)] and int(z["n_atoms"].sum()) == len(z["pos"]) == 12 * 9
    said = capsys.readouterr().out
    run_tool(monkeypatch, small + ["--poscar", str(tmp_path / "q*.vasp"), "--out", str(tmp_path / "a")])
    run_tool(monkeypatch, small + ["--frames", bundle, "--out", str(tmp_path / "b")])
    assert said.split("sha256/16 ")[1][:16] == capsys.readouterr().out.split("sha256/16 ")[1][:16]      # the same file, by its checksum
    rows = [list(csv.reader(open(str(tmp_path / k / "train_log.csv")))) for k in ("a", "b")]
    assert len(rows[0]) == 3
    for ra, rb in zip(rows[0][1:], rows[1][1:]):
        assert ra[:1] + ra[2:] == rb[:1] + rb[2:]                             # every column but the minutes, as written
    one, two = [torch.load(str(tmp_path / k / "model.pt"), map_location="cpu") for k in ("a", "b")]
    assert all(torch.equal(one["model"][k], two["model"][k]) for k in one["model"])


def test_the_file_of_structures_is_read_once(tmp_path, monkeypatch, capsys):
    """Each array of the file is unpacked once and every structure owns its rows. An earlier version asked the file again for
    every structure and kept a slice of the whole position array each time: one copy of that array per structure,
    17 GB for the 1,886 structures of the first training set, and minutes of reading."""
    import argparse
    spec = importlib.util.spec_from_file_location("a11_train_denoiser", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    frames = [("s%03d" % k, ["Ca", "Si", "O", "O", "H"] * (2 + k % 3), rng.normal(size=(5 * (2 + k % 3), 3)), np.eye(3) * (9.0 + k))
              for k in range(300)]
    path = str(tmp_path / "set.npz")
    mod.save_frames(frames, path)
    asked = []
    real = np.lib.npyio.NpzFile.__getitem__
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", lambda self, key: (asked.append(key), real(self, key))[1])
    back = mod.read_frames(argparse.Namespace(frames=path, deepmd="", poscar=[]))
    assert sorted(asked) == ["cells", "n_atoms", "names", "pos", "symbols"]
    assert len(back) == 300
    for (name, sym, pos, cell), (name2, sym2, pos2, cell2) in zip(frames, back):
        assert name == name2 and sym == sym2 and np.array_equal(pos, pos2) and np.array_equal(cell, cell2)
        assert pos2.base is None and cell2.base is None


def test_a_gpu_that_is_not_there_is_refused(tmp_path, monkeypatch, capsys):
    write_cells(str(tmp_path), 4)
    missing = "cuda:%d" % torch.cuda.device_count() if torch.cuda.is_available() else "cuda"
    run_tool(monkeypatch, ["--poscar", str(tmp_path / "q*.vasp"), "--out", str(tmp_path / "run"), "--steps", "2", "--device", missing], expect=1)
    assert "nothing was done" in capsys.readouterr().out
    assert not os.path.exists(str(tmp_path / "run" / "model.pt"))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU here"))])
def test_training_and_generation_on_a_device(tmp_path, monkeypatch, device):
    """The same short training on the CPU and on the device: the same batches and noise, so nearly the same losses;
    a model stopped on the device goes on on the CPU; the device generates, with and without guidance."""
    write_cells(str(tmp_path), 12)
    common = ["--poscar", str(tmp_path / "q*.vasp"), "--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2",
              "--eval-every", "2", "--eval-n", "2", "--steps", "4", "--seed", "5"]
    a, b, c = str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c")
    run_tool(monkeypatch, common + ["--out", a])
    run_tool(monkeypatch, common + ["--out", b, "--device", device])
    rows_a, rows_b = (list(csv.reader(open(os.path.join(d, "train_log.csv")))) for d in (a, b))
    assert [r[0] for r in rows_b] == ["step", "2", "4"]
    for r1, r2 in zip(rows_a[1:], rows_b[1:]):
        assert np.allclose([float(v) for v in r1[2:]], [float(v) for v in r2[2:]], atol=5e-3), (r1, r2)
    run_tool(monkeypatch, common + ["--out", c, "--device", device, "--job-steps", "2"])
    run_tool(monkeypatch, common + ["--out", c, "--resume"])                   # stopped on the device, continued on the CPU
    one, two = torch.load(os.path.join(a, "model.pt"), map_location="cpu"), torch.load(os.path.join(c, "model.pt"), map_location="cpu")
    assert one["step"] == two["step"] == 4
    for k in one["ema"]:
        assert torch.allclose(one["ema"][k], two["ema"][k], rtol=2e-2, atol=2e-3), k
    out = str(tmp_path / "gen")
    run_tool(monkeypatch, common[:2] + ["--seed", "5", "--out", out, "--load", os.path.join(b, "model.pt"), "--steps", "0", "--sample", "1",
                                        "--guide", "1", "--sample-steps", "6", "--device", device])
    assert sorted(os.listdir(os.path.join(out, "samples"))) == ["gen_00.vasp", "gui_00.vasp", "ref_00.vasp"]
    rows = list(csv.DictReader(open(os.path.join(out, "samples.csv"))))
    assert [r["kind"] for r in rows] == ["held out", "rattled", "generated", "guided"]
    assert all(float(r["rw"]) == float(r["rw"]) for r in rows)                 # every Rw is a number
