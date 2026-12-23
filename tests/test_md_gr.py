"""G(r) averaged over a run (tools/md_gr.py): the inputs of the runs are written, the frames of a run are read back and
followed through the periodic boundaries, the average over frames in which every atom moves on its own is the G(r) of
a static structure with wider peaks, and a curve made from a structure is found again with its terms. With --npt the
cell is free: the input asks for the barostat, every frame is read with its own cell, and a run whose cell has
shrunk is compared in its mean cell."""
import csv
import importlib.util
import json
import os
import sys

import numpy as np
import torch

import mineral_cifs as C
from cshdiff import SYMBOLS
from cshdiff.heavy import HEAVY
from cshdiff.minerals import build
from cshdiff.pdf import PDF

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "md_gr.py")
IMAGES = np.array([[a, b, c] for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4)])


def tool():
    spec = importlib.util.spec_from_file_location("a11_md_gr", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_tool(monkeypatch, args, expect=0):
    """Run tools/md_gr.py in this process; the number of threads of torch is put back afterwards."""
    mod = tool()
    monkeypatch.setattr(sys, "argv", [TOOL] + [str(a) for a in args])
    threads = torch.get_num_threads()
    try:
        assert mod.main() == expect
    finally:
        torch.set_num_threads(threads)
    return mod


def tobermorite(path, n=(1, 1, 1)):
    """The heavy atoms of tobermorite 14 A (n cells) as a POSCAR-type file -> symbols, positions, cell. With n = (2, 2, 1)
    every cell vector is longer than 13 A: no atom meets its own image inside 10 A (such a pair has no width in a run)."""
    res = build(C.TOBERMORITE_14, n=n, seed=3)
    sym, pos, cell = np.array(res["symbols"]), np.array(res["pos"]), np.array(res["cell"])
    order = np.concatenate([np.flatnonzero(sym == e) for e in ("Ca", "Si", "O")])     # the order of the file
    sym, pos = sym[order], pos[order]
    with open(path, "w") as f:
        f.write("tobermorite 14 A, heavy atoms\n1.0\n" + "".join("%.10f %.10f %.10f\n" % tuple(v) for v in cell))
        f.write("Ca Si O\n%d %d %d\nCartesian\n" % tuple((sym == e).sum() for e in ("Ca", "Si", "O")))
        for e in ("Ca", "Si", "O"):
            f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in pos[sym == e]))
    return sym, pos, cell


def write_dump(path, steps, frames, cell, origin=(0.0, 0.0, 0.0), order=None, cut=False):
    """Frames as LAMMPS writes them (dump custom id type x y z, triclinic box): atoms inside the box, in the given order.
    cell is one cell for all frames or one per frame (m, 3, 3). With cut, a last snapshot follows that ends in the middle."""
    cells = np.broadcast_to(np.asarray(cell, dtype=float), (len(steps), 3, 3))
    with open(path, "w") as f:
        for step, x, cell in zip(steps, frames, cells):
            (lx, _, _), (xy, ly, _), (xz, yz, lz) = cell
            inv = np.linalg.inv(cell)
            s = x @ inv
            x = (s - np.floor(s)) @ cell + np.asarray(origin)
            ids = np.arange(len(x)) if order is None else order
            f.write("ITEM: TIMESTEP\n%d\nITEM: NUMBER OF ATOMS\n%d\nITEM: BOX BOUNDS xy xz yz pp pp pp\n" % (step, len(x)))
            f.write("%.16e %.16e %.16e\n" % (origin[0] + min(0.0, xy, xz, xy + xz), origin[0] + lx + max(0.0, xy, xz, xy + xz), xy))
            f.write("%.16e %.16e %.16e\n" % (origin[1] + min(0.0, yz), origin[1] + ly + max(0.0, yz), xz))
            f.write("%.16e %.16e %.16e\nITEM: ATOMS id type x y z\n" % (origin[2], origin[2] + lz, yz))
            f.write("".join("%d 1 %.5f %.5f %.5f\n" % (k + 1, x[k, 0], x[k, 1], x[k, 2]) for k in ids))
        if cut:
            f.write("ITEM: TIMESTEP\n%d\nITEM: NUMBER OF ATOMS\n%d\nITEM: BOX BOUNDS xy xz yz pp pp pp\n0 1 0\n0 1 0\n0 1 0\n" % (steps[-1] + 1, len(x)))
            f.write("ITEM: ATOMS id type x y z\n1 1 0.5 0.5")


def test_inputs_of_the_runs(tmp_path, monkeypatch, capsys):
    sym, pos, cell = tobermorite(str(tmp_path / "tob__cell.vasp"))
    out = str(tmp_path / "runs")
    run_tool(monkeypatch, ["prepare", out, "--pb", "/somewhere/model.pb", "--copies", "2", "--steps", "40", "--settle", "10", "--dump-every", "5",
                           "--timeout", "00:01:00", str(tmp_path / "tob__cell.vasp"), "other=" + str(tmp_path / "tob__cell.vasp"),
                           str(tmp_path / "not_there.vasp"), "other=" + str(tmp_path / "tob__cell.vasp")])
    said = capsys.readouterr().out
    assert said.count("SKIPPED") == 2 and "name used twice" in said and "prepared 4 runs of 2 structures" in said
    names = open(os.path.join(out, "names.txt")).read().split()
    assert names == ["tob_c1", "tob_c2", "other_c1", "other_c2"]                 # the ending __cell of a file name is left out
    seeds = set()
    for name in names:
        text = open(os.path.join(out, name, "in.lmp")).read()
        assert "pair_style deepmd /somewhere/model.pb\npair_coeff * * Ca Si O H\n" in text and "\nrun 40\n" in text
        assert "timer timeout 00:01:00 every 100" in text and "fix md all nvt temp 300 300 0.05" in text and "timestep 0.0005" in text
        assert "velocity all create 600 " in text and "dump trj all custom 5 md_trj.dump id type x y z" in text
        meta = json.load(open(os.path.join(out, name, "meta.json")))
        seeds.add(meta["seed"])
        assert meta["symbols"] == [str(e) for e in sym] and meta["settle"] == 10 and meta["steps"] == 40 and meta["dump_every"] == 5
        L = np.array(meta["cell"])
        assert np.allclose(np.triu(L, 1), 0.0) and np.isclose(abs(np.linalg.det(L)), abs(np.linalg.det(cell)))
        assert np.allclose(np.sort(np.linalg.norm(IMAGES @ L, axis=1))[:14], np.sort(np.linalg.norm(IMAGES @ cell, axis=1))[:14])   # the same lattice
        data = open(os.path.join(out, name, "in.data")).read()
        assert "%d atoms\n4 atom types" % len(sym) in data
        atoms = np.array([ln.split() for ln in data.split("Atoms # atomic\n\n")[1].strip().split("\n")], dtype=float)
        assert [int(t) for t in atoms[:, 1]] == [1 + ["Ca", "Si", "O", "H"].index(s) for s in sym]
        s = atoms[:, 2:] @ np.linalg.inv(L)
        assert s.min() > -1e-9 and s.max() < 1.0                                # every atom inside the box
        # the same distances between the atoms as in the file: the cell was turned, not changed
        near = lambda x, c: np.linalg.norm((x[1:] - x[0])[:, None, :] + (IMAGES @ c)[None], axis=2).min(axis=1)
        assert np.allclose(near(atoms[:, 2:], L), near(pos, cell), atol=1e-6)
    assert len(seeds) == 4                                                      # every run starts with velocities of its own
    with open(str(tmp_path / "pair.txt"), "w") as f:
        f.write("pair_style lj/cut 2.5\npair_coeff * * 0.01 2.0\n")
    run_tool(monkeypatch, ["prepare", str(tmp_path / "toy"), "--pair-file", str(tmp_path / "pair.txt"), "--copies", "1", str(tmp_path / "tob__cell.vasp")])
    text = open(str(tmp_path / "toy" / "tob_c1" / "in.lmp")).read()
    assert "pair_style lj/cut 2.5\npair_coeff * * 0.01 2.0\nneighbor" in text and "deepmd" not in text and "\nrun 24000\n" in text
    run_tool(monkeypatch, ["prepare", str(tmp_path / "none"), str(tmp_path / "not_there.vasp")], expect=1)


def test_frames_are_read_and_followed(tmp_path):
    mod = tool()
    rng = np.random.default_rng(1)
    cell = np.array([[7.0, 0.0, 0.0], [-2.5, 6.0, 0.0], [1.5, -0.8, 9.0]])
    n, m = 12, 40
    start = rng.uniform(0, 1, (n, 3)) @ cell
    steps = np.arange(m) * 5
    drift = np.array([0.33, -0.21, 0.27])                                       # every atom crosses the box more than once
    true = start[None] + np.arange(m)[:, None, None] * drift[None, None] + rng.normal(0, 0.05, (m, n, 3))
    order = rng.permutation(n)
    path = str(tmp_path / "md_trj.dump")
    write_dump(path, steps, true, cell, origin=(1.0, -2.0, 0.5), order=order, cut=True)
    got_steps, frames = mod.read_frames(path)
    assert list(got_steps) == list(steps) and frames.shape == (m, n, 3)         # the snapshot that was cut short does not count
    s = frames @ np.linalg.inv(cell)
    assert s.min() > -1e-4 and s.max() < 1.0 + 1e-4                             # as written: inside the box, the origin taken out
    back = mod.unwrap(frames, cell)
    shift = np.round((back[0] - true[0]) @ np.linalg.inv(cell)) @ cell          # the first frame is known up to cell vectors
    assert np.abs(back - shift[None] - true).max() < 2e-5
    assert abs(mod.shortest_vector(cell) - 6.5) < 1e-9 and abs(mod.shortest_vector(np.diag([3.0, 4.0, 5.0])) - 3.0) < 1e-12
    with open(str(tmp_path / "lmp.out"), "w") as f:
        f.write("   Step   Temp   PotEng   Press\n   0  600  -1.0  0.0\nA11BEGIN md\nsome words\n   Step          Temp          PotEng         Press\n")
        f.write("".join("%10d %12.4f %14.6f %12.3f\n" % (k * 100, 300.0 + k, -5.0 - 0.01 * k, 1.0) for k in range(8)) + "Loop time of 1 on 1 procs\n")
    th = mod.thermo(str(tmp_path / "lmp.out"))
    assert th.shape == (8, 3) and th[0, 0] == 0 and th[-1, 1] == 307.0 and abs(th[-1, 2] + 5.07) < 1e-9
    assert mod.thermo(str(tmp_path / "none.out")).shape == (0, 3)


def test_the_average_over_frames_is_a_static_structure_with_wider_peaks(tmp_path):
    mod = tool()
    sym, pos, cell = tobermorite(str(tmp_path / "tob.vasp"), n=(2, 2, 1))
    assert mod.shortest_vector(cell) > 13.0
    species = torch.tensor([HEAVY.index(s) for s in sym])
    cell_t = torch.tensor(cell)
    counts, vol = torch.bincount(species, minlength=len(SYMBOLS)), torch.abs(torch.linalg.det(cell_t))
    move, kernel = 0.05, 0.04
    rng = np.random.default_rng(2)
    frames = pos[None] + rng.normal(0, move, (60, len(sym), 3))
    op = PDF(SYMBOLS, r_max=10.0, dr=0.02, sigma=kernel, radiation="xray", qmax=16.0, mode="qspace", qdamp=0.04)
    raw = [op.raw_histograms(torch.as_tensor(x), cell_t, species) for x in frames[:4]]
    each = torch.stack([op(torch.as_tensor(x), cell_t, species) for x in frames[:4]])
    # G(r) is linear in the raw histograms: the mean G(r) of frames is the G(r) of their mean histogram
    assert torch.allclose(op.from_histograms(raw[0], counts, vol), each[0], atol=1e-12)
    assert torch.allclose(op.from_histograms(torch.stack(raw).mean(0), counts, vol), each.mean(0), atol=1e-10)
    hist = torch.stack(raw).sum(0)
    for x in frames[4:]:
        hist += op.raw_histograms(torch.as_tensor(x), cell_t, species)
    average = op.from_histograms(hist / len(frames), counts, vol)
    inside = op.r >= 1.0
    rw = lambda a, b: float(torch.sqrt(((a - b)[inside] ** 2).sum() / (b[inside] ** 2).sum()))
    static = lambda width: PDF(SYMBOLS, r_max=10.0, dr=0.02, sigma=width, radiation="xray", qmax=16.0, mode="qspace", qdamp=0.04)(
        torch.as_tensor(pos), cell_t, species)
    # two atoms that move on their own: the variance of their distance is twice that of one atom
    wide = float(np.sqrt(kernel ** 2 + 2 * move ** 2))
    assert rw(average, static(wide)) < 0.03
    assert rw(average, static(kernel)) > 0.15 and rw(average, static(0.9 * wide)) > 0.04 and rw(average, static(1.1 * wide)) > 0.04
    # the spread of a pair in the frames is what the tool reports as its width
    sp = species.numpy()
    st = mod.bond_stats(pos, frames, cell, sp, HEAVY.index("Si"), HEAVY.index("O"), 2.15)
    assert st[3] == 4 * int((sym == "Si").sum()) and abs(st[1] - np.sqrt(2) * move) < 0.006 and 1.55 < st[0] < 1.72


def test_a_curve_made_from_the_structure_is_found(tmp_path, monkeypatch, capsys):
    mod = tool()
    sym, pos, cell = tobermorite(str(tmp_path / "tob__cell.vasp"), n=(2, 2, 1))
    out = str(tmp_path / "runs")
    run_tool(monkeypatch, ["prepare", out, "--copies", "2", "--steps", "500", "--settle", "100", "--dump-every", "20",
                           str(tmp_path / "tob__cell.vasp"), "empty=" + str(tmp_path / "tob__cell.vasp")])
    meta = json.load(open(os.path.join(out, "tob_c1", "meta.json")))
    L = np.array(meta["cell"])
    start = np.array([[float(v) for v in ln.split()[2:]] for ln in
                      open(os.path.join(out, "tob_c1", "in.data")).read().split("Atoms # atomic\n\n")[1].strip().split("\n")])
    # the "measured" curve: G(r) of the start with the terms of an instrument, peaks 0.10 A wide, a domain of 40 A, on a scale of its
    # own and with every distance 1 % longer
    species = torch.tensor([HEAVY.index(s) for s in sym])
    op = PDF(SYMBOLS, r_max=10.0, dr=0.02, sigma=0.10, radiation="xray", qmax=16.0, mode="qspace", qdamp=0.04, qbroad=0.05, sp_diameter=40.0)
    r = np.arange(0.9, 9.9001, 0.05)
    values = 0.8 * mod.spline(op.r.numpy(), op(torch.as_tensor(start), torch.as_tensor(L), species).numpy(), r / 1.01)
    curve = str(tmp_path / "made.gr")
    with open(curve, "w") as f:
        f.write("# made for this test: not a measurement\n# name: made\n# qmax: 16\n# qdamp: 0.04\n# qbroad: 0.05\n# start: 0.9\n# step: 0.05\n")
        f.write(" ".join("%.4f" % v for v in values) + "\n")
    # two "runs": after the first 100 steps every atom moves on its own by 0.05 A per direction about its place, so that
    # a pair is as wide as the kernel 0.07 A makes a pair of the curve: 0.07^2 + 2 x 0.05^2 = 0.10^2
    steps = np.arange(0, 501, 20)
    for k, folder in enumerate(("tob_c1", "tob_c2")):
        rng = np.random.default_rng(10 + k)
        frames = start[None] + rng.normal(0, 0.0505, (len(steps), len(sym), 3))
        frames[0] = start
        write_dump(os.path.join(out, folder, "md_trj.dump"), steps, frames, L, order=rng.permutation(len(sym)), cut=(k == 1))
        with open(os.path.join(out, folder, "lmp.out"), "w") as f:
            f.write("A11BEGIN md\n   Step   Temp   PotEng   Press\n")
            f.write("".join("%8d %10.3f %14.6f %10.2f\n" % (s, 300.0 + 2 * k, -500.0 - 1e-4 * s, 0.0) for s in range(0, 501, 100)) + "A11END md\n")
    tried = ["--gr-width", "0.07", "0.1", "--gr-delta2", "0", "2", "--gr-domain", "0", "40", "--gr-stretch", "1", "1.01", "--md-width", "0.04", "0.07"]
    run_tool(monkeypatch, ["collect", out, "--curves", curve, str(tmp_path / "none.gr")] + tried)
    said = capsys.readouterr().out
    assert "curve left out" in said and "=== tob: %d atoms (%d heavy)" % (len(sym), len(sym)) in said
    assert "c1 21 frames (steps 100 to 500, 0.2 ps), T 300 K" in said and "c2 21 frames (steps 100 to 500, 0.2 ps), T 302 K" in said
    assert said.count("Q fractions of its mean structure as at the start") == 2
    assert "=== empty:" in said and "no run with frames: nothing to compare" in said and said.count("no frames") == 2
    rows = list(csv.DictReader(open(os.path.join(out, "md_gr_tob.csv"))))
    assert len(rows) == 1 and not os.path.exists(os.path.join(out, "md_gr_empty.csv"))
    row = rows[0]
    assert row["curve"] == "made" and row["copies"] == "2" and row["frames"] == "42" and float(row["temperature"]) == 301.0
    # as given: the terms of the curve come back
    assert float(row["given_rw"]) < 0.01 and float(row["given_width"]) == 0.1 and float(row["given_delta2"]) == 0 and row["given_domain"] == "40"
    assert float(row["given_stretch"]) == 1.01
    # the run average: the kernel that completes the width of the curve fits best, with the domain and the length scale of the curve
    assert float(row["run_kernel"]) == 0.07 and row["run_domain"] == "40" and float(row["run_stretch"]) == 1.01
    assert float(row["run_rw_kernel_0.07"]) < 0.06 and float(row["run_rw_kernel_0.04"]) > 1.5 * float(row["run_rw_kernel_0.07"])
    assert float(row["two_copies_rw"]) < 0.06 and float(row["mean_rw"]) < 0.05
    parts = [float(row["given_part_%d" % k]) for k in range(3)]
    assert abs(sum(parts) - float(row["given_rw"]) ** 2) < 1e-4                  # the parts of Rw^2 by range add up
    table = list(csv.reader(open(os.path.join(out, "curves", "tob__made.csv"))))
    assert table[0] == ["r", "measured_given", "computed_given", "measured_mean", "computed_mean", "measured_run", "computed_run"]
    t = np.array(table[1:], dtype=float)
    assert abs(t[0, 0] - 1.01) < 1e-9 and t[-1, 0] < 9.9 / 1.01 and np.abs(t[:, 1] - t[:, 2]).max() < 0.02 * np.abs(t[:, 1]).max()
    run_tool(monkeypatch, ["collect", out, "--curves", str(tmp_path / "none.gr")], expect=1)
    run_tool(monkeypatch, ["collect", out, "--curves", curve, "--only", "another"], expect=1)


def test_inputs_of_a_run_at_constant_pressure(tmp_path, monkeypatch, capsys):
    tobermorite(str(tmp_path / "tob__cell.vasp"))
    out = str(tmp_path / "runs")
    run_tool(monkeypatch, ["prepare", out, "--copies", "1", "--steps", "40", "--settle", "10", "--npt", "1.01325", str(tmp_path / "tob__cell.vasp")])
    assert "40 steps of 0.5 fs at 300 K and 1.01325 bar (cell free: tri)" in capsys.readouterr().out
    text = open(os.path.join(out, "tob_c1", "in.lmp")).read()
    assert "fix md all npt temp 300 300 0.05 tri 1.01325 1.01325 0.5 flip no\n" in text and " nvt " not in text
    assert "thermo_style custom step temp pe press vol cella cellb cellc cellalpha cellbeta cellgamma\n" in text
    assert json.load(open(os.path.join(out, "tob_c1", "meta.json")))["npt"] == 1.01325
    run_tool(monkeypatch, ["prepare", str(tmp_path / "z"), "--copies", "1", "--npt", "0", "--npt-style", "z", "--pdamp", "1.0", str(tmp_path / "tob__cell.vasp")])
    assert "fix md all npt temp 300 300 0.05 z 0 0 1.0\n" in open(str(tmp_path / "z" / "tob_c1" / "in.lmp")).read()
    # without --npt nothing of this is written: the input of a run at fixed cell is what it was
    run_tool(monkeypatch, ["prepare", str(tmp_path / "nvt"), "--copies", "1", str(tmp_path / "tob__cell.vasp")])
    text = open(str(tmp_path / "nvt" / "tob_c1" / "in.lmp")).read()
    assert "thermo_style custom step temp pe press\n" in text and "fix md all nvt temp 300 300 0.05\n" in text
    assert "npt" not in json.load(open(str(tmp_path / "nvt" / "tob_c1" / "meta.json")))


def test_frames_of_a_moving_cell_are_read_and_followed(tmp_path):
    mod = tool()
    rng = np.random.default_rng(4)
    cell = np.array([[7.0, 0.0, 0.0], [-2.5, 6.0, 0.0], [1.5, -0.8, 9.0]])
    n, m = 12, 30
    cells = np.array([cell * np.array([1.0 + 0.002 * k, 1.0 - 0.001 * k, 1.0 - 0.004 * k])[:, None] + np.array([[0, 0, 0], [0.01 * k, 0, 0], [0.02 * k, -0.01 * k, 0]])
                      for k in range(m)])                                       # lengths and tilts change from frame to frame
    f_true = rng.uniform(0, 1, (n, 3))[None] + np.arange(m)[:, None, None] * np.array([0.045, -0.03, 0.035])[None, None] + rng.normal(0, 0.004, (m, n, 3))
    frames = np.einsum("kni,kij->knj", f_true, cells)
    path = str(tmp_path / "md_trj.dump")
    write_dump(path, np.arange(m) * 5, frames, cells, origin=(1.0, -2.0, 0.5), order=rng.permutation(n), cut=True)
    steps, got, got_cells = mod.read_frames_cells(path)
    assert list(steps) == list(np.arange(m) * 5) and got.shape == (m, n, 3) and np.abs(got_cells - cells).max() < 1e-9
    s = np.einsum("kni,kij->knj", got, np.linalg.inv(got_cells))
    assert s.min() > -1e-4 and s.max() < 1.0 + 1e-4
    steps2, got2 = mod.read_frames(path)                                        # the reading without the cells is what it was
    assert (steps2 == steps).all() and (got2 == got).all()
    back = mod.unwrap_cells(got, got_cells)
    assert np.abs(back - np.round(back[0] - f_true[0])[None] - f_true).max() < 1e-5
    assert np.allclose(mod.cell_heights(np.diag([3.0, 4.0, 5.0])), [3.0, 4.0, 5.0]) and abs(mod.cell_heights(cell)[2] - 9.0) < 1e-12
    with open(str(tmp_path / "lmp.out"), "w") as f:
        f.write("A11BEGIN md\n   Step   Temp   PotEng   Press   Volume   Cella   Cellb   Cellc   CellAlpha   CellBeta   CellGamma\n")
        f.write("".join("%8d %8.2f %12.5f %9.2f %10.3f 13.4 13.5 %7.3f 96.0 103.0 66.5\n" % (k * 100, 300.0 + k, -5.0 - 0.01 * k, 1.0, 4400.0 - k, 28.0 - 0.1 * k)
                        for k in range(8)) + "Loop time of 1 on 1 procs\nA11END md\n")
    names, table = mod.thermo_table(str(tmp_path / "lmp.out"))
    assert names[:5] == ["Step", "Temp", "PotEng", "Press", "Volume"] and table.shape == (8, 11) and table[-1, names.index("Cellc")] == 27.3
    th = mod.thermo(str(tmp_path / "lmp.out"))
    assert th.shape == (8, 3) and th[-1, 1] == 307.0 and abs(th[-1, 2] + 5.07) < 1e-9
    assert mod.thermo_table(str(tmp_path / "none.out"))[1].shape == (0, 4)


def test_a_run_whose_cell_has_shrunk_is_compared_in_its_mean_cell(tmp_path, monkeypatch, capsys):
    mod = tool()
    sym, pos, cell = tobermorite(str(tmp_path / "tob__cell.vasp"), n=(2, 2, 1))
    out = str(tmp_path / "runs")
    run_tool(monkeypatch, ["prepare", out, "--copies", "2", "--steps", "500", "--settle", "100", "--dump-every", "20", "--npt", "1.01325",
                           str(tmp_path / "tob__cell.vasp")])
    meta = json.load(open(os.path.join(out, "tob_c1", "meta.json")))
    L = np.array(meta["cell"])
    start = np.array([[float(v) for v in ln.split()[2:]] for ln in
                      open(os.path.join(out, "tob_c1", "in.data")).read().split("Atoms # atomic\n\n")[1].strip().split("\n")])
    species = torch.tensor([HEAVY.index(s) for s in sym])
    # the "measured" curve: G(r) of the structure in a cell that is 1 % smaller in every direction, peaks 0.10 A wide
    op = PDF(SYMBOLS, r_max=10.0, dr=0.02, sigma=0.10, radiation="xray", qmax=16.0, mode="qspace", qdamp=0.04, qbroad=0.05, sp_diameter=40.0)
    r = np.arange(0.9, 9.9001, 0.05)
    values = 0.8 * mod.spline(op.r.numpy(), op(torch.as_tensor(0.99 * start), torch.as_tensor(0.99 * L), species).numpy(), r)
    curve = str(tmp_path / "made.gr")
    with open(curve, "w") as f:
        f.write("# made for this test: not a measurement\n# name: made\n# qmax: 16\n# qdamp: 0.04\n# qbroad: 0.05\n# start: 0.9\n# step: 0.05\n")
        f.write(" ".join("%.4f" % v for v in values) + "\n")
    # two "runs": the first frame is the start; after it the cell is 1 % smaller (it breathes by 0.1 %) and every atom moves
    # on its own by 0.05 A per direction about its place in that cell
    steps = np.arange(0, 501, 20)
    f0 = start @ np.linalg.inv(L)
    for k, folder in enumerate(("tob_c1", "tob_c2")):
        rng = np.random.default_rng(20 + k)
        scale = 0.99 * (1.0 + 0.001 * np.sin(np.arange(len(steps))))
        scale[0] = 1.0
        cells = scale[:, None, None] * L[None]
        frames = np.einsum("ni,kij->knj", f0, cells) + rng.normal(0, 0.0505, (len(steps), len(sym), 3))
        frames[0] = start
        write_dump(os.path.join(out, folder, "md_trj.dump"), steps, frames, cells, order=rng.permutation(len(sym)))
        with open(os.path.join(out, folder, "lmp.out"), "w") as f:
            f.write("A11BEGIN md\n   Step   Temp   PotEng   Press   Volume   Cella   Cellb   Cellc   CellAlpha   CellBeta   CellGamma\n")
            f.write("".join("%8d %10.3f %14.6f %10.2f 4000.0 13.0 13.0 28.0 90.0 90.0 60.0\n" % (s, 300.0 + 2 * k, -500.0 - 1e-4 * s, 0.0) for s in range(0, 501, 100)))
            f.write("A11END md\n")
    tried = ["--gr-width", "0.07", "0.1", "--gr-delta2", "0", "2", "--gr-domain", "0", "40", "--gr-stretch", "0.99", "1", "1.01", "--md-width", "0.04", "0.07"]
    run_tool(monkeypatch, ["collect", out, "--curves", curve] + tried)
    said = capsys.readouterr().out
    assert "c1 21 frames (steps 100 to 500, 0.2 ps), T 300 K" in said and said.count("Q fractions of its mean structure as at the start") == 2
    h = mod.cell_heights(L)
    line = [ln for ln in said.split("\n") if "cell at 1.01325 bar" in ln][0]
    counted = scale[steps >= 100]                                               # the same in both runs
    assert "heights along the three cell vectors %s A at the start, %s A in the mean of the counted frames" % (
        " ".join("%.2f" % v for v in h), " ".join("%.2f" % v for v in counted.mean() * h)) in line
    assert "volume %+.2f %%" % (100.0 * ((counted ** 3).mean() - 1.0)) in line and abs(counted.mean() - 0.99) < 2e-4
    row = list(csv.DictReader(open(os.path.join(out, "md_gr_tob.csv"))))[0]
    assert row["copies"] == "2" and row["frames"] == "42"
    # as given: the structure of the file in its own cell, whose distances are 1 % longer than those of the curve
    assert float(row["given_rw"]) < 0.02 and float(row["given_stretch"]) == 0.99 and float(row["given_width"]) == 0.1 and row["given_domain"] == "40"
    # the mean structure and the run average stand in the mean cell: no length scale is needed
    assert float(row["mean_rw"]) < 0.05 and float(row["mean_stretch"]) == 1.0
    assert float(row["run_kernel"]) == 0.07 and float(row["run_stretch"]) == 1.0 and row["run_domain"] == "40"
    assert float(row["run_rw_kernel_0.07"]) < 0.06 and float(row["run_rw_kernel_0.04"]) > 1.5 * float(row["run_rw_kernel_0.07"])
    assert float(row["two_copies_rw"]) < 0.06
