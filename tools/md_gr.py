"""G(r) of a structure averaged over a run at constant temperature, against measured curves.

  python md_gr.py prepare OUT --pb MODEL.pb [options] ITEM ...
      ITEM is a POSCAR-type file; "name=ITEM" sets the name. Writes OUT/<name>_c<k>/in.data, in.lmp and meta.json
      for k = 1 .. --copies (the same start, other velocities) and the list OUT/names.txt of these folders.
  (cd OUT/<name>_c<k> && lmp -in in.lmp -log none -echo none > lmp.out 2>&1)        once per folder
  python md_gr.py collect OUT --curves CURVE [CURVE ...] [--only NAME ...] [options]
      prints one block per structure and writes OUT/md_gr_<name>.csv (one row per curve) and, for figures,
      OUT/curves/<name>__<curve>.csv (the measured curve and the three computed ones on the grid of the fit).

The run: LAMMPS with a DeePMD model, fixed cell, Nose-Hoover thermostat. The velocities start at twice the
temperature, because half of the kinetic energy of a relaxed structure goes into potential energy. Frames after
--settle steps count. A run that reaches the wall time limit (--timeout) ends early and its frames still count.
With --npt P (bar) the cell is free as well (Nose-Hoover barostat on all six cell components, or on fewer with
--npt-style): the thermo lines then carry the volume and the cell, every frame is read with its own cell, the mean
structure is formed from the fractional coordinates in the mean cell, and the run average takes every frame in
its own cell and the mean volume. "as given" stays the structure of the file in its own cell.

What is compared: the X-ray G(r) of the heavy atoms over --rmin to --rmax A, computed with the Q_max, the damping
and the broadening of the measurement, exactly as tools/train_denoiser.py --target-gr does. Rw is the profile
difference with the scale fitted. Three models of every structure:
  as given        the structure of the file (the first frame), with one peak width for all pairs. Fitted besides
                  the scale: peak width (--gr-width), sharpening of the near peaks (--gr-delta2), coherent domain
                  (--gr-domain), length scale (--gr-stretch). These are the numbers of the earlier fits.
  mean structure  the mean positions of the run, fitted in the same way.
  run average     the histograms of all frames averaged: every pair has the width and the shape that the run gives
                  it, correlated motion included. Fitted: scale, coherent domain, length scale. Every frame is
                  smoothed by a narrow kernel (--md-width). A classical run has no zero-point motion (its Si-O
                  peak at 300 K is too narrow by a factor of about 1.5), so wider kernels are tried as well; the
                  kernel that fits best says how much width the run leaves out. The broadening of the
                  measurement (qbroad) widens a pair at distance d by the factor sqrt(1 + qbroad^2 d^2); for the
                  run average the kernel grows with d so that a far pair, whose width is that of two atoms that
                  move independently (2 u^2 + kernel^2, u = the median rms move of an atom per direction), gets
                  this factor.
"two copies" is Rw between the run averages of the first two copies: the sampling error of a run average.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.connectivity import R0  # noqa: E402
from cshdiff.geometry import pair_distances, pair_index  # noqa: E402
from cshdiff.heavy import HEAVY  # noqa: E402
from cshdiff.pdf import PDF  # noqa: E402
from lmp_eval import to_lammps  # noqa: E402
from lmp_relax import ELEMS, MASS, load_item  # noqa: E402
from train_denoiser import metrics, read_gr, spline  # noqa: E402

TEMPLATE = """# A11: run of {name} at {temp} K for G(r) ({natoms} atoms, copy {copy})
units metal
boundary p p p
atom_style atomic
read_data in.data
{pair}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
timer timeout {timeout} every 100
thermo {thermo}
thermo_style custom step temp pe press{more}
thermo_modify flush yes
velocity all create {t_start} {seed} mom yes rot yes dist gaussian
fix md all {fix}
timestep {dt}
dump trj all custom {dump_every} md_trj.dump id type x y z
dump_modify trj sort id format float %.5f
print "A11BEGIN md"
run {steps}
print "A11END md"
undump trj
print "A11DONE"
"""
RANGES = ((0.0, 3.0), (3.0, 6.0), (6.0, 1e9))          # parts of the compared range in which the misfit is counted


# ---------------------------------------------------------------- prepare

def prepare(args):
    os.makedirs(args.out, exist_ok=True)
    if args.pair_file:
        pair = open(args.pair_file).read().strip()
    else:
        pair = "pair_style deepmd %s\npair_coeff * * %s" % (args.pb, " ".join(ELEMS))
    folders, seen = [], []
    for item in args.items:
        try:
            name, symbols, _, pos, cell, src = load_item(item)
            name = name[:-6] if name.endswith("__cell") else name
            bad = sorted(set(symbols) - set(ELEMS))
            if bad:
                raise ValueError("contains %s; the model has only %s" % (", ".join(bad), ", ".join(ELEMS)))
            if name in seen:
                raise ValueError("name used twice")
        except Exception as ex:
            print("SKIPPED %s: %s" % (item, ex))
            continue
        L, r, _ = to_lammps(cell, pos)
        ty = [ELEMS.index(s) + 1 for s in symbols]
        heights = abs(np.linalg.det(L)) / np.array([np.linalg.norm(np.cross(L[(k + 1) % 3], L[(k + 2) % 3])) for k in range(3)])
        for copy in range(1, args.copies + 1):
            d = os.path.join(args.out, "%s_c%d" % (name, copy))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "in.data"), "w") as f:
                f.write("A11 %s\n\n%d atoms\n%d atom types\n\n" % (name, len(ty), len(ELEMS)))
                f.write("0.0 %.10f xlo xhi\n0.0 %.10f ylo yhi\n0.0 %.10f zlo zhi\n" % (L[0, 0], L[1, 1], L[2, 2]))
                f.write("%.10f %.10f %.10f xy xz yz\n\nMasses\n\n" % (L[1, 0], L[2, 0], L[2, 1]))
                f.write("".join("%d %.4f\n" % (k + 1, MASS[e]) for k, e in enumerate(ELEMS)))
                f.write("\nAtoms # atomic\n\n")
                f.write("".join("%d %d %.10f %.10f %.10f\n" % (k + 1, ty[k], r[k, 0], r[k, 1], r[k, 2]) for k in range(len(ty))))
            seed = args.seed + 1000 * len(seen) + copy
            fix, more = "nvt temp %g %g %s" % (args.temp, args.temp, args.tdamp), ""
            if args.npt is not None:
                fix = "npt temp %g %g %s %s %g %g %s%s" % (args.temp, args.temp, args.tdamp, args.npt_style, args.npt, args.npt, args.pdamp,
                                                            " flip no" if args.npt_style == "tri" else "")
                more = " vol cella cellb cellc cellalpha cellbeta cellgamma"
            with open(os.path.join(d, "in.lmp"), "w") as f:
                f.write(TEMPLATE.format(name=name, natoms=len(ty), copy=copy, pair=pair, timeout=args.timeout, thermo=args.thermo,
                                        t_start="%g" % (2.0 * args.temp), temp="%g" % args.temp, seed=seed, fix=fix, more=more,
                                        dt="%g" % args.dt, dump_every=args.dump_every, steps=args.steps))
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(dict(dict(name=name, copy=copy, source=src, symbols=symbols, cell=L.tolist(), dt=args.dt, temp=args.temp,
                                    steps=args.steps, settle=args.settle, dump_every=args.dump_every, seed=seed),
                               **({} if args.npt is None else dict(npt=args.npt))), f)
            folders.append("%s_c%d" % (name, copy))
        seen.append(name)
        print("%-30s %4d atoms (%d heavy), %d copies, heights of the cell %s A, shortest cell vector %.2f A" % (
            name, len(ty), len(ty) - symbols.count("H"), args.copies, " ".join("%.2f" % h for h in heights), shortest_vector(L)))
    with open(os.path.join(args.out, "names.txt"), "w") as f:
        f.write("".join(n + "\n" for n in folders))
    print("prepared %d runs of %d structures in %s: %d steps of %g fs at %g K%s, a frame every %d steps, the first %d steps left out" % (
        len(folders), len(seen), args.out, args.steps, 1000 * args.dt, args.temp,
        "" if args.npt is None else " and %g bar (cell free: %s)" % (args.npt, args.npt_style), args.dump_every, args.settle))
    return 0 if folders else 1


def shortest_vector(cell):
    """Length of the shortest lattice vector: the closest that an atom comes to its own image."""
    k = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3) if (a, b, c) != (0, 0, 0)])
    return float(np.linalg.norm(k @ np.asarray(cell), axis=1).min())


# ---------------------------------------------------------------- collect

def read_frames(path):
    """All complete snapshots of a LAMMPS custom dump with id, x, y, z -> steps (m,), positions (m, n, 3) sorted by id
    with the origin of the box at zero."""
    return read_frames_cells(path)[:2]


def read_frames_cells(path):
    """As read_frames, and the cell of every snapshot (m, 3, 3; rows are the cell vectors, as LAMMPS holds them)."""
    with open(path, errors="replace") as f:
        lines = f.read().split("\n")
    steps, frames, cells = [], [], []
    for k in (k for k, ln in enumerate(lines) if ln.startswith("ITEM: TIMESTEP")):
        try:
            n = int(lines[k + 3])
            head = lines[k + 4].split()
            b = [[float(v) for v in lines[k + 5 + a].split()] for a in range(3)]
            if "xy" in head:
                xy, xz, yz = b[0][2], b[1][2], b[2][2]
                lo = [b[0][0] - min(0.0, xy, xz, xy + xz), b[1][0] - min(0.0, yz), b[2][0]]
                hi = [b[0][1] - max(0.0, xy, xz, xy + xz), b[1][1] - max(0.0, yz), b[2][1]]
            else:
                xy = xz = yz = 0.0
                lo, hi = [b[0][0], b[1][0], b[2][0]], [b[0][1], b[1][1], b[2][1]]
            cols = lines[k + 8].split()[2:]
            data = np.array(" ".join(lines[k + 9:k + 9 + n]).split(), dtype=float).reshape(n, len(cols))
            data = data[np.argsort(data[:, cols.index("id")], kind="stable")]
            pos = np.stack([data[:, cols.index(c)] - o for c, o in zip("xyz", lo)], axis=1)
        except (ValueError, IndexError):
            break                                                              # a snapshot that was cut short
        steps.append(int(lines[k + 1]))
        frames.append(pos)
        cells.append([[hi[0] - lo[0], 0.0, 0.0], [xy, hi[1] - lo[1], 0.0], [xz, yz, hi[2] - lo[2]]])
    return np.array(steps, dtype=int), np.array(frames).reshape(len(frames), -1, 3), np.array(cells, dtype=float).reshape(len(frames), 3, 3)


def unwrap(frames, cell):
    """Frames with every atom followed through the periodic boundaries, starting from the first frame."""
    inv = np.linalg.inv(cell)
    out = np.array(frames, dtype=float)
    for k in range(1, len(out)):
        f = (frames[k] - out[k - 1]) @ inv
        out[k] = out[k - 1] + (f - np.round(f)) @ cell
    return out


def unwrap_cells(frames, cells):
    """Frames of a run whose cell moves -> fractional coordinates (m, n, 3) with every atom followed through the
    periodic boundaries, starting from the first frame."""
    out = np.einsum("kni,kij->knj", np.asarray(frames, dtype=float), np.linalg.inv(cells))
    for k in range(1, len(out)):
        out[k] -= np.round(out[k] - out[k - 1])
    return out


def cell_heights(cell):
    """Distance between opposite faces of the cell along each cell vector."""
    c = np.asarray(cell, dtype=float)
    return abs(np.linalg.det(c)) / np.array([np.linalg.norm(np.cross(c[(k + 1) % 3], c[(k + 2) % 3])) for k in range(3)])


def thermo_table(path):
    """The thermo lines of the run from the output of LAMMPS -> the names of the columns as LAMMPS prints them
    (Step, Temp, PotEng, Press; with --npt also Volume, Cella, Cellb, Cellc, CellAlpha, CellBeta, CellGamma) and
    the values (lines, columns)."""
    try:
        text = open(path, errors="replace").read()
        text = text[text.index("A11BEGIN md"):]
    except (OSError, ValueError):
        return [], np.zeros((0, 4))
    names, rows = [], []
    for r in (ln.split() for ln in text.split("\n")):
        if not names and r[:1] == ["Step"]:
            names = r
        elif len(r) == (len(names) or 4) and re.fullmatch(r"\d+", r[0]):
            rows.append(r)
    try:
        return names, np.array(rows, dtype=float).reshape(-1, len(names) or 4)
    except ValueError:
        return names, np.zeros((0, len(names) or 4))


def thermo(path):
    """Step, temperature and potential energy of the run from the output of LAMMPS."""
    return thermo_table(path)[1][:, :3]


def bond_stats(x_start, frames, cell, sp, first, second, rc):
    """Pairs of the species first and second closer than rc at the start: their mean length over the frames, the
    width that the run gives one pair (rms over frames, mean over pairs), and the spread of the mean lengths."""
    xs, c = torch.as_tensor(x_start), torch.as_tensor(cell)
    i, j, s = pair_index(xs, c, rc)
    d0 = pair_distances(xs, c, i, j, s).numpy()
    i, j, s = i.numpy(), j.numpy(), s.numpy()
    m = (((sp[i] == first) & (sp[j] == second)) | ((sp[i] == second) & (sp[j] == first))) & (d0 < rc)
    if not m.any():
        return None
    i, j, shift = i[m], j[m], s[m] @ cell
    d = np.linalg.norm(frames[:, j] + shift[None] - frames[:, i], axis=2)       # (frames, pairs)
    return float(d.mean()), float(d.std(axis=0).mean()), float(d.mean(axis=0).std()), int(m.sum())


def measured(curve, r, args):
    """The measured curve on the grid at every length scale, and the points of the grid that are compared."""
    inside = (r >= args.rmin) & (r * min(args.gr_stretch) >= curve["r"][0]) & (r * max(args.gr_stretch) <= curve["r"][-1])
    on_grid = np.stack([spline(curve["r"], curve["g"], s * r[inside]) for s in args.gr_stretch])
    return torch.as_tensor(on_grid), torch.as_tensor(inside)


def fit(models, shape, on_grid, inside):
    """The lowest Rw over the model curves, the coherent domains and the length scales, with the scale fitted (a scale
    below zero does not count) -> Rw, number of the model, of the domain, of the length scale, the scale."""
    m = torch.stack([(g * e)[inside] for g in models for e in shape])
    mt, mm = (m @ on_grid.T).clamp(min=0.0), (m * m).sum(1).clamp(min=1e-30)
    r2 = (1.0 - mt ** 2 / (mm[:, None] * (on_grid ** 2).sum(1)[None, :])).clamp(min=0.0)
    a, b = divmod(int(r2.argmin()), r2.shape[1])
    return float(r2[a, b].sqrt()), a // len(shape), a % len(shape), b, float(mt[a, b] / mm[a])


def by_range(model, target, r):
    """The parts of Rw^2 that the ranges of r give (they add up to Rw^2)."""
    res, norm = (target - model) ** 2, float((target ** 2).sum())
    return [float(res[(r >= lo) & (r < hi)].sum()) / norm for lo, hi in RANGES]


def collect_one(out, name, folders, curves, args):
    meta = json.load(open(os.path.join(out, folders[0], "meta.json")))
    sym = np.array(meta["symbols"])
    heavy = sym != "H"
    sp_np = np.array([HEAVY.index(s) for s in sym[heavy]])
    species = torch.tensor(sp_np, dtype=torch.long)
    cell_np = np.array(meta["cell"], dtype=float)
    cell = torch.tensor(cell_np, dtype=torch.float64)
    counts = torch.bincount(species, minlength=len(SYMBOLS))
    vol = torch.abs(torch.linalg.det(cell))
    n_si = int((sym == "Si").sum())
    grid = PDF(SYMBOLS, r_max=args.rmax, dr=0.02, sigma=0.1)                   # for the grid and the raw histograms only
    r = grid.r.numpy()
    raw = lambda x: grid.raw_histograms(torch.as_tensor(x, dtype=torch.float64), cell, species)

    # ---- the frames of every copy
    npt = meta.get("npt") is not None                                          # the cell moves: every frame has its own
    x_start, runs, notes = None, [], []
    for folder in folders:
        d = os.path.join(out, folder)
        try:
            steps, frames, cells = read_frames_cells(os.path.join(d, "md_trj.dump"))
        except OSError:
            notes.append("%s: no frames" % folder)
            continue
        if not len(steps) or frames.shape[1] != len(sym):
            notes.append("%s: no complete frame" % folder)
            continue
        if npt:
            frac = unwrap_cells(frames, cells)[:, heavy]
            frames = np.einsum("kni,kij->knj", frac, cells)
        else:
            frames = unwrap(frames, cell_np)[:, heavy]
        if x_start is None:
            x_start = frames[0]
            f_start = frac[0] if npt else None
        keep = steps >= meta["settle"]
        if keep.sum() < 2:
            notes.append("%s: %d frames, none after the first %d steps" % (folder, len(steps), meta["settle"]))
            continue
        th = thermo(os.path.join(d, "lmp.out"))
        th = th[th[:, 0] >= meta["settle"]] if len(th) else th
        hist = torch.zeros_like(raw(frames[0]))
        if npt:
            for x, c in zip(frames[keep], cells[keep]):
                hist += grid.raw_histograms(torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(c, dtype=torch.float64), species)
            c_mean = cells[keep].mean(0)
            mean = metrics(species, torch.as_tensor(frac[keep].mean(0) @ c_mean), torch.as_tensor(c_mean))
        else:
            for x in frames[keep]:
                hist += raw(x)
            mean = metrics(species, torch.as_tensor(frames[keep].mean(0)), cell)
        q4 = len(th) // 4                                                      # potential energy: last quarter against the second one
        runs.append(dict(folder=folder, frames=frames[keep], hist=hist / int(keep.sum()), last_step=int(steps[-1]), n=int(keep.sum()),
                         temp=float(th[:, 1].mean()) if len(th) else float("nan"),
                         drift=1e3 * float(th[-q4:, 2].mean() - th[q4:2 * q4, 2].mean()) / len(sym) if q4 else float("nan"),
                         mean=mean, **(dict(frac=frac[keep], cells=cells[keep]) if npt else {})))
    print("=== %s: %d atoms (%d heavy), Ca/Si %.2f, shortest cell vector %.2f A" % (
        name, len(sym), int(heavy.sum()), (sym == "Ca").sum() / max(n_si, 1), shortest_vector(cell_np)))
    for note in notes:
        print("    note: " + note)
    if not runs:
        print("    no run with frames: nothing to compare")
        return []
    m_start = metrics(species, torch.as_tensor(x_start), cell)
    same = lambda m: all(abs(m[k] - m_start[k]) < 1e-6 for k in ("q0", "q1", "q2", "q3", "si4"))
    every = meta["dump_every"] * meta["dt"]
    print("    runs: %s" % "; ".join("%s %d frames (steps %d to %d, %.1f ps), T %.0f K, potential energy of the last quarter against the second "
                                     "%+.1f meV/atom, Q fractions of its mean structure %s" % (
        q["folder"][len(name) + 1:], q["n"], meta["settle"], q["last_step"], (q["n"] - 1) * every, q["temp"], q["drift"],
        "as at the start" if same(q["mean"]) else "CHANGED (Q1 Q2 Q3 %.0f %.0f %.0f %%, Si with four O %.0f %%; at the start %.0f %.0f %.0f %%, %.0f %%)" % tuple(
            100 * m[k] for m in (q["mean"], m_start) for k in ("q1", "q2", "q3", "si4"))) for q in runs))
    if npt:           # the mean cell of the counted frames; the frames, the start and the moves are taken in this cell
        cells = np.concatenate([q["cells"] for q in runs])
        cell_np = cells.mean(0)
        frames, x_start_m = np.concatenate([q["frac"] for q in runs]) @ cell_np, f_start @ cell_np
        cell_mean, vols = torch.tensor(cell_np, dtype=torch.float64), np.abs(np.linalg.det(cells))
        for q in runs:
            q["vol"] = torch.tensor(float(np.abs(np.linalg.det(q["cells"])).mean()), dtype=torch.float64)
        h0, h1 = cell_heights(meta["cell"]), cell_heights(cell_np)
        print("    cell at %g bar: heights along the three cell vectors %s A at the start, %s A in the mean of the counted frames; "
              "volume %+.2f %%, density %.3f g/cm3" % (meta["npt"], " ".join("%.2f" % v for v in h0), " ".join("%.2f" % v for v in h1),
                                                   100.0 * (vols.mean() / float(vol) - 1.0), sum(MASS[e] for e in sym) / vols.mean() * 1.66053907))
        vol = torch.tensor(float(vols.mean()), dtype=torch.float64)
    else:
        frames, x_start_m, cell_mean = np.concatenate([q["frames"] for q in runs]), x_start, cell
    x_mean = frames.mean(0)
    dev = frames - x_mean[None]
    u2 = float(np.median((dev ** 2).mean(axis=(0, 2))))                        # per atom: mean square move per direction; the median atom
    print("    rms move about the mean position, per direction: %s A, the median atom %.3f A; mean structure against the start: %.3f A" % (
        ", ".join("%s %.3f" % (e, np.sqrt((dev[:, sp_np == HEAVY.index(e)] ** 2).mean())) for e in ("Ca", "Si", "O") if (sp_np == HEAVY.index(e)).any()),
        np.sqrt(u2), np.sqrt(((x_mean - x_start_m) ** 2).mean())))
    for what, a, b, rc in (("Si-O", "Si", "O", R0["SiO"]), ("Ca-O", "Ca", "O", R0["CaO"])):
        st = bond_stats(x_start_m, frames, cell_np, sp_np, HEAVY.index(a), HEAVY.index(b), rc)
        if st:
            print("    %s pairs closer than %.2f A at the start (%d): mean length %.3f A, width of one pair in the run %.3f A, spread of the "
                  "mean lengths %.3f A" % (what, rc, st[3], st[0], st[1], st[2]))
    total = sum(q["n"] for q in runs)
    hist = sum(q["hist"] * (q["n"] / total) for q in runs)

    # ---- the three models against every curve
    shape = [torch.ones_like(grid.r) if not d else 1.0 - 1.5 * (grid.r / d).clamp(max=1.0) + 0.5 * (grid.r / d).clamp(max=1.0) ** 3
             for d in args.gr_domain]
    dom = lambda k: "%g" % args.gr_domain[k] if args.gr_domain[k] else "none"
    ops, rows = {}, []
    os.makedirs(os.path.join(out, "curves"), exist_ok=True)
    print("    %-12s | %-34s | %-34s | run average, Rw with kernel %s A; best: kernel, domain, length scale | two copies | parts of Rw^2 below 3 A, "
          "3 to 6 A, above: as given > run average" % ("curve", "as given: Rw (width, delta2, domain,", "mean structure: Rw (the same terms)",
                                                       " ".join("%g" % w for w in args.md_width)))
    print("    %-12s | %-34s |" % ("", "length scale)"))
    for curve in curves:
        key = (curve["qmax"], curve["qdamp"], curve["qbroad"])
        if key not in ops:
            mk = lambda w, d2, qb, key=key: PDF(SYMBOLS, r_max=args.rmax, dr=0.02, sigma=w, radiation="xray", qmax=key[0], mode="qspace",
                                                qdamp=key[1], qbroad=qb, delta2=d2)
            one = [(w, d2, mk(w, d2, key[2])) for w in args.gr_width for d2 in args.gr_delta2]
            run = [mk(w, 0.0, key[2] * float(np.sqrt(1.0 + 2.0 * u2 / w ** 2))) for w in args.md_width]
            xs, xm = torch.as_tensor(x_start), torch.as_tensor(x_mean)
            ops[key] = dict(one=one, given=[o(xs, cell, species) for _, _, o in one], mean=[o(xm, cell_mean, species) for _, _, o in one],
                            run=[o.from_histograms(hist, counts, vol) for o in run],
                            copies=[[o.from_histograms(q["hist"], counts, q.get("vol", vol)) for q in runs[:2]] for o in run[:1]])
        o = ops[key]
        on_grid, inside = measured(curve, r, args)
        rin = r[inside.numpy()]
        res = {}
        for what in ("given", "mean"):
            rw, a, b, c, scale = fit(o[what], shape, on_grid, inside)
            res[what] = dict(rw=rw, width=o["one"][a][0], delta2=o["one"][a][1], domain=dom(b), stretch=args.gr_stretch[c],
                             model=(scale * o[what][a] * shape[b])[inside].numpy(), target=on_grid[c].numpy())
        per = [fit([g], shape, on_grid, inside) for g in o["run"]]
        k = int(np.argmin([p[0] for p in per]))
        rw, _, b, c, scale = per[k]
        res["run"] = dict(rw=rw, width=args.md_width[k], domain=dom(b), stretch=args.gr_stretch[c],
                          model=(scale * o["run"][k] * shape[b])[inside].numpy(), target=on_grid[c].numpy())
        if len(runs) > 1:
            g1, g2 = (g[inside] for g in o["copies"][0])
            s = float((g1 * g2).sum() / (g2 * g2).sum().clamp(min=1e-30))
            two = float(torch.sqrt(((g1 - s * g2) ** 2).sum() / (g1 ** 2).sum().clamp(min=1e-30)))
        else:
            two = float("nan")
        parts = {what: by_range(res[what]["model"], res[what]["target"], rin) for what in ("given", "run")}
        said = lambda q: "%.3f (%.2f, %g, %s, %.3f)" % (q["rw"], q["width"], q["delta2"], q["domain"], q["stretch"])
        print("    %-12s | %-34s | %-34s | %s; best %.3f: %.2f, %s, %.3f | %s | %s > %s" % (
            curve["name"].replace("CSH_", "")[:12], said(res["given"]), said(res["mean"]), " ".join("%.3f" % p[0] for p in per),
            res["run"]["rw"], res["run"]["width"], res["run"]["domain"], res["run"]["stretch"], "%.3f" % two if two == two else "-",
            " ".join("%.3f" % v for v in parts["given"]), " ".join("%.3f" % v for v in parts["run"])), flush=True)
        rows.append([name, curve["name"], len(runs), total, round(float(np.mean([q["temp"] for q in runs])), 1)]
                    + [round(res["given"][k2], 4) if k2 != "domain" else res["given"][k2] for k2 in ("rw", "width", "delta2", "domain", "stretch")]
                    + [round(res["mean"][k2], 4) if k2 != "domain" else res["mean"][k2] for k2 in ("rw", "width", "delta2", "domain", "stretch")]
                    + [round(p[0], 4) for p in per] + [args.md_width[k], res["run"]["domain"], res["run"]["stretch"],
                                                      round(two, 4) if two == two else ""]
                    + [round(v, 4) for v in parts["given"]] + [round(v, 4) for v in parts["run"]])
        with open(os.path.join(out, "curves", "%s__%s.csv" % (name, re.sub(r"[^A-Za-z0-9_.+-]", "_", curve["name"]))), "w", newline="") as f:
            w = csv.writer(f)                    # per model: the measured curve read at (its length scale) x r, and the computed one
            w.writerow(["r"] + ["%s_%s" % (a, what) for what in ("given", "mean", "run") for a in ("measured", "computed")])
            w.writerows([["%.2f" % rin[k]] + ["%.3f" % res[what][a][k] for what in ("given", "mean", "run") for a in ("target", "model")]
                         for k in range(len(rin))])
    head = (["structure", "curve", "copies", "frames", "temperature"] + ["given_" + k for k in ("rw", "width", "delta2", "domain", "stretch")]
            + ["mean_" + k for k in ("rw", "width", "delta2", "domain", "stretch")] + ["run_rw_kernel_%g" % w for w in args.md_width]
            + ["run_kernel", "run_domain", "run_stretch", "two_copies_rw"] + ["given_part_%d" % k for k in range(len(RANGES))]
            + ["run_part_%d" % k for k in range(len(RANGES))])
    with open(os.path.join(out, "md_gr_%s.csv" % name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    return rows


def collect(args):
    torch.set_num_threads(max(1, args.threads))
    folders = [ln.strip() for ln in open(os.path.join(args.out, "names.txt")) if ln.strip()]
    by_name = {}
    for folder in folders:
        by_name.setdefault(folder.rsplit("_c", 1)[0], []).append(folder)
    names = [n for n in by_name if not args.only or n in args.only]
    curves = []
    for path in args.curves:
        try:
            curves.append(read_gr(path))
        except (OSError, ValueError) as err:
            print("curve left out: %s" % err)
    if not names or not curves:
        print("no structure or no curve: nothing was done")
        return 1
    for name in names:
        collect_one(args.out, name, by_name[name], curves, args)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out")
    p.add_argument("items", nargs="+")
    p.add_argument("--pb", default=os.environ.get("A11_PB", "CSH-MLP.pb"))
    p.add_argument("--pair-file", default="", help="file with the pair_style and pair_coeff lines to use instead")
    p.add_argument("--copies", type=int, default=2, help="runs per structure, each with other velocities")
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--settle", type=int, default=4000, help="steps at the start that do not count")
    p.add_argument("--dump-every", type=int, default=50)
    p.add_argument("--dt", type=float, default=0.0005, help="time step (ps)")
    p.add_argument("--temp", type=float, default=300.0)
    p.add_argument("--tdamp", default="0.05")
    p.add_argument("--npt", type=float, default=None, metavar="P", help="pressure in bar: the cell is free (without it: fixed cell)")
    p.add_argument("--npt-style", default="tri", choices=["iso", "aniso", "tri", "z"], help="what the barostat moves: tri = all six cell components")
    p.add_argument("--pdamp", default="0.5", help="damping time of the barostat (ps)")
    p.add_argument("--thermo", type=int, default=100)
    p.add_argument("--seed", type=int, default=4711)
    p.add_argument("--timeout", default="01:00:00", help="wall time after which LAMMPS ends the run")
    c = sub.add_parser("collect")
    c.add_argument("out")
    c.add_argument("--curves", nargs="+", required=True, help="measured G(r) files as for train_denoiser.py --target-gr")
    c.add_argument("--only", nargs="*", default=[], help="names of the structures to collect (default: all)")
    c.add_argument("--rmin", type=float, default=1.0)
    c.add_argument("--rmax", type=float, default=10.0)
    c.add_argument("--gr-width", type=float, nargs="*", default=[0.07, 0.10, 0.14, 0.18])
    c.add_argument("--gr-delta2", type=float, nargs="*", default=[0.0, 3.0])
    c.add_argument("--gr-domain", type=float, nargs="*", default=[0.0, 60.0, 40.0, 28.0, 20.0])
    c.add_argument("--gr-stretch", type=float, nargs="*", default=[round(0.97 + 0.005 * k, 3) for k in range(13)])
    c.add_argument("--md-width", type=float, nargs="*", default=[0.02, 0.04, 0.07, 0.10], help="kernels on the frames of the run (A)")
    c.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    return prepare(args) if args.cmd == "prepare" else collect(args)


if __name__ == "__main__":
    sys.exit(main())
