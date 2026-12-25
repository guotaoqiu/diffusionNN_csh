"""Train the heavy-atom denoiser and look at what it generates.

  python train_denoiser.py --out RUN [--deepmd ROOT --table TABLE.csv --fmax 0.05] [--poscar FILE ...] [options]
  python train_denoiser.py --out RUN --load RUN/model.pt --steps 0 --sample 8 --guide 4 [the same data options]
  python train_denoiser.py --out RUN --load RUN/model.pt --steps 0 --sample 8 --start-sigma 0.5 1.5 [the same data options]
  python train_denoiser.py --out RUN --load RUN/model.pt --restore FILE [FILE ...] --start-sigma 0.25 0.5 [--guide N]
  python train_denoiser.py --out RUN --load RUN/model.pt --restore A [A ...] --target B [B ...] --guided-only --start-sigma 0.25 --guide N
  python train_denoiser.py --out RUN --load RUN/model.pt --restore A [A ...] --target-gr CURVE [CURVE ...] --guided-only --start-sigma 0.25 --guide N --pdf-rmin 1
  python train_denoiser.py --out RUN --resume --steps TOTAL --minutes M [the same options as the first time]
  python train_denoiser.py --out RUN [data options] --save-frames SET.npz     (only writes the structures it read)
  python train_denoiser.py --out RUN --frames SET.npz [options]               (the same structures on another machine)
  python train_denoiser.py --out RUN --frames SET.npz --keep-layer [--keep-sigma 0.1] [options]   (noise on a part only)
  python train_denoiser.py --out RUN --frames SET.npz --layer-stats           (only prints which atoms are main layer)

Structures: frames of DeePMD npy systems listed in a table written by analyze.py (columns system, frame, fmax;
only frames with a largest force below --fmax are used), and/or POSCAR-type files, and/or one file with such
structures written by --save-frames (all atoms, in the order they were read; its checksum is printed, so that
two machines can be seen to train on the same set and hold out the same structures). H atoms are dropped,
every O keeps the number of H it had as a label, composition and density become the condition.
Held out: whole compositions (every structure with the same atom list) when the set has 20 or more of them,
single structures otherwise. Every --eval-every steps: loss on held-out structures at fixed noise levels
(1 = nothing learned; the level a model can reach depends on sigma), with the averaged weights.
At the end --sample N structures are generated from uniform noise in the cells and with the atom lists of
held-out structures and compared with them: shortest distances, coordination, Q fractions, oxygen labels and
the profile difference Rw of the X-ray G(r) of the heavy atoms. The oxygen labels of a generated structure are
the most likely ones that make the cell neutral. For the first --guide of them a second
structure is generated from the same noise with the G(r) of the held-out structure as guidance, together
with a penalty on atoms closer than --guide-floor (G(r) does not see a pair below the start of its range).
With --start-sigma S [S ...] every held-out structure is also restored from itself: noise of S (A, rms per direction)
on every atom, then only the reverse steps below that level, without and (for the first --guide) with the
guidance. The table then also shows such a noised start as it is, another held-out structure of the same
composition (the Rw that a different sound structure reaches) and, as distance, how far a structure is from
the held-out one: rms per direction, every atom paired with one of the same element (for the other
structure: its atoms at the same fractional positions in the cell of the held-out one).
With --restore FILE [FILE ...] the structures of these POSCAR-type files (all atoms) take the place of the held-out
ones and the set is not read: each of them is restored from itself as with --start-sigma (which must be given),
the first --guide of them also with the guidance, and nothing is generated from pure noise. In the table their
own lines are of the kind "reference".
With --target FILE [FILE ...] (one file for all structures of --restore, or one each) the G(r) of that structure
takes the place of the structure's own in Rw and in the guidance: the structure's own line then gives its Rw against
that G(r) and names the target in its note. --guided-only leaves out the runs without the guidance.
With --target-gr CURVE [CURVE ...] (one file for all structures of --restore, or one each) a measured G(r) takes that
place. CURVE is a text file: lines "# key: value" (qmax; if known qdamp, qbroad, name, ca_si), then two columns, r (A)
and G, or, with the keys start and step, the values of G at start, start + step, ... The computed G(r) then has the
Q_max, the damping and the broadening of the measurement. Its scale is fitted, and of the peak widths (--gr-width),
the sharpenings of the near peaks (--gr-delta2: delta2 of PDFgui, the width of a pair at distance d is multiplied by
sqrt(1 - delta2 / d^2)), coherent domains (--gr-domain) and length scales (--gr-stretch: the factor on the distances
of the structure that brings them onto the measured r axis) the combination with the lowest Rw counts and is named
in the note. The guidance keeps the combination found for the structure as it was given and fits the scale at
every step.
With --keep-layer the noise above --keep-sigma falls on a part of every structure only. The atoms of the main layers
(the Ca-O sheets with the paired tetrahedra, found by cshdiff/parts.py from the heavy atoms) never get more noise than
--keep-sigma; the bridging tetrahedra, the Ca between the layers and the O without a paired tetrahedron get the full
level. The model file remembers this, and everything done with that model follows it: the held-out loss is also given
for the two parts, a structure is restored with the full noise on the other atoms only (the distance of these atoms
is given too), and what is generated starts from the layer atoms of the held-out structure, with the other atoms at
uniform positions. --layer-stats prints what the rule finds in the structures of the set and stops.
A training can run over several jobs: RUN/model.pt also holds the optimiser and the random numbers, and --resume
goes on from it in the same schedule (--steps describes the whole training, --minutes and --job-steps end one
job). Stopped and continued, a training takes the same steps as one that ran through.
--total-minutes gives the whole training a time as well: the learning rate then falls with the time used where
that is ahead of the steps, and the training ends when the time is used up, also when it is spread over jobs.
--device cuda runs the network and the guidance on a GPU; the structures, the noise and the random numbers
stay on the CPU, so that a training draws the same batches and noise on either, and a model file written
on one is read on the other.
Writes RUN/model.pt, RUN/train_log.csv, RUN/samples.csv, RUN/samples/*.vasp.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.connectivity import R0  # noqa: E402
from cshdiff.geometry import pair_distances, pair_index  # noqa: E402
from cshdiff.heavy import HEAVY, O_LABELS, heavy_item  # noqa: E402
from cshdiff.io import read_deepmd_npy, read_poscar  # noqa: E402
from cshdiff.parts import RULE, layer_parts  # noqa: E402
from cshdiff.pdf import PDF, rw  # noqa: E402

EVAL_SIGMAS = (0.05, 0.15, 0.5, 1.5, 5.0)
FLOOR_WEIGHT = 100.0       # 1/A^2: weight of the penalty on overlapping atoms in guided runs


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def peak_memory(dev=None):
    """', peak memory N GB' of this process (and of its tensors on the GPU), for the lines that end a run."""
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kilobytes on Linux, bytes on macOS
    text = "; peak memory %.1f GB" % (rss / (1073741824.0 if sys.platform == "darwin" else 1048576.0))
    if dev is not None and dev.type == "cuda":
        text += ", on the card %.1f GB" % (torch.cuda.max_memory_allocated(dev) / 1073741824.0)
    return text


def read_frames(args):
    """All-atom structures (name, symbols, positions, cell) from the three kinds of input, in a fixed order."""
    frames = []
    if args.frames:
        with np.load(args.frames, allow_pickle=False) as z:
            # every z[...] reads and unpacks that array again, so each array is taken out once; the structures
            # get copies of their own rows (a slice would keep the whole array alive once per structure)
            names, n_atoms, symbols, pos, cells = (z[k] for k in ("names", "n_atoms", "symbols", "pos", "cells"))
        ends = np.cumsum(n_atoms)
        for k, name in enumerate(names.tolist()):
            lo, hi = int(ends[k] - n_atoms[k]), int(ends[k])
            frames.append((name, symbols[lo:hi].tolist(), np.array(pos[lo:hi]), np.array(cells[k])))
        print("%d structures from %s (sha256/16 %s)" % (len(frames), args.frames, sha16(args.frames)), flush=True)
    if args.deepmd:
        rows = [r for r in csv.DictReader(open(args.table)) if not r.get("error") and float(r["fmax"]) < args.fmax]
        for r in rows[::args.stride]:
            sym, pos, cell = read_deepmd_npy(os.path.join(args.deepmd, r["system"]), int(r["frame"]))
            frames.append(("%s#%s" % (r["system"], r["frame"]), list(sym), np.asarray(pos, float), np.asarray(cell, float)))
    for pattern in args.poscar:
        for path in sorted(glob.glob(pattern)):
            sym, pos, cell = read_poscar(path)
            frames.append((os.path.basename(path), list(sym), np.asarray(pos, float), np.asarray(cell, float)))
    return frames


def save_frames(frames, path):
    """One file with every structure as it was read (no pickle inside); written under another name first."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, names=np.array([f[0] for f in frames]), n_atoms=np.array([len(f[1]) for f in frames], dtype=np.int64),
                        symbols=np.array([s for f in frames for s in f[1]]), pos=np.concatenate([f[2] for f in frames]).astype(np.float64),
                        cells=np.stack([f[3] for f in frames]).astype(np.float64))
    os.replace(tmp, path)
    print("%d structures with %d atoms written to %s (%.1f MB, sha256/16 %s)" % (
        len(frames), sum(len(f[1]) for f in frames), path, os.path.getsize(path) / 1e6, sha16(path)))


def load(args):
    frames = read_frames(args)
    if args.save_frames:
        save_frames(frames, args.save_frames)
        return None
    return [dict(heavy_item(sym, pos, cell), name=name) for name, sym, pos, cell in frames]


def split(items, rng):
    """Training and held-out structures. Whole compositions are held out when the set has many of them."""
    key = [tuple(np.bincount(it["species"].numpy(), minlength=len(HEAVY)).tolist()) + (int(it["labels"].clamp(min=0).sum()),)
           for it in items]
    groups = sorted(set(key))
    n_val = max(1, min(len(items) // 10, 200))
    if len(groups) >= 20:
        held, n = set(), 0
        for g in rng.permutation(len(groups)):
            if n >= n_val:
                break
            held.add(groups[g]); n += key.count(groups[g])
        val = [it for it, k in zip(items, key) if k in held]
        train = [it for it, k in zip(items, key) if k not in held]
        return train, [val[k] for k in rng.permutation(len(val))], "%d of %d compositions held out whole" % (len(held), len(groups))
    order = rng.permutation(len(items))
    return [items[k] for k in order[n_val:]], [items[k] for k in order[:n_val]], "single structures held out"


def metrics(species, x, cell):
    """Simple checks of a heavy-atom structure: shortest distances, O around Si and Ca, Si-O-Si links."""
    sp = species.cpu().numpy()
    xd, cd = x.detach().double().cpu(), cell.detach().double().cpu()
    i, j, s = pair_index(xd, cd, 3.2)
    d = pair_distances(xd, cd, i, j, s).numpy()
    i, j = i.numpy(), j.numpy()
    a, b = np.concatenate([i, j]), np.concatenate([j, i])
    d = np.concatenate([d, d])
    k = {e: n for n, e in enumerate(HEAVY)}
    out = dict(dmin=float(d.min()) if len(d) else float("nan"))
    for name, e, rc in (("si", "Si", R0["SiO"]), ("ca", "Ca", R0["CaO"])):
        m = (sp[a] == k[e]) & (sp[b] == k["O"]) & (d < rc)
        cn = np.bincount(a[m], minlength=len(sp))[sp == k[e]]
        out["cn_" + name] = float(cn.mean()) if len(cn) else float("nan")
        if e == "Si":
            out["si4"] = float((cn == 4).mean()) if len(cn) else float("nan")
            n_si = np.bincount(b[m], minlength=len(sp))              # Si neighbours of every O
            bridges = np.zeros(len(sp))
            np.add.at(bridges, a[m], (n_si[b[m]] >= 2).astype(float))
            q = np.bincount(bridges[sp == k["Si"]].astype(int), minlength=5)[:5] / max(int((sp == k["Si"]).sum()), 1)
            out.update(q0=float(q[0]), q1=float(q[1]), q2=float(q[2]), q3=float(q[3] + q[4]))
    for name, e1, e2 in (("d_sio", "Si", "O"), ("d_cao", "Ca", "O"), ("d_oo", "O", "O"), ("d_sisi", "Si", "Si")):
        m = (sp[a] == k[e1]) & (sp[b] == k[e2])
        out[name] = float(d[m].min()) if m.any() else float("nan")
    return out


def composition(it):
    """Numbers of the heavy atoms and of the H atoms of a structure."""
    return tuple(np.bincount(it["species"].numpy(), minlength=len(HEAVY)).tolist()) + (int(it["labels"].clamp(min=0).sum()),)


def matched_distance(species, x, x_ref, cell, species_ref=None):
    """Rms distance per direction between two structures with the same atoms in the same cell. Every atom is
    paired with an atom of the same element of the other structure (nearest images), so that the sum of the
    squared distances is the smallest: atoms that changed places do not count as moved. species_ref: the
    elements of x_ref when its atoms come in another order."""
    from scipy.optimize import linear_sum_assignment
    c, sp = cell.detach().double().cpu(), species.cpu()
    sp_ref = sp if species_ref is None else species_ref.cpu()
    xa, xb = x.detach().double().cpu(), x_ref.detach().double().cpu()
    shifts = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)] * 3)
    total = 0.0
    for e in sp.unique():
        ma, mb = sp == e, sp_ref == e
        f = torch.linalg.solve(c.T, (xa[ma][:, None, :] - xb[mb][None, :, :]).reshape(-1, 3).T).T    # differences in units of the cell
        f = f - torch.round(f)
        d2 = (((f[:, None, :] + shifts[None, :, :]) @ c) ** 2).sum(-1).min(1).values.reshape(int(ma.sum()), int(mb.sum())).numpy()
        pair_a, pair_b = linear_sum_assignment(d2)
        total += float(d2[pair_a, pair_b].sum())
    return math.sqrt(total / (3 * len(sp)))


def mean_of(values):
    """Mean of the values that are numbers (nan when there is none)."""
    v = [x for x in values if x == x]
    return sum(v) / len(v) if v else float("nan")


def write_vasp(path, title, species, x, cell, labels):
    names = list(HEAVY[:3]) + ["O", "Oh", "Ow"]
    kind = species.clone()
    is_o = species == 3
    kind[is_o] = 3 + labels[is_o].clamp(min=0)
    with open(path, "w") as f:
        f.write("%s\n1.0\n" % title)
        f.write("".join("%.8f %.8f %.8f\n" % tuple(v) for v in cell.tolist()))
        present = [n for n in range(6) if (kind == n).any()]
        f.write(" ".join(names[n] for n in present) + "\n" + " ".join(str(int((kind == n).sum())) for n in present) + "\nCartesian\n")
        for n in present:
            f.write("".join("%.8f %.8f %.8f\n" % tuple(v) for v in x[kind == n].tolist()))


def layer_report(items, rule=RULE, name="set"):
    """Marks the atoms of the main layers of every structure (entry keep) and prints what the rule found."""
    rows, t0 = [], time.time()
    for it in items:
        part = layer_parts(it["species"], it["x"], it["cell"], rule)
        it["keep"] = part.pop("keep")
        rows.append(dict(part, name=it["name"], ca_si=it["raw"][0], n=len(it["species"]), kept=int(it["keep"].sum())))
    tot = lambda key: sum(r[key] for r in rows)
    hist = lambda key: " ".join("%d" % v for v in np.sum([r[key] for r in rows], axis=0))
    share = np.array([r["kept"] / r["n"] for r in rows])
    equal = [r["n_paired"] > 0 and r["n_layer_ca"] == r["n_paired"] for r in rows]
    pairs = [r["n_paired"] > 0 and r["n_partner"] == r["n_paired"] for r in rows]
    print("main layers in the %d structures of the %s (%.0f s; a sheet O has %d or more layer Ca, a paired tetrahedron %d or more "
          "sheet O, a layer Ca %d or more sheet O): %d of %d heavy atoms (%.1f %%; per structure %.0f to %.0f %%, median %.0f %%)" % (
              (len(rows), name, time.time() - t0) + tuple(rule) + (tot("kept"), tot("n"), 100.0 * tot("kept") / max(tot("n"), 1),
                                                                  100 * share.min(), 100 * share.max(), 100 * np.median(share))))
    print("  tetrahedra: %d paired, %d others; by their number of sheet O (0 to 4): %s" % (
        tot("n_paired"), tot("n_t") - tot("n_paired"), hist("hist_t")))
    print("  Ca: %d in the layers, %d others; by their number of sheet O (0 to 8): %s" % (
        tot("n_layer_ca"), tot("n_ca") - tot("n_layer_ca"), hist("hist_ca")))
    print("  O: %d of paired tetrahedra, %d others" % (tot("n_layer_o"), tot("n_o") - tot("n_layer_o")))
    print("  checks: as many layer Ca as paired tetrahedra in %d structures; every paired tetrahedron with one paired partner "
          "in %d; no main layer in %d; most turns of the rule %d" % (
              sum(equal), sum(pairs), sum(r["n_paired"] == 0 for r in rows), max(r["turns"] for r in rows)))
    edges = [0.0, 1.0, 1.25, 1.5, 1.75, 2.0, 99.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [k for k, r in enumerate(rows) if lo <= r["ca_si"] < hi]
        if sel:
            print("  Ca/Si %s: %d structures, both checks passed in %d, atoms kept %.0f %%, paired of all tetrahedra %.0f %%, "
                  "layer Ca of all Ca %.0f %%" % (
                      "%.2f to %.2f" % (lo, hi) if hi < 99 else "from %.2f" % lo, len(sel), sum(equal[k] and pairs[k] for k in sel),
                      100 * np.mean(share[sel]), 100.0 * sum(rows[k]["n_paired"] for k in sel) / max(sum(rows[k]["n_t"] for k in sel), 1),
                      100.0 * sum(rows[k]["n_layer_ca"] for k in sel) / max(sum(rows[k]["n_ca"] for k in sel), 1)))
    bad = [r for k, r in enumerate(rows) if not (equal[k] and pairs[k])]
    for r in bad[:12]:
        print("  not both checks: %s, Ca/Si %.2f: %d paired tetrahedra (%d with one partner) of %d, %d layer Ca of %d" % (
            r["name"][-40:], r["ca_si"], r["n_paired"], r["n_partner"], r["n_t"], r["n_layer_ca"], r["n_ca"]))
    if len(bad) > 12:
        print("  ... and %d more" % (len(bad) - 12))
    sys.stdout.flush()


def read_gr(path):
    """A measured G(r) from a text file: lines "# key: value" (qmax; if known qdamp, qbroad, name, ca_si), then either
    two columns, r (A) and G, or, with the keys start and step, the values of G at start, start + step, ..."""
    said, numbers = {}, []
    for text in open(path):
        text = text.strip()
        if text.startswith("#"):
            key, colon, value = text[1:].partition(":")
            if colon and key.strip() and " " not in key.strip():
                said[key.strip().lower()] = value.strip()
            continue
        try:
            numbers += [float(v) for v in text.replace(",", " ").split()]
        except ValueError:
            pass                                                               # a line of words, such as the titles of the columns
    try:
        if "step" in said:
            g = np.array(numbers)
            r = float(said.get("start", 0.0)) + float(said["step"]) * np.arange(len(g))
        else:
            r, g = np.array(numbers[0::2]), np.array(numbers[1::2])
            order = np.argsort(r)
            r, g = r[order], g[order]
        curve = dict(name=said.get("name", os.path.basename(path)), r=r, g=g, said=said, qmax=float(said["qmax"]),
                     qdamp=float(said.get("qdamp", 0.0)), qbroad=float(said.get("qbroad", 0.0)))
    except (KeyError, ValueError, IndexError):
        curve = None
    if curve is None or len(r) != len(g) or len(g) < 4 or (np.diff(r) <= 0).any() or curve["qmax"] <= 0:
        raise ValueError("%s: a measured G(r) needs a line '# qmax: VALUE' and four or more points with rising r" % path)
    return curve


def spline(x, y, at):
    """The natural cubic spline through (x, y) at the points `at`; x rises and the points lie inside its range."""
    x, y, at = (np.asarray(v, dtype=float) for v in (x, y, at))
    h, n = np.diff(x), len(x)
    a, b = np.zeros((n, n)), np.zeros(n)
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]
        b[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, b)                                                  # second derivatives at the points
    i = np.clip(np.searchsorted(x, at) - 1, 0, n - 2)
    t, u = at - x[i], x[i + 1] - at
    return ((m[i] * u ** 3 + m[i + 1] * t ** 3) / (6.0 * h[i]) + (y[i] / h[i] - m[i] * h[i] / 6.0) * u
            + (y[i + 1] / h[i] - m[i + 1] * h[i] / 6.0) * t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deepmd", default="")
    ap.add_argument("--table", default="")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--poscar", nargs="*", default=[])
    ap.add_argument("--frames", default="", help="structures from a file written by --save-frames")
    ap.add_argument("--save-frames", default="", help="write the structures that were read to this file (.npz) and stop")
    ap.add_argument("--load", default="", help="start from this model.pt (with --steps 0: only generate)")
    ap.add_argument("--resume", action="store_true", help="go on from OUT/model.pt if it is there (same options as the first time)")
    ap.add_argument("--steps", type=int, default=2000,
                    help="steps of the whole training (the default is for a quick try; our trainings had 100000)")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop this job after this time (0: no limit)")
    ap.add_argument("--total-minutes", type=float, default=0.0,
                    help="time of the whole training over all its jobs: the learning rate follows it too and the training "
                         "ends when it is used up (0: no such time, --steps alone counts)")
    ap.add_argument("--job-steps", type=int, default=0, help="stop this job after this many steps (0: no limit)")
    ap.add_argument("--keep-every", type=int, default=0, help="keep a copy of the model every this many steps (a multiple of --eval-every)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3, help="highest learning rate (100 steps of warm-up, then a cosine down to a tenth)")
    ap.add_argument("--hidden", default="48x0e + 24x1o + 12x2e")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--rcut", type=float, default=5.0)
    ap.add_argument("--rbf", type=int, default=16, help="number of radial basis functions")
    ap.add_argument("--no-env", action="store_true", help="leave out the radial histogram of the neighbours at the input")
    ap.add_argument("--sigma-min", type=float, default=0.03)
    ap.add_argument("--sigma-max", type=float, default=8.0)
    ap.add_argument("--keep-layer", action="store_true",
                    help="noise above --keep-sigma only on the atoms outside the main layers (the model file remembers it)")
    ap.add_argument("--keep-sigma", type=float, default=0.1, help="with --keep-layer: the most noise on an atom of the main layers (A)")
    ap.add_argument("--layer-stats", action="store_true", help="print which atoms of the set the rule takes as main layer and stop")
    ap.add_argument("--layer-rule", type=int, nargs=3, default=list(RULE), metavar="N",
                    help="the fewest layer Ca of a sheet O, sheet O of a paired tetrahedron, sheet O of a layer Ca (cshdiff/parts.py)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=16)
    ap.add_argument("--sample", type=int, default=0, help="number of held-out structures to generate for")
    ap.add_argument("--sample-steps", type=int, default=300)
    ap.add_argument("--eta", type=float, default=1.0, help="1: stochastic reverse steps, 0: deterministic ones")
    ap.add_argument("--corrector", type=int, default=0, help="Langevin steps after every reverse step")
    ap.add_argument("--cfg", type=float, default=0.0, help="classifier-free guidance weight on the condition")
    ap.add_argument("--guide", type=int, default=0, help="for the first N generated structures: also one guided by G(r)")
    ap.add_argument("--guide-tol", type=float, default=0.1, help="tolerance of the G(r) misfit, as a fraction of the rms of G(r)")
    ap.add_argument("--guide-clip", type=float, default=1.0, help="largest guidance on an atom, in units of the prior score")
    ap.add_argument("--guide-sigma-on", type=float, default=1.0, help="guidance fades out above this noise level (A)")
    ap.add_argument("--guide-floor", type=float, default=1.3, help="guided runs also push apart atoms closer than this (A; 0: off)")
    ap.add_argument("--start-sigma", type=float, nargs="*", default=[],
                    help="also restore every held-out structure from itself with noise of these sizes (A, rms per direction)")
    ap.add_argument("--restore", nargs="*", default=[],
                    help="POSCAR-type files of structures outside the set: restore these (needs --load and --start-sigma)")
    ap.add_argument("--target", nargs="*", default=[],
                    help="with --restore: POSCAR-type files, one for all or one each, whose G(r) Rw and the guidance compare with")
    ap.add_argument("--guided-only", action="store_true", help="with --restore: leave out the runs without the guidance")
    ap.add_argument("--target-gr", nargs="*", default=[],
                    help="with --restore: text files with a measured G(r), one for all or one each, that Rw and the guidance compare with")
    ap.add_argument("--gr-width", type=float, nargs="*", default=[0.07, 0.10, 0.14, 0.18], help="peak widths tried against a measured G(r) (A)")
    ap.add_argument("--gr-delta2", type=float, nargs="*", default=[0.0, 3.0],
                    help="sharpenings of the near peaks tried against a measured G(r) (delta2 of PDFgui, A^2; 0: none)")
    ap.add_argument("--gr-domain", type=float, nargs="*", default=[0.0, 60.0, 40.0, 28.0, 20.0],
                    help="coherent domains tried against a measured G(r) (A; 0: none)")
    ap.add_argument("--gr-stretch", type=float, nargs="*", default=[round(0.97 + 0.005 * k, 3) for k in range(13)],
                    help="length scales tried against a measured G(r): factors on the distances of the structure")
    ap.add_argument("--pdf-width", type=float, default=0.10)
    ap.add_argument("--pdf-rmin", type=float, default=0.5, help="G(r) is compared from here on, so that overlapping atoms count")
    ap.add_argument("--pdf-rmax", type=float, default=10.0)
    ap.add_argument("--pdf-qmax", type=float, default=22.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or auto (a GPU if there is one)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.start_sigma = sorted(set(args.start_sigma))
    if any(not args.sigma_min < s <= args.sigma_max for s in args.start_sigma):
        print("--start-sigma: every value must lie above --sigma-min (%g A) and not above --sigma-max (%g A): nothing was done" % (
            args.sigma_min, args.sigma_max)); return 1
    if args.restore and (not args.load or not args.start_sigma or args.frames or args.deepmd or args.poscar or args.resume
                         or args.save_frames or args.layer_stats):
        print("--restore needs --load and --start-sigma, and no option that reads or continues a set: nothing was done"); return 1
    if args.keep_layer and not args.sigma_min <= args.keep_sigma < args.sigma_max:
        print("--keep-sigma must lie between --sigma-min (%g A) and --sigma-max (%g A): nothing was done" % (
            args.sigma_min, args.sigma_max)); return 1
    targets = [path for pattern in args.target for path in sorted(glob.glob(pattern))]
    if ((args.target or args.guided_only) and not args.restore) or (
            args.target and len(targets) not in (1, sum(len(glob.glob(pattern)) for pattern in args.restore))):
        print("--target (one file for all structures of --restore, or one each) and --guided-only need --restore: nothing was done"); return 1
    curves = [path for pattern in args.target_gr for path in sorted(glob.glob(pattern))]
    if args.target_gr and (not args.restore or args.target or not (args.gr_width and args.gr_delta2 and args.gr_domain and args.gr_stretch)
                           or len(curves) not in (1, sum(len(glob.glob(pattern)) for pattern in args.restore))):
        print("--target-gr (one file for all structures of --restore, or one each) needs --restore, not --target, and a width, "
              "a sharpening, a domain and a length scale to try: nothing was done"); return 1
    try:
        gr_files = {path: read_gr(path) for path in curves}
    except ValueError as err:
        print("--target-gr: %s: nothing was done" % err); return 1
    for path, c in gr_files.items():                                           # the part of the curve that can be compared
        if min(args.pdf_rmax, c["r"][-1] / max(args.gr_stretch)) - max(args.pdf_rmin, c["r"][0] / min(args.gr_stretch)) < 1.0:
            print("--target-gr: %s covers less than 1 A of %g to %g A: nothing was done" % (path, args.pdf_rmin, args.pdf_rmax)); return 1
    torch.set_default_dtype(torch.float32)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    if dev.type == "cuda" and (not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count()):
        print("--device %s: this Python finds %d GPU (torch %s): nothing was done" % (
            args.device, torch.cuda.device_count() if torch.cuda.is_available() else 0, torch.__version__)); return 1
    from cshdiff.denoiser import Denoiser, denoising_loss, n_parameters
    from cshdiff.diffusion import observable_guidance, random_sigma, sample

    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    ckpt = os.path.join(args.out, "model.pt")
    resumed = bool(args.resume and os.path.exists(ckpt))
    if resumed:
        args.load = ckpt
    t_load = time.time()
    rng = np.random.default_rng(args.seed)
    if args.restore:  # structures from outside the set, each to be restored from itself
        items = [dict(heavy_item(*read_poscar(path)), name=os.path.basename(path))
                 for pattern in args.restore for path in sorted(glob.glob(pattern))]
        if not items:
            print("--restore: no such file"); return 1
        for it, path in zip(items, targets * len(items) if len(targets) == 1 else targets):  # the G(r) to reach, of another structure
            it["target"] = dict(heavy_item(*read_poscar(path)), name=os.path.basename(path))
        for it, path in zip(items, curves * len(items) if len(curves) == 1 else curves):  # the measured G(r) to reach
            it["target_gr"] = gr_files[path]
        train, val, how, args.steps, args.sample = [], items, "given with --restore, none of them from the set", 0, len(items)
    else:
        items = load(args)
        if items is None:
            return 0
        if args.layer_stats:
            if items:
                layer_report(items, args.layer_rule)
            return 0 if items else 1
        if len(items) < 2:
            print("fewer than two structures: nothing to train on"); return 1
        train, val, how = split(items, rng)
        how = "%d for training, %d held out; %s" % (len(train), len(val), how)
    nat = np.array([len(it["species"]) for it in items])
    raw = np.array([it["raw"] for it in items])
    print("%d structures read in %.0f s (%s); heavy atoms %d to %d; Ca/Si %.2f to %.2f, "
          "H2O/Si %.2f to %.2f, density %.2f to %.2f; H without O: %d, O with three H: %d" % (
              len(items), time.time() - t_load, how, nat.min(), nat.max(), raw[:, 0].min(), raw[:, 0].max(),
              raw[:, 2].min(), raw[:, 2].max(), raw[:, 3].min(), raw[:, 3].max(), sum(it["n_h_free"] for it in items),
              sum(it["n_h3"] for it in items)), flush=True)
    config = dict(hidden=args.hidden, n_blocks=args.blocks, r_cut=args.rcut, n_rbf=args.rbf, env=not args.no_env)
    start, first, minutes0 = 0, 0, 0.0
    if args.load:
        ck = torch.load(args.load, map_location="cpu")
        config, start = ck["config"], int(ck["step"])
        if resumed:
            first, minutes0 = start, float(ck.get("minutes", 0.0))
    config = dict(dict(n_rbf=16, env=False), **config)      # files written before these options existed
    keep_sigma, rule = args.keep_sigma if args.keep_layer else None, [int(v) for v in args.layer_rule]
    if args.load and ck.get("keep_sigma") is not None:     # a model trained with noise on a part is used that way
        if args.keep_layer and (abs(float(ck["keep_sigma"]) - args.keep_sigma) > 1e-9 or list(ck["layer_rule"]) != rule):
            print("--keep-sigma %g and --layer-rule %s are not what %s was trained with: its %g A and %s are used" % (
                args.keep_sigma, " ".join("%d" % v for v in rule), args.load, ck["keep_sigma"], " ".join("%d" % v for v in ck["layer_rule"])))
        keep_sigma, rule = float(ck["keep_sigma"]), [int(v) for v in ck["layer_rule"]]
    elif args.load and args.keep_layer:
        print("note: %s was trained with noise on every atom; --keep-layer now asks it for something it has not seen" % args.load)
    if keep_sigma is not None:
        print("noise on a part: the atoms of the main layers never get more than %g A, the other atoms the full level" % keep_sigma)
        layer_report(items, rule, "structures given with --restore" if args.restore else "set")
    model, ema = Denoiser(**config), Denoiser(**config)
    if args.load:
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        print("loaded %s (step %d)%s" % (args.load, start, ", the training goes on from there" if resumed else ""))
    else:
        ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    model.to(dev); ema.to(dev)
    print("model: %s, %d blocks, cutoff %.1f A, %d radial functions, %s the neighbour histogram, %d parameters; %d threads; on %s" % (
        config["hidden"], config["n_blocks"], config["r_cut"], config["n_rbf"], "with" if config["env"] else "without",
        n_parameters(model), torch.get_num_threads(),
        "%s (%s)" % (dev, torch.cuda.get_device_name(dev)) if dev.type == "cuda" else "the CPU"), flush=True)

    def evaluate():
        """Held-out loss at the fixed noise levels, the share of right labels, and with noise on a part the loss
        of the other atoms and of the layer atoms at the same levels."""
        g = torch.Generator().manual_seed(12345)
        sub = val[:args.eval_n]
        out, free, kept = [], [], []
        with torch.no_grad():
            for s in EVAL_SIGMAS:
                _, parts = denoising_loss(ema, sub, [s] * len(sub), p_uncond=0.0, generator=g, keep_sigma=keep_sigma)
                out.append(parts["eps"])
                if keep_sigma is not None:
                    free.append(parts["eps_free"]); kept.append(parts["eps_kept"])
            hit = tot = 0
            for it in sub:
                _, logits = ema(it["species"], it["x"], it["cell"], args.sigma_min, cond=it["cond"])
                m = it["labels"] >= 0
                hit += int((logits.cpu()[m].argmax(1) == it["labels"][m]).sum()); tot += int(m.sum())
        return out, hit / max(tot, 1), free + kept

    total_min = args.total_minutes      # --minutes ends a job, not the training
    if args.steps > first and not (resumed and 0 < total_min <= minutes0):
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
        gen = torch.Generator().manual_seed(args.seed)
        log_path = os.path.join(args.out, "train_log.csv")
        new_log = not (resumed and os.path.exists(log_path))
        if resumed and "opt" in ck:              # the optimiser and the random numbers go on where they stopped
            opt.load_state_dict(ck["opt"])
            gen.set_state(ck["rng_torch"])
            rng.bit_generator.state = json.loads(ck["rng_numpy"])
        elif resumed:                            # a model file without them: other random numbers than in its first steps
            gen.manual_seed(args.seed + first)
            rng = np.random.default_rng([args.seed, first])
        log = open(log_path, "w" if new_log else "a", newline="")
        wr = csv.writer(log)
        if new_log:
            wr.writerow(["step", "minutes", "train_eps", "train_labels"] + ["val_%g" % s for s in EVAL_SIGMAS] + ["val_label_acc"]
                        + (["val_%s_%g" % (part, s) for part in ("free", "kept") for s in EVAL_SIGMAS] if keep_sigma is not None else []))
        t0 = time.time()
        run_eps, run_lab, n_run, skipped, step, ended = 0.0, 0.0, 0, 0, first, "all %d steps done" % args.steps
        levels = " ".join("%6g" % s for s in EVAL_SIGMAS)
        print("  step    min  train    labels | held out at sigma " + levels + " | labels right" + (
            " | the atoms outside the layers at " + levels + " | the layer atoms (never above %g A) at " % keep_sigma + levels
            if keep_sigma is not None else ""))
        for step in range(first + 1, args.steps + 1):
            done = max(step / args.steps, (minutes0 + (time.time() - t0) / 60.0) / total_min if total_min > 0 else 0.0)
            lr = args.lr * min(1.0, step / 100.0) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(done, 1.0))))
            for gr in opt.param_groups:
                gr["lr"] = lr
            pick = rng.integers(0, len(train), args.batch)
            sig = random_sigma(args.batch, args.sigma_min, args.sigma_max, generator=gen)
            loss, parts = denoising_loss(model, [train[k] for k in pick], sig.tolist(), generator=gen, keep_sigma=keep_sigma)
            if bool(torch.isfinite(loss)):
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                with torch.no_grad():
                    decay = min(args.ema, (1.0 + step) / (10.0 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                run_eps += parts["eps"]; run_lab += parts["labels"]; n_run += 1
            else:
                skipped += 1                       # a batch without a finite loss changes nothing
                if skipped > 50:
                    ended = "more than 50 batches without a finite loss: training stopped at step %d" % step
                    break
            mins = minutes0 + (time.time() - t0) / 60.0
            if step == args.steps:
                pass
            elif total_min > 0 and mins > total_min:
                ended = "time of the training (%g minutes) reached at step %d" % (total_min, step)
            elif (args.minutes > 0 and mins - minutes0 > args.minutes) or (args.job_steps > 0 and step - first >= args.job_steps):
                ended = "this job ends at step %d, the training is not finished: go on with --resume" % step
            out_of_time = not ended.startswith("all")
            if step % args.eval_every == 0 or step == args.steps or out_of_time:
                v, acc, by_part = evaluate()
                n_run = max(n_run, 1)
                five = lambda xs: " ".join("%6.3f" % x for x in xs)
                print("%6d %6.1f %6.3f %9.4f |                   %s | %.3f%s" % (
                    step, mins, run_eps / n_run, run_lab / n_run, five(v), acc,
                    "        | %s%s | %s" % (" " * 32, five(by_part[:5]), " " * 37 + five(by_part[5:])) if by_part else ""), flush=True)
                wr.writerow([step, round(mins, 2), round(run_eps / n_run, 5), round(run_lab / n_run, 5)] + [round(x, 5) for x in v] + [round(acc, 4)]
                            + [round(x, 5) for x in by_part])
                log.flush()
                run_eps, run_lab, n_run = 0.0, 0.0, 0
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), rng_torch=gen.get_state(),
                                rng_numpy=json.dumps(rng.bit_generator.state), step=step if resumed else start + step, minutes=mins, config=config,
                                keep_sigma=keep_sigma, layer_rule=rule),
                           ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)              # a job that is killed while it writes leaves the last model whole
                if args.keep_every > 0 and step % args.keep_every == 0:
                    shutil.copyfile(ckpt, os.path.join(args.out, "model_%07d.pt" % step))
            if out_of_time:
                break
        log.close()
        n_job = max(step - first, 1)
        print("%s" % ended)
        print("training: %d steps in %.1f minutes (%.2f s per step, %.1f passes over the training set)%s%s%s" % (
            step - first, (time.time() - t0) / 60.0, (time.time() - t0) / n_job, (step - first) * args.batch / len(train),
            "; %d steps and %.1f minutes with the jobs before" % (step, minutes0 + (time.time() - t0) / 60.0) if first else "",
            "; %d batches without a finite loss were skipped" % skipped if skipped else "", peak_memory(dev)), flush=True)
    elif args.steps > 0:
        print("the model in %s has %d steps of %d and %.0f minutes: nothing left to train" % (args.out, first, args.steps, minutes0))

    if args.sample:
        generate(args, ema, val, sample, observable_guidance, keep_sigma)
    return 0


def generate(args, ema, val, sample, observable_guidance, keep_sigma=None):
    """Structures from uniform noise for held-out structures, without and with G(r) guidance; with --start-sigma
    also structures restored from the held-out ones with noise of these sizes. keep_sigma: the atoms marked in the
    entry keep of a structure never get more noise than this, and what is generated starts from them."""
    from cshdiff.diffusion import atom_sigma, overlap_penalty, sigma_schedule
    from cshdiff.protonate import assign_labels, neutral_h
    keys = ("dmin", "d_sio", "d_cao", "d_oo", "d_sisi", "cn_si", "si4", "cn_ca", "q0", "q1", "q2", "q3")
    ref = "reference" if args.restore else "held out"  # the kind of the lines of the structures themselves
    dev = next(ema.parameters()).device                                        # G(r) and the guidance run where the network is
    op = PDF(SYMBOLS, r_max=args.pdf_rmax, dr=0.02, sigma=args.pdf_width, radiation="xray", qmax=args.pdf_qmax, mode="qspace").to(dev)
    mask = op.r >= args.pdf_rmin
    n_eff = (args.pdf_rmax - args.pdf_rmin) / (2.355 * args.pdf_width)        # independent points of G(r): range over peak width

    def big_g(species, x, cell):
        return op(x.detach().double().to(dev), cell.double().to(dev), species.to(dev))

    gr_ops, shape = {}, []                                                     # for measured curves: operators by instrument, domain factors
    if any("target_gr" in it for it in val):
        shape = [torch.ones_like(op.r) if not d else 1.0 - 1.5 * (op.r / d).clamp(max=1.0) + 0.5 * (op.r / d).clamp(max=1.0) ** 3
                 for d in args.gr_domain]

    def measured(curve):
        """A measured G(r): the curve on the grid at every length scale, the points that are compared, and per peak
        width and sharpening an operator with the Q_max, the damping and the broadening of the measurement."""
        key = (curve["qmax"], curve["qdamp"], curve["qbroad"])
        if key not in gr_ops:
            gr_ops[key] = [(w, d2, PDF(SYMBOLS, r_max=args.pdf_rmax, dr=0.02, sigma=w, radiation="xray", qmax=curve["qmax"], mode="qspace",
                                       qdamp=curve["qdamp"], qbroad=curve["qbroad"], delta2=d2).to(dev))
                           for w in args.gr_width for d2 in args.gr_delta2]
        if "on_grid" not in curve:
            r = op.r.cpu().numpy()
            inside = (r >= args.pdf_rmin) & (r * min(args.gr_stretch) >= curve["r"][0]) & (r * max(args.gr_stretch) <= curve["r"][-1])
            curve["inside"] = torch.as_tensor(inside).to(dev)
            curve["on_grid"] = torch.as_tensor(np.stack([spline(curve["r"], curve["g"], s * r[inside]) for s in args.gr_stretch])).to(dev)
        return curve["on_grid"], curve["inside"], gr_ops[key]

    starts = []                                                                # (asked noise, level of the schedule, reverse steps)
    levels = sigma_schedule(args.sample_steps, args.sigma_min, args.sigma_max, dtype=next(ema.parameters()).dtype)
    for s0 in args.start_sigma:
        below = levels[levels <= s0 * (1 + 1e-9)]                              # as the sampler takes them
        starts.append((s0, float(below[0]), len(below) - 1))
    if args.restore:
        print("--restore: the structures of these files take the place of the held-out ones in everything below "
              "(their own lines: reference); nothing is generated from pure noise.")
    if any("target" in it for it in val):
        print("--target: Rw and the guidance compare with the G(r) of the target named in the note of every reference line, "
              "not with the structure's own.%s" % (" --guided-only: no runs without the guidance." if args.guided_only else ""))
    if shape:
        print("--target-gr: Rw and the guidance compare with the measured G(r) named in the note of every reference line, from %g A "
              "on, computed with its Q_max, damping and broadening. The scale is fitted; of the peak widths (%s A), sharpenings of "
              "the near peaks (delta2 %s A2), coherent domains (%s A; 0: none) and length scales (%s; the factor on the distances of "
              "the structure) the combination with the lowest Rw counts and is named in the note. The guidance keeps the combination "
              "of the reference line.%s" % (
                  args.pdf_rmin, ", ".join("%g" % w for w in args.gr_width), ", ".join("%g" % d for d in args.gr_delta2),
                  ", ".join("%g" % d for d in args.gr_domain), ", ".join("%g" % s for s in args.gr_stretch),
                  " --guided-only: no runs without the guidance." if args.guided_only else ""))
    print("generated against held-out structures: same cell, same atoms, same condition, %d reverse steps%s%s. Rw is the profile "
          "difference of the X-ray G(r) of the heavy atoms over %g to %g A (peak width %.2f A) against the held-out structure." % (
              args.sample_steps, (", eta %g" % args.eta if args.eta != 1 else "") + (", %d corrector steps" % args.corrector if args.corrector else ""),
              ", condition weight %g" % args.cfg if args.cfg else "", args.pdf_rmin, args.pdf_rmax, args.pdf_width))
    if args.guide:
        print("guided: the same noise, with the G(r) of the held-out structure as guidance (tolerance %g of its rms, at most %g "
              "of the prior score on an atom, fading out above %g A of noise)%s" % (
                  args.guide_tol, args.guide_clip, args.guide_sigma_on,
                  "; atoms closer than %g A are pushed apart" % args.guide_floor if args.guide_floor > 0 else ""))
    if starts:
        print("restored (from S): the held-out structure itself with noise of S on every atom (rms per direction), then only the "
              "reverse steps below that level (%s), without and with the guidance. noised S: such a start as it is. other frame: "
              "another held-out structure of the same composition, the Rw that a different sound structure reaches. distance: "
              "rms per direction to the held-out structure, every atom paired with one of the same element (other frame: its atoms "
              "at the same fractional positions in the cell of the held-out structure)." % (
                  "; ".join("%g A: %d steps from %.3f A" % (s0, n_rev, level) for s0, level, n_rev in starts)))
    if keep_sigma is not None:
        print("noise on a part: in every run the atoms of the main layers start from the held-out structure with noise of at most "
              "%g A and only the other atoms get the full noise. generated and guided: the other atoms start from uniform positions. "
              "restored from S: the other atoms start with noise of S. outside the layers: the distance of the other atoms alone to "
              "the held-out structure. Q as held out: structures with the Q fractions of the held-out one." % keep_sigma)
    print("%-30s %5s | " % ("structure", "atoms") + " ".join("%6s" % k for k in keys) + " |    Rw | ")
    rows, table = {ref: [], "rattled": [], "other frame": [], "generated": [], "guided": []}, []
    for s0, _, _ in starts:
        rows.update({"noised %g" % s0: [], "from %g" % s0: [], "guided from %g" % s0: []})
    rnd, rnd_start = torch.Generator().manual_seed(99), torch.Generator().manual_seed(98)
    nan = float("nan")

    def line(kind, name, nat, m, r, note, dist=nan, dist_free=nan, m_ref=None):
        same_q = nan if m_ref is None else float(all(abs(m[k] - m_ref[k]) < 1e-6 for k in ("q0", "q1", "q2", "q3")))
        rows[kind].append(dict(m, rw=r, dist=dist, dist_free=dist_free, same_q=same_q))
        table.append([name, kind, nat] + [round(m[k], 4) for k in keys] + [round(r, 4), round(dist, 4) if dist == dist else "", note]
                     + ([round(dist_free, 4) if dist_free == dist_free else ""] if keep_sigma is not None else []))
        print("%-30s %5s | " % (name[-30:], nat) + " ".join("%6.2f" % m[k] for k in keys) + " | %5.2f | %s" % (r, note), flush=True)

    for n, it in enumerate(val[:args.sample]):
        sp, cell, is_o = it["species"], it["cell"], it["species"] == 3
        n_h = neutral_h([HEAVY[k] for k in sp.tolist()])
        other = it.get("target")  # with --target: the structure whose G(r) is to be reached
        curve = it.get("target_gr")  # with --target-gr: the measured G(r) that is to be reached
        target = big_g(other["species"], other["x"], other["cell"]) if other else None if curve else big_g(sp, it["x"], cell)
        rw_of = lambda x: float(rw(big_g(sp, x, cell), target, fit_scale=False, mask=mask))
        if curve:
            on_grid, inside, ops = measured(curve)
            fit = {}

            def rw_of(x):  # the lowest Rw over widths, sharpenings, coherent domains and length scales, with the scale fitted
                xd, cd, sd = x.detach().double().to(dev), cell.double().to(dev), sp.to(dev)
                base = [o(xd, cd, sd) for _, _, o in ops]
                m = torch.stack([(g * e)[inside] for g in base for e in shape])                    # (operators x domains, points)
                mt, mm = (m @ on_grid.T).clamp(min=0.0), (m * m).sum(1).clamp(min=1e-30)             # a scale below zero does not count
                r2 = (1.0 - mt ** 2 / (mm[:, None] * (on_grid ** 2).sum(1)[None, :])).clamp(min=0.0)
                a, b = divmod(int(r2.argmin()), r2.shape[1])
                (w, d2, o), d = ops[a // len(shape)], args.gr_domain[a % len(shape)]
                fit.update(op=o, shape=shape[a % len(shape)], curve=on_grid[b], width=w,
                           said="width %.2f A, delta2 %g A2, domain %s, length scale %.3f, scale %.3g" % (
                               w, d2, "%g A" % d if d else "none", args.gr_stretch[b], float(mt[a, b] / mm[a])))
                return float(r2[a, b].sqrt())
        count = lambda lab: " ".join("%s %d/%d" % (O_LABELS[c], int((lab[is_o] == c).sum()), int((it["labels"][is_o] == c).sum())) for c in range(3))
        about = lambda what, of: "%s: Ca/Si %.2f, H2O/Si %.2f, %.2f g/cm3" % (what, of["raw"][0], of["raw"][2], of["raw"][3])
        keep = it["keep"] if keep_sigma is not None else None                  # the atoms of the main layers
        part = {} if keep is None else dict(keep=keep, keep_sigma=keep_sigma)
        outside = lambda x: matched_distance(sp[~keep], x[~keep], it["x"][~keep], cell) if keep is not None and (~keep).any() else nan
        m_ref = metrics(sp, it["x"], cell)
        line(ref, it["name"], len(sp), m_ref, rw_of(it["x"]) if other or curve else 0.0,
             about(ref, it) + ("; " + about("target " + other["name"], other) if other else "") + (
                 "; measured target %s: Ca/Si %s, Qmax %g; fitted: %s" % (curve["name"], curve["said"].get("ca_si", "?"), curve["qmax"],
                                                                          fit["said"]) if curve else ""), 0.0)
        guide = dict(fit) if curve else None  # what the guidance keeps: the combination found for the structure as it was given
        shaken = it["x"] + 0.1 * torch.randn(it["x"].shape, generator=rnd)
        line("rattled", "", "", metrics(sp, shaken, cell), rw_of(shaken), "held out, every atom moved by 0.1 A (rms per direction)",
             matched_distance(sp, shaken, it["x"], cell), outside(shaken), m_ref)
        others = [o for o in val if o is not it and composition(o) == composition(it)][:10] if starts and not args.restore else []
        if others:
            rw_others = [float(rw(big_g(o["species"], o["x"], o["cell"]), target, fit_scale=False, mask=mask)) for o in others]
            o = others[0]
            here = torch.linalg.solve(o["cell"].double().T, o["x"].double().T).T @ cell.double()     # its atoms in the cell of this structure
            line("other frame", "", "", metrics(o["species"], o["x"], o["cell"]), rw_others[0],
                 "another held-out structure of the same composition: %s, %.2f g/cm3; Rw of %d such structures %.2f to %.2f" % (
                     o["name"], o["raw"][3], len(others), min(rw_others), max(rw_others)),
                 matched_distance(o["species"], here, it["x"], cell, sp))
        runs = [("generated", None, None, None)]
        if n < args.guide:
            c64, sp_d = cell.double().to(dev), sp.to(dev)
            misfit = lambda y: 0.5 * n_eff / args.guide_tol ** 2 * ((op(y.double(), c64, sp_d) - target)[mask] ** 2).sum() / (target[mask] ** 2).sum()
            if curve:  # the measured curve, with the scale of the computed G(r) fitted at every step
                g_op, g_shape, g_curve = guide["op"], guide["shape"], guide["curve"]
                n_gr = float(inside.sum()) * 0.02 / (2.355 * guide["width"])                        # independent points, as n_eff

                def misfit(y):
                    m = (g_op(y.double(), c64, sp_d) * g_shape)[inside]
                    return 0.5 * n_gr / args.guide_tol ** 2 * ((g_curve - (m * g_curve).sum() / (m * m).sum() * m) ** 2).sum() / (g_curve ** 2).sum()
            terms = [observable_guidance(misfit, clip=args.guide_clip, sigma_on=args.guide_sigma_on)]
            if args.guide_floor > 0:
                terms.append(observable_guidance(lambda y: FLOOR_WEIGHT * overlap_penalty(y.double(), c64, args.guide_floor),
                                                 clip=args.guide_clip, sigma_on=args.guide_sigma_on))
            runs.append(("guided", lambda x, x0, s, terms=terms: sum(t(x, x0, s) for t in terms), None, None))
        for s0, level, _ in starts:
            runs += [("from %g" % s0 if g is None else "guided from %g" % s0, g, s0, level) for _, g, _, _ in runs[:1 + (n < args.guide)]]
        if args.restore:
            runs = [r for r in runs if r[2] is not None and (r[1] is not None or not args.guided_only)]  # nothing from pure noise
        for kind, guidance, s0, level in runs:
            if s0 is not None and guidance is None:                            # what the runs from this level start from
                size = level if keep is None else atom_sigma(level, keep, keep_sigma, it["x"].dtype)[:, None]
                noised = it["x"] + size * torch.randn(it["x"].shape, generator=rnd_start)
                line("noised %g" % s0, "", "", metrics(sp, noised, cell), rw_of(noised),
                     "held out, every atom moved by %.3f A (rms per direction)" % level if keep is None else
                     "held out, the atoms outside the layers moved by %.3f A, the layer atoms by %.3f A (rms per direction)" % (
                         level, min(level, keep_sigma)), matched_distance(sp, noised, it["x"], cell), outside(noised), m_ref)
            t1 = time.time()
            start = dict(x_init=it["x"], sigma_start=s0) if s0 is not None else {} if keep is None else dict(x_init=it["x"])
            x, logits = sample(ema, sp, cell, cond=it["cond"], n_steps=args.sample_steps, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
                               guidance=guidance, cfg=args.cfg, eta=args.eta, n_corrector=args.corrector,
                               generator=torch.Generator().manual_seed(1000 + n), **start, **part)
            x, logits = x.cpu(), logits.cpu()
            free = torch.where(is_o, logits.argmax(1), torch.full_like(sp, -1))
            lab = torch.full_like(sp, -1)                      # the most likely labels that make the cell neutral
            lab[is_o] = torch.as_tensor(assign_labels(torch.log_softmax(logits[is_o].double(), dim=1).numpy(), n_h), dtype=lab.dtype)
            dist = matched_distance(sp, x, it["x"], cell)
            line(kind, "", "", metrics(sp, x, cell), rw_of(x), "%s in %.0f s; labels as held out: %s; %d of them changed for a neutral cell%s%s" % (
                kind, time.time() - t1, count(lab), int((lab != free).sum()),
                "; distance %.2f A, outside the layers %.2f A" % (dist, outside(x)) if keep is not None else
                "" if s0 is None else "; distance %.2f A" % dist,
                "; fitted: " + fit["said"] if curve else ""), dist, outside(x), m_ref)
            tag = kind[:3] if s0 is None else kind.replace("guided ", "g").replace(" ", "")
            write_vasp(os.path.join(args.out, "samples", "%s_%02d.vasp" % (tag, n)), "%s for %s" % (kind, it["name"]), sp, x, cell, lab)
        write_vasp(os.path.join(args.out, "samples", "ref_%02d.vasp" % n), "held out %s" % it["name"], sp, it["x"], cell, it["labels"])
    for kind in rows:
        if rows[kind]:
            print("%-30s %5d | " % ("mean, " + kind, len(rows[kind])) + " ".join("%6.2f" % mean_of([m[k] for m in rows[kind]]) for k in keys)
                  + " | %5.2f |" % np.mean([m["rw"] for m in rows[kind]])
                  + (" distance %.2f A" % mean_of([m["dist"] for m in rows[kind]]) if (starts or keep_sigma is not None) and kind != ref else "")
                  + (", outside the layers %.2f A; Q as held out in %d of %d" % (
                      mean_of([m["dist_free"] for m in rows[kind]]), sum(m["same_q"] == 1.0 for m in rows[kind]), len(rows[kind]))
                     if keep_sigma is not None and kind not in (ref, "other frame") else ""))
    if rows["guided"]:
        ng = len(rows["guided"])
        print("the %d structures with both: Rw %.2f without and %.2f with guidance; four-coordinated Si %.2f and %.2f" % (
            ng, np.mean([m["rw"] for m in rows["generated"][:ng]]), np.mean([m["rw"] for m in rows["guided"]]),
            mean_of([m["si4"] for m in rows["generated"][:ng]]), mean_of([m["si4"] for m in rows["guided"]])))
    for s0, level, n_rev in starts:
        said = lambda r: "four-coordinated Si %.2f, Rw %.2f, distance %.2f A" % tuple(mean_of([m[k] for m in r]) for k in ("si4", "rw", "dist")) + (
            ", outside the layers %.2f A, Q as held out in %d of %d" % (mean_of([m["dist_free"] for m in r]), sum(m["same_q"] == 1.0 for m in r), len(r))
            if keep_sigma is not None else "")
        plain, guided = rows["from %g" % s0], rows["guided from %g" % s0]
        if not plain:  # --guided-only
            print("restored from %g A of noise with the guidance (%d structures): %s" % (s0, len(guided), said(guided)))
            continue
        print("restored from %g A of noise (%d structures): %s; the noised starts: %s%s" % (
            s0, len(plain), said(plain), said(rows["noised %g" % s0]),
            "; the %d structures with both: %s without and %s with guidance" % (len(guided), said(plain[:len(guided)]), said(guided))
            if guided else ""))
    with open(os.path.join(args.out, "samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["structure", "kind", "atoms"] + list(keys) + ["rw", "dist", "note"] + (["dist_free"] if keep_sigma is not None else []))
        w.writerows(table)


if __name__ == "__main__":
    sys.exit(main())
