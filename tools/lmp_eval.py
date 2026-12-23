"""Test a DeePMD model through LAMMPS on DeePMD npy systems (one LAMMPS run per frame).

  python lmp_eval.py prepare ROOT WORK SYS_STRIDE FRAME_STRIDE
      writes WORK/d/ID.data for the chosen frames, WORK/frames.csv and WORK/ref.npz (reference forces
      rotated into the LAMMPS cell frame)
  python lmp_eval.py collect WORK OUT.csv [PY_CSV NAME]
      reads WORK/d/ID.out (line "A11PE ID energy") and WORK/d/ID.dump, prints the errors against the
      reference, and against the Python results in PY_CSV (column de_NAME) when given
"""
import csv
import os
import sys

import numpy as np

ELEMS = ["Ca", "Si", "O", "H"]
MASS = {"Ca": 40.078, "Si": 28.0855, "O": 15.999, "H": 1.008}


def to_lammps(h, r):
    """General cell h (rows a, b, c) and positions r -> lower-triangular cell L with small tilts,
    positions inside it, and the matrix R with r_lammps = r @ R (so f_lammps = f @ R)."""
    a, b, c = h
    lx = np.linalg.norm(a)
    ah = a / lx
    xy = b @ ah
    ly = np.sqrt(b @ b - xy * xy)
    xz = c @ ah
    yz = (b @ c - xy * xz) / ly
    lz = np.sqrt(c @ c - xz * xz - yz * yz)
    L = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])
    R = np.linalg.solve(h, L)
    L[1] -= np.round(L[1, 0] / lx) * L[0]
    L[2] -= np.round(L[2, 1] / ly) * L[1]
    L[2] -= np.round(L[2, 0] / lx) * L[0]
    s = (r @ R) @ np.linalg.inv(L)
    s -= np.floor(s)
    s[s >= 1.0] = 0.0
    return L, s @ L, R


def systems(root):
    for d, _, files in sorted(os.walk(root)):
        if "type.raw" not in files:
            continue
        types = np.loadtxt(os.path.join(d, "type.raw"), dtype=int, ndmin=1)
        tmap = open(os.path.join(d, "type_map.raw")).read().split()
        co, bo, en, fo = [], [], [], []
        for s in sorted(x for x in os.listdir(d) if x.startswith("set.")):
            co.append(np.load(os.path.join(d, s, "coord.npy")))
            bo.append(np.load(os.path.join(d, s, "box.npy")))
            en.append(np.load(os.path.join(d, s, "energy.npy")).ravel())
            fo.append(np.load(os.path.join(d, s, "force.npy")))
        nat = len(types)
        yield (os.path.relpath(d, root), [tmap[t] for t in types], np.concatenate(co).reshape(-1, nat, 3),
               np.concatenate(bo).reshape(-1, 3, 3), np.concatenate(en), np.concatenate(fo).reshape(-1, nat, 3))


def prepare(root, work, sys_stride, frame_stride):
    os.makedirs(os.path.join(work, "d"), exist_ok=True)
    rows, ref, worst = [], {}, 0.0
    for k, (name, elems, coord, box, energy, force) in enumerate(systems(root)):
        if k % sys_stride:
            continue
        ty = [ELEMS.index(e) + 1 for e in elems]
        for a in range(0, len(energy), frame_stride):
            fid = "%06d" % len(rows)
            L, r, R = to_lammps(box[a], coord[a])
            worst = max(worst, float(np.abs(R.T @ R - np.eye(3)).max()))
            with open(os.path.join(work, "d", fid + ".data"), "w") as f:
                f.write("A11 %s frame %d\n\n%d atoms\n%d atom types\n\n" % (name, a, len(ty), len(ELEMS)))
                f.write("0.0 %.10f xlo xhi\n0.0 %.10f ylo yhi\n0.0 %.10f zlo zhi\n" % (L[0, 0], L[1, 1], L[2, 2]))
                f.write("%.10f %.10f %.10f xy xz yz\n\nMasses\n\n" % (L[1, 0], L[2, 0], L[2, 1]))
                f.write("".join("%d %.4f\n" % (i + 1, MASS[e]) for i, e in enumerate(ELEMS)))
                f.write("\nAtoms # atomic\n\n")
                f.write("".join("%d %d %.10f %.10f %.10f\n" % (i + 1, ty[i], r[i, 0], r[i, 1], r[i, 2]) for i in range(len(ty))))
            ref[fid] = force[a] @ R
            rows.append(dict(id=fid, system=name, frame=a, natoms=len(ty), e_ref=repr(float(energy[a])),
                             fmax=float(np.abs(force[a]).max())))
    with open(os.path.join(work, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(work, "ref.npz"), **ref)
    print("prepared %d frames of %d systems; largest deviation of the cell rotation from orthogonal %.1e" % (
        len(rows), len({r["system"] for r in rows}), worst))


def collect(work, out, py_csv=None, py_name=None):
    rows = list(csv.DictReader(open(os.path.join(work, "frames.csv"))))
    ref = np.load(os.path.join(work, "ref.npz"))
    res, missing = [], 0
    for r in rows:
        fid, nat = r["id"], int(r["natoms"])
        e = None
        p = os.path.join(work, "d", fid + ".out")
        if os.path.exists(p):
            for line in open(p, errors="replace"):
                if line.startswith("A11PE "):
                    e = float(line.split()[2])
        p = os.path.join(work, "d", fid + ".dump")
        if e is None or not os.path.exists(p):
            missing += 1
            continue
        lines = open(p).read().split("\n")
        i0 = next(i for i, x in enumerate(lines) if x.startswith("ITEM: ATOMS")) + 1
        f = np.array([x.split()[1:4] for x in lines[i0:i0 + nat]], dtype=float)
        res.append(dict(system=r["system"], frame=int(r["frame"]), natoms=nat, fmax=float(r["fmax"]),
                        de_lmp=(e - float(r["e_ref"])) / nat, df_lmp=float(np.sqrt(((f - ref[fid]) ** 2).mean()))))
    print("LAMMPS results for %d of %d frames (%d missing)" % (len(res), len(rows), missing))
    if not res:
        return
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    fm = np.array([r["fmax"] for r in res])
    de = np.array([r["de_lmp"] for r in res])
    df = np.array([r["df_lmp"] for r in res])
    for label, m in [("all frames", fm >= 0), ("relaxed, fmax < 0.1 eV/A", fm < 0.1), ("0.1 <= fmax < 1", (fm >= 0.1) & (fm < 1)),
                     ("1 <= fmax < 5", (fm >= 1) & (fm < 5)), ("fmax >= 5", fm >= 5)]:
        if m.any():
            print("%-26s frames %4d   energy RMSE %8.2f meV/atom (MAE %7.2f, mean %+7.2f)   force RMSE %6.3f eV/A" % (
                label, m.sum(), 1e3 * np.sqrt((de[m] ** 2).mean()), 1e3 * np.abs(de[m]).mean(), 1e3 * de[m].mean(),
                np.sqrt((df[m] ** 2).mean())))
    if py_csv and os.path.exists(py_csv):
        py = {(r["system"], int(r["frame"])): r for r in csv.DictReader(open(py_csv))}
        dd = [(abs(r["de_lmp"] - float(py[(r["system"], r["frame"])]["de_" + py_name])),
               abs(r["df_lmp"] - float(py[(r["system"], r["frame"])]["df_" + py_name])))
              for r in res if (r["system"], r["frame"]) in py and ("de_" + py_name) in py[(r["system"], r["frame"])]]
        if dd:
            dd = np.array(dd)
            print("LAMMPS against Python on %d common frames: largest difference %.2e meV/atom in energy, %.2e eV/A in force RMSE" % (
                len(dd), 1e3 * dd[:, 0].max(), dd[:, 1].max()))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        collect(*sys.argv[2:6])
