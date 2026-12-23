"""Energy and force errors of Deep Potential models on DeePMD npy systems, frame by frame, and the spread
between the models whose name starts with "seed" (model deviation).

  python eval_models.py ROOT OUT.csv name=model_file [name=model_file ...]
"""
import csv
import os
import sys
import time
import traceback

import numpy as np

root, out = sys.argv[1], sys.argv[2]
models = [a.split("=", 1) for a in sys.argv[3:]]
data = []
for d, _, files in sorted(os.walk(root)):
    if "type.raw" not in files:
        continue
    types = np.loadtxt(os.path.join(d, "type.raw"), dtype=int, ndmin=1)
    tmap = open(os.path.join(d, "type_map.raw")).read().split()
    for s in sorted(x for x in os.listdir(d) if x.startswith("set.")):
        coord = np.load(os.path.join(d, s, "coord.npy"))
        box = np.load(os.path.join(d, s, "box.npy"))
        energy = np.load(os.path.join(d, s, "energy.npy")).ravel()
        force = np.load(os.path.join(d, s, "force.npy"))
        data.append((os.path.relpath(d, root), types, tmap, coord, box, energy, force))
print("systems %d  frames %d" % (len(data), sum(len(x[5]) for x in data)), flush=True)

from deepmd.infer import DeepPot  # noqa: E402

pred = {}
for name, path in models:
    t0 = time.time()
    try:
        dp = DeepPot(path)
        mt = list(dp.get_type_map())
        print("model %-10s type map %s  cutoff %.2f A  file %s" % (name, mt, dp.get_rcut(), path), flush=True)
        res = []
        for sysname, types, tmap, coord, box, energy, force in data:
            nf = len(energy)
            atype = np.array([mt.index(tmap[t]) for t in types])
            ret = dp.eval(coord.reshape(nf, -1), box.reshape(nf, 9), atype)
            res.append((np.asarray(ret[0]).reshape(-1), np.asarray(ret[1]).reshape(nf, -1, 3)))
        pred[name] = res
        print("   evaluated in %.0f s" % (time.time() - t0), flush=True)
    except Exception:
        print("model %s FAILED" % name)
        traceback.print_exc(file=sys.stdout)

seeds = [n for n in pred if n.startswith("seed")]
rows = []
for k, (sysname, types, tmap, coord, box, energy, force) in enumerate(data):
    nat, nf = len(types), len(energy)
    fref = force.reshape(nf, nat, 3)
    for a in range(nf):
        row = dict(system=sysname, frame=a, natoms=nat, fmax=float(np.abs(fref[a]).max()),
                   volume=float(abs(np.linalg.det(box[a].reshape(3, 3)))), e_ref=float(energy[a] / nat))
        for name in pred:
            e, f = pred[name][k]
            row["de_" + name] = float((e[a] - energy[a]) / nat)
            row["df_" + name] = float(np.sqrt(((f[a] - fref[a]) ** 2).mean()))
        if len(seeds) > 1:
            fs = np.stack([pred[n][k][1][a] for n in seeds])
            dev = np.sqrt(((fs - fs.mean(0)) ** 2).sum(-1).mean(0))
            row["devf_max"] = float(dev.max())
            row["deve"] = float(np.std([pred[n][k][0][a] / nat for n in seeds]))
            row["df_seedmean"] = float(np.sqrt(((fs.mean(0) - fref[a]) ** 2).mean()))
        rows.append(row)
if rows:
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

print("first two systems, frame by frame (volume A^3, largest reference force eV/A):")
for sysname in [data[0][0], data[1][0]] if len(data) > 1 else []:
    print("   %s: %s" % (sysname, "  ".join("%.0f/%.2f" % (r["volume"], r["fmax"]) for r in rows if r["system"] == sysname)))
fm = np.array([r["fmax"] for r in rows])
classes = [("all frames", fm >= 0), ("relaxed, fmax < 0.1 eV/A", fm < 0.1), ("0.1 <= fmax < 1", (fm >= 0.1) & (fm < 1)),
           ("1 <= fmax < 5", (fm >= 1) & (fm < 5)), ("fmax >= 5", fm >= 5)]
for label, m in classes:
    if not m.any():
        continue
    print("%-26s frames %4d" % (label, m.sum()))
    for name in pred:
        de = np.array([r["de_" + name] for r in rows])[m]
        df = np.array([r["df_" + name] for r in rows])[m]
        print("    %-10s energy RMSE %8.2f meV/atom (MAE %7.2f)   force RMSE %6.3f eV/A" % (
            name, 1e3 * np.sqrt((de ** 2).mean()), 1e3 * np.abs(de).mean(), np.sqrt((df ** 2).mean())))
    if len(seeds) > 1:
        dv = np.array([r["devf_max"] for r in rows])[m]
        er = np.array([r["df_seedmean"] for r in rows])[m]
        cc = np.corrcoef(np.log(dv), np.log(er))[0, 1] if m.sum() > 2 else float("nan")
        print("    seed ensemble: largest force deviation per frame, median %.3f, 95th percentile %.3f, max %.3f eV/A; "
              "correlation of log deviation with log force error %.2f" % (np.median(dv), np.percentile(dv, 95), dv.max(), cc))
