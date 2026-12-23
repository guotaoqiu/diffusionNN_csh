"""Observables of finished structures -> one CSV row per structure.

  python analyze.py --out table.csv file1.vasp file2.vasp ...        (POSCAR-type files)
  python analyze.py --out table.csv --deepmd ROOT [--frame 0]        (every DeePMD npy system below ROOT)
  python analyze.py --out table.csv --deepmd ROOT --frame -1 --nproc 8   (all frames; adds energy and largest force)

Counting columns come from hard cutoffs (cshdiff.reference); columns starting with "soft_" come from the
differentiable versions (cshdiff.connectivity) and should agree with them. For CASHgen/pyCSH structures
the generator's own log (same name, .log) is read and reported in the "gen_" columns.

Chain columns come twice: plain names count only four-coordinated Al as a chain member (the conventional
reading of 29Si NMR); names ending in "_all" count every Al bonded to silicate oxygen (the topology, and
CASHgen's convention). Without Al the two are equal. If any structure contains Al, OUT_al.csv lists for
every Al atom its coordination number at three cutoffs and its nearest O distances.
--r0 AlO=2.25,OH=1.2 changes cutoffs (Angstrom) for the counting and the smooth versions alike.
"""
import argparse
import csv
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.connectivity import Connectivity  # noqa: E402
from cshdiff.elements import MASS  # noqa: E402
from cshdiff.geometry import density  # noqa: E402
from cshdiff.io import read_poscar, to_tensors  # noqa: E402
from cshdiff.pdf import PDF  # noqa: E402
from cshdiff.reference import count_connectivity  # noqa: E402

GEN_KEYS = {"Ca/Si ratio": "gen_ca_si", "SiOH/Si ratio": "gen_sioh_si", "CaOH/Ca ratio": "gen_caoh_ca", "MCL": "gen_mcl",
            "Al/Si ratio": "gen_al_si", "AlOH/Al ratio": "gen_aloh_al", "Al_Four_ratio": "gen_al4",
            "Al_Five_ratio": "gen_al5", "Al_Six_ratio": "gen_al6"}


def generator_log(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"\s*([A-Za-z_/ ]+?):\s+(-?[0-9.]+)\s*$", line)
            if m and m.group(1).strip() in GEN_KEYS:
                out[GEN_KEYS[m.group(1).strip()]] = float(m.group(2))
    return out


def analyse(name, symbols, pos, cell, conn, pdfs, masses, r0=None):
    x, c, sp = to_tensors(symbols, pos, cell)
    n = {s: int((sp == k).sum()) for k, s in enumerate(SYMBOLS)}
    hard = count_connectivity(pos, cell, sp.numpy(), SYMBOLS, r0=r0)
    wide = count_connectivity(pos, cell, sp.numpy(), SYMBOLS, r0=r0, al_chain="all") if n["Al"] else hard
    soft = conn(x, c, sp)
    si = max(n["Si"], 1)
    row = dict(name=name, natoms=len(symbols), **n, ca_si=n["Ca"] / si, al_si=n["Al"] / si, h_si=n["H"] / si,
               density=float(density(sp, c, masses)), volume=float(abs(np.linalg.det(cell))))
    for k in range(5):
        row["q%d" % k] = hard["q"][k]
    row.update(q2_1al=hard["q_al"][2, 1] + hard["q_al"][2, 2], q3_1al=hard["q_al"][3, 1] + hard["q_al"][3, 2],
               mcl_chains=hard["mcl_chains"], mcl_from_q=hard["mcl_from_q"], n_chains=len(hard["chain_sizes"]),
               n_endless=hard["n_endless"], n_endless_all=wide["n_endless"],
               longest_chain=int(hard["chain_sizes"][0]) if len(hard["chain_sizes"]) else 0,
               sioh_si=hard["sioh_si"], caoh_ca=hard["caoh_ca"], aloh_al=hard["aloh_al"], h2o_si=hard["h2o_si"],
               al4=hard["al_cn"][0], al5=hard["al_cn"][1], al6=hard["al_cn"][2],
               cn_ca=hard["cn_ca"], cn_si=hard["cn_si"], cn_al=hard["cn_al"],
               o_h0=int(hard["o_h_hist"][0]), o_h1=int(hard["o_h_hist"][1]), o_h2=int(hard["o_h_hist"][2]),
               o_h3=int(hard["o_h_hist"][3:].sum()), h_unbonded=hard["h_unbonded"], h_multi=hard["h_multi"],
               q1_all=wide["q"][1], q2_all=wide["q"][2], q3_all=wide["q"][3],
               q2_1al_all=wide["q_al"][2, 1] + wide["q_al"][2, 2], mcl_chains_all=wide["mcl_chains"],
               mcl_from_q_all=wide["mcl_from_q"], n_chains_all=len(wide["chain_sizes"]),
               si_o_al4=int(hard["per_si_links"][:, 1].sum()), si_o_al56=int(hard["per_si_links"][:, 2].sum()))
    al_rows = [dict(name=name, al=k, cn_205=int((dd < 2.05).sum()), cn_225=int((dd < 2.25).sum()),
                    cn_245=int((dd < 2.45).sum()), cn_used=int(hard["per_al_cn"][k]),
                    **{"d%d" % (m + 1): round(float(v), 3) for m, v in enumerate(dd[:8])})
               for k, dd in enumerate(hard["per_al_o_dist"])]
    for k in range(5):
        row["soft_q%d" % k] = float(soft["q"][k])
    row.update(soft_mcl=float(soft["mcl"]), soft_sioh_si=float(soft["sioh_si"]), soft_caoh_ca=float(soft["caoh_ca"]),
               soft_h2o_si=float(soft["h2o_si"]), soft_al4=float(soft["al_cn"][0]), soft_al6=float(soft["al_cn"][2]))
    curves = {k: p(x, c, sp).numpy() for k, p in pdfs.items()}
    return row, curves, al_rows


def deepmd_frames(path, which):
    """Yield (frame, symbols, positions, cell, energy per atom, largest force component) of one system folder."""
    types = np.loadtxt(os.path.join(path, "type.raw"), dtype=int, ndmin=1)
    tmap = open(os.path.join(path, "type_map.raw")).read().split()
    symbols = [tmap[t] for t in types]
    k = 0
    for s in sorted(d for d in os.listdir(path) if d.startswith("set.")):
        coord = np.load(os.path.join(path, s, "coord.npy"))
        box = np.load(os.path.join(path, s, "box.npy"))
        ep = os.path.join(path, s, "energy.npy")
        fp = os.path.join(path, s, "force.npy")
        energy = np.load(ep).ravel() if os.path.exists(ep) else None
        force = np.load(fp) if os.path.exists(fp) else None
        for a in range(coord.shape[0]):
            if which < 0 or which == k:
                yield (k, symbols, coord[a].reshape(-1, 3).astype(float), box[a].reshape(3, 3).astype(float),
                       float(energy[a]) / len(types) if energy is not None else float("nan"),
                       float(np.abs(force[a]).max()) if force is not None else float("nan"))
            k += 1


STATE = {}


def setup(pdf, rmax, r0=None):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    STATE["r0"] = r0
    STATE["conn"] = Connectivity(SYMBOLS, r0=r0)
    STATE["masses"] = torch.tensor([MASS[s] for s in SYMBOLS])
    STATE["pdfs"] = {}
    if pdf:
        STATE["pdfs"] = {"xray": PDF(SYMBOLS, r_max=rmax, dr=0.02, sigma=0.08, radiation="xray", qmax=22.0, mode="qspace"),
                         "neutron_d": PDF(SYMBOLS, r_max=rmax, dr=0.02, sigma=0.08, radiation="neutron", qmax=30.0,
                                          isotopes={"H": "D"})}


def run_one(task):
    """All requested structures of one file or system folder -> (rows, curves, rows per Al atom)."""
    path, kind, frame, root = task
    rows, store, al_rows = [], {}, []
    try:
        if kind == "poscar":
            symbols, pos, cell = read_poscar(path)
            name = os.path.basename(path)
            row, curves, al = analyse(name, symbols, pos, cell, STATE["conn"], STATE["pdfs"], STATE["masses"], STATE["r0"])
            row.update(generator_log(os.path.splitext(path)[0] + ".log"))
            rows.append(row); al_rows += al
            for key, g in curves.items():
                store["%s|%s" % (key, name)] = g.astype(np.float32)
        else:
            system = os.path.relpath(path, root)
            for k, symbols, pos, cell, epa, fmax in deepmd_frames(path, frame):
                name = "%s#%d" % (system, k)
                row, curves, al = analyse(name, symbols, pos, cell, STATE["conn"], STATE["pdfs"], STATE["masses"], STATE["r0"])
                row.update(system=system, frame=k, e_per_atom=epa, fmax=fmax)
                rows.append(row); al_rows += al
                for key, g in curves.items():
                    store["%s|%s" % (key, name)] = g.astype(np.float32)
    except Exception as ex:  # keep going, report at the end
        rows.append(dict(name=path, error=repr(ex)))
    return rows, store, al_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--deepmd", help="root folder with DeePMD npy systems")
    ap.add_argument("--frame", type=int, default=0, help="frame of every system; -1 takes all frames")
    ap.add_argument("--match", default="", help="only systems whose path contains this text")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdf", action="store_true", help="also save X-ray and neutron G(r) to OUT_pdf.npz")
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--r0", default="", help="cutoff overrides, e.g. AlO=2.25,OH=1.2")
    args = ap.parse_args()
    r0 = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.r0.split(",") if kv} or None
    tasks = [(f, "poscar", 0, "") for f in args.files]
    if args.deepmd:
        found = []
        for dirpath, dirnames, filenames in os.walk(args.deepmd, followlinks=True):
            if "type.raw" in filenames:
                dirnames[:] = []
                if args.match in dirpath:
                    found.append((dirpath, "deepmd", args.frame, args.deepmd))
        tasks += sorted(found)
    if args.limit:
        tasks = tasks[: args.limit]
    rows, store, al_rows, t0 = [], {}, [], time.time()
    if args.nproc > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(args.nproc, initializer=setup, initargs=(args.pdf, args.rmax, r0))
        results = pool.imap(run_one, tasks, chunksize=4)
    else:
        setup(args.pdf, args.rmax, r0)
        results = map(run_one, tasks)
    for k, (r, s, al) in enumerate(results):
        rows += r
        store.update(s)
        al_rows += al
        if (k + 1) % 100 == 0:
            print("  %d / %d files or systems, %d structures, %.0f s" % (k + 1, len(tasks), len(rows), time.time() - t0), flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 6)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if al_rows:
        keys = ["name", "al", "cn_205", "cn_225", "cn_245", "cn_used"] + ["d%d" % m for m in range(1, 9)]
        with open(os.path.splitext(args.out)[0] + "_al.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(al_rows)
    if store:
        setup(True, args.rmax, r0)
        store["r"] = next(iter(STATE["pdfs"].values())).r.numpy().astype(np.float32)
        np.savez_compressed(os.path.splitext(args.out)[0] + "_pdf.npz", **store)
    bad = [r for r in rows if "error" in r]
    print("analysed %d structures in %.0f s, %d failed -> %s" % (len(rows) - len(bad), time.time() - t0, len(bad), args.out))
    for r in bad[:5]:
        print("  FAILED", r["name"], r["error"])


if __name__ == "__main__":
    main()
