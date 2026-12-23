"""Turn crystal structures of minerals (CIF files) into heavy-atom starting structures with oxygen labels.

  python minerals.py OUT FILE.cif [FILE.cif ...] [--supercell 2 2 1] [--min-length 10] [--min-heavy 100]
                     [--samples 1] [--seed 0] [--labels auto]

For every file: the sites are spread over the cell with the symmetry operations of the file, a supercell is built
(the smallest with all three widths of at least --min-length and at least --min-heavy atoms, or the one given),
one ordered arrangement is chosen where sites are partly occupied (no two atoms closer than they can be; --samples
gives several arrangements), and every O is labelled as bare, hydroxyl or water: from the column of attached
hydrogens if the file has one, from the H positions if it has those, from bond valences otherwise. Where the
file or its H positions leave the cell charged (many files name the water but not the hydroxyl groups), the
missing hydrogen is placed by bond valences ("file+bv", "H sites+bv"). --labels can force one of "file",
"H sites", "bond valence".
Writes OUT/<name>.vasp with the heavy atoms and the species O, Oh and Ow, which tools/protonate.py turns into an
all-atom structure, and OUT/minerals.csv. Prints one line per structure.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.minerals import build  # noqa: E402
from cshdiff.reference import count_connectivity  # noqa: E402

SPECIES = ("Ca", "Si", "Al", "O", "Oh", "Ow")
COLUMNS = ("name", "mineral", "space_group", "supercell", "a", "b", "c", "alpha", "beta", "gamma", "heavy", "Ca", "Si", "Al", "O",
           "H", "ca_si", "h2o_si", "density", "charge", "o_bare", "o_oh", "o_h2o", "labels", "completed", "charge_source", "bv_agree", "partial", "kept",
           "clashes", "exact", "rounding", "q0", "q1", "q2", "q3", "q4", "cn_si", "cn_ca", "reference")


def write_heavy_poscar(path, title, symbols, pos, cell, labels):
    """Heavy atoms with the oxygen written as O (bare), Oh (hydroxyl) and Ow (water)."""
    sym, lab = np.asarray(symbols), np.asarray(labels)
    name = np.where(sym == "O", np.array(["O", "Oh", "Ow"])[np.clip(lab, 0, 2)], sym)
    present = [s for s in SPECIES if (name == s).any()]
    with open(path, "w") as f:
        f.write("%s\n1.0\n" % title)
        f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in cell))
        f.write(" ".join(present) + "\n" + " ".join(str(int((name == s).sum())) for s in present) + "\nCartesian\n")
        for s in present:
            f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in np.asarray(pos)[name == s]))


def cell_parameters(cell):
    a, b, c = (np.linalg.norm(v) for v in cell)
    ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    return a, b, c, ang(cell[1], cell[2]), ang(cell[0], cell[2]), ang(cell[0], cell[1])


def describe(name, res):
    """One row of the table for a structure returned by cshdiff.minerals.build."""
    rep, sym = res["report"], res["symbols"]
    species = np.array([SYMBOLS.index(s) for s in sym])
    conn = count_connectivity(res["pos"], res["cell"], species, SYMBOLS)
    n = rep["count"]
    par = cell_parameters(res["cell"])
    row = dict(name=name, mineral=rep["mineral"], space_group=rep["space_group"], supercell="%dx%dx%d" % tuple(rep["supercell"]),
               heavy=rep["n_heavy"], H=rep["n_h"], ca_si=n["Ca"] / max(n["Si"], 1), h2o_si=0.5 * rep["n_h"] / max(n["Si"], 1),
               density=rep["density"], charge=rep["charge"], o_bare=rep["o_labels"][0], o_oh=rep["o_labels"][1],
               o_h2o=rep["o_labels"][2], labels=rep["source"], completed=rep["n_completed"], charge_source=rep["charge_source"], bv_agree="%d/%d" % (rep["bv_agree"], rep["n_o"]),
               partial=rep["n_partial"], kept=rep["n_kept"], clashes=rep["clashes"], exact=int(rep["exact"]),
               rounding=rep["rounding"], cn_si=conn["cn_si"], cn_ca=conn["cn_ca"], reference=rep["reference"])
    row.update({k: v for k, v in zip(("a", "b", "c", "alpha", "beta", "gamma"), par)})
    row.update({e: n[e] for e in ("Ca", "Si", "Al", "O")})
    row.update({"q%d" % k: float(conn["q"][k]) for k in range(5)})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--supercell", type=int, nargs=3, default=None)
    ap.add_argument("--min-length", type=float, default=10.0)
    ap.add_argument("--min-heavy", type=int, default=100)
    ap.add_argument("--samples", type=int, default=1, help="arrangements per file where sites are partly occupied")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default="auto", choices=("auto", "file", "H sites", "bond valence"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("%-30s %-16s %-7s %5s %-17s %4s %5s %5s %5s %3s | %-12s %3s %-7s | %-9s %3s | %-24s %4s %4s | %s" % (
        "structure", "mineral", "cells", "heavy", "Ca Si Al O", "H", "Ca/Si", "H2O/Si", "g/cm3", "chg", "labels", "new", "bv same",
        "part kept", "bad", "Q0 Q1 Q2 Q3 Q4 (%)", "cnSi", "cnCa", "reference"))
    rows, bad = [], 0
    for path in args.files:
        base = os.path.splitext(os.path.basename(path))[0]
        try:
            text = open(path, errors="replace").read()
            for k in range(max(args.samples, 1)):
                res = build(text, n=args.supercell, min_length=args.min_length, min_heavy=args.min_heavy, seed=args.seed + k,
                            labels=args.labels)
                rep = res["report"]
                name = base if k == 0 else "%s_s%d" % (base, k)
                row = describe(name, res)
                write_heavy_poscar(os.path.join(args.out, name + ".vasp"),
                                   "%s, %s, %s; O labels from %s" % (name, rep["mineral"] or "?", rep["reference"], rep["source"]),
                                   res["symbols"], res["pos"], res["cell"], res["labels"])
                rows.append(row)
                print("%-30s %-16s %-7s %5d %-17s %4d %5.2f %5.2f %5.2f %+3d | %-12s %3d %-7s | %4d %4d %3d | %-24s %4.2f %4.2f | %s" % (
                    name[-30:], row["mineral"][:16], row["supercell"], row["heavy"], "%d %d %d %d" % tuple(row[e] for e in ("Ca", "Si", "Al", "O")),
                    row["H"], row["ca_si"], row["h2o_si"], row["density"], row["charge"], row["labels"], row["completed"], row["bv_agree"],
                    row["partial"], row["kept"], row["clashes"], " ".join("%3.0f" % (100 * row["q%d" % q]) for q in range(5)),
                    row["cn_si"], row["cn_ca"], row["reference"][:70]), flush=True)
                if not rep["n_partial"]:
                    break                               # nothing to choose: one structure
        except Exception as ex:
            bad += 1
            print("%-30s left out: %s" % (base[-30:], str(ex)[:150]), flush=True)
    with open(os.path.join(args.out, "minerals.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("%.4f" % v if isinstance(v, float) else v) for k, v in row.items()})
    print("%d structures written to %s, %d files left out" % (len(rows), args.out, bad))
    return 1 if not rows else 0


if __name__ == "__main__":
    sys.exit(main())
