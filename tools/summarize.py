"""Binned summary of a table written by analyze.py.

  python summarize.py table.csv [--by ca_si] [--step 0.1] [--fmax 0.1] [--cols q1,q2,sioh_si]

Prints, per bin of the --by column: number of structures, the ensemble Q-species fractions and the mean
chain length that NMR would report for that ensemble, MCL = 2 (Q1 + Q2 + 0.5 Q2(1Al)) / Q1, then mean and
standard deviation of the other columns. --fmax keeps only rows whose largest force is below the value
(the relaxed frames of a DFT data set).
"""
import argparse
import csv

import numpy as np

DEFAULT = "density,sioh_si,caoh_ca,h2o_si,cn_ca,cn_si,mcl_chains"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--by", default="ca_si")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--fmax", type=float, default=0.0)
    ap.add_argument("--cols", default=DEFAULT)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.table)) if not r.get("error")]
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")
    print("rows read: %d" % len(rows))
    if rows and "fmax" in rows[0]:
        f = np.array([num(r, "fmax") for r in rows])
        edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 1e9]
        print("largest force component per frame (eV/A): " + "  ".join(
            "<%g: %d" % (edges[k + 1], ((f >= edges[k]) & (f < edges[k + 1])).sum()) for k in range(len(edges) - 1)))
        if args.fmax > 0:
            rows = [r for r, v in zip(rows, f) if v < args.fmax]
            print("kept %d rows with fmax < %g" % (len(rows), args.fmax))
    if not rows:
        return
    by = np.array([num(r, args.by) for r in rows])
    cols = [c for c in args.cols.split(",") if c in rows[0]]
    q = np.array([[num(r, "q%d" % k) for k in range(5)] for r in rows])
    q2al = np.array([num(r, "q2_1al") for r in rows])
    data = {c: np.array([num(r, c) for r in rows]) for c in cols}
    bad_h = np.array([num(r, "h_unbonded") for r in rows]) if "h_unbonded" in rows[0] else np.zeros(len(rows))
    o3 = np.array([num(r, "o_h3") for r in rows]) if "o_h3" in rows[0] else np.zeros(len(rows))
    print("structures with an H atom bonded to no O: %d ; with an O carrying three or more H: %d" % ((bad_h > 0).sum(), (o3 > 0).sum()))
    lo = np.floor(np.nanmin(by) / args.step) * args.step
    edges = np.arange(lo, np.nanmax(by) + args.step, args.step)
    print("%-11s %5s  %5s %5s %5s %5s %5s  %6s | %s" % (args.by, "n", "Q0", "Q1", "Q2", "Q3", "Q4", "MCL",
                                                      "  ".join("%-13s" % c[:13] for c in cols)))
    for a in edges:
        m = (by >= a - 1e-9) & (by < a + args.step - 1e-9)
        if not m.any():
            continue
        qm = q[m].mean(0)
        mcl = 2.0 * (qm[1] + qm[2] + 0.5 * q2al[m].mean()) / qm[1] if qm[1] > 1e-9 else float("inf")
        print("%4.2f-%4.2f   %5d  %5.3f %5.3f %5.3f %5.3f %5.3f  %6.2f | %s" % (
            a, a + args.step, m.sum(), qm[0], qm[1], qm[2], qm[3], qm[4], mcl,
            "  ".join("%6.3f+-%5.3f" % (np.nanmean(data[c][m]), np.nanstd(data[c][m])) for c in cols)))


if __name__ == "__main__":
    main()
