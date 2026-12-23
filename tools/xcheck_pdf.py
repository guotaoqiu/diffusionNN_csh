"""Cross-check of the PDF operator against diffpy (diffpy.srreal, the code behind PDFgui and diffpy-CMI).

  python xcheck_pdf.py [--sigma 0.08] [--rmax 20] [--qmax 20] [--csv OUT.csv] [--curves PREFIX] ITEM ...
                       [--instr QMAX,QDAMP,QBROAD,DELTA2,DIAMETER]

ITEM: a POSCAR-type file, a DeePMD npy system folder (folder or folder:frame), or one of the built-in
test structures quartz, portlandite, chains. One line per structure with the profile residual Rw between
the two codes, over 0.5 A to rmax - 1 A:

  n_plain   neutron G(r), no termination                 this code (r space)  vs  PDFCalculator
  n_qmax    neutron G(r), terminated at qmax             this code (r space)  vs  PDFCalculator
  x_debye   X-ray G(r), Q-dependent form factors, qmax   this code (Q space)  vs  DebyePDFCalculator
  x_short   size of the r-space shortcut for X-rays      this code: r space (Q-averaged weights) vs Q space
  x_z       size of the usual Z-weight approximation     PDFCalculator (weights f(0) = Z) vs this code (Q space)
  n_instr   neutron G(r) with the terms of a measurement this code (r space)  vs  PDFCalculator
            (--instr: Q resolution qdamp and qbroad, correlated motion delta2, a spherical domain; the
            default is the one-day series of Grangeon 2017 with delta2 = 0.3 A^2 and 4 nm). diffpy cuts
            F(Q) on its own Q grid, so this code is run at the cut-off that diffpy really uses.
  instr     how much these terms change G(r)             this code: with the terms vs without

The first three and n_instr test the code; x_short and x_z say how much the cheaper X-ray formulas differ
from the calculation that corresponds to a measurement. Every atom gets U_iso = sigma^2 / 2 in diffpy, which is
the same peak width. DebyePDFCalculator keeps the density ramp 4 pi rho0 r, which is subtracted here.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.elements import B_NEUTRON, MASS  # noqa: E402
from cshdiff.io import ALIASES, read_deepmd_npy, read_poscar, to_tensors  # noqa: E402
from cshdiff.pdf import PDF, rw  # noqa: E402


def load(item):
    if item in ("quartz", "portlandite", "chains"):
        sys.path.insert(0, os.path.join(HERE, "..", "tests"))
        import builders
        if item == "chains":
            atoms = builders.chains([5, 8, 7, 5], al_at={(0, 2): True}, box=44.0, silanol_every=3, n_water=40, n_caoh=12)[0]
        else:
            atoms = getattr(builders, item)().repeat((3, 3, 2))
        return atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.cell)
    path, _, frame = item.partition(":")
    if os.path.isdir(path):
        return read_deepmd_npy(path, int(frame or 0))
    return read_poscar(path)


def diffpy_cutoff(qmax, dr, rmax):
    """The cut-off that PDFCalculator really applies: the middle of the cell of its Q grid that holds qmax."""
    from diffpy.srreal.pdfcalculator import PDFCalculator
    c = PDFCalculator(rmin=dr / 2, rmax=rmax + dr, rstep=dr / 2)
    c.qmax = qmax
    return (math.floor(qmax / c.qstep) + 0.5) * c.qstep


def reference(kind, symbols, pos, cell, sigma, radiation, r, dr, rmax, qmax, instr=None):
    from diffpy.srreal.pdfcalculator import DebyePDFCalculator, PDFCalculator
    from diffpy.structure import Atom, Lattice, Structure
    stru = Structure(lattice=Lattice(base=cell))
    for s, f in zip(symbols, pos @ np.linalg.inv(cell)):
        stru.append(Atom(s, f - np.floor(f), Uisoequiv=sigma ** 2 / 2))
    c = (PDFCalculator if kind == "pdf" else DebyePDFCalculator)(rmin=dr / 2, rmax=rmax + dr, rstep=dr / 2)
    c.qmax = qmax
    if instr:
        c.qdamp, c.qbroad, c.delta2 = instr[1], instr[2], instr[3]
        c.addEnvelope("sphericalshape")
        c.spdiameter = instr[4]
    c.scatteringfactortable = radiation
    if radiation == "neutron":                      # same scattering lengths in both codes
        for s in set(symbols):
            c.scatteringfactortable.setCustomAs(s, s, B_NEUTRON[s])
    rr, gg = c(stru)
    g = np.interp(r, rr, gg)
    if kind == "debye":
        g = g - 4 * math.pi * len(symbols) / abs(np.linalg.det(cell)) * r
    return torch.tensor(g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+")
    ap.add_argument("--sigma", type=float, default=0.08)
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--qmax", type=float, default=20.0)
    ap.add_argument("--dr", type=float, default=0.02)
    ap.add_argument("--instr", default="16.7,0.044,0.048,0.3,40", help="qmax, qdamp, qbroad, delta2, domain diameter of the n_instr column")
    ap.add_argument("--csv")
    ap.add_argument("--curves", help="write r and all curves of the first structure to PREFIX_curves.csv")
    a = ap.parse_args()
    try:
        import diffpy.srreal
        print("diffpy.srreal %s" % diffpy.srreal.__version__)
    except Exception as e:                           # noqa: BLE001
        print("diffpy.srreal is not available here: %s" % e)
        return 3
    kw = dict(r_max=a.rmax, dr=a.dr, sigma=a.sigma)
    instr = [float(v) for v in a.instr.split(",")]
    q_used = diffpy_cutoff(instr[0], a.dr, a.rmax)
    print("n_instr: qmax %g (diffpy cuts at %.3f), qdamp %g, qbroad %g, delta2 %g, domain %g A" % (instr[0], q_used, *instr[1:]))
    rows = []
    print("%-44s %5s %8s %8s %8s %8s %8s %8s %8s %8s %6s" % ("structure", "atoms", "g/cm3", "n_plain", "n_qmax", "x_debye", "x_short", "x_z", "n_instr", "instr", "s"))
    for n, item in enumerate(a.items):
        t0 = time.time()
        try:
            symbols, pos, cell = load(item)
        except Exception as e:                       # noqa: BLE001
            print("%-44s cannot be read: %s" % (item[-44:], e))
            continue
        symbols = [ALIASES.get(s, s) for s in symbols]
        pos, cell = np.asarray(pos, float), np.asarray(cell, float)
        x, c, sp = to_tensors(symbols, pos, cell)
        rho_m = sum(MASS[s] for s in symbols) / abs(np.linalg.det(cell)) * 1.66053907
        mine = {}
        for key, k2 in (("n_plain", dict(radiation="neutron")),
                        ("n_qmax", dict(radiation="neutron", qmax=a.qmax)),
                        ("x_q", dict(radiation="xray", mode="qspace", qmax=a.qmax, dq=0.01)),
                        ("x_r", dict(radiation="xray", qmax=a.qmax)),
                        ("n_instr", dict(radiation="neutron", qmax=q_used, qdamp=instr[1], qbroad=instr[2], delta2=instr[3], sp_diameter=instr[4]))):
            pdf = PDF(SYMBOLS, **kw, **k2)
            mine[key] = pdf(x, c, sp)
        r = pdf.r.numpy()
        ref = {"n_plain": reference("pdf", symbols, pos, cell, a.sigma, "neutron", r, a.dr, a.rmax, 0.0),
               "n_qmax": reference("pdf", symbols, pos, cell, a.sigma, "neutron", r, a.dr, a.rmax, a.qmax),
               "x_debye": reference("debye", symbols, pos, cell, a.sigma, "xray", r, a.dr, a.rmax, a.qmax),
               "x_z": reference("pdf", symbols, pos, cell, a.sigma, "xray", r, a.dr, a.rmax, a.qmax),
               "n_instr": reference("pdf", symbols, pos, cell, a.sigma, "neutron", r, a.dr, a.rmax, instr[0], instr=instr)}
        sel = slice(int(round(0.5 / a.dr)), int(round((a.rmax - 1.0) / a.dr)))
        res = {"n_plain": rw(mine["n_plain"][sel], ref["n_plain"][sel], fit_scale=False).item(),
               "n_qmax": rw(mine["n_qmax"][sel], ref["n_qmax"][sel], fit_scale=False).item(),
               "x_debye": rw(mine["x_q"][sel], ref["x_debye"][sel], fit_scale=False).item(),
               "x_short": rw(mine["x_r"][sel], mine["x_q"][sel], fit_scale=False).item(),
               "x_z": rw(ref["x_z"][sel], mine["x_q"][sel], fit_scale=False).item(),
               "n_instr": rw(mine["n_instr"][sel], ref["n_instr"][sel], fit_scale=False).item(),
               "instr": rw(mine["n_instr"][sel], mine["n_plain"][sel], fit_scale=False).item()}
        name = item if len(item) <= 44 else "..." + item[-41:]
        print("%-44s %5d %8.3f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %6.1f" % (
            name, len(symbols), rho_m, res["n_plain"], res["n_qmax"], res["x_debye"], res["x_short"], res["x_z"],
            res["n_instr"], res["instr"], time.time() - t0))
        rows.append(dict(structure=item, atoms=len(symbols), density=round(rho_m, 4), **{k: round(v, 5) for k, v in res.items()}))
        if a.curves and n == 0:
            with open(a.curves + "_curves.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["r", "n_plain", "n_plain_diffpy", "n_qmax", "n_qmax_diffpy", "x_qspace", "x_debye_diffpy", "x_rspace", "x_z_diffpy"])
                for k in range(len(r)):
                    w.writerow(["%.3f" % r[k]] + ["%.5f" % float(v[k]) for v in (mine["n_plain"], ref["n_plain"], mine["n_qmax"], ref["n_qmax"],
                                                                                  mine["x_q"], ref["x_debye"], mine["x_r"], ref["x_z"])])
    if rows:
        keys = ("n_plain", "n_qmax", "x_debye", "x_short", "x_z", "n_instr", "instr")
        print("median  %-36s %5s %8s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f" % ("", "", "", *[float(np.median([q[k] for q in rows])) for k in keys]))
        print("largest %-36s %5s %8s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f" % ("", "", "", *[float(np.max([q[k] for q in rows])) for k in keys]))
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
