#!/usr/bin/env python3
"""compare_extxyz.py - errors of a MACE model against the DFT labels of an extended XYZ file.

  mace_eval_configs --configs DATA/test.xyz --model MODEL.model --output OUT.xyz --compute_stress [--head HEAD]
  python compare_extxyz.py OUT.xyz [--by source] [--csv ERRORS.csv]

mace_eval_configs (a command of mace-torch) keeps every frame with its labels and adds MACE_energy, MACE_forces
and MACE_stress; this script reads the two sets of numbers from that one file. Other key names: --ref REF_
and --pred MACE_ are the prefixes of energy, forces and stress.

Printed, for all frames and with --by KEY for every value of that entry of the frames (source: where
make_extxyz.py took the frame from):
  energy   root mean square and mean of (model - DFT) per atom, in meV/atom. A foundation model and your DFT
           differ by a constant per atom of every element, so the mean can be large before a fine-tuning.
           "offsets fitted" is the root mean square that is left after one constant per element has been
           fitted to the differences by least squares: the part that reference energies cannot take away.
  forces   root mean square and mean absolute difference of the components (meV/A), and the root mean square
           of the DFT forces as a scale
  stress   root mean square of the six components (GPa) and of the pressure, where both stresses are there

Needs numpy and ASE only.
"""
import argparse
import csv
import sys

import numpy as np

EV_A3_TO_GPA = 160.21766208


def as_matrix(s):
    """A stress as 3 x 3, from 3 x 3, nine numbers or the six numbers of Voigt (xx yy zz yz xz xy)."""
    s = np.asarray(s, float)
    if s.shape == (3, 3):
        return s
    if s.size == 9:
        return s.reshape(3, 3)
    if s.size == 6:
        s = s.reshape(6)
        return np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    raise ValueError("a stress of shape %s" % (s.shape,))


def collect(frames, ref="REF_", pred="MACE_"):
    """The numbers of every frame that has both energies and both forces."""
    out = []
    for at in frames:
        if ref + "energy" not in at.info or pred + "energy" not in at.info or ref + "forces" not in at.arrays or pred + "forces" not in at.arrays:
            continue
        d = dict(symbols=at.get_chemical_symbols(), n=len(at), e_ref=float(at.info[ref + "energy"]), e_pred=float(at.info[pred + "energy"]),
                 f_ref=np.asarray(at.arrays[ref + "forces"], float), f_pred=np.asarray(at.arrays[pred + "forces"], float), info=at.info)
        if ref + "stress" in at.info and pred + "stress" in at.info:
            d["s_ref"], d["s_pred"] = as_matrix(at.info[ref + "stress"]), as_matrix(at.info[pred + "stress"])
        out.append(d)
    return out


def errors(items):
    """Error numbers of a list of frames (see the text at the top)."""
    de = np.array([(d["e_pred"] - d["e_ref"]) / d["n"] for d in items])
    elements = sorted({s for d in items for s in d["symbols"]})
    counts = np.array([[d["symbols"].count(e) for e in elements] for d in items], float)
    diff = np.array([d["e_pred"] - d["e_ref"] for d in items])
    offsets, *_ = np.linalg.lstsq(counts, diff, rcond=None)
    left = (diff - counts @ offsets) / np.array([d["n"] for d in items])
    df = np.concatenate([(d["f_pred"] - d["f_ref"]).reshape(-1) for d in items])
    fr = np.concatenate([d["f_ref"].reshape(-1) for d in items])
    out = dict(frames=len(items), atoms=int(sum(d["n"] for d in items)),
               e_rmse_meV=1e3 * float(np.sqrt((de ** 2).mean())), e_mean_meV=1e3 * float(de.mean()),
               e_fit_rmse_meV=1e3 * float(np.sqrt((left ** 2).mean())),
               offsets_eV={e: float(o) for e, o in zip(elements, offsets)}, offsets_rank=int(np.linalg.matrix_rank(counts)),
               f_rmse_meV_A=1e3 * float(np.sqrt((df ** 2).mean())), f_mae_meV_A=1e3 * float(np.abs(df).mean()),
               f_ref_rms_meV_A=1e3 * float(np.sqrt((fr ** 2).mean())))
    with_s = [d for d in items if "s_ref" in d]
    out["frames_with_stress"] = len(with_s)
    if with_s:
        idx = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
        ds = np.array([[d["s_pred"][i] - d["s_ref"][i] for i in idx] for d in with_s]) * EV_A3_TO_GPA
        dp = np.array([-(np.trace(d["s_pred"]) - np.trace(d["s_ref"])) / 3.0 for d in with_s]) * EV_A3_TO_GPA
        out.update(s_rmse_GPa=float(np.sqrt((ds ** 2).mean())), p_rmse_GPa=float(np.sqrt((dp ** 2).mean())), p_mean_GPa=float(dp.mean()))
    return out


def line(name, r):
    text = "%-28s %6d frames | energy rms %8.2f mean %+9.2f meV/atom, offsets fitted %7.2f | forces rms %7.1f mae %7.1f meV/A (DFT rms %7.1f)" % (
        name[:28], r["frames"], r["e_rmse_meV"], r["e_mean_meV"], r["e_fit_rmse_meV"], r["f_rmse_meV_A"], r["f_mae_meV_A"], r["f_ref_rms_meV_A"])
    if r["frames_with_stress"]:
        text += " | stress rms %.3f GPa, pressure rms %.3f mean %+.3f GPa (%d frames)" % (r["s_rmse_GPa"], r["p_rmse_GPa"], r["p_mean_GPa"], r["frames_with_stress"])
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--ref", default="REF_", help="prefix of the DFT labels")
    ap.add_argument("--pred", default="MACE_", help="prefix of the numbers of the model")
    ap.add_argument("--by", default="", help="also one line for every value of this entry of the frames, for example source")
    ap.add_argument("--csv", default="", help="write the lines to this file")
    args = ap.parse_args(argv)
    from ase.io import read
    frames = read(args.file, index=":")
    items = collect(frames, args.ref, args.pred)
    if not items:
        print("no frame of %s has %senergy, %senergy, %sforces and %sforces" % (args.file, args.ref, args.pred, args.ref, args.pred)); return 1
    if len(items) < len(frames):
        print("%d of %d frames have both sets of numbers; the others are left out" % (len(items), len(frames)))
    table = [("all", errors(items))]
    if args.by:
        values = sorted({str(d["info"].get(args.by, "")) for d in items})
        table += [(v, errors([d for d in items if str(d["info"].get(args.by, "")) == v])) for v in values]
    for name, r in table:
        print(line(name, r))
    r = table[0][1]
    print("fitted offsets (eV per atom of the element, model - DFT): %s%s" % (
        ", ".join("%s %+.4f" % kv for kv in r["offsets_eV"].items()),
        "" if r["offsets_rank"] == len(r["offsets_eV"]) else
        "; the frames have only %d independent compositions for %d elements, so the single offsets are not fixed, only the part they leave"
        % (r["offsets_rank"], len(r["offsets_eV"]))))
    if args.csv:
        cols = ["frames", "atoms", "e_rmse_meV", "e_mean_meV", "e_fit_rmse_meV", "f_rmse_meV_A", "f_mae_meV_A", "f_ref_rms_meV_A",
                "frames_with_stress", "s_rmse_GPa", "p_rmse_GPa", "p_mean_GPa"]
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name"] + cols)
            for name, r in table:
                w.writerow([name] + [r.get(c, "") for c in cols])
    return 0


if __name__ == "__main__":
    sys.exit(main())
