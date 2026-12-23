"""Add hydrogen to heavy-atom structures, or take the hydrogen of an all-atom structure out and put it back by rule.

  python protonate.py OUT ITEM [ITEM ...] [--seed 0]

ITEM is a POSCAR-type file or FOLDER:frame of a DeePMD npy system; name=ITEM names the output.
  - Heavy atoms only, with the oxygen written as O, Oh and Ow (the way train_denoiser.py writes generated
    structures): every Oh gets one H and every Ow two.
  - An all-atom structure: its H atoms are removed, every O keeps the number of H it had, and the H are placed
    again by rule. Relaxing this next to the original shows how much the heavy atoms and the oxygen labels leave open.
Writes OUT/<name>.vasp (all atoms, species in the order Ca Si Al O H; the heavy atoms keep their order within
a species) and prints one line per structure: number of H, formal charge of the cell, shortest contacts of
the new H and, for a rebuilt structure, how far the new H are from the old ones.
"""
import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cshdiff.heavy import oxygen_labels  # noqa: E402
from cshdiff.io import ALIASES, read_deepmd_npy, read_poscar  # noqa: E402
from cshdiff.protonate import protonate  # noqa: E402

ORDER = ("Ca", "Si", "Al", "O", "H")


def load_item(item):
    """-> name, symbols, species names as written (or None), positions, cell."""
    name = None
    if "=" in item.split(os.sep)[0]:
        name, item = item.split("=", 1)
    if os.path.isfile(item):
        symbols, pos, cell = read_poscar(item)
        with open(item) as f:
            lines = [f.readline() for _ in range(7)]
        written = []
        for lab, c in zip(lines[5].split(), lines[6].split()):
            written += [lab.split("_")[0].split("/")[0]] * int(c)
        name = name or os.path.splitext(os.path.basename(item))[0]
    else:
        folder, _, frame = item.rpartition(":")
        if not folder:
            folder, frame = item, "0"
        symbols, pos, cell = read_deepmd_npy(folder, int(frame))
        written = None
        name = name or "%s_f%d" % (os.path.basename(os.path.normpath(folder)), int(frame))
    symbols = [ALIASES.get(s, s) for s in symbols]
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name), np.array(symbols), written, np.asarray(pos, float), np.asarray(cell, float)


def write_poscar(path, title, symbols, pos, cell):
    sym = np.asarray(symbols)
    present = [e for e in ORDER if (sym == e).any()]
    with open(path, "w") as f:
        f.write("%s\n1.0\n" % title)
        f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in cell))
        f.write(" ".join(present) + "\n" + " ".join(str(int((sym == e).sum())) for e in present) + "\nCartesian\n")
        for e in present:
            f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in np.asarray(pos)[sym == e]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("items", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("%-34s %-7s %5s %4s %6s | %5s %5s %5s | new H from the old ones (A): median, largest; old H that were on no O or a third on one O" % (
        "structure", "mode", "heavy", "H", "charge", "H-H", "H-cat", "H..O"))
    bad = 0
    for item in args.items:
        try:
            name, sym, written, pos, cell = load_item(item)
            unknown = sorted(set(sym) - set(ORDER))
            if unknown:
                raise ValueError("elements outside Ca, Si, Al, O, H: %s" % " ".join(unknown))
            if (sym == "H").any():
                mode = "rebuilt"
                lab, free, h3 = oxygen_labels(sym, pos, cell)
                keep = sym != "H"
                old_h = pos[~keep]
                sym, pos, lab = sym[keep], pos[keep], lab[keep]
            else:
                mode, old_h, free, h3 = "added", None, 0, 0
                written = np.array(written if written is not None else list(sym))
                lab = np.where(written == "Oh", 1, np.where(written == "Ow", 2, np.where(sym == "O", 0, -1)))
            out_sym, out_pos, info = protonate(sym, pos, cell, lab, seed=args.seed)
            note = ""
            if old_h is not None and len(old_h) and info["n_h"]:
                f = (out_pos[len(sym):, None, :] - old_h[None, :, :]) @ np.linalg.inv(cell)
                d = np.linalg.norm((f - np.round(f)) @ cell, axis=2).min(axis=1)
                note = "%.2f %.2f; %d %d" % (np.median(d), d.max(), free, h3)
            write_poscar(os.path.join(args.out, name + ".vasp"), "%s, H %s by rule" % (name, mode), out_sym, out_pos, cell)
            print("%-34s %-7s %5d %4d %+6d | %5.2f %5.2f %5.2f | %s" % (
                name[-34:], mode, len(sym), info["n_h"], info["charge"], info["d_hh"], info["d_hcat"], info["d_ho"], note), flush=True)
        except Exception as ex:
            bad += 1
            print("%-34s FAILED %r" % (item[-34:], ex), flush=True)
    return 1 if bad == len(args.items) else 0


if __name__ == "__main__":
    sys.exit(main())
