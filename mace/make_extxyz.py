#!/usr/bin/env python3
"""make_extxyz.py - write DFT-labelled frames as extended XYZ files for mace_run_train.

  python make_extxyz.py --out DATA --deepmd ROOT [ROOT ...] [options]
  python make_extxyz.py --out DATA --ase FILE [FILE ...] [--ase-format FORMAT] [options]

--deepmd ROOT  every DeePMD npy system at or below ROOT: a folder with type.raw, type_map.raw and
               set.*/coord.npy, box.npy, energy.npy, force.npy and, if it is there, virial.npy, in the units
               of DeePMD-kit and dpdata (A, eV, eV/A, virial in eV). dpdata writes such folders from the
               output of most DFT codes.
--ase FILE     every frame of a file that ASE reads together with its energy and forces, for example a VASP
               OUTCAR or vasprun.xml, or an extended XYZ file with calculator results. Wildcards are allowed.

Written: DATA/train.xyz, DATA/valid.xyz, DATA/test.xyz and DATA/summary.csv. Every frame carries
  REF_energy  total energy of the cell (eV); from ASE the energy that the forces belong to (the free energy
              of a calculation with smearing) where the file has it
  REF_forces  (eV/A)
  REF_stress  3 x 3 (eV/A^3), only where the source has a virial or a stress. Sign of ASE: tension is
              positive, stress = (1/V) dE/d(strain). A DeePMD virial is turned into -virial / volume, as
              dpdata does. Check the sign once against the pressure that your DFT code prints.
  source, frame   where the frame came from
REF_energy, REF_forces and REF_stress are the key names that mace_run_train reads by default
(mace-torch 0.3.17). The energies of all frames must come from one DFT setting (functional, pseudopotentials,
cutoffs, dispersion correction): the reference energies of the atoms are fitted to them.

Which frames are held out (--split):
  group   whole groups go to valid.xyz and test.xyz, a group being one DeePMD system or one file (default).
          Frames of one run resemble each other, so frames picked at random overstate the accuracy.
  block   of every group the last frames go to test.xyz and the ones before them to valid.xyz: for a few long runs.
  frame   frames picked at random.
--stride N keeps every N-th frame of a group, --max-force F leaves out frames with a larger force (eV/A).

Needs numpy and ASE only, so it runs in the environment of MACE.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

KEYS = ("REF_energy", "REF_forces", "REF_stress")


def find_systems(root):
    """DeePMD npy system folders at or below root, sorted."""
    found = []
    for folder, sub, files in os.walk(root):
        sub.sort()
        if "type.raw" in files and any(s.startswith("set.") for s in sub):
            found.append(folder)
    return sorted(found)


def read_deepmd(folder):
    """Frames of one DeePMD npy system: list of dicts with symbols, pos, cell, energy, forces, stress or None."""
    types = np.loadtxt(os.path.join(folder, "type.raw"), dtype=int, ndmin=1)
    path = os.path.join(folder, "type_map.raw")
    if not os.path.exists(path):
        raise ValueError("%s has no type_map.raw: the elements are not known" % folder)
    names = open(path).read().split()
    symbols = [names[t] for t in types]
    frames = []
    for s in sorted(d for d in os.listdir(folder) if d.startswith("set.")):
        d = os.path.join(folder, s)
        coord = np.load(os.path.join(d, "coord.npy")).reshape(-1, len(types), 3)
        box = np.load(os.path.join(d, "box.npy")).reshape(-1, 3, 3)
        energy = np.load(os.path.join(d, "energy.npy")).reshape(-1)
        force = np.load(os.path.join(d, "force.npy")).reshape(-1, len(types), 3)
        virial = np.load(os.path.join(d, "virial.npy")).reshape(-1, 3, 3) if os.path.exists(os.path.join(d, "virial.npy")) else None
        if not len(coord) == len(box) == len(energy) == len(force):
            raise ValueError("%s: the arrays do not have the same number of frames" % d)
        for k in range(len(coord)):
            stress = None
            if virial is not None:
                stress = -virial[k] / abs(np.linalg.det(box[k]))          # ASE sign, as dpdata converts it
                stress = 0.5 * (stress + stress.T)
            frames.append(dict(symbols=symbols, pos=np.array(coord[k], float), cell=np.array(box[k], float), energy=float(energy[k]),
                               forces=np.array(force[k], float), stress=stress))
    return frames


def read_ase(path, fmt=None):
    """Frames of a file that ASE reads with energy and forces."""
    from ase.io import read
    frames = []
    for at in read(path, index=":", format=fmt):
        if at.calc is None:
            raise ValueError("%s: ASE finds no energy and forces in this file" % path)
        try:
            energy = at.get_potential_energy(force_consistent=True)
        except Exception:                                # the file has one energy only
            energy = at.get_potential_energy()
        try:
            stress = np.array(at.get_stress(voigt=False), float)
            stress = 0.5 * (stress + stress.T)
        except Exception:                                # no stress in the file
            stress = None
        frames.append(dict(symbols=at.get_chemical_symbols(), pos=at.get_positions(), cell=np.array(at.get_cell()),
                           energy=float(energy), forces=np.array(at.get_forces(), float), stress=stress))
    return frames


def to_atoms(fr, source, k):
    from ase import Atoms
    at = Atoms(symbols=fr["symbols"], positions=fr["pos"], cell=fr["cell"], pbc=True)
    at.info["REF_energy"] = fr["energy"]
    at.arrays["REF_forces"] = fr["forces"]
    if fr["stress"] is not None:
        at.info["REF_stress"] = fr["stress"]
    at.info["source"] = source
    at.info["frame"] = int(k)
    return at


def check(fr):
    """A reason to leave the frame out, or an empty string."""
    if not np.isfinite(fr["energy"]) or not np.all(np.isfinite(fr["forces"])) or not np.all(np.isfinite(fr["pos"])):
        return "a number that is not finite"
    if fr["forces"].shape != fr["pos"].shape:
        return "forces and positions of different shape"
    if abs(np.linalg.det(fr["cell"])) < 1e-6:
        return "a cell without volume"
    return ""


def split(groups, how, f_valid, f_test, rng):
    """part[g][k] for every kept frame: "train", "valid" or "test"."""
    part = [["train"] * len(g["frames"]) for g in groups]
    if how == "group":
        n = len(groups)
        n_test = max(1, int(round(f_test * n))) if f_test > 0 else 0
        n_valid = max(1, int(round(f_valid * n))) if f_valid > 0 else 0
        if n - n_test - n_valid < 1:
            raise ValueError("%d groups are too few to hold out whole groups: use --split block or --split frame" % n)
        order = rng.permutation(n)
        for g in order[:n_test]:
            part[g] = ["test"] * len(groups[g]["frames"])
        for g in order[n_test:n_test + n_valid]:
            part[g] = ["valid"] * len(groups[g]["frames"])
    elif how == "block":
        for g, grp in enumerate(groups):
            n = len(grp["frames"])
            n_test = int(round(f_test * n))
            n_valid = int(round(f_valid * n))
            for k in range(n):
                part[g][k] = "test" if k >= n - n_test else "valid" if k >= n - n_test - n_valid else "train"
    else:
        where = [(g, k) for g, grp in enumerate(groups) for k in range(len(grp["frames"]))]
        order = rng.permutation(len(where))
        n_test = int(round(f_test * len(where)))
        n_valid = int(round(f_valid * len(where)))
        for i in order[:n_test]:
            part[where[i][0]][where[i][1]] = "test"
        for i in order[n_test:n_test + n_valid]:
            part[where[i][0]][where[i][1]] = "valid"
    return part


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deepmd", nargs="*", default=[], help="folders with DeePMD npy systems")
    ap.add_argument("--ase", nargs="*", default=[], help="files that ASE reads with energy and forces")
    ap.add_argument("--ase-format", default=None, help="format name for ASE, if it cannot tell from the file name")
    ap.add_argument("--split", default="group", choices=["group", "block", "frame"])
    ap.add_argument("--valid-fraction", type=float, default=0.1)
    ap.add_argument("--test-fraction", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=1, help="keep every N-th frame of a group")
    ap.add_argument("--max-force", type=float, default=0.0, help="leave out frames with a larger force (eV/A); 0: keep all")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not args.deepmd and not args.ase:
        print("give --deepmd ROOT or --ase FILE"); return 1
    if args.stride < 1 or not 0 <= args.valid_fraction < 1 or not 0 <= args.test_fraction < 1 or args.valid_fraction + args.test_fraction >= 1:
        print("--stride must be 1 or more, and the two fractions together below 1"); return 1

    groups, left_out = [], {}
    for root in args.deepmd:
        systems = find_systems(root)
        if not systems:
            print("no DeePMD npy system at or below %s" % root); return 1
        for folder in systems:
            groups.append(dict(name=os.path.relpath(folder, root) if folder != root else os.path.basename(os.path.normpath(root)),
                               frames=read_deepmd(folder)))
    for pattern in args.ase:
        paths = sorted(glob.glob(pattern))
        if not paths:
            print("no such file: %s" % pattern); return 1
        for path in paths:
            groups.append(dict(name=path, frames=read_ase(path, args.ase_format)))
    for grp in groups:
        kept = []
        for k, fr in enumerate(grp["frames"]):
            if k % args.stride:
                continue
            why = check(fr)
            if not why and args.max_force > 0 and float(np.linalg.norm(fr["forces"], axis=1).max()) > args.max_force:
                why = "a force above --max-force"
            if why:
                left_out[why] = left_out.get(why, 0) + 1
            else:
                kept.append((k, fr))
        grp["index"] = [k for k, fr in kept]
        grp["frames"] = [fr for k, fr in kept]
    groups = [g for g in groups if g["frames"]]
    if not groups:
        print("no frame is left"); return 1
    try:
        part = split(groups, args.split, args.valid_fraction, args.test_fraction, np.random.default_rng(args.seed))
    except ValueError as ex:
        print(ex); return 1

    from ase.data import atomic_numbers
    from ase.io import write
    os.makedirs(args.out, exist_ok=True)
    sets = {"train": [], "valid": [], "test": []}
    rows = []
    for grp, pg in zip(groups, part):
        for k, fr, p in zip(grp["index"], grp["frames"], pg):
            sets[p].append(to_atoms(fr, grp["name"], k))
        e = np.array([fr["energy"] / len(fr["symbols"]) for fr in grp["frames"]])
        fmax = max(float(np.linalg.norm(fr["forces"], axis=1).max()) for fr in grp["frames"])
        rows.append([grp["name"], len(grp["frames"]), len(grp["frames"][0]["symbols"]), "+".join(sorted(set(pg))),
                     "%.6f" % e.min(), "%.6f" % e.max(), "%.4f" % fmax, sum(fr["stress"] is not None for fr in grp["frames"])])
    for name, frames in sets.items():
        path = os.path.join(args.out, name + ".xyz")
        if frames:
            write(path, frames, format="extxyz")
        elif os.path.exists(path):                       # a file of an earlier call would be taken for a part of this set
            os.remove(path)
            print("removed %s of an earlier call: this call has no frames for it" % path)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "frames", "atoms", "part", "e_per_atom_min_eV", "e_per_atom_max_eV", "largest_force_eV_A", "frames_with_stress"])
        w.writerows(rows)

    every = [at for frames in sets.values() for at in frames]
    elements = sorted({s for at in every for s in at.get_chemical_symbols()}, key=lambda s: atomic_numbers[s])
    n_stress = sum("REF_stress" in at.info for at in every)
    nat = [len(at) for at in every]
    print("%d groups, %d frames of %d to %d atoms; %d of them with stress" % (len(groups), len(every), min(nat), max(nat), n_stress))
    for why, n in sorted(left_out.items()):
        print("left out: %d frames with %s" % (n, why))
    print("split by %s: train %d, valid %d, test %d frames" % (args.split, len(sets["train"]), len(sets["valid"]), len(sets["test"])))
    print("elements: %s; for --atomic_numbers: \"[%s]\"" % (" ".join(elements), ", ".join(str(atomic_numbers[s]) for s in elements)))
    if 0 < n_stress < len(every):
        print("note: only a part of the frames has a stress. Before training with a stress in the loss on this set, check how "
              "your version of MACE treats a frame without one.")
    print("written: %s" % ", ".join(os.path.join(args.out, n + ".xyz") for n, fr in sets.items() if fr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
