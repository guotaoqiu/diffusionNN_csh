"""Small readers that turn structure files into (symbols, positions, cell) and tensors."""
import os
import numpy as np
import torch

from . import SYMBOLS

ALIASES = {"Ow": "O", "Oh": "O", "O(S)": "O", "Os": "O", "Hw": "H", "Ho": "H", "Cw": "Ca", "D": "H"}


def read_poscar(path):
    """VASP POSCAR/CONTCAR (version 5 with a species line; zero counts and labels like Ow, Hw are accepted)."""
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    scale = float(lines[1].split()[0])
    cell = np.array([[float(v) for v in lines[k].split()[:3]] for k in (2, 3, 4)])
    labels = lines[5].split()
    counts = [int(v) for v in lines[6].split()]
    cell = cell * scale if scale > 0 else cell * (abs(scale) / abs(np.linalg.det(cell))) ** (1.0 / 3.0)
    k = 7
    if lines[k].strip()[:1].lower() == "s":
        k += 1
    direct = lines[k].strip()[:1].lower() == "d"
    n = sum(counts)
    xyz = np.array([[float(v) for v in lines[k + 1 + a].split()[:3]] for a in range(n)])
    pos = xyz @ cell if direct else xyz * (scale if scale > 0 else 1.0)
    symbols = []
    for lab, c in zip(labels, counts):
        lab = lab.split("_")[0].split("/")[0]
        symbols += [ALIASES.get(lab, lab)] * c
    return symbols, pos, cell


def read_deepmd_npy(system_dir, frame=0, set_name=None):
    """One frame of a DeePMD-kit npy system folder (type.raw, type_map.raw, set.*/coord.npy, box.npy)."""
    types = np.loadtxt(os.path.join(system_dir, "type.raw"), dtype=int, ndmin=1)
    tmap = open(os.path.join(system_dir, "type_map.raw")).read().split()
    sets = sorted(d for d in os.listdir(system_dir) if d.startswith("set.")) if set_name is None else [set_name]
    for s in sets:
        coord = np.load(os.path.join(system_dir, s, "coord.npy"), mmap_mode="r")
        if frame < coord.shape[0]:
            box = np.load(os.path.join(system_dir, s, "box.npy"), mmap_mode="r")
            return [tmap[t] for t in types], np.array(coord[frame]).reshape(-1, 3), np.array(box[frame]).reshape(3, 3)
        frame -= coord.shape[0]
    raise IndexError("frame beyond the end of %s" % system_dir)


def to_tensors(symbols, pos, cell, order=SYMBOLS, dtype=torch.float64, device=None):
    idx = {s: k for k, s in enumerate(order)}
    species = torch.tensor([idx[ALIASES.get(s, s)] for s in symbols], dtype=torch.long, device=device)
    return (torch.tensor(np.asarray(pos), dtype=dtype, device=device),
            torch.tensor(np.asarray(cell), dtype=dtype, device=device), species)
