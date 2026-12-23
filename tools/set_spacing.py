"""Put the main layers of a tobermorite-like structure at a given layer-to-layer distance.

  python set_spacing.py OUT --distance D [--mode layers|affine] [--layer-rule 2 1 4] [--core 3.0] ITEM [ITEM ...]

ITEM is a POSCAR-type file (all atoms, or heavy atoms only); "name=ITEM" names the output. Writes OUT/<name>.vasp
(all atoms of the input, species in the order Ca Si Al O H; the atoms keep their order within a species) and
prints one line per structure.

The layers are taken parallel to the first two cell vectors, as in the cells of pyCSH and CASHgen. The main layers
are found by the rule of cshdiff/parts.py, and the sheets of their Ca give the height of every layer. The third
cell vector keeps its part along the layers and gets the height (number of layers) x D. Nothing moves along the
layers, so two neighbouring layers keep their position relative to each other.
  --mode layers  (the start for the generator) every main layer moves as a rigid body. The chain atoms outside the
                 main layers (the bridging tetrahedra: Si, and O bonded to Si) move with the layer nearest to them.
                 The other atoms (Ca between the layers, water, hydroxyl on Ca) keep their distance to the nearest
                 layer up to --core A from its middle; beyond that the distance is scaled, so that the middle of a
                 gap stays its middle.
  --mode affine  (the plain way, without a generator) every heavy atom keeps its fractional coordinates: all heights
                 are scaled by one factor, the layers included. A relaxation has to restore the layers afterwards.
In both ways every H goes with its O and is written --oh A from it (0.3 by default), in its old direction: squeezed
atoms come close, and an H at its full distance could then be nearer to another O and be counted with that one. So
every O keeps the number of H it had. The file is a start for tools/protonate.py and, with --mode layers, for the
generator (tools/train_denoiser.py --restore), which place the H anew; it is not a structure to relax as it is.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cshdiff.connectivity import R0  # noqa: E402
from cshdiff.elements import MASS  # noqa: E402
from cshdiff.geometry import pair_distances, pair_index  # noqa: E402
from cshdiff.heavy import HEAVY, oxygen_labels  # noqa: E402
from cshdiff.io import ALIASES, read_poscar  # noqa: E402
from cshdiff.parts import layer_parts  # noqa: E402

ORDER = ("Ca", "Si", "Al", "O", "H")
RULE = (2, 1, 4)             # the rule of the model that keeps the main layers
AMU_A3 = 1.66053907          # amu / A^3 in g / cm^3


def load_item(item):
    """-> name, symbols, positions, cell."""
    name = None
    if "=" in item.split(os.sep)[0]:
        name, item = item.split("=", 1)
    symbols, pos, cell = read_poscar(item)
    return name or os.path.splitext(os.path.basename(item))[0], symbols, pos, cell


def write_poscar(path, title, symbols, pos, cell):
    sym = np.array(symbols)
    present = [e for e in ORDER if (sym == e).any()]
    with open(path, "w") as f:
        f.write("%s\n1.0\n" % title + "".join("%.10f %.10f %.10f\n" % tuple(v) for v in cell))
        f.write(" ".join(present) + "\n" + " ".join("%d" % (sym == e).sum() for e in present) + "\nCartesian\n")
        for e in present:
            f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in pos[sym == e]))


def pairs(pos, cell, r_max):
    """All pairs closer than r_max, both ways -> first atom, second atom, vector from the first to the second."""
    x, c = torch.as_tensor(pos), torch.as_tensor(cell)
    i, j, s = pair_index(x, c, r_max)
    v = (x[j] + s @ c - x[i]).numpy()
    i, j = i.numpy(), j.numpy()
    return np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([v, -v])


def shortest(pos, cell, r_max=3.0):
    """Shortest distance between two atoms (r_max if none is closer), and the number of pairs below 1.3 A."""
    x, c = torch.as_tensor(pos), torch.as_tensor(cell)
    i, j, s = pair_index(x, c, r_max)
    if i.numel() == 0:
        return r_max, 0
    d = pair_distances(x, c, i, j, s).numpy()
    return float(d.min()), int((d < 1.3).sum())


def sheets(z, h, gap=5.0):
    """Heights of the layer Ca (within 0 to h, periodic) -> the middle of every sheet, in rising order, and the
    largest thickness of a sheet. Two Ca belong to different sheets when more than gap lies between them."""
    zc = np.sort(np.asarray(z, float))
    steps = np.diff(np.concatenate([zc, zc[:1] + h]))
    cuts = np.flatnonzero(steps > gap)
    if len(cuts) == 0:
        raise ValueError("the Ca of the main layers do not form sheets parallel to the first two cell vectors")
    mids, thick = [], 0.0
    for a, b in zip(cuts, np.roll(cuts, -1)):
        ids = np.arange(a + 1, b + 1) if b > a else np.concatenate([np.arange(a + 1, len(zc)), np.arange(0, b + 1)])
        zz = zc[ids].copy()
        zz[zz < zz[0]] += h
        mids.append(zz.mean() % h)
        thick = max(thick, float(zz.max() - zz.min()))
    return np.sort(np.array(mids)), thick


def set_spacing(symbols, pos, cell, distance, mode="layers", rule=RULE, core=3.0, oh=0.3):
    """-> new positions (n, 3; in the order of the input, inside the new cell), new cell, and a dict for the report:
    layers, before (mean layer-to-layer distance), after, thick (of the Ca sheets), kept, chain, free, n_h, kept_same
    (atoms of the main layers that the rule finds again afterwards), kept_after, o_changed (O that are counted with
    another number of H afterwards)."""
    sym = np.array([ALIASES.get(s, s) for s in symbols])
    cell = np.asarray(cell, float)
    frac = np.asarray(pos, float) @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    pos = frac @ cell
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    h = float(cell[2] @ normal)
    if h < 0:
        normal, h = -normal, -h
    z = pos @ normal                                                           # the height of every atom, 0 to h
    n = len(sym)
    heavy = np.flatnonzero(sym != "H")
    species = torch.tensor([HEAVY.index(s) for s in sym[heavy]], dtype=torch.long)
    keep = np.zeros(n, bool)
    keep[heavy] = layer_parts(species, torch.as_tensor(pos[heavy]), torch.as_tensor(cell), rule)["keep"].numpy()
    if not (keep & (sym == "Ca")).any():
        raise ValueError("the rule finds no main layer")
    mids, thick = sheets(z[keep & (sym == "Ca")], h)
    n_lay = len(mids)
    factor = n_lay * float(distance) / h
    gaps = np.diff(np.concatenate([mids, mids[:1] + h]))                       # from every layer to the next one above
    d = z[:, None] - mids[None, :]
    d -= h * np.round(d / h)
    lay = np.abs(d).argmin(1)                                                  # the layer nearest to every atom
    delta = d[np.arange(n), lay]                                               # its height above the middle of that layer
    # the chain atoms outside the main layers: Si, Al, and O bonded to one of them
    i, j, v = pairs(pos[heavy], cell, max(R0["SiO"], R0["AlO"]))
    dist = np.linalg.norm(v, axis=1)
    si, sj = sym[heavy][i], sym[heavy][j]
    bonded = (sj == "O") & (((si == "Si") & (dist < R0["SiO"])) | ((si == "Al") & (dist < R0["AlO"])))
    chain = np.zeros(n, bool)
    chain[heavy[j[bonded]]] = True
    chain |= (sym == "Si") | (sym == "Al")
    chain &= ~keep
    free = (sym != "H") & ~keep & ~chain
    if mode == "affine":
        z_new = z * factor
        shift = np.zeros(n)                                                    # no atom leaves its image
    else:
        a = np.abs(delta)
        half = 0.5 * np.where(delta >= 0, gaps[lay], gaps[lay - 1])            # half of the gap that the atom is in
        half_new = half * factor
        wide = (half > core) & (half_new > core)
        scaled = np.where(wide, np.where(a <= core, a, core + (a - core) * (half_new - core) / np.maximum(half - core, 1e-9)),
                          a * half_new / half)
        a_new = np.where(free, scaled, a)
        z_new = mids[lay] * factor + np.sign(delta) * a_new
        shift = np.round((mids[lay] + delta - z) / h)                          # the image of the atom that lies at its layer
    cell_new = cell.copy()
    cell_new[2] = cell[2] + (n_lay * float(distance) - h) * normal
    new = pos + shift[:, None] * cell[2][None, :] + (z_new - (z + shift * h))[:, None] * normal[None, :]
    if (sym == "H").any():                                                     # in both ways every H goes with its O
        i, j, v = pairs(pos, cell, 2.0)
        m = (sym[i] == "H") & (sym[j] == "O")
        i, j, v = i[m], j[m], v[m]
        order = np.argsort(np.linalg.norm(v, axis=1), kind="stable")
        i, j, v = i[order], j[order], v[order]
        first = np.unique(i, return_index=True)[1]                             # the nearest O of every H that has one
        v = v[first] / np.linalg.norm(v[first], axis=1, keepdims=True) * np.minimum(np.linalg.norm(v[first], axis=1, keepdims=True), oh)
        new[i[first]] = new[j[first]] - v
    f = new @ np.linalg.inv(cell_new)
    new = (f - np.floor(f)) @ cell_new
    again = layer_parts(species, torch.as_tensor(new[heavy]), torch.as_tensor(cell_new), rule)["keep"].numpy()
    o_changed = int((oxygen_labels(sym, pos, cell)[0] != oxygen_labels(sym, new, cell_new)[0]).sum()) if (sym == "H").any() else 0
    info = dict(layers=n_lay, before=h / n_lay, after=float(distance), thick=thick, kept=int(keep.sum()), chain=int(chain.sum()),
                free=int(free.sum()), n_h=int((sym == "H").sum()), kept_same=int((again & keep[heavy]).sum()), kept_after=int(again.sum()),
                o_changed=o_changed)
    return new, cell_new, info


def density(symbols, cell):
    sym = [ALIASES.get(s, s) for s in symbols]
    return sum(MASS[s] for s in sym) / abs(np.linalg.det(np.asarray(cell, float))) * AMU_A3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("items", nargs="+")
    ap.add_argument("--distance", type=float, required=True, help="layer-to-layer distance to set (A)")
    ap.add_argument("--mode", default="layers", choices=["layers", "affine"])
    ap.add_argument("--layer-rule", type=int, nargs=3, default=list(RULE), metavar="N", help="the rule of cshdiff/parts.py")
    ap.add_argument("--core", type=float, default=3.0, help="mode layers: atoms nearer than this to the middle of a layer keep their distance to it (A)")
    ap.add_argument("--oh", type=float, default=0.3, help="every H is written this far from its O (A)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    done = 0
    for item in args.items:
        try:
            name, symbols, pos, cell = load_item(item)
            new, cell_new, info = set_spacing(symbols, pos, cell, args.distance, args.mode, tuple(args.layer_rule), args.core, args.oh)
        except Exception as ex:
            print("SKIPPED %s: %s" % (item, ex))
            continue
        sym = np.array([ALIASES.get(s, s) for s in symbols])
        hv = sym != "H"
        d0, _ = shortest(np.asarray(pos, float)[hv], cell)
        d1, close = shortest(new[hv], cell_new)
        write_poscar(os.path.join(args.out, name + ".vasp"), "%s, layers at %.3f A (%s)" % (name, args.distance, args.mode), sym, new, cell_new)
        done += 1
        print("%-30s %d layers, %.2f -> %.2f A (%s); Ca sheets %.2f A thick; main layers %d atoms, %d of them found again (%d after); "
              "chains outside %d, others %d, H %d (O counted with another number of H: %d); shortest distance of heavy atoms %.2f -> %.2f A, pairs below 1.3 A: %d; "
              "density %.2f -> %.2f g/cm3" % (
                  name, info["layers"], info["before"], info["after"], args.mode, info["thick"], info["kept"], info["kept_same"],
                  info["kept_after"], info["chain"], info["free"], info["n_h"], info["o_changed"], d0, d1, close, density(symbols, cell), density(symbols, cell_new)), flush=True)
    print("done: %d of %d structures" % (done, len(args.items)))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
