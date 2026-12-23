"""Hydrogen for a heavy-atom structure: one H on every O labelled hydroxyl, two on every O labelled water.

The heavy-atom model generates Ca, Si, Al and O and labels every O. This module turns such a structure into an
all-atom starting point for a relaxation with a potential. It does not look for the best hydrogen-bond network.
It places every H at the bond length from its O, in the direction with the lowest value of a simple score:
point charges (H is pushed away from the cations and from other H and pulled towards O) plus a short-range
wall that keeps H out of the other atoms; on an O bonded to Si or Al the T-O-H angle is held near 118 degrees.
The directions are tried on a fixed set of points on the sphere; the two H of a water molecule are a pair of
such points at the water angle. A few sweeps over all O let the H atoms adjust to each other.
"""
import numpy as np
import torch

from .geometry import pair_index, pair_vectors

# partial charges (e) and contact distances to H (A) of the score; O by label: no H, hydroxyl, water
CHARGE = {"Ca": 1.4, "Si": 2.1, "Al": 1.6, "H": 0.41}
CHARGE_O = (-1.05, -0.95, -0.82)
WALL = {"Ca": 2.25, "Si": 1.9, "Al": 1.9, "O": 1.45, "H": 1.45}
T_O_H, K_ANGLE, R_TO = 118.0, 3.0, 2.1       # angle (degrees) and its weight for O bonded to Si or Al within R_TO


def sphere_points(n):
    """n nearly even points on the unit sphere (Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    phi = np.pi * (1.0 + 5.0 ** 0.5) * k
    s = np.sqrt(1.0 - z * z)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)


def charge_balance(symbols, labels):
    """Formal charge of the cell: 2 Ca + 4 Si + 3 Al + H - 2 O, with the H the labels ask for (0 = neutral)."""
    sym = np.asarray(symbols)
    n_h = int(np.clip(np.asarray(labels), 0, None).sum())
    return 2 * int((sym == "Ca").sum()) + 4 * int((sym == "Si").sum()) + 3 * int((sym == "Al").sum()) + n_h - 2 * int((sym == "O").sum())


def neutral_h(symbols):
    """Number of H that makes a cell of Ca, Si, Al and O neutral: 2 O - 2 Ca - 4 Si - 3 Al (not below zero)."""
    sym = np.asarray(symbols)
    return max(0, 2 * int((sym == "O").sum()) - 2 * int((sym == "Ca").sum()) - 4 * int((sym == "Si").sum()) - 3 * int((sym == "Al").sum()))


def assign_labels(logp, n_h):
    """logp (n_o, 3): log-probabilities of 0, 1 and 2 H on every O. Returns the labels with the largest total
    log-probability among all assignments that carry n_h hydrogen atoms (a dynamic programme over the O atoms).
    n_h is limited to what the O atoms can carry."""
    logp = np.asarray(logp, float)
    n = len(logp)
    n_h = int(min(max(int(n_h), 0), 2 * n))
    best = np.full((n + 1, n_h + 1), -np.inf)
    best[0, 0] = 0.0
    choice = np.zeros((n + 1, n_h + 1), dtype=int)
    for k in range(n):
        for c in range(min(2, n_h) + 1):
            cand = np.full(n_h + 1, -np.inf)
            cand[c:] = best[k, :n_h + 1 - c] + logp[k, c]
            better = cand > best[k + 1]
            best[k + 1][better] = cand[better]
            choice[k + 1][better] = c
    lab, h = np.zeros(n, dtype=int), n_h
    for k in range(n, 0, -1):
        lab[k - 1] = choice[k, h]
        h -= lab[k - 1]
    return lab


def protonate(symbols, pos, cell, labels, d_oh=0.98, angle=104.5, n_dir=200, sweeps=3, r_cut=4.5, seed=0):
    """symbols, pos (n, 3), cell (3, 3) of the heavy atoms; labels (n,): number of H on every O (others -1 or 0).

    Returns the symbols and positions of all atoms (the heavy atoms first, unchanged, then the H in the order
    of their O) and a dict: n_h, the formal charge, the shortest H-H, H-cation and H...O (not its own O) distances
    and the index of the O of every H."""
    sym = np.asarray(symbols)
    pos, cell = np.asarray(pos, float), np.asarray(cell, float)
    n_h = np.clip(np.asarray(labels), 0, 2)
    n_h[sym != "O"] = 0
    donors = np.nonzero(n_h > 0)[0]
    x, c = torch.as_tensor(pos), torch.as_tensor(cell)
    i, j, s = pair_index(x, c, r_cut)
    v = pair_vectors(x, c, i, j, s).numpy()
    i, j = i.numpy(), j.numpy()
    ii, jj, vv = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([v, -v])      # vv: from ii to jj
    order = np.argsort(ii, kind="stable")
    ii, jj, vv = ii[order], jj[order], vv[order]
    first = np.searchsorted(ii, np.arange(len(sym) + 1))
    q_heavy = np.array([CHARGE[e] if e != "O" else CHARGE_O[k] for e, k in zip(sym, n_h)])
    wall_heavy = np.array([WALL[e] for e in sym])
    is_t, cos_toh = (sym == "Si") | (sym == "Al"), np.cos(np.radians(T_O_H))
    dirs = sphere_points(n_dir)
    cosang = dirs @ dirs.T
    target = np.cos(np.radians(angle))
    pa, pb = np.nonzero(np.triu(np.abs(cosang - target) < 0.06, 1))                           # pairs of directions at the water angle
    best = np.argsort(np.abs(cosang[pa, pb] - target))[:max(4 * n_dir, 1)]
    pa, pb = pa[best], pb[best]
    off = {int(o): np.zeros((0, 3)) for o in donors}                                           # H of every donor, relative to its O
    rng = np.random.default_rng(seed)

    def score(o):
        """Score of every direction for an H on O number o, given the heavy atoms and the H of the other O."""
        a, b = first[o], first[o + 1]
        nb, vec = jj[a:b], vv[a:b]
        cand = d_oh * dirs                                                                     # (n_dir, 3), relative to the O
        r = np.linalg.norm(cand[:, None, :] - vec[None, :, :], axis=2)                         # to the heavy neighbours
        e = (q_heavy[nb][None, :] / np.maximum(r, 0.5) + (wall_heavy[nb][None, :] / np.maximum(r, 0.3)) ** 9).sum(1)
        dist = np.linalg.norm(vec, axis=1)
        for k in np.nonzero(is_t[nb] & (dist < R_TO))[0]:                                      # T-O-H angle
            e += K_ANGLE * (dirs @ vec[k] / dist[k] - cos_toh) ** 2
        hs = [vec[k] + off[int(m)] for k, m in enumerate(nb) if int(m) in off and len(off[int(m)])]
        if hs:
            r = np.linalg.norm(cand[:, None, :] - np.concatenate(hs)[None, :, :], axis=2)
            e += (CHARGE["H"] / np.maximum(r, 0.5) + (WALL["H"] / np.maximum(r, 0.3)) ** 9).sum(1)
        return e

    for sweep in range(sweeps):
        for o in (rng.permutation(donors) if sweep else donors):
            o = int(o)
            off[o] = np.zeros((0, 3))
            e = score(o)
            if n_h[o] == 1:
                off[o] = d_oh * dirs[[int(np.argmin(e))]]
            else:
                k = int(np.argmin(e[pa] + e[pb]))
                off[o] = d_oh * dirs[[pa[k], pb[k]]]
    h_pos = np.concatenate([pos[o] + off[int(o)] for o in donors]) if len(donors) else np.zeros((0, 3))
    owner = np.concatenate([[int(o)] * int(n_h[o]) for o in donors]).astype(int) if len(donors) else np.zeros(0, int)
    info = dict(n_h=len(h_pos), charge=charge_balance(sym, n_h), owner=owner)
    info.update(contacts(sym, pos, cell, h_pos, owner))
    return list(sym) + ["H"] * len(h_pos), np.concatenate([pos, h_pos]), info


def contacts(symbols, pos, cell, h_pos, owner, r_max=3.0):
    """Shortest H-H, H-cation and H...O (not the own O) distances of placed H atoms (nan where there is none)."""
    out = dict(d_hh=float("nan"), d_hcat=float("nan"), d_ho=float("nan"))
    if not len(h_pos):
        return out
    sym = np.asarray(symbols)
    n = len(sym)
    x, c = torch.as_tensor(np.concatenate([pos, h_pos])), torch.as_tensor(np.asarray(cell, float))
    i, j, s = pair_index(x, c, r_max)
    d = pair_vectors(x, c, i, j, s).norm(dim=1).numpy()
    i, j = i.numpy(), j.numpy()
    hh = (i >= n) & (j >= n)
    hx = (i >= n) != (j >= n)
    h, a = np.where(i >= n, i, j)[hx] - n, np.where(i >= n, j, i)[hx]
    is_o = sym[a] == "O"
    other = is_o & (a != owner[h])
    if hh.any():
        out["d_hh"] = float(d[hh].min())
    if (~is_o).any():
        out["d_hcat"] = float(d[hx][~is_o].min())
    if other.any():
        out["d_ho"] = float(d[hx][other].min())
    return out
