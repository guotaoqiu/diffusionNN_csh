"""From an all-atom structure to the input of the heavy-atom model: Ca, Si, Al and O positions, the
protonation label of every O (no H, hydroxyl, water) and the conditioning vector."""
import numpy as np
import torch

from .elements import MASS
from .geometry import pair_distances, pair_index
from .io import ALIASES

HEAVY = ("Ca", "Si", "Al", "O")
O_LABELS = ("O", "OH", "H2O")
COND = ("ca_si", "al_si", "h2o_si", "density")     # h2o_si = H / (2 Si): water and hydroxyl together, per Si
COND_REF = np.array([[1.4, 0.5], [0.05, 0.1], [1.5, 0.7], [2.3, 0.3]])     # centre and width of every entry


def condition(ca_si, al_si, h2o_si, density, dtype=torch.float32):
    """The normalised conditioning vector."""
    raw = np.array([ca_si, al_si, h2o_si, density], dtype=float)
    return torch.tensor((raw - COND_REF[:, 0]) / COND_REF[:, 1], dtype=dtype)


def oxygen_labels(symbols, pos, cell, r_max=2.0):
    """Number of H on every O, capped at 2 (-1 for other atoms). Every H belongs to its nearest O within r_max.
    Also returns the number of H without an O and the number of O with more than two H."""
    sym = np.array([ALIASES.get(s, s) for s in symbols])
    x, c = torch.as_tensor(np.asarray(pos, float)), torch.as_tensor(np.asarray(cell, float))
    i, j, s = pair_index(x, c, r_max)
    d = pair_distances(x, c, i, j, s).numpy()
    i, j = i.numpy(), j.numpy()
    ii, jj, dd = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, d])
    m = (sym[ii] == "H") & (sym[jj] == "O")
    order = np.argsort(dd[m], kind="stable")
    hi, oj = ii[m][order], jj[m][order]
    first = np.unique(hi, return_index=True)[1]
    n_h = np.bincount(oj[first], minlength=len(sym))
    return np.where(sym == "O", np.minimum(n_h, 2), -1), int((sym == "H").sum() - len(first)), int(((sym == "O") & (n_h > 2)).sum())


def heavy_item(symbols, pos, cell, dtype=torch.float32):
    """All-atom structure -> dict for the heavy-atom model: species (index into HEAVY), x, cell, labels,
    cond (normalised), raw (the four condition values), n_h_free, n_h3."""
    sym = np.array([ALIASES.get(s, s) for s in symbols])
    pos, cell = np.asarray(pos, float), np.asarray(cell, float)
    lab, n_free, n_h3 = oxygen_labels(symbols, pos, cell)
    keep = sym != "H"
    n = {e: int((sym == e).sum()) for e in ("Ca", "Si", "Al", "O", "H")}
    rho = sum(MASS[e] * n[e] for e in n) / abs(np.linalg.det(cell)) * 1.66053907
    raw = np.array([n["Ca"] / max(n["Si"], 1), n["Al"] / max(n["Si"], 1), 0.5 * n["H"] / max(n["Si"], 1), rho])
    return dict(species=torch.tensor([HEAVY.index(s) for s in sym[keep]], dtype=torch.long),
                x=torch.tensor(pos[keep], dtype=dtype), cell=torch.tensor(cell, dtype=dtype),
                labels=torch.tensor(lab[keep], dtype=torch.long), cond=condition(*raw, dtype=dtype), raw=raw,
                n_h_free=n_free, n_h3=n_h3)
