"""The two parts of a tobermorite-like structure, read from the heavy atoms alone.

Main layer: the Ca-O sheet with the paired tetrahedra on both of its sides, that is the layer Ca, the paired Si (or
Al) and every O bonded to one of them. The rest: the bridging tetrahedra (their Si and the O that belong to them
alone), the Ca between the layers and every O without a paired tetrahedron (water, hydroxyl). In C-S-H the main
layer is the part that is known; the rest is what differs from sample to sample.

The rule uses the bond cut-offs of the Q analysis and nothing else. Three sets define each other:
- a sheet O belongs to a paired tetrahedron and has two or more layer Ca (three in the tobermorite minerals),
- a paired tetrahedron has two or more sheet O (it lies on the sheet with an edge; a bridging one has none),
- a layer Ca has four or more sheet O (six in the minerals; a Ca between the layers has none).
They are found in turns, starting with every tetrahedron as paired and every Ca as layer Ca. A structure without
such a sheet (portlandite, jennite) ends with nothing in the main layer.
"""
import numpy as np
import torch

from .connectivity import R0
from .geometry import pair_distances, pair_index
from .heavy import HEAVY

RULE = (2, 2, 4)      # layer Ca of a sheet O, sheet O of a paired tetrahedron, sheet O of a layer Ca: the fewest


def layer_parts(species, x, cell, rule=RULE, turns=30):
    """species (n,) as indices into HEAVY, x (n, 3), cell (3, 3) -> dict with the boolean tensor keep (n,), True for
    the atoms of the main layers, and counts for a report: n_t (tetrahedra), n_paired, n_partner (paired tetrahedra
    linked to exactly one other paired one), n_ca, n_layer_ca, n_o, n_layer_o (O of paired tetrahedra), hist_t
    (tetrahedra by their number of sheet O, 0 to 4), hist_ca (Ca by their number of sheet O, 0 to 8), turns."""
    min_ca, min_sheet, min_layer = rule
    sp = species.cpu().numpy()
    k = {e: n for n, e in enumerate(HEAVY)}
    xd, cd = x.detach().double().cpu(), cell.detach().double().cpu()
    i, j, s = pair_index(xd, cd, max(R0["SiO"], R0["AlO"], R0["CaO"]))
    d = pair_distances(xd, cd, i, j, s).numpy()
    i, j = i.numpy(), j.numpy()
    a, b, d = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, d])
    n = len(sp)
    is_o, is_ca, is_t = sp == k["O"], sp == k["Ca"], (sp == k["Si"]) | (sp == k["Al"])
    to = is_o[b] & (((sp[a] == k["Si"]) & (d < R0["SiO"])) | ((sp[a] == k["Al"]) & (d < R0["AlO"])))     # bonds T-O, T first
    cao = is_ca[a] & is_o[b] & (d < R0["CaO"])                                                            # bonds Ca-O, Ca first
    count = lambda bonds, first, of: np.bincount((a if first else b)[bonds], weights=of[(b if first else a)[bonds]], minlength=n)
    paired, layer_ca = is_t.copy(), is_ca.copy()
    for turn in range(1, turns + 1):
        sheet_o = is_o & (count(to, False, paired) > 0) & (count(cao, False, layer_ca) >= min_ca)
        m_t, m_ca = count(to, True, sheet_o).astype(int), count(cao, True, sheet_o).astype(int)           # sheet O of every T, of every Ca
        new_t, new_ca = is_t & (m_t >= min_sheet), is_ca & (m_ca >= min_layer)
        if (new_t == paired).all() and (new_ca == layer_ca).all():
            break
        paired, layer_ca = new_t, new_ca
    layer_o = is_o & (count(to, False, paired) > 0)                                                       # every O of a paired tetrahedron
    # the paired tetrahedra that share an O with exactly one other paired tetrahedron
    t_of_o = {}
    for t, o in zip(a[to], b[to]):
        if paired[t]:
            t_of_o.setdefault(o, []).append(t)
    partners = {}
    for ts in t_of_o.values():
        for t in ts:
            partners.setdefault(t, set()).update(u for u in ts if u != t)
    keep = paired | layer_o | layer_ca
    return dict(keep=torch.as_tensor(keep), n_t=int(is_t.sum()), n_paired=int(paired.sum()),
                n_partner=sum(len(partners.get(t, ())) == 1 for t in np.nonzero(paired)[0]),
                n_ca=int(is_ca.sum()), n_layer_ca=int(layer_ca.sum()), n_o=int(is_o.sum()), n_layer_o=int(layer_o.sum()),
                hist_t=np.bincount(np.minimum(m_t[is_t], 4), minlength=5), hist_ca=np.bincount(np.minimum(m_ca[is_ca], 8), minlength=9),
                turns=turn)
