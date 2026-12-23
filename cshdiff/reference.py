"""Plain counting versions of the observables (hard cutoffs, NumPy). Used to validate the smooth ones
and to analyse finished structures. Not differentiable."""
import numpy as np
import torch

from .connectivity import R0, al_chain_weights
from .geometry import pair_distances, pair_index


def count_connectivity(x, cell, species, symbols, r0=None, al_chain="IV", r_list=3.2):
    """Hard-cutoff counting. al_chain as in cshdiff.connectivity ("IV" or "all"). Every H belongs to its
    nearest O only, so a raw structure with an H close to two O still gives sensible OH and H2O counts;
    h_multi tells how many such H there are. per_al_o_dist lists, per Al, the O distances below r_list.
    Chain length: mcl_from_q is the NMR quantity (chain ends counted through Q1). mcl_chains is the mean
    size of the connected groups in this cell; it is smaller whenever a chain runs through the periodic
    cell without an end (n_endless of them), so compare with experiment and with the generators' own
    numbers through mcl_from_q."""
    r0 = dict(R0, **(r0 or {}))
    idx = {s: k for k, s in enumerate(symbols)}
    xt, ct, st = (torch.as_tensor(np.asarray(v)) for v in (x, cell, species))
    xt, ct = xt.double(), ct.double()
    i, j, s = pair_index(xt, ct, max(max(r0.values()), r_list))
    d = pair_distances(xt, ct, i, j, s).numpy()
    i, j, sp = i.numpy(), j.numpy(), np.asarray(species)
    n = len(sp)

    def pairs(centre, rc):
        a, o = idx.get(centre, -1), idx.get("O", -1)
        fwd = (sp[i] == a) & (sp[j] == o) & (d < rc)
        rev = (sp[i] == o) & (sp[j] == a) & (d < rc)
        return np.concatenate([i[fwd], j[rev]]), np.concatenate([j[fwd], i[rev]]), np.concatenate([d[fwd], d[rev]])

    c_si, o_si, _ = pairs("Si", r0["SiO"]); c_al, o_al, _ = pairs("Al", r0["AlO"])
    c_ca, o_ca, _ = pairs("Ca", r0["CaO"]); c_h, o_h, d_h = pairs("H", r0["OH"])
    cnt = lambda k: np.bincount(k, minlength=n)
    is_si, is_al, is_o, is_ca, is_h = (sp == idx.get(k, -1) for k in ("Si", "Al", "O", "Ca", "H"))
    o_per_h = cnt(c_h)                                   # per H: O atoms inside the cutoff
    order = np.lexsort((d_h, c_h))                       # by H, nearest O first
    first = np.ones(len(order), dtype=bool)
    first[1:] = c_h[order][1:] != c_h[order][:-1]
    c_h, o_h = c_h[order][first], o_h[order][first]
    t_si, t_al, h_o = cnt(o_si), cnt(o_al), cnt(o_h)
    cn_al, cn_ca, cn_si = cnt(c_al), cnt(c_ca), cnt(c_si)
    al4 = is_al & (cn_al <= 4)
    member = is_al & (np.asarray(al_chain_weights(al_chain))[np.clip(cn_al, 3, 7) - 3] >= 0.5)
    t_al4 = np.bincount(o_al[al4[c_al]], minlength=n)
    t_mem = np.bincount(o_al[member[c_al]], minlength=n)
    br_si = np.bincount(c_si, weights=(t_si[o_si] - 1), minlength=n)
    br_al = np.bincount(c_si, weights=t_mem[o_si], minlength=n)
    br_al4 = np.bincount(c_si, weights=t_al4[o_si], minlength=n)
    br_alx = np.bincount(c_si, weights=(t_al - t_al4)[o_si], minlength=n)
    nb = (br_si + br_al)[is_si].astype(int); mb = br_al[is_si].astype(int)
    n_si, n_al, n_ca = max(is_si.sum(), 1), max(is_al.sum(), 1), max(is_ca.sum(), 1)
    q = np.bincount(np.clip(nb, 0, 4), minlength=5) / n_si
    q_al = np.zeros((5, 3))
    for a, b in zip(np.clip(nb, 0, 4), np.clip(mb, 0, 2)):
        q_al[a, b] += 1.0 / n_si
    # chains: connected groups of Si and chain-member Al linked through shared O; groups without Si are left out
    tet = np.where(is_si | member)[0]
    pos = {a: k for k, a in enumerate(tet)}
    parent = list(range(len(tet)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    by_o = {}
    for c, o in list(zip(c_si, o_si)) + [(c, o) for c, o in zip(c_al, o_al) if member[c]]:
        by_o.setdefault(o, []).append(pos[c])
    links = np.zeros(len(tet), dtype=int)                # per tetrahedron: bridges to other tetrahedra
    for members in by_o.values():
        for m in members:
            links[m] += len(members) - 1
        for m in members[1:]:
            ra, rb = find(members[0]), find(m)
            if ra != rb:
                parent[ra] = rb
    root = np.array([find(a) for a in range(len(tet))], dtype=int)
    with_si = np.unique(root[is_si[tet]]) if len(tet) else np.array([], dtype=int)
    sizes = np.bincount(root, minlength=len(tet))[with_si] if len(tet) else np.array([])
    # a chain that runs through the periodic cell (or a ring) has no end: every member has two bridges
    n_endless = int(sum(1 for g in with_si if links[root == g].min() >= 2))
    o_t = t_si + t_al
    a_al, _, d_al = pairs("Al", r_list)
    return {
        "q": q, "q_al": q_al,
        "mcl_from_q": 2.0 * (q[1] + q[2] + 0.5 * (q_al[1:3, 1].sum() + 2.0 * q_al[1:3, 2].sum())) / max(q[1], 1e-12),
        "mcl_chains": float(sizes.mean()) if len(sizes) else 0.0,
        "chain_sizes": np.sort(sizes)[::-1], "n_endless": n_endless,
        "al_cn": np.array([al4.sum(), (is_al & (cn_al == 5)).sum(), (is_al & (cn_al >= 6)).sum()]) / n_al,
        "sioh_si": (is_o & (t_si == 1) & (t_al == 0) & (h_o == 1)).sum() / n_si,
        "caoh_ca": (is_o & (o_t == 0) & (h_o == 1)).sum() / n_ca,
        "aloh_al": (is_o & (t_si == 0) & (t_al >= 1) & (h_o == 1)).sum() / n_al,
        "h2o_si": (is_o & (h_o == 2)).sum() / n_si,
        "cn_ca": cn_ca[is_ca].sum() / n_ca, "cn_si": cn_si[is_si].sum() / n_si, "cn_al": cn_al[is_al].sum() / n_al,
        "per_si_bridges": nb, "per_al_cn": cn_al[is_al],
        "per_si_links": np.stack([br_si[is_si], br_al4[is_si], br_alx[is_si]], axis=1).astype(int),
        "per_al_o_dist": [np.sort(d_al[a_al == a]) for a in np.where(is_al)[0]],
        "o_h_hist": np.bincount(h_o[is_o], minlength=4),
        "h_unbonded": int((o_per_h[is_h] == 0).sum()), "h_multi": int((o_per_h[is_h] >= 2).sum()),
    }


def count_rdf(x, cell, species, n_species, r_max, dr):
    """Ordered-pair histogram per species pair with plain binning: shape (ns, ns, nbins)."""
    xt, ct = torch.as_tensor(np.asarray(x)).double(), torch.as_tensor(np.asarray(cell)).double()
    i, j, s = pair_index(xt, ct, r_max)
    d = pair_distances(xt, ct, i, j, s).numpy()
    sp = np.asarray(species); nb = int(round(r_max / dr))
    k = np.floor(d / dr).astype(int); ok = k < nb
    h = np.zeros((n_species, n_species, nb))
    np.add.at(h, (sp[i.numpy()][ok], sp[j.numpy()][ok], k[ok]), 1.0)
    np.add.at(h, (sp[j.numpy()][ok], sp[i.numpy()][ok], k[ok]), 1.0)
    return h
