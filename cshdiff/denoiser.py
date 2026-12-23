"""A minimal equivariant denoiser for atoms in a periodic box (PyTorch + e3nn).

Input: species, noisy Cartesian positions, the cell, the noise level sigma and a conditioning vector
(composition and density). Output per atom: a vector (the predicted noise eps, see diffusion.py) and
invariant logits (for oxygen: no H, hydroxyl or water).

The network is a stack of message-passing blocks over the periodic neighbour graph. A message is the
tensor product of the sender's features with the spherical harmonics of the bond direction, with
weights from a radial network (as in NequIP); it is summed over the neighbours with attention weights,
one softmax per angular channel, computed from invariant features of both atoms and the distance.
Attention weights sum to one, so a message says who the neighbours are but not how many there are.
The count enters at the input instead: every atom starts from its species and from the radial histogram
of its neighbours by species (option env). Noise level and conditions enter through the normalisation of
every block (scale of every channel, shift of the scalar channels), which keeps the network equivariant.
The noise level can differ from atom to atom (sigma_atom, see diffusion.py): every atom then carries its own.
Leaving out the condition
(cond=None, or cond_mask in training) uses a learned "no condition" vector, so classifier-free
guidance needs no second network. The receptive field is local: a model trained on small cells
can be run on large ones.
"""
import math

import torch
from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import Gate

from .geometry import pair_index, pair_vectors

from .heavy import HEAVY


def periodic_edges(x, cell, r_cut):
    """Directed edges of the periodic neighbour graph: src, dst and the vector from dst to src (with gradient)."""
    i, j, s = pair_index(x, cell, r_cut)
    v = pair_vectors(x, cell, i, j, s)
    return torch.cat([j, i]), torch.cat([i, j]), torch.cat([v, -v])


def scatter_softmax(a, index, n):
    """Softmax of the rows of a (e, c) over the entries with the same index."""
    idx = index[:, None].expand_as(a)
    top = torch.full((n, a.shape[1]), -float("inf"), dtype=a.dtype, device=a.device).scatter_reduce(0, idx, a, "amax")
    ex = torch.exp(a - top[index])
    den = torch.zeros((n, a.shape[1]), dtype=a.dtype, device=a.device).index_add_(0, index, ex)
    return ex / den[index]


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    return torch.nn.Sequential(*layers[:-1])


class AdaNorm(torch.nn.Module):
    """Equivariant layer normalisation whose channel scales (and scalar shifts) depend on the condition."""

    def __init__(self, irreps, emb):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.n_ch = sum(mul for mul, _ in self.irreps)
        self.n_scal = sum(mul for mul, ir in self.irreps if ir.l == 0)
        self.to_scale = torch.nn.Linear(emb, self.n_ch)
        self.to_shift = torch.nn.Linear(emb, self.n_scal)
        for lin in (self.to_scale, self.to_shift):
            torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)

    def forward(self, h, c):
        scale, shift = 1.0 + self.to_scale(c), self.to_shift(c)
        out, ix, ich, isc = [], 0, 0, 0
        for mul, ir in self.irreps:
            f = h[:, ix:ix + mul * ir.dim].reshape(-1, mul, ir.dim)
            if ir.l == 0:
                f = f - f.mean(dim=1, keepdim=True)
            f = f / torch.sqrt(f.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6) * scale[:, ich:ich + mul, None]
            if ir.l == 0:
                f = f + shift[:, isc:isc + mul, None]
                isc += mul
            out.append(f.reshape(-1, mul * ir.dim))
            ix += mul * ir.dim; ich += mul
        return torch.cat(out, dim=1)


class AttentionConv(torch.nn.Module):
    def __init__(self, irreps_in, irreps_sh, irreps_out, n_edge, n_scal, width=64):
        super().__init__()
        irreps_in, irreps_sh, irreps_out = o3.Irreps(irreps_in), o3.Irreps(irreps_sh), o3.Irreps(irreps_out)
        keep = {ir for _, ir in irreps_out}
        mid, instr = [], []
        for a, (mul, ir_a) in enumerate(irreps_in):
            for b, (_, ir_b) in enumerate(irreps_sh):
                for ir in ir_a * ir_b:
                    if ir in keep:
                        instr.append((a, b, len(mid), "uvu", True))
                        mid.append((mul, ir))
        mid, perm, _ = o3.Irreps(mid).sort()
        instr = [(a, b, perm[k], mode, train) for a, b, k, mode, train in instr]
        self.tp = o3.TensorProduct(irreps_in, irreps_sh, mid, instr, shared_weights=False, internal_weights=False)
        self.radial = mlp([n_edge, width, self.tp.weight_numel])
        self.att = mlp([2 * n_scal + n_edge, width, len(mid)])
        self.lin = o3.Linear(mid, irreps_out)
        self.n_scal = n_scal
        self.register_buffer("part", torch.cat([torch.full((mul * ir.dim,), k) for k, (mul, ir) in enumerate(mid)]))

    def forward(self, h, src, dst, sh, efeat):
        m = self.tp(h[src], sh, self.radial(efeat))
        s = h[:, :self.n_scal]
        alpha = scatter_softmax(self.att(torch.cat([s[dst], s[src], efeat], dim=1)), dst, h.shape[0])
        agg = torch.zeros((h.shape[0], m.shape[1]), dtype=m.dtype, device=m.device).index_add_(0, dst, m * alpha[:, self.part])
        return self.lin(agg)


class Block(torch.nn.Module):
    def __init__(self, hidden, irreps_sh, n_edge, emb):
        super().__init__()
        hidden = o3.Irreps(hidden)
        scalars = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l == 0])
        gated = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l > 0])
        gates = o3.Irreps("%dx0e" % gated.num_irreps) if gated.num_irreps else o3.Irreps("")
        self.gate = Gate(scalars, [torch.nn.functional.silu], gates, [torch.sigmoid], gated)
        self.norm = AdaNorm(hidden, emb)
        self.conv = AttentionConv(hidden, irreps_sh, self.gate.irreps_in, n_edge, scalars.dim)
        self.lin = o3.Linear(self.gate.irreps_out, hidden)

    def forward(self, h, src, dst, sh, efeat, c):
        return h + self.lin(self.gate(self.conv(self.norm(h, c), src, dst, sh, efeat)))


class Denoiser(torch.nn.Module):
    def __init__(self, n_species=len(HEAVY), hidden="48x0e + 24x1o + 12x2e", n_blocks=4, lmax=2, r_cut=5.0, n_rbf=16,
                 cond_dim=4, emb=64, n_labels=3, sigma_ref=0.5, env=True):
        super().__init__()
        self.hidden = o3.Irreps(hidden)
        assert self.hidden[0][1] == o3.Irrep("0e"), "the scalar channels come first"
        self.n_scal = self.hidden[0][0]
        self.r_cut, self.n_rbf, self.cond_dim, self.sigma_ref = float(r_cut), n_rbf, cond_dim, float(sigma_ref)
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.n_species = n_species
        self.embed = torch.nn.Embedding(n_species, self.n_scal)
        self.env = mlp([n_species * n_rbf, emb, self.n_scal]) if env else None
        self.register_buffer("freq", torch.randn(emb // 2) * 3.0)
        self.t_net = mlp([emb, emb, emb])
        self.c_net = mlp([cond_dim, emb, emb])
        self.c_null = torch.nn.Parameter(torch.zeros(emb))
        self.node_c = torch.nn.Linear(emb, self.n_scal)
        self.edge_c = torch.nn.Linear(emb, 8)
        self.blocks = torch.nn.ModuleList([Block(self.hidden, self.irreps_sh, n_rbf + 8, emb) for _ in range(n_blocks)])
        self.norm = AdaNorm(self.hidden, emb)
        self.out_vec = o3.Linear(self.hidden, "1x1o")
        self.out_lab = mlp([self.n_scal, emb, n_labels])

    def forward(self, species, x, cell, sigma, cond=None, batch=None, cond_mask=None, sigma_atom=None):
        """species (n,), x (n, 3), cell (3, 3) or (b, 3, 3), sigma scalar or (b,), cond (cond_dim,) or (b, cond_dim),
        batch (n,) graph index of every atom, cond_mask (b,) True where the condition is to be left out,
        sigma_atom (n,) the noise level of every atom where it is not that of its structure (sigma then plays no part).
        -> eps (n, 3), logits (n, n_labels)."""
        dtype, dev = self.c_null.dtype, self.c_null.device
        n = species.shape[0]
        species, x = species.to(dev), x.to(dtype=dtype, device=dev)      # the input may live on another device than the network
        batch = torch.zeros(n, dtype=torch.long, device=dev) if batch is None else batch.to(dev)
        cell = cell.to(dtype=dtype, device=dev).reshape(-1, 3, 3)
        nb = cell.shape[0]
        sigma = torch.as_tensor(sigma, dtype=dtype, device=dev).reshape(-1).expand(nb)
        src, dst, vec = [], [], []
        for b in range(nb):
            ids = torch.nonzero(batch == b, as_tuple=False)[:, 0]
            s, d, v = periodic_edges(x[ids], cell[b], self.r_cut)
            src.append(ids[s]); dst.append(ids[d]); vec.append(v)
        src, dst, vec = torch.cat(src), torch.cat(dst), torch.cat(vec)
        r = torch.sqrt((vec * vec).sum(-1) + 1e-12)
        sh = o3.spherical_harmonics(self.irreps_sh, vec, normalize=True, normalization="component")
        rbf = soft_one_hot_linspace(r, 0.0, self.r_cut, self.n_rbf, basis="smooth_finite", cutoff=True) * self.n_rbf ** 0.5

        level = sigma if sigma_atom is None else torch.as_tensor(sigma_atom, dtype=dtype, device=dev).reshape(n)
        t = torch.log(level / self.sigma_ref)[:, None] * self.freq[None, :]
        c = self.t_net(torch.cat([torch.sin(t), torch.cos(t)], dim=1))      # one row per structure, or per atom with sigma_atom
        if sigma_atom is None:
            c = c[batch]
        if cond is None:
            c = c + self.c_null[None, :]
        else:
            cc = self.c_net(cond.to(dtype=dtype, device=dev).reshape(-1, self.cond_dim).expand(nb, self.cond_dim))
            if cond_mask is not None:
                cc = torch.where(cond_mask.to(dev)[:, None], self.c_null[None, :].expand_as(cc), cc)
            c = c + cc[batch]
        h = torch.zeros((n, self.hidden.dim), dtype=dtype, device=dev)
        h0 = self.embed(species) + self.node_c(c)
        if self.env is not None:      # radial histogram of the neighbours of every atom, by species of the neighbour
            hist = torch.zeros((n * self.n_species, self.n_rbf), dtype=dtype, device=dev).index_add_(0, dst * self.n_species + species[src], rbf)
            h0 = h0 + self.env(hist.view(n, self.n_species * self.n_rbf) * (0.5 / self.n_rbf ** 0.5))
        h[:, :self.n_scal] = h0
        efeat = torch.cat([rbf, self.edge_c(c)[dst]], dim=1)
        for block in self.blocks:
            h = block(h, src, dst, sh, efeat, c)
        h = self.norm(h, c)
        return self.out_vec(h), self.out_lab(h[:, :self.n_scal])


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def denoising_loss(model, batch_items, sigmas, p_uncond=0.15, label_weight=0.1, generator=None, keep_sigma=None):
    """One training loss over a list of structures.

    batch_items: dicts with species (n,), x (n, 3), cell (3, 3), cond (cond_dim,), labels (n,) with -1 where
    no label applies. sigmas: one noise level per structure. keep_sigma: the atoms marked in the entry keep (n,) of
    every structure never get more noise than this (see diffusion.py). Returns the loss and a dict of its parts:
    eps (all atoms), labels, per_graph, and with keep_sigma eps_kept and eps_free (the atoms in keep, the others)."""
    from .diffusion import add_noise, atom_sigma
    p = next(model.parameters())
    xs, eps, sp, lab, bat, cells, conds, own, kept = [], [], [], [], [], [], [], [], []
    for b, (it, s) in enumerate(zip(batch_items, sigmas)):
        keep = it["keep"] if keep_sigma is not None else None
        xt, e = add_noise(it["x"], it["cell"], float(s), generator, keep=keep, keep_sigma=keep_sigma)
        xs.append(xt); eps.append(e); sp.append(it["species"]); lab.append(it["labels"])
        bat.append(torch.full((len(it["species"]),), b, dtype=torch.long)); cells.append(it["cell"]); conds.append(it["cond"])
        if keep_sigma is not None:
            own.append(atom_sigma(float(s), keep, keep_sigma, p.dtype)); kept.append(keep)
    bat = torch.cat(bat).to(p.device)
    sig = torch.as_tensor(sigmas, dtype=p.dtype, device=p.device)
    level = sig[bat] if keep_sigma is None else torch.cat(own).to(p.device)      # the noise level of every atom
    mask = (torch.rand(len(batch_items), generator=generator) < p_uncond).to(p.device)
    out, logits = model(torch.cat(sp).to(p.device), torch.cat(xs).to(p.device), torch.stack(cells).to(p.device), sig,
                        cond=torch.stack(conds).to(p.device), batch=bat, cond_mask=mask,
                        sigma_atom=None if keep_sigma is None else level)
    target = torch.cat(eps).to(dtype=p.dtype, device=p.device)
    per_atom = ((out - target) ** 2).mean(dim=1)
    l_eps = per_atom.mean()
    lab = torch.cat(lab).to(p.device)
    has = lab >= 0
    if has.any():
        w = 1.0 / (1.0 + (level[has] / 0.3) ** 2)             # labels are only readable at low noise
        ce = torch.nn.functional.cross_entropy(logits[has], lab[has], reduction="none")
        l_lab = (w * ce).sum() / w.sum().clamp(min=1e-9)
    else:
        l_lab = torch.zeros((), dtype=p.dtype, device=p.device)
    per_graph = torch.zeros(len(batch_items), dtype=p.dtype, device=p.device).index_add_(0, bat, per_atom) / \
        torch.bincount(bat, minlength=len(batch_items)).to(p.dtype)
    parts = dict(eps=float(l_eps.detach()), labels=float(l_lab.detach()), per_graph=per_graph.detach())
    if keep_sigma is not None:
        kept = torch.cat(kept).to(p.device)
        mean = lambda m: float(per_atom.detach()[m].mean()) if m.any() else float("nan")
        parts.update(eps_kept=mean(kept), eps_free=mean(~kept), n_kept=int(kept.sum()), n_free=int((~kept).sum()))
    return l_eps + label_weight * l_lab, parts
