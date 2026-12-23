"""Differentiable local-structure observables that map onto NMR and thermal analysis.

  29Si NMR : fractions of Q^n silicon (n = number of Si-O-T bridges, T = Si or chain aluminium),
             split by the number m of Al neighbours, Q^n(mAl); mean chain length.
  27Al NMR : fractions of four-, five- and six-coordinated aluminium.
  1H / TGA : silanol Si-OH per Si, hydroxide Ca-OH per Ca, Al-OH per Al, molecular water per Si.

Which aluminium counts as a member of the silicate chains is set by al_chain:
  "IV"  : four-coordinated Al only. This is the conventional reading of 29Si spectra, in which the
          signal near -81 ppm is Q2(1Al) and a Si next to a six-coordinated bridging Al (near -77 ppm)
          falls into the Q1 range.
  "all" : every Al that shares an oxygen with Si, whatever its coordination. This is the topology of
          the structure when Al(V) and Al(VI) sit on bridging sites (Kunhi Mohamed et al., JACS 142,
          11060 (2020)) and it is the convention of the CASHgen generator.
The two differ only for structures that contain five- or six-coordinated Al bonded to silicate oxygen.

Bonds are counted with a smooth switching function s(r) = 1 / (1 + exp((r - r0) / w)); integer classes
are assigned with a soft one-hot of width tau. With well-formed structures the numbers agree with
hard-cutoff counting; unlike counting, they have gradients with respect to atomic positions.
"""
import torch

from .geometry import pair_distances, pair_index

# Al-O: bonds of four- to six-coordinated Al end near 2.1 A; the raw bricks of the generators also have
# non-bonded Al...O contacts from 2.2 A on, and the generator's own labels are reproduced up to 2.25 A.
R0 = {"SiO": 2.15, "AlO": 2.25, "OH": 1.25, "CaO": 2.95}
W = {"SiO": 0.08, "AlO": 0.06, "OH": 0.04, "CaO": 0.10}
AL_CLASSES = (3, 4, 5, 6, 7)                       # coordination classes of Al used by the soft one-hot
AL_CHAIN = {"IV": (1.0, 1.0, 0.0, 0.0, 0.0), "all": (1.0, 1.0, 1.0, 1.0, 1.0)}


def al_chain_weights(al_chain):
    """Weight of each Al coordination class (3, 4, 5, 6, 7) as a chain member: a name or five numbers."""
    w = AL_CHAIN[al_chain] if isinstance(al_chain, str) else tuple(float(v) for v in al_chain)
    if len(w) != len(AL_CLASSES):
        raise ValueError("al_chain needs %d weights" % len(AL_CLASSES))
    return w


def soft_classes(v, classes, tau):
    """Soft one-hot of the continuous counts v over the integer classes; rows sum to one."""
    k = torch.as_tensor(classes, dtype=v.dtype, device=v.device)
    return torch.softmax(-((v[:, None] - k[None, :]) ** 2) / (2.0 * tau * tau), dim=1)


class Connectivity(torch.nn.Module):
    def __init__(self, symbols, r0=None, w=None, tau=0.25, tail=12.0, al_chain="IV"):
        super().__init__()
        self.idx = {s: k for k, s in enumerate(symbols)}
        self.r0 = dict(R0, **(r0 or {}))
        self.w = dict(W, **(w or {}))
        self.tau, self.tail = float(tau), float(tail)
        self.al_chain = al_chain_weights(al_chain)

    def r_cut(self, sharpness=1.0):
        return max(self.r0[b] + self.tail * self.w[b] / sharpness for b in self.r0)

    def _bonds(self, species, i, j, d, centre, bond, sharpness):
        """Pairs centre-O of one bond type: (index of centre atom, index of O, switching value)."""
        a, o = self.idx.get(centre, -1), self.idx.get("O", -1)
        si, sj = species[i], species[j]
        fwd, rev = (si == a) & (sj == o), (si == o) & (sj == a)
        c = torch.cat([i[fwd], j[rev]]); ox = torch.cat([j[fwd], i[rev]]); dd = torch.cat([d[fwd], d[rev]])
        return c, ox, torch.sigmoid((self.r0[bond] - dd) * sharpness / self.w[bond])

    def forward(self, x, cell, species, sharpness=1.0):
        n = x.shape[0]
        i, j, s = pair_index(x, cell, self.r_cut(sharpness))
        d = pair_distances(x, cell, i, j, s)
        z = torch.zeros(n, dtype=d.dtype, device=d.device)
        tau = self.tau
        is_si, is_al = species == self.idx.get("Si", -1), species == self.idx.get("Al", -1)
        is_o, is_ca = species == self.idx.get("O", -1), species == self.idx.get("Ca", -1)
        # a ratio "per Si" (or per Al, per Ca) is zero when the structure has none of that element
        has = lambda m: (m.sum() > 0).to(d.dtype)
        n_si, n_al, n_ca = (m.sum().clamp(min=1) / has(m).clamp(min=1e-30) for m in (is_si, is_al, is_ca))

        c_si, o_si, s_si = self._bonds(species, i, j, d, "Si", "SiO", sharpness)
        c_al, o_al, s_al = self._bonds(species, i, j, d, "Al", "AlO", sharpness)
        c_h, o_h, s_h = self._bonds(species, i, j, d, "H", "OH", sharpness)
        c_ca, o_ca, s_ca = self._bonds(species, i, j, d, "Ca", "CaO", sharpness)

        t_si = z.index_add(0, o_si, s_si)            # per O: number of Si neighbours
        t_al = z.index_add(0, o_al, s_al)            # per O: number of Al neighbours
        h_o = z.index_add(0, o_h, s_h)               # per O: number of H neighbours
        cn_al = z.index_add(0, c_al, s_al)           # per Al: number of O neighbours
        cn_ca = z.index_add(0, c_ca, s_ca)           # per Ca: number of O neighbours
        cn_si = z.index_add(0, c_si, s_si)           # per Si: number of O neighbours

        p_al = soft_classes(cn_al, AL_CLASSES, tau)
        p_al4 = p_al[:, 0] + p_al[:, 1]
        t_al4 = z.index_add(0, o_al, s_al * p_al4[c_al])     # per O: four-coordinated Al neighbours
        t_alx = t_al - t_al4                                 # per O: five- and six-coordinated Al neighbours
        p_mem = p_al @ torch.as_tensor(self.al_chain, dtype=d.dtype, device=d.device)   # per Al: chain member?
        t_mem = z.index_add(0, o_al, s_al * p_mem[c_al])     # per O: chain-member Al neighbours

        bridges_si = z.index_add(0, c_si, s_si * (t_si[o_si] - s_si))   # per Si: Si-O-Si bridges
        bridges_al = z.index_add(0, c_si, s_si * t_mem[o_si])           # per Si: bridges to chain Al
        bridges_al4 = z.index_add(0, c_si, s_si * t_al4[o_si])          # per Si: Si-O-Al(IV)
        bridges_alx = z.index_add(0, c_si, s_si * t_alx[o_si])          # per Si: Si-O-Al(V, VI)
        nb = (bridges_si + bridges_al)[is_si]
        mb = bridges_al[is_si]
        p_n = soft_classes(nb, (0, 1, 2, 3, 4), tau)
        p_m = soft_classes(mb, (0, 1, 2), tau)
        q = p_n.sum(0) / n_si
        q_al = (p_n[:, :, None] * p_m[:, None, :]).sum(0) / n_si

        eps = 1e-8
        # Si per chain end, plus half an Al for every Si-O-Al link (each chain Al has two Si neighbours)
        mcl = 2.0 * (q[1] + q[2] + 0.5 * (q_al[1:3, 1].sum() + 2.0 * q_al[1:3, 2].sum())) / (q[1] + eps)

        p_ts = soft_classes(t_si[is_o], (0, 1, 2, 3), tau)
        p_ta = soft_classes(t_al[is_o], (0, 1, 2, 3), tau)
        p_h = soft_classes(h_o[is_o], (0, 1, 2, 3), tau)
        no_al = p_ta[:, 0]
        out = {
            "q": q,                                  # Q0..Q4 fractions of Si
            "q_al": q_al,                            # [n, m] fractions, m = 0, 1, 2 Al neighbours
            "mcl": mcl,                              # mean chain length from the Q fractions
            "al_cn": torch.stack([p_al4[is_al].sum(), p_al[is_al, 2].sum(), (p_al[is_al, 3] + p_al[is_al, 4]).sum()]) / n_al,
            "sioh_si": (p_ts[:, 1] * no_al * p_h[:, 1]).sum() / n_si,
            "caoh_ca": (p_ts[:, 0] * no_al * p_h[:, 1]).sum() / n_ca,
            "aloh_al": (p_ts[:, 0] * (1.0 - no_al) * p_h[:, 1]).sum() / n_al,
            "h2o_si": p_h[:, 2].sum() / n_si,
            "bridging_o_si": (p_ts[:, 2] + p_ts[:, 1] * (1.0 - no_al)).sum() / n_si,
            "cn_ca": cn_ca[is_ca].sum() / n_ca,
            "cn_si": cn_si[is_si].sum() / n_si,
            "cn_al": cn_al[is_al].sum() / n_al,
            "per_si_bridges": nb,
            "per_si_links": torch.stack([bridges_si[is_si], bridges_al4[is_si], bridges_alx[is_si]], dim=1),
            "per_al_cn": cn_al[is_al],                # per_si_links: bridges to Si, to Al(IV), to Al(V, VI)
        }
        return out
