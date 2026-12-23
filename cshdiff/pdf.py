"""Differentiable pair distribution function G(r) = 4 pi r rho0 [g(r) - 1] of a periodic structure.

Pipeline: pair distances -> smooth histogram per pair of species (linear binning, then Gaussian
broadening) -> partial g_ab(r) -> total G(r). Everything after the histogram is linear algebra, so
G(r) averaged over the frames of a run at fixed cell follows from the averaged raw histograms
(raw_histograms, from_histograms).

Peak shape: with sigma > 0 a pair at distance d adds Gaussian(r - d; sigma) / d to G(r). This is the
shape that isotropic harmonic motion gives, it equals a Debye-Waller factor exp(-sigma^2 Q^2 / 2) in
Q space, and it is the convention of PDFfit2 and diffpy (U_iso = sigma^2 / 2 on every atom). The
variance dr^2 / 6 that linear binning adds is taken out of the kernel width. Pairs closer than
d_floor (0.5 A, shorter than any bond) count as if they were at d_floor, so that overlapping atoms
in a noisy sample cannot make G(r) or its gradient diverge.

What a measurement adds (all off by default, same meaning as in PDFfit2 / PDFgui / diffpy):
  qdamp        limited Q resolution: G(r) is multiplied by exp(-(r qdamp)^2 / 2);
  qbroad, delta1, delta2
               the peak width depends on the pair distance d:
               sigma(d) = sigma sqrt(1 - delta1 / d - delta2 / d^2 + qbroad^2 d^2)
               (correlated motion sharpens the near peaks, Q resolution widens the far ones).
               The bracket is not allowed to fall below width_floor, so that a pair closer than the
               formula is meant for keeps a finite peak (diffpy leaves such a pair out);
  sp_diameter  coherent domain of finite size: G(r) is multiplied by the shape factor of a sphere,
               1 - 1.5 r/D + 0.5 (r/D)^3 for r < D and zero beyond.
The two envelopes multiply the terminated G(r), which is the order of PDFgui and diffpy and therefore
of published fits. envelope_first=True applies them before the Q_max termination, the order of the
measurement itself; the two orders differ by about one percent in Rw for domains of 4 nm.

Two ways to form the total:
  mode="rspace": Faber-Ziman weights that do not depend on Q (neutron: exact; X-ray: Q-average of the
                 form-factor weights), then an optional convolution with the Q_max termination function.
  mode="qspace": partial F_ab(Q) by sine transform, Q-dependent X-ray weights, back-transform over
                 [q_min, q_max]. This is what a measured X-ray G(r) is.
"""
import math
import torch
import torch.nn.functional as F

from .elements import B_NEUTRON, xray_form_factor
from .geometry import pair_distances, pair_index, volume


class PDF(torch.nn.Module):
    def __init__(self, symbols, r_max=20.0, dr=0.02, r_pad=3.0, sigma=0.08, radiation="xray",
                 mode="rspace", qmax=None, qmin=0.0, dq=0.02, lorch=False, isotopes=None,
                 d_floor=0.5, dtype=torch.float64, qdamp=0.0, qbroad=0.0, delta1=0.0, delta2=0.0,
                 sp_diameter=None, envelope_first=False, width_floor=0.05):
        super().__init__()
        assert radiation in ("xray", "neutron") and mode in ("rspace", "qspace")
        if mode == "qspace":
            assert qmax is not None, "qspace mode needs qmax"
        self.symbols = [(isotopes or {}).get(s, s) for s in symbols]
        self.ns = len(self.symbols)
        self.r_max, self.dr, self.sigma, self.d_floor = float(r_max), float(dr), float(sigma), float(d_floor)
        self.radiation, self.mode, self.qmax, self.qmin = radiation, mode, qmax, float(qmin)
        self.k_out = int(round(r_max / dr))
        self.k_calc = int(round((r_max + r_pad) / dr))
        self.r_search = self.k_calc * self.dr
        r = (torch.arange(self.k_calc, dtype=dtype) + 0.5) * dr
        self.register_buffer("r_calc", r)
        self.register_buffer("r", r[: self.k_out].clone())
        self.register_buffer("shell", 4.0 * math.pi / 3.0 * ((r + dr / 2) ** 3 - (r - dr / 2) ** 3))
        self.register_buffer("ring", 4.0 * math.pi * r * dr)
        taper = torch.ones_like(r)                     # fades G(r) out over the padding beyond r_max
        pad = r > self.r_max
        if pad.any():
            taper[pad] = 0.5 * (1.0 + torch.cos(math.pi * (r[pad] - self.r_max) / (self.r_search - self.r_max)))
        self.register_buffer("taper", taper)
        env = torch.exp(-0.5 * (float(qdamp) * r) ** 2)
        if sp_diameter:
            t = (r / float(sp_diameter)).clamp(max=1.0)
            env = env * (1.0 - 1.5 * t + 0.5 * t ** 3)
        self.register_buffer("envelope", env)
        self.has_envelope = bool(qdamp) or bool(sp_diameter)
        self.envelope_first = bool(envelope_first)
        self.qdamp, self.qbroad, self.delta1, self.delta2 = float(qdamp), float(qbroad), float(delta1), float(delta2)
        self.sp_diameter = float(sp_diameter) if sp_diameter else None
        var = self.sigma ** 2 - dr * dr / 6.0          # linear binning already adds dr^2 / 6
        if self.sigma > 0 and (self.qbroad or self.delta1 or self.delta2):
            # one Gaussian per distance bin (column), as wide as a pair at that distance is
            corr = (1.0 - self.delta1 / r - self.delta2 / r ** 2 + (self.qbroad * r) ** 2).clamp(min=float(width_floor))
            v = (self.sigma ** 2 * corr - dr * dr / 6.0).clamp(min=1e-12)
            m = torch.exp(-0.5 * (r[:, None] - r[None, :]) ** 2 / v[None, :])
            self.register_buffer("broaden", m / m.sum(0, keepdim=True))
            self.kernel = None
        elif var > 0:
            half = int(math.ceil(4.0 * self.sigma / dr))
            t = torch.arange(-half, half + 1, dtype=dtype) * dr
            k = torch.exp(-0.5 * t * t / var)
            self.register_buffer("kernel", (k / k.sum()).view(1, 1, -1))
            self.broaden = None
        else:
            self.kernel = self.broaden = None
        # scattering power on a Q grid (neutron: constant in Q)
        q_hi = float(qmax) if qmax is not None else 25.0
        nq = max(2, int(round((q_hi - self.qmin) / dq)))
        q = self.qmin + (torch.arange(nq, dtype=dtype) + 0.5) * (q_hi - self.qmin) / nq
        self.register_buffer("q", q)
        self.dq = (q_hi - self.qmin) / nq
        if radiation == "xray":
            f = torch.stack([xray_form_factor(s, q) for s in self.symbols])
        else:
            f = torch.stack([torch.full_like(q, B_NEUTRON[s]) for s in self.symbols])
        self.register_buffer("f", f)                                   # (ns, nq)
        if mode == "rspace":
            if qmax is not None:
                rk, rl = r[:, None], r[None, :]
                def band(qc):
                    d = rk - rl
                    a = torch.where(d.abs() < 1e-9, torch.full_like(d, qc), torch.sin(qc * d) / torch.where(d.abs() < 1e-9, torch.ones_like(d), d))
                    return (a - torch.sin(qc * (rk + rl)) / (rk + rl)) * dr / math.pi
                m = band(float(qmax))
                if self.qmin > 0:
                    m = m - band(self.qmin)
                self.register_buffer("term", m)
            else:
                self.term = None
        else:
            self.register_buffer("fwd", torch.sin(q[:, None] * r[None, :]) * dr)            # (nq, k_calc)
            win = torch.ones_like(q)
            if lorch:
                arg = math.pi * q / float(qmax)
                win = torch.sin(arg) / arg
            self.register_buffer("back", (2.0 / math.pi) * torch.sin(self.r[:, None] * q[None, :]) * win[None, :] * self.dq)

    # ---- pieces -------------------------------------------------------------------------------
    def raw_histograms(self, x, cell, species):
        """Ordered-pair sums per species pair and distance bin before any broadening, shape (ns * ns, k_calc):
        counts when sigma = 0, and 1/d per pair when sigma > 0 (see the module text). They depend on the grid
        only, not on the peak shape or on the terms of a measurement."""
        ns, K = self.ns, self.k_calc
        i, j, s = pair_index(x, cell, self.r_search)
        d = pair_distances(x, cell, i, j, s).to(self.r_calc.dtype)
        u = d / self.dr - 0.5
        k0 = torch.floor(u).detach()
        frac = u - k0
        k0 = k0.long()
        a, b = species[i], species[j]
        h = torch.zeros(ns * ns * K, dtype=d.dtype, device=d.device)
        unit = 1.0 / d.clamp(min=self.d_floor) if self.sigma > 0 else torch.ones_like(d)
        for kk, w in ((k0, (1.0 - frac) * unit), (k0 + 1, frac * unit)):
            ok = (kk >= 0) & (kk < K)
            h = h.index_add(0, ((a * ns + b) * K + kk)[ok], w[ok])
            h = h.index_add(0, ((b * ns + a) * K + kk)[ok], w[ok])
        return h.view(ns * ns, K)

    def broadened(self, h):
        """Raw histograms (ns * ns, k_calc) with the peak shape applied, shape (ns, ns, k_calc)."""
        ns, K = self.ns, self.k_calc
        h = h.view(ns * ns, 1, K)
        if self.broaden is not None:
            h = h.view(ns * ns, K) @ self.broaden.T
        elif self.kernel is not None:
            h = F.conv1d(h, self.kernel, padding=self.kernel.shape[-1] // 2)
        return h.view(ns, ns, K)

    def histograms(self, x, cell, species):
        """Ordered-pair sums per species pair and distance bin, shape (ns, ns, k_calc): counts when
        sigma = 0, and 1/d per pair, then broadened, when sigma > 0 (see the module text)."""
        return self.broadened(self.raw_histograms(x, cell, species))

    def partial_g(self, x, cell, species):
        """Partial pair distribution functions g_ab(r) on the calculation grid, plus counts and volume."""
        h = self.histograms(x, cell, species)
        counts = torch.bincount(species, minlength=self.ns).to(h.dtype)
        vol = volume(cell).to(h.dtype)
        return self.g_from(h, counts, vol), counts, vol

    def g_from(self, h, counts, vol):
        """Partial g_ab(r) from broadened histograms, the numbers of atoms per species and the cell volume."""
        norm = counts[:, None] * counts[None, :] / vol
        return h / (norm.clamp(min=1e-30)[:, :, None] * (self.ring if self.sigma > 0 else self.shell))

    def weights(self, counts):
        """Faber-Ziman weights w_ab(Q), shape (ns, ns, nq); they sum to one over the species pairs."""
        c = counts / counts.sum()
        cf = c[:, None] * self.f                                         # (ns, nq)
        return cf[:, None, :] * cf[None, :, :] / cf.sum(0) ** 2

    def forward(self, x, cell, species, return_parts=False):
        g_ab, counts, vol = self.partial_g(x, cell, species)
        return self.total(g_ab, counts, vol, return_parts)

    def from_histograms(self, h, counts, vol, return_parts=False):
        """G(r) from raw histograms (see raw_histograms), the numbers of atoms per species and the cell volume.
        Everything after the pair search is linear in the histograms, so the mean of the raw histograms over
        frames of one cell and one composition gives the mean G(r) of these frames."""
        counts, vol = counts.to(h.dtype), torch.as_tensor(vol, dtype=h.dtype, device=h.device)
        return self.total(self.g_from(self.broadened(h), counts, vol), counts, vol, return_parts)

    def total(self, g_ab, counts, vol, return_parts=False):
        """The total G(r) from the partial g_ab(r)."""
        rho0 = counts.sum() / vol
        w = self.weights(counts)
        present = (counts[:, None] * counts[None, :] > 0).to(g_ab.dtype)[:, :, None]
        parts = {"g_ab": g_ab, "counts": counts, "volume": vol}
        if self.mode == "rspace":
            g = (w.mean(-1)[:, :, None] * g_ab * present).sum((0, 1))
            big_g = 4.0 * math.pi * self.r_calc * rho0 * (g - 1.0)
            if self.has_envelope and self.envelope_first:
                big_g = big_g * self.envelope
            if self.term is not None:
                big_g = self.term @ (big_g * self.taper)
            out = big_g[: self.k_out]
        else:
            gab = 4.0 * math.pi * rho0 * self.r_calc * (g_ab - 1.0) * self.taper * present
            if self.has_envelope and self.envelope_first:
                gab = gab * self.envelope
            fab = gab @ self.fwd.T                                       # (ns, ns, nq)
            fq = (w * fab).sum((0, 1))                                   # Q [S(Q) - 1]
            out = self.back @ fq
            parts["F_q"] = fq
            parts["S_q"] = 1.0 + fq / self.q
        if self.has_envelope and not self.envelope_first:
            out = out * self.envelope[: self.k_out]
        return (out, parts) if return_parts else out


def rw(model, target, fit_scale=True, mask=None):
    """Weighted-profile residual sqrt(sum (t - s m)^2 / sum t^2); the scale s is fitted when asked."""
    if mask is not None:
        model, target = model[mask], target[mask]
    s = (model * target).sum() / (model * model).sum().clamp(min=1e-30) if fit_scale else 1.0
    return torch.sqrt(((target - s * model) ** 2).sum() / (target ** 2).sum().clamp(min=1e-30))
