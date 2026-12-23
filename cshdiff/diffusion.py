"""Diffusion over atomic positions in a fixed periodic cell. Species are given, positions are generated.

Forward process: x_t = x_0 + sigma * eps, eps ~ N(0, 1) per Cartesian component, positions taken modulo
the cell. The noise is isotropic in Cartesian space and its size does not depend on the cell, so a network
with a local receptive field meets the same problem in a small and in a large cell. On the torus of the
cell the transition density is a wrapped normal,

    p(x_t | x_0) = sum over lattice vectors T of N(x_t - x_0 + T; sigma^2),

and denoising score matching regresses on its score. The target is written as
eps_w = -sigma * grad log p, which is the applied eps as long as sigma is far below the cell size.
The network predicts eps_w, so the score is -eps_hat / sigma and the denoised estimate x_t - sigma * eps_hat.
Once sigma reaches a few Angstrom every density wave of the structure is gone (a 12 A layer spacing is
damped by exp(-k^2 sigma^2 / 2) = 1e-4 at sigma = 8 A), so sampling starts from uniform positions.

Noise on a part of the structure (keep, keep_sigma): the atoms marked in keep never get more noise than keep_sigma,
the other atoms get the level sigma. Every atom then has its own level, sigma_i = min(sigma, keep_sigma) or sigma;
the network is told the level of every atom, and the target and the reverse step of an atom use its own level.
Above keep_sigma the kept atoms stay where they are and only the others move; below it all atoms are at one level
again and the process is the ordinary one.
"""
import math

import torch

from .geometry import pair_distances, pair_index, perpendicular_widths, wrap_positions


def sigma_schedule(n_steps, sigma_min=0.03, sigma_max=8.0, dtype=torch.float64):
    """Geometric sequence from sigma_max down to sigma_min (n_steps + 1 values)."""
    return torch.exp(torch.linspace(math.log(sigma_max), math.log(sigma_min), n_steps + 1, dtype=dtype))


def random_sigma(n, sigma_min=0.03, sigma_max=8.0, generator=None, dtype=torch.float64):
    """Noise levels for training, uniform in log sigma. The n values are stratified: one from each of n equal
    slices of the range, in random order, so that every batch covers all noise levels."""
    u = (torch.randperm(n, generator=generator).to(dtype) + torch.rand(n, generator=generator, dtype=dtype)) / n
    return torch.exp(math.log(sigma_min) + u * (math.log(sigma_max) - math.log(sigma_min)))


def wrapped_eps(d, cell, sigma, reach=5.0):
    """eps_w = -sigma * grad_d log sum_T exp(-|d + T|^2 / (2 sigma^2)) for displacements d (n, 3).

    The sum runs over all lattice vectors T that can come within reach * sigma of a displacement."""
    sigma = float(sigma)
    f = d @ torch.linalg.inv(cell)
    d0 = (f - torch.round(f)) @ cell
    n_img = torch.ceil(reach * sigma / perpendicular_widths(cell) + 0.5).clamp(min=1).to(torch.long).tolist()
    shifts = torch.cartesian_prod(*[torch.arange(-k, k + 1, device=d.device) for k in n_img]).to(d.dtype) @ cell
    out = torch.empty_like(d0)
    step = max(1, int(2 ** 24 // shifts.shape[0]))
    for a in range(0, d0.shape[0], step):
        v = d0[a:a + step, None, :] + shifts[None, :, :]
        w = torch.softmax(-(v * v).sum(-1) / (2.0 * sigma * sigma), dim=1)
        out[a:a + step] = (w[:, :, None] * v).sum(1) / sigma
    return out


def atom_sigma(sigma, keep, keep_sigma, dtype=torch.float64):
    """The noise level of every atom (n,): sigma, and min(sigma, keep_sigma) for the atoms marked in keep."""
    level = torch.full(keep.shape, float(sigma), dtype=dtype, device=keep.device)
    level[keep] = min(float(sigma), float(keep_sigma))
    return level


def add_noise(x0, cell, sigma, generator=None, keep=None, keep_sigma=None):
    """-> x_t wrapped into the cell, and the regression target eps_w. With keep (n,) and keep_sigma the atoms
    marked in keep get noise of min(sigma, keep_sigma), and the target of every atom belongs to its own level."""
    eps = torch.randn(x0.shape, generator=generator, dtype=x0.dtype).to(x0.device)
    if keep is None or keep_sigma is None or float(sigma) <= float(keep_sigma):
        return wrap_positions(x0 + float(sigma) * eps, cell), wrapped_eps(float(sigma) * eps, cell, sigma)
    keep = keep.to(x0.device)
    d = atom_sigma(sigma, keep, keep_sigma, x0.dtype)[:, None] * eps
    target = torch.empty_like(d)
    for part, level in ((keep, keep_sigma), (~keep, sigma)):
        if part.any():
            target[part] = wrapped_eps(d[part], cell, level)
    return wrap_positions(x0 + d, cell), target


def uniform_positions(n, cell, generator=None):
    return torch.rand(n, 3, generator=generator, dtype=cell.dtype).to(cell.device) @ cell


def observable_guidance(loss_fn, scale=1.0, clip=None, sigma_on=None):
    """Guidance term from a differentiable misfit: -scale * grad loss(x0_hat), taken at the denoised estimate
    and applied to x_t as it is (the Jacobian of x0_hat with respect to x_t is set to one, which avoids
    the backward pass through the network). With loss = -log p(data | structure) and scale 1 this is the
    score of the likelihood. sigma_on fades the term out above that noise level, where the denoised estimate
    says little about the structure. clip limits the term on every atom to clip * sqrt(3) / sigma, the
    typical size of the prior score, so that a large misfit cannot throw atoms around."""
    def term(x, x0_hat, sigma):
        with torch.enable_grad():
            y = x0_hat.detach().clone().requires_grad_(True)
            (g,) = torch.autograd.grad(loss_fn(y), y)
        g, s = -scale * g, float(sigma)
        if sigma_on is not None:
            g = g / (1.0 + (s / sigma_on) ** 2)
        if clip is not None:
            g = g * torch.clamp(clip * math.sqrt(3.0) / s / g.norm(dim=1, keepdim=True).clamp(min=1e-30), max=1.0)
        return g
    return term


def overlap_penalty(x, cell, d_min=1.3):
    """0.5 * sum over the pairs closer than d_min of (d_min - d)^2, in A^2: zero when no two atoms overlap.

    As a misfit for observable_guidance it pushes apart atoms that have been put on top of each other. G(r)
    cannot do that: a pair at a distance below the start of the fitted range has no peak in it, so that
    merging two atoms is one way of lowering the misfit of G(r)."""
    i, j, s = pair_index(x, cell, d_min)
    if i.numel() == 0:
        return (x * 0.0).sum()
    return 0.5 * ((d_min - pair_distances(x, cell, i, j, s)) ** 2).sum()


@torch.no_grad()
def sample(model, species, cell, cond=None, n_steps=200, sigma_min=0.03, sigma_max=8.0, x_init=None, sigma_start=None,
           guidance=None, cfg=0.0, eta=1.0, n_corrector=0, snr=0.15, generator=None, callback=None, keep=None, keep_sigma=None):
    """Reverse diffusion of the variance-exploding process on the periodic cell.

    Starts from uniform positions at sigma_max, or from x_init noised to sigma_start (then only the levels
    below sigma_start are run). One step from sigma to the next level s: with the denoised estimate
    x0 = x - sigma * eps, x <- x0 + sqrt(s^2 - v) * eps + sqrt(v) * z, v = eta^2 * s^2 * (1 - s^2 / sigma^2).
    eta = 1 is the ancestral step of the stochastic process, eta = 0 the deterministic step of the
    probability-flow equation, values between mix the two. cfg > 0 mixes the conditional and the unconditional
    prediction (classifier-free guidance). guidance(x, x0_hat, sigma) returns an extra score term (n, 3), which
    enters eps as -sigma * term. n_corrector Langevin steps follow every step.
    With keep (n,) and keep_sigma the atoms marked in keep are never above keep_sigma (see the top of this file):
    they start from x_init with noise of min(sigma_start, keep_sigma) and stay there until the level of the others
    has come down to keep_sigma. x_init without sigma_start then starts the other atoms from uniform positions at
    sigma_max. Returns positions (denoised at sigma_min, wrapped) and the label logits of the last network call."""
    p = next(model.parameters())
    dtype, dev = p.dtype, p.device
    cell = cell.to(dtype=dtype, device=dev)
    species = species.to(dev)
    sig = sigma_schedule(n_steps, sigma_min, sigma_max, dtype=dtype).to(dev)
    rnd = lambda: torch.randn(len(species), 3, generator=generator, dtype=dtype).to(dev)
    partial = keep is not None and keep_sigma is not None
    if partial:
        keep = keep.to(dev)
        at = lambda s: torch.where(keep, s.clamp(max=float(keep_sigma)), s)[:, None]      # the level of every atom (n, 1)
    else:
        at = lambda s: s
    if x_init is None:
        x = uniform_positions(len(species), cell.cpu(), generator).to(dev)
    elif sigma_start is None:
        if not partial:
            raise ValueError("x_init needs sigma_start, or keep and keep_sigma")
        x = wrap_positions(x_init.to(dtype=dtype, device=dev) + at(sig[0]) * rnd(), cell)
        x = torch.where(keep[:, None], x, uniform_positions(len(species), cell.cpu(), generator).to(dev))
    else:
        sig = sig[sig <= float(sigma_start) * (1 + 1e-9)]
        x = wrap_positions(x_init.to(dtype=dtype, device=dev) + at(sig[0]) * rnd(), cell)

    def predict(x, s):
        """eps with the condition weight and the guidance term folded in, and the label logits."""
        a = at(s)
        own = dict(sigma_atom=a[:, 0]) if partial else {}
        eps, logits = model(species, x, cell, s, cond=cond, **own)
        if cfg > 0 and cond is not None:
            eps0, _ = model(species, x, cell, s, cond=None, **own)
            eps = (1.0 + cfg) * eps - cfg * eps0
        if guidance is not None:
            eps = eps - a * guidance(x, x - a * eps, s).to(dtype)
        return eps, logits

    for k in range(len(sig) - 1):
        s, s_next = at(sig[k]), at(sig[k + 1])
        eps, _ = predict(x, sig[k])
        v = eta * eta * s_next * s_next * (1.0 - s_next * s_next / (s * s))
        x = wrap_positions(x - s * eps + torch.sqrt(s_next * s_next - v) * eps + torch.sqrt(v) * rnd(), cell)
        for _ in range(n_corrector):
            eps, _ = predict(x, sig[k + 1])
            z = rnd()
            step = 2.0 * (snr * z.norm() / (eps / s_next).norm().clamp(min=1e-12)) ** 2
            x = wrap_positions(x - step * eps / s_next + torch.sqrt(2.0 * step) * z, cell)
        if callback is not None:
            callback(k, float(sig[k + 1]), x)
    eps, logits = predict(x, sig[-1])
    return wrap_positions(x - at(sig[-1]) * eps, cell), logits
