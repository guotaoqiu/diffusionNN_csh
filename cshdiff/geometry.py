"""Periodic geometry in PyTorch. Cell rows are the lattice vectors (Angstrom); positions are Cartesian.

The pair search runs without gradients; distances are then recomputed for the selected pairs,
so they are differentiable with respect to positions and cell.
"""
import math
import torch


def volume(cell):
    return torch.abs(torch.linalg.det(cell))


def perpendicular_widths(cell):
    """Distance between opposite faces of the cell along each lattice direction."""
    inv = torch.linalg.inv(cell)  # frac = x @ inv
    return 1.0 / torch.linalg.norm(inv, dim=0)


def wrap_positions(x, cell):
    frac = x @ torch.linalg.inv(cell)
    return (frac - torch.floor(frac)) @ cell


def _half_shifts(n):
    """Integer shifts: the zero shift first, then one of each +/- pair."""
    rng = [torch.arange(-int(k), int(k) + 1) for k in n]
    s = torch.cartesian_prod(*rng)
    key = (s[:, 0] > 0) | ((s[:, 0] == 0) & (s[:, 1] > 0)) | ((s[:, 0] == 0) & (s[:, 1] == 0) & (s[:, 2] > 0))
    return torch.cat([torch.zeros(1, 3, dtype=s.dtype), s[key]], dim=0)


@torch.no_grad()
def pair_index(x, cell, r_max, chunk_bytes=2 ** 28):
    """All unordered pairs closer than r_max, periodic images included, each pair once.

    Returns (i, j, S): the pair vector is x[j] + S @ cell - x[i]. A pair of an atom with its own
    image has i == j. Works for unwrapped positions and for r_max larger than the cell.
    """
    xd = x.detach().to(torch.float64)
    cd = cell.detach().to(torch.float64)
    inv = torch.linalg.inv(cd)
    frac = xd @ inv
    off = torch.floor(frac)
    xw = (frac - off) @ cd
    n_img = torch.ceil(r_max / perpendicular_widths(cd) - 1e-12).clamp(min=1).to(torch.long)
    shifts = _half_shifts(n_img.tolist()).to(xd.device)
    svec = shifts.to(torch.float64) @ cd
    n = xd.shape[0]
    sq = (xw * xw).sum(-1)
    r2 = float(r_max) ** 2
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=xd.device), diagonal=1)
    m = max(1, int(chunk_bytes // (8 * n * n)))
    out_i, out_j, out_s = [], [], []
    for a in range(0, shifts.shape[0], m):
        sv = svec[a:a + m]                                     # (m, 3)
        xj = xw[None, :, :] + sv[:, None, :]                   # (m, n, 3)
        d2 = sq[None, :, None] + (xj * xj).sum(-1)[:, None, :] - 2.0 * torch.einsum("id,mjd->mij", xw, xj)
        mask = d2 < r2
        if a == 0:
            mask[0] &= upper                                   # zero shift: i < j only
        idx = torch.nonzero(mask, as_tuple=False)
        out_i.append(idx[:, 1]); out_j.append(idx[:, 2]); out_s.append(shifts[a:a + m][idx[:, 0]])
    i = torch.cat(out_i); j = torch.cat(out_j); s = torch.cat(out_s).to(torch.float64)
    s = s - off[j] + off[i]                                    # refer the shift to the unwrapped input
    return i, j, s


def pair_vectors(x, cell, i, j, s):
    return x[j] + s.to(x.dtype) @ cell - x[i]


def pair_distances(x, cell, i, j, s, eps=1e-12):
    v = pair_vectors(x, cell, i, j, s)
    return torch.sqrt((v * v).sum(-1) + eps)


def density(species, cell, masses):
    """Mass density in g/cm^3; masses is a tensor of atomic masses per species index."""
    from .elements import AMU_PER_A3_TO_G_PER_CM3
    return masses[species].sum() / volume(cell) * AMU_PER_A3_TO_G_PER_CM3
