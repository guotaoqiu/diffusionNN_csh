import numpy as np
import pytest
import torch

pytest.importorskip("e3nn")
from e3nn import o3

from cshdiff.denoiser import Denoiser, denoising_loss, n_parameters
from cshdiff.diffusion import add_noise, observable_guidance, overlap_penalty, random_sigma, sample, sigma_schedule, wrapped_eps
from cshdiff.heavy import heavy_item, oxygen_labels

from builders import chains, portlandite, quartz

torch.set_default_dtype(torch.float64)
CELL = torch.tensor([[9.0, 0.0, 0.0], [-3.0, 8.0, 0.0], [1.0, -2.5, 7.0]])


def item(atoms):
    return heavy_item(atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.cell), dtype=torch.float64)


def test_wrapped_target_is_the_score_of_the_wrapped_normal():
    g = torch.Generator().manual_seed(0)
    images = torch.cartesian_prod(*[torch.arange(-9, 10)] * 3).double() @ CELL
    for sigma, size in ((0.05, 0.02), (1.5, 1.0), (6.0, 1.7)):
        d = ((torch.rand(30, 3, generator=g) - 0.5) @ CELL * size).requires_grad_(True)
        logp = torch.logsumexp(-((d[:, None, :] + images[None]) ** 2).sum(-1) / (2 * sigma ** 2), dim=1).sum()
        (grad,) = torch.autograd.grad(logp, d)
        got = wrapped_eps(d.detach(), CELL, sigma)
        assert torch.allclose(got, -sigma * grad, atol=1e-6)
        assert torch.allclose(got, wrapped_eps(d.detach() + 2 * CELL[0] - CELL[2], CELL, sigma), atol=1e-8)
    x0 = torch.rand(50, 3, generator=g) @ CELL
    xt, eps = add_noise(x0, CELL, 0.1, g)                        # far below the cell size: the applied noise itself
    f = (xt - x0) @ torch.linalg.inv(CELL)
    assert torch.allclose(eps, (f - torch.round(f)) @ CELL / 0.1, atol=1e-8)
    assert (xt @ torch.linalg.inv(CELL)).min() >= 0 and (xt @ torch.linalg.inv(CELL)).max() < 1
    s = sigma_schedule(50)
    assert abs(s[0] - 8.0) < 1e-9 and abs(s[-1] - 0.03) < 1e-9 and (s[1:] < s[:-1]).all()
    r = random_sigma(1000, generator=g)
    assert r.min() >= 0.03 and r.max() <= 8.0 and 0.3 < torch.exp(torch.log(r).mean()) < 0.8


def test_oxygen_labels_and_conditions():
    atoms, truth = chains([5, 8], silanol_every=2, n_water=10, n_caoh=4)
    lab, free, h3 = oxygen_labels(atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.cell))
    n_sioh = round(truth["sioh_si"] * truth["n_si"])
    assert free == 0 and h3 == 0
    assert (lab == 1).sum() == n_sioh + 2 * 4 and (lab == 2).sum() == 10
    it = item(atoms)
    assert len(it["species"]) == sum(s != "H" for s in atoms.get_chemical_symbols())
    assert (it["labels"][it["species"] != 3] == -1).all() and (it["labels"][it["species"] == 3] >= 0).all()
    assert abs(it["raw"][0] - 4 / 13) < 1e-12 and abs(it["raw"][2] - 0.5 * (n_sioh + 8 + 20) / 13) < 1e-12


def test_denoiser_is_equivariant():
    torch.manual_seed(0)
    model = Denoiser(hidden="16x0e + 8x1o + 4x2e", n_blocks=2, r_cut=4.0)
    for p in list(model.norm.parameters()) + [q for b in model.blocks for q in b.norm.parameters()]:
        torch.nn.init.normal_(p, std=0.3)                         # so that noise level and condition matter
    it = item(quartz().repeat((2, 2, 2)))
    sp, cell = it["species"], it["cell"]
    x = it["x"] + 0.3 * torch.randn(len(sp), 3)
    cond = torch.tensor([0.3, -0.2, 0.5, 0.1])
    eps, logits = model(sp, x, cell, 0.7, cond=cond)
    assert eps.shape == (len(sp), 3) and logits.shape == (len(sp), 3) and eps.abs().mean() > 1e-3
    rot = -o3.rand_matrix()                                       # a rotation with inversion
    perm = torch.randperm(len(sp))
    moved = x + torch.tensor([0.7, -1.9, 3.3]) + torch.randint(-2, 3, (len(sp), 3)).double() @ cell
    eps2, logits2 = model(sp[perm], (moved @ rot.T)[perm], cell @ rot.T, 0.7, cond=cond)
    assert torch.allclose(eps2, (eps @ rot.T)[perm], atol=1e-8)
    assert torch.allclose(logits2, logits[perm], atol=1e-8)
    # noise level and condition change the output; leaving the condition out is a third answer
    assert (model(sp, x, cell, 0.2, cond=cond)[0] - eps).abs().max() > 1e-4
    assert (model(sp, x, cell, 0.7, cond=-cond)[0] - eps).abs().max() > 1e-4
    # two structures in one call give what they give alone
    it2 = item(portlandite().repeat((3, 3, 2)))
    x2 = it2["x"] + 0.2 * torch.randn(len(it2["species"]), 3)
    both, _ = model(torch.cat([sp, it2["species"]]), torch.cat([x, x2]), torch.stack([cell, it2["cell"]]),
                    torch.tensor([0.7, 0.2]), cond=torch.stack([cond, -cond]),
                    batch=torch.cat([torch.zeros(len(sp), dtype=torch.long), torch.ones(len(x2), dtype=torch.long)]),
                    cond_mask=torch.tensor([False, True]))
    assert torch.allclose(both[:len(sp)], eps, atol=1e-8)
    assert torch.allclose(both[len(sp):], model(it2["species"], x2, it2["cell"], 0.2, cond=None)[0], atol=1e-8)


def test_overlap_penalty_pushes_close_atoms_apart():
    cell = torch.tensor([[6.0, 0.0, 0.0], [1.0, 7.0, 0.0], [0.0, 0.5, 8.0]], dtype=torch.float64)
    x = torch.tensor([[0.2, 0.3, 0.1], [1.0, 0.9, 0.1], [3.0, 3.0, 3.0], [3.0, 3.0, 5.0]], dtype=torch.float64, requires_grad=True)
    e = overlap_penalty(x, cell, d_min=1.3)                       # one pair at 1.0 A
    assert torch.allclose(e, torch.tensor(0.5 * 0.3 ** 2, dtype=torch.float64))
    (g,) = torch.autograd.grad(e, x)
    u = (x[1] - x[0]).detach()
    assert torch.allclose(-g[1], 0.3 * u) and torch.allclose(g[0], -g[1]) and g[2:].abs().max() == 0
    # the same pair across the cell boundary; a structure without close pairs costs nothing and has no gradient
    y = (x.detach() + torch.tensor([-0.5, -0.5, -0.05])).requires_grad_(True)
    assert torch.allclose(overlap_penalty(y, cell, 1.3), e)
    z = x.detach()[[0, 2, 3]].clone().requires_grad_(True)
    (gz,) = torch.autograd.grad(overlap_penalty(z, cell, 1.3), z)
    assert float(overlap_penalty(z.detach(), cell, 1.3)) == 0.0 and gz.abs().max() == 0
    # as guidance: the score term points away from the other atom
    term = observable_guidance(lambda v: 100.0 * overlap_penalty(v, cell, 1.3))(x.detach(), x.detach(), 0.1)
    assert torch.allclose(term[1], 100.0 * 0.3 * u) and torch.allclose(term[0], -term[1])


def test_training_and_sampling_on_two_crystals():
    """A small model learns to pull noisy quartz and portlandite back to their lattices, tells the O of one
    from the OH of the other, and a guidance term moves the samples."""
    torch.manual_seed(1)
    g = torch.Generator().manual_seed(1)
    data = [item(quartz().repeat((2, 2, 2))), item(portlandite().repeat((3, 3, 2)))]
    model = Denoiser(hidden="16x0e + 8x1o + 4x2e", n_blocks=2, r_cut=4.0)
    assert 1e4 < n_parameters(model) < 2e5
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first, last = [], []
    for step in range(160):
        loss, parts = denoising_loss(model, data, random_sigma(2, 0.03, 0.6, generator=g), generator=g)
        opt.zero_grad(); loss.backward(); opt.step()
        (first if step < 10 else last).append(parts["eps"])
    assert np.mean(last[-20:]) < 0.5 * np.mean(first)
    model.eval()
    q = data[0]
    start = q["x"] + 0.3 * torch.randn(q["x"].shape, generator=g)
    out, logits = sample(model, q["species"], q["cell"], cond=q["cond"], n_steps=60, sigma_min=0.03, sigma_max=8.0,
                         x_init=q["x"], sigma_start=0.3, generator=g)

    def off(x):                                                   # distance of every atom from its lattice site
        f = (x - q["x"]) @ torch.linalg.inv(q["cell"])
        return ((f - torch.round(f)) @ q["cell"]).norm(dim=1)

    assert off(out).mean() < 0.5 * off(start).mean()
    is_o = q["species"] == 3
    assert (logits[is_o].argmax(1) == 0).double().mean() > 0.9   # quartz: no H on any O
    p = data[1]
    _, logits_p = model(p["species"], p["x"], p["cell"], 0.03, cond=p["cond"])
    assert (logits_p[p["species"] == 3].argmax(1) == 1).double().mean() > 0.9   # portlandite: every O is a hydroxyl
    # guidance: a misfit that asks for one atom to sit somewhere else
    want = q["x"][0] + torch.tensor([0.4, 0.0, 0.0])
    pull = observable_guidance(lambda x: ((x[0] - want) ** 2).sum(), scale=20.0)
    guided, _ = sample(model, q["species"], q["cell"], cond=q["cond"], n_steps=60, x_init=q["x"], sigma_start=0.3,
                       guidance=pull, generator=torch.Generator().manual_seed(5))
    plain, _ = sample(model, q["species"], q["cell"], cond=q["cond"], n_steps=60, x_init=q["x"], sigma_start=0.3,
                      generator=torch.Generator().manual_seed(5))
    assert (guided[0] - want).norm() < (plain[0] - want).norm() - 0.1
    # deterministic steps reach the lattice as well; the size limit of a guidance term holds on every atom
    det, _ = sample(model, q["species"], q["cell"], cond=q["cond"], n_steps=60, x_init=q["x"], sigma_start=0.3, eta=0.0,
                    generator=torch.Generator().manual_seed(5))
    assert off(det).mean() < 0.5 * off(start).mean()
    hard = observable_guidance(lambda x: 1e3 * ((x[0] - want) ** 2).sum() + 1e-3 * ((x[1] - x[2]) ** 2).sum(), clip=0.5, sigma_on=1.0)
    term = hard(q["x"], q["x"], 0.2)
    assert torch.allclose(term[0].norm(), torch.tensor(0.5 * 3 ** 0.5 / 0.2)) and term[3:].abs().max() == 0
    # a small term keeps its size: 2e-3 |x1 - x2|, faded by 1 / (1 + (0.2 / 1.0)^2)
    assert torch.allclose(term[1], -2e-3 * (q["x"][1] - q["x"][2]) / 1.04) and torch.allclose(term[2], -term[1])
