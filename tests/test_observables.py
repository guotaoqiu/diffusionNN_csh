import math
import numpy as np
import pytest
import torch
from ase.neighborlist import neighbor_list

from cshdiff import SYMBOLS
from cshdiff.connectivity import Connectivity
from cshdiff.elements import B_NEUTRON, MASS
from cshdiff.geometry import density, pair_distances, pair_index, volume
from cshdiff.io import to_tensors
from cshdiff.pdf import PDF, rw
from cshdiff.reference import count_connectivity, count_rdf

from builders import chains, corundum, portlandite, quartz

torch.set_default_dtype(torch.float64)


def tensors(atoms):
    return to_tensors(atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.get_cell()))


# ---------------------------------------------------------------- neighbour search
@pytest.mark.parametrize("builder,rmax", [(quartz, 3.0), (quartz, 11.0), (portlandite, 7.5), (corundum, 6.0)])
def test_pairs_match_ase(builder, rmax):
    atoms = builder()
    x, cell, sp = tensors(atoms)
    i, j, s = pair_index(x, cell, rmax)
    d = np.sort(pair_distances(x, cell, i, j, s).numpy())
    d_ase = np.sort(neighbor_list("d", atoms, rmax))          # ASE lists every pair twice
    assert len(d_ase) == 2 * len(d)
    assert np.allclose(d, d_ase[::2], atol=1e-8)


def test_pairs_unwrapped_and_triclinic():
    rng = np.random.default_rng(1)
    cell = np.array([[9.0, 0.0, 0.0], [-3.0, 8.0, 0.0], [1.0, -2.5, 7.0]])
    frac = rng.random((40, 3))
    x = torch.tensor(frac @ cell); c = torch.tensor(cell)
    i, j, s = pair_index(x, c, 12.0)
    d0 = torch.sort(pair_distances(x, c, i, j, s))[0]
    shift = torch.tensor(rng.integers(-2, 3, size=(40, 3)).astype(float)) @ c
    i2, j2, s2 = pair_index(x + shift, c, 12.0)
    d1 = torch.sort(pair_distances(x + shift, c, i2, j2, s2))[0]
    assert d0.shape == d1.shape and torch.allclose(d0, d1, atol=1e-9)
    # brute force over explicit images
    imgs = np.array([[a, b, cc] for a in range(-3, 4) for b in range(-3, 4) for cc in range(-3, 4)]) @ cell
    xa = x.numpy()
    dd = np.linalg.norm(xa[None, :, None, :] + imgs[None, None, :, :] - xa[:, None, None, :], axis=-1).ravel()
    dd = np.sort(dd[(dd > 1e-9) & (dd < 12.0)])
    assert len(dd) == 2 * len(d0) and np.allclose(dd[::2], d0.numpy(), atol=1e-8)


# ---------------------------------------------------------------- pair distribution function
def test_partial_g_matches_counting():
    atoms = quartz().repeat((2, 2, 2))
    x, cell, sp = tensors(atoms)
    pdf = PDF(SYMBOLS, r_max=10.0, dr=0.05, r_pad=1.0, sigma=0.0)
    h = pdf.histograms(x, cell, sp).numpy()
    ref = count_rdf(x, cell, sp, len(SYMBOLS), pdf.r_search, 0.05)
    # linear binning spreads each pair over two neighbouring bins: compare cumulative counts
    assert np.allclose(h.sum(-1), ref.sum(-1), rtol=0, atol=1.5 * ref.sum(-1).max() * 0.02 + 5)
    cs, cr = np.cumsum(h, -1), np.cumsum(ref, -1)
    assert np.abs(cs[..., 5:-5] - cr[..., 5:-5]).max() <= np.abs(ref).max() + 1e-9
    # first Si-O shell: 4 oxygens per Si
    si, o = SYMBOLS.index("Si"), SYMBOLS.index("O")
    n_si = (sp == si).sum().item()
    assert abs(h[si, o, : int(2.0 / 0.05)].sum() / n_si - 4.0) < 1e-9


def test_ideal_gas_is_flat():
    rng = np.random.default_rng(0)
    n, box = 3000, 30.0
    x = torch.tensor(rng.random((n, 3)) * box); cell = torch.eye(3) * box
    sp = torch.tensor(rng.integers(0, 2, size=n) * 3)          # Ca and O
    pdf = PDF(SYMBOLS, r_max=12.0, dr=0.1, r_pad=1.0, sigma=0.1, radiation="neutron")
    g, counts, vol = pdf.partial_g(x, cell, sp)
    for a, b in ((0, 0), (0, 3), (3, 3)):
        gg = g[a, b, 20:110]
        assert abs(gg.mean().item() - 1.0) < 0.01
    big_g = pdf(x, cell, sp)
    assert big_g[20:].abs().mean().item() < 0.05


def test_g_baseline_and_density():
    atoms = quartz().repeat((3, 3, 3))
    x, cell, sp = tensors(atoms)
    pdf = PDF(SYMBOLS, r_max=8.0, dr=0.02, r_pad=1.0, sigma=0.05, radiation="neutron")
    big_g = pdf(x, cell, sp)
    rho0 = len(atoms) / atoms.get_volume()
    low = pdf.r < 1.2                                            # below the first Si-O distance
    assert torch.allclose(big_g[low], -4 * math.pi * rho0 * pdf.r[low], atol=1e-6)
    m = torch.tensor([MASS[s] for s in SYMBOLS])
    assert abs(density(sp, cell, m).item() - 2.648) < 0.01


def test_rspace_and_qspace_agree_for_neutrons():
    atoms = quartz().repeat((3, 3, 3))
    rng = np.random.default_rng(3)
    atoms.positions += rng.normal(0, 0.05, atoms.positions.shape)
    x, cell, sp = tensors(atoms)
    kw = dict(r_max=10.0, dr=0.02, r_pad=6.0, sigma=0.06, radiation="neutron", qmax=22.0)
    g_r = PDF(SYMBOLS, mode="rspace", **kw)(x, cell, sp)
    g_q = PDF(SYMBOLS, mode="qspace", dq=0.01, **kw)(x, cell, sp)
    sel = slice(20, 400)                                         # 0.4 to 8 A
    assert rw(g_q[sel], g_r[sel], fit_scale=False).item() < 0.03


def test_xray_qspace_close_to_rspace_average():
    atoms = quartz().repeat((3, 3, 3))
    x, cell, sp = tensors(atoms)
    kw = dict(r_max=10.0, dr=0.02, r_pad=6.0, sigma=0.06, radiation="xray", qmax=22.0)
    g_r = PDF(SYMBOLS, mode="rspace", **kw)(x, cell, sp)
    g_q = PDF(SYMBOLS, mode="qspace", dq=0.01, **kw)(x, cell, sp)
    assert rw(g_q[60:400], g_r[60:400]).item() < 0.25            # same peaks, weights differ slightly


def test_pdf_matches_a_plain_pair_sum():
    """Each pair adds b_i b_j Gaussian(r - d) / d; the histogram route must give the same curve."""
    sigma = 0.08
    for atoms in (portlandite().repeat((3, 3, 2)), chains([5, 8], silanol_every=2, n_water=10, n_caoh=4)[0]):
        x, cell, sp = tensors(atoms)
        pdf = PDF(SYMBOLS, r_max=8.0, dr=0.02, sigma=sigma, radiation="neutron")
        r = pdf.r.numpy()
        b = np.array([B_NEUTRON[s] for s in atoms.get_chemical_symbols()])
        i, j, d = neighbor_list("ijd", atoms, 8.0 + 6 * sigma)
        w = b[i] * b[j] / (b.mean() ** 2 * len(atoms)) / d
        ref = np.zeros_like(r)
        for lo in range(0, len(d), 20000):
            gau = np.exp(-0.5 * ((r[:, None] - d[None, lo:lo + 20000]) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
            ref += gau @ w[lo:lo + 20000]
        ref -= 4 * math.pi * r * len(atoms) / atoms.get_volume()
        assert rw(pdf(x, cell, sp)[25:], torch.tensor(ref)[25:], fit_scale=False).item() < 3e-3


def test_overlapping_atoms_stay_finite():
    atoms = quartz().repeat((2, 2, 2))
    x, cell, sp = tensors(atoms)
    x = x.clone()
    x[1] = x[0]                                                  # two atoms on the same point
    x.requires_grad_(True)
    for mode in ("rspace", "qspace"):
        pdf = PDF(SYMBOLS, r_max=6.0, dr=0.05, r_pad=1.0, sigma=0.08, radiation="xray", mode=mode, qmax=20.0)
        g = pdf(x, cell, sp)
        (grad,) = torch.autograd.grad((g ** 2).mean(), x)
        assert torch.isfinite(g).all() and torch.isfinite(grad).all()
        assert g.abs().max() < 1e3


def test_pdf_matches_diffpy():
    """An independent code: PDFCalculator in r space, DebyePDFCalculator with Q-dependent X-ray weights."""
    pytest.importorskip("diffpy.srreal")
    from diffpy.srreal.pdfcalculator import DebyePDFCalculator, PDFCalculator
    from diffpy.structure import Atom, Lattice, Structure
    sigma, dr, r_max = 0.08, 0.02, 20.0
    atoms = chains([5, 8, 7, 5], al_at={(0, 2): True}, box=44.0, silanol_every=3, n_water=40, n_caoh=12)[0]
    stru = Structure(lattice=Lattice(base=np.array(atoms.cell)))
    for s, f in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions()):
        stru.append(Atom(s, f, Uisoequiv=sigma ** 2 / 2))
    x, cell, sp = tensors(atoms)

    def reference(cls, radiation, qmax, r):
        c = cls(rmin=dr / 2, rmax=r_max + dr, rstep=dr / 2)
        c.qmax = qmax
        c.scatteringfactortable = radiation
        if radiation == "neutron":
            for s in set(atoms.get_chemical_symbols()):
                c.scatteringfactortable.setCustomAs(s, s, B_NEUTRON[s])
        rr, gg = c(stru)
        return torch.tensor(np.interp(r.numpy(), rr, gg))

    sel = slice(25, 950)                                         # 0.5 to 19 A
    pdf = PDF(SYMBOLS, r_max=r_max, dr=dr, sigma=sigma, radiation="neutron")
    assert rw(pdf(x, cell, sp)[sel], reference(PDFCalculator, "neutron", 0.0, pdf.r)[sel], fit_scale=False).item() < 5e-3
    pdf = PDF(SYMBOLS, r_max=r_max, dr=dr, sigma=sigma, radiation="xray", mode="qspace", qmax=20.0, dq=0.01)
    ramp = 4 * math.pi * len(atoms) / atoms.get_volume() * pdf.r    # the Debye sum keeps the density ramp
    ref = reference(DebyePDFCalculator, "xray", 20.0, pdf.r) - ramp
    assert rw(pdf(x, cell, sp)[sel], ref[sel], fit_scale=False).item() < 5e-3


def test_pdf_instrument_terms_match_diffpy():
    """Q resolution (qdamp, qbroad), correlated motion (delta2) and a finite domain, as PDFgui fits use them.
    diffpy cuts F(Q) on its own Q grid, so the comparison is made at the cut-off it really uses."""
    pytest.importorskip("diffpy.srreal")
    from diffpy.srreal.pdfcalculator import PDFCalculator
    from diffpy.structure import Atom, Lattice, Structure
    sigma, dr, r_max = 0.08, 0.02, 20.0
    sel = slice(25, 950)                                         # 0.5 to 19 A
    for atoms, delta2 in ((chains([5, 8, 7, 5], al_at={(0, 2): True}, box=44.0, silanol_every=3, n_water=40, n_caoh=12)[0], 0.3),
                          (quartz().repeat((3, 3, 2)), 2.0)):
        stru = Structure(lattice=Lattice(base=np.array(atoms.cell)))
        for s, f in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions()):
            stru.append(Atom(s, f, Uisoequiv=sigma ** 2 / 2))
        x, cell, sp = tensors(atoms)
        plain = PDF(SYMBOLS, r_max=r_max, dr=dr, sigma=sigma, radiation="neutron")(x, cell, sp)
        for qmax, qdamp, qbroad, diameter in ((16.7, 0.044, 0.048, 40.0), (16.7, 0.044, 0.048, 15.0)):
            c = PDFCalculator(rmin=dr / 2, rmax=r_max + dr, rstep=dr / 2)
            c.qmax, c.qdamp, c.qbroad, c.delta2 = qmax, qdamp, qbroad, delta2
            c.scatteringfactortable = "neutron"
            for s in set(atoms.get_chemical_symbols()):
                c.scatteringfactortable.setCustomAs(s, s, B_NEUTRON[s])
            c.addEnvelope("sphericalshape")
            c.spdiameter = diameter
            q_used = (math.floor(qmax / c.qstep) + 0.5) * c.qstep
            pdf = PDF(SYMBOLS, r_max=r_max, dr=dr, sigma=sigma, radiation="neutron", qmax=q_used, qdamp=qdamp,
                      qbroad=qbroad, delta2=delta2, sp_diameter=diameter)
            rr, gg = c(stru)
            ref = torch.tensor(np.interp(pdf.r.numpy(), rr, gg))
            g = pdf(x, cell, sp)
            assert rw(g[sel], ref[sel], fit_scale=False).item() < 5e-3
            assert rw(g[sel], plain[sel], fit_scale=False).item() > 0.2          # the terms are not small
            if diameter < r_max:
                assert g[pdf.r > diameter].abs().max() == 0                       # nothing beyond the domain


def test_pdf_envelopes_and_width_by_hand():
    atoms = quartz().repeat((2, 2, 2))
    x, cell, sp = tensors(atoms)
    kw = dict(r_max=10.0, dr=0.02, sigma=0.08, radiation="neutron")
    plain = PDF(SYMBOLS, **kw)
    g0 = plain(x, cell, sp)
    r = plain.r
    # resolution damping and a spherical domain multiply G(r); without a termination the order does not matter
    for first in (False, True):
        g = PDF(SYMBOLS, qdamp=0.05, sp_diameter=8.0, envelope_first=first, **kw)(x, cell, sp)
        t = (r / 8.0).clamp(max=1.0)
        assert torch.allclose(g, g0 * torch.exp(-0.5 * (0.05 * r) ** 2) * (1 - 1.5 * t + 0.5 * t ** 3), atol=1e-12)
    # with a termination the two orders differ a little, and both stay close to "envelope times terminated curve"
    a = PDF(SYMBOLS, qmax=16.0, qdamp=0.05, sp_diameter=30.0, **kw)(x, cell, sp)
    b = PDF(SYMBOLS, qmax=16.0, qdamp=0.05, sp_diameter=30.0, envelope_first=True, **kw)(x, cell, sp)
    assert 1e-4 < rw(b, a, fit_scale=False).item() < 0.05
    # a width that does not depend on the distance gives the plain curve again (matrix against convolution)
    g = PDF(SYMBOLS, qbroad=1e-9, **kw)(x, cell, sp)
    assert rw(g, g0, fit_scale=False).item() < 1e-3
    # the first Si-O peak (1.61 A): delta2 makes it sharper and higher, qbroad leaves it and widens the far peaks
    k = int(round(1.61 / 0.02))
    sharp = PDF(SYMBOLS, delta2=1.5, **kw)(x, cell, sp)
    wide = PDF(SYMBOLS, qbroad=0.1, **kw)(x, cell, sp)
    assert sharp[k - 3:k + 4].max() > 1.3 * g0[k - 3:k + 4].max()
    assert abs(wide[k - 3:k + 4].max() / g0[k - 3:k + 4].max() - 1.0) < 0.03
    far = r > 7.0
    assert wide[far].std() < 0.9 * g0[far].std()
    # the number of pairs under a peak does not change with its width: r G(r) integrates to the same value
    for other in (sharp, wide):
        lo, hi = int(round(1.2 / 0.02)), int(round(2.0 / 0.02))
        base = 4 * math.pi * len(atoms) / atoms.get_volume() * r ** 2
        assert abs(((other * r + base)[lo:hi].sum() / (g0 * r + base)[lo:hi].sum()).item() - 1.0) < 2e-3
    # a pair closer than the width formula allows keeps a finite peak
    close = atoms.copy()
    close.positions[1] = close.positions[0] + [0.6, 0.0, 0.0]
    g = PDF(SYMBOLS, delta2=2.0, **kw)(*tensors(close))
    assert torch.isfinite(g).all() and g.abs().max() < 1e3


def test_pdf_gradient_matches_finite_differences():
    atoms = quartz().repeat((2, 2, 2))
    rng = np.random.default_rng(5)
    atoms.positions += rng.normal(0, 0.08, atoms.positions.shape)
    x, cell, sp = tensors(atoms)
    for extra in (dict(), dict(mode="qspace", qdamp=0.04, qbroad=0.05, delta2=1.5, sp_diameter=30.0)):
        pdf = PDF(SYMBOLS, r_max=6.0, dr=0.05, r_pad=1.0, sigma=0.08, radiation="xray", qmax=20.0, **extra)
        target = pdf(tensors(quartz().repeat((2, 2, 2)))[0], cell, sp).detach()
        x = x.detach().clone().requires_grad_(True)
        loss = ((pdf(x, cell, sp) - target) ** 2).mean()
        (grad,) = torch.autograd.grad(loss, x)
        assert grad.abs().max() > 0
        for a, k in [(0, 0), (7, 1), (30, 2), (55, 0)]:
            h = 1e-4
            xp, xm = x.detach().clone(), x.detach().clone()
            xp[a, k] += h; xm[a, k] -= h
            fd = (((pdf(xp, cell, sp) - target) ** 2).mean() - ((pdf(xm, cell, sp) - target) ** 2).mean()) / (2 * h)
            assert abs(fd.item() - grad[a, k].item()) < 2e-2 * max(abs(fd.item()), 1e-6) + 1e-9


# ---------------------------------------------------------------- connectivity
def check_against_counting(atoms, atol=2e-3, al_chain="IV"):
    x, cell, sp = tensors(atoms)
    soft = Connectivity(SYMBOLS, al_chain=al_chain)(x, cell, sp)
    hard = count_connectivity(x.numpy(), cell.numpy(), sp.numpy(), SYMBOLS, al_chain=al_chain)
    for key in ("q", "q_al", "al_cn", "sioh_si", "caoh_ca", "aloh_al", "h2o_si", "per_si_links"):
        assert np.allclose(np.asarray(soft[key].detach()), hard[key], atol=atol, rtol=2e-3), key
    return soft, hard


def test_quartz_is_q4():
    soft, hard = check_against_counting(quartz().repeat((2, 2, 2)))
    assert abs(soft["q"][4].item() - 1.0) < 1e-3 and abs(soft["cn_si"].item() - 4.0) < 1e-2
    assert hard["q"][4] == 1.0


def test_portlandite_hydroxide():
    soft, hard = check_against_counting(portlandite().repeat((3, 3, 2)))
    assert hard["caoh_ca"] == 2.0 and abs(soft["caoh_ca"].item() - 2.0) < 5e-3
    assert abs(soft["cn_ca"].item() - 6.0) < 0.05 and hard["h_unbonded"] == 0


def test_corundum_is_six_coordinated():
    soft, hard = check_against_counting(corundum())
    assert hard["al_cn"][2] == 1.0 and abs(soft["al_cn"][2].item() - 1.0) < 1e-3


def test_chains_q_species_and_chain_length():
    lengths = [1, 2, 2, 5, 5, 8, 11, 3]
    atoms, truth = chains(lengths, silanol_every=3, n_water=12, n_caoh=4)
    soft, hard = check_against_counting(atoms)
    assert np.allclose(hard["q"], truth["q"]) and abs(hard["mcl_chains"] - truth["mcl_chains"]) < 1e-12
    assert np.allclose(soft["q"].numpy(), truth["q"], atol=2e-3)
    assert abs(hard["sioh_si"] - truth["sioh_si"]) < 1e-12 and abs(hard["h2o_si"] - truth["h2o_si"]) < 1e-12
    assert hard["caoh_ca"] == truth["caoh_ca"]
    # without monomers the Q formula gives the chain length exactly
    atoms2, truth2 = chains([2, 5, 5, 8])
    soft2, hard2 = check_against_counting(atoms2)
    assert abs(hard2["mcl_from_q"] - truth2["mcl_chains"]) < 1e-9
    assert abs(soft2["mcl"].item() - truth2["mcl_chains"]) < 0.02


def test_chains_with_aluminium():
    atoms, truth = chains([5, 8, 5], al_at={(0, 2): True, (1, 4): True})
    soft, hard = check_against_counting(atoms)
    assert np.allclose(hard["q_al"], truth["q_al"]) and np.allclose(soft["q_al"].numpy(), truth["q_al"], atol=2e-3)
    assert hard["al_cn"][0] == 1.0 and abs(hard["mcl_chains"] - 6.0) < 1e-12
    assert abs(hard["mcl_from_q"] - 6.0) < 1e-9          # Richardson's formula recovers Al-containing chains


def test_five_and_six_coordinated_aluminium_in_chains():
    # chain 0: Al(IV) at site 2; chain 1: Al(VI) at site 4; chain 2: Al(V) at site 3; chain 3: no Al
    atoms, truth = chains([5, 8, 7, 5], al_at={(0, 2): True, (1, 4): True, (2, 3): True}, al_extra={(1, 4): 2, (2, 3): 1})
    for name, want in (("all", truth), ("IV", truth["iv"])):
        soft, hard = check_against_counting(atoms, al_chain=name)
        assert np.allclose(hard["q"], want["q"]) and np.allclose(hard["q_al"], want["q_al"]), name
        assert np.allclose(soft["q_al"].numpy(), want["q_al"], atol=2e-3), name
        assert list(hard["chain_sizes"]) == want["chain_sizes"], name
        assert abs(hard["mcl_from_q"] - want["mcl_chains"]) < 1e-9, name       # Richardson's formula, both readings
        assert abs(soft["mcl"].item() - want["mcl_chains"]) < 0.02, name
        assert np.allclose(hard["al_cn"], [1 / 3, 1 / 3, 1 / 3])
        assert abs(hard["aloh_al"] - 1.0) < 1e-12                               # three hydroxyls on three Al
    # every bridging Al is a member: chains keep their full length; only Al(IV): the other two cut their chains
    assert truth["chain_sizes"] == [8, 7, 5, 5] and truth["iv"]["chain_sizes"] == [5, 5, 4, 3, 3, 3]
    x, cell, sp = tensors(atoms)
    links = count_connectivity(x.numpy(), cell.numpy(), sp.numpy(), SYMBOLS)["per_si_links"]
    assert links[:, 1].sum() == 2 and links[:, 2].sum() == 4                    # Si-O-Al(IV) and Si-O-Al(V, VI) bridges
    custom = count_connectivity(x.numpy(), cell.numpy(), sp.numpy(), SYMBOLS, al_chain=(1, 1, 1, 0, 0))
    assert list(custom["chain_sizes"]) == [7, 5, 5, 4, 3]                       # Al(IV) and Al(V) as members


def test_hydrogen_belongs_to_its_nearest_oxygen():
    from ase import Atoms
    # two water molecules; one H of the first lies 1.15 A from the O of the second (a raw, unrelaxed contact)
    o1, o2 = np.array([10.0, 10.0, 10.0]), np.array([12.1, 10.0, 10.0])
    pos = [o1, o1 + [0.95, 0.0, 0.0], o1 + [-0.24, 0.93, 0.0], o2, o2 + [0.60, 0.76, 0.0], o2 + [0.60, -0.76, 0.0]]
    atoms = Atoms("OHHOHH", positions=pos, cell=[25.0] * 3, pbc=True)
    x, cell, sp = tensors(atoms)
    hard = count_connectivity(x.numpy(), cell.numpy(), sp.numpy(), SYMBOLS)
    assert list(hard["o_h_hist"][:4]) == [0, 0, 2, 0] and hard["h_multi"] == 1 and hard["h_unbonded"] == 0


def test_isolated_aluminate_is_not_a_chain():
    from ase import Atoms
    atoms, truth = chains([4, 6])
    al = np.array([40.0, 40.0, 20.0])
    tet = 1.75 / np.sqrt(3.0) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    atoms += Atoms("AlO4H4", positions=[al] + list(al + tet) + list(al + tet * (1 + 0.97 / 1.75)), cell=atoms.cell, pbc=True)
    for name in ("IV", "all"):
        soft, hard = check_against_counting(atoms, al_chain=name)
        assert list(hard["chain_sizes"]) == [6, 4] and hard["al_cn"][0] == 1.0 and abs(hard["aloh_al"] - 4.0) < 1e-12
        assert np.allclose(hard["q"], truth["q"])


def test_cell_conversion_for_lammps_keeps_all_distances():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "lmp_eval.py")
    spec = importlib.util.spec_from_file_location("lmp_eval", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rng = np.random.default_rng(11)
    for trial in range(6):
        h = rng.normal(0, 1, (3, 3)) * 2.0 + np.eye(3) * 9.0
        if trial % 2:
            h[2] = -h[2]                                                        # left-handed cell
        r = rng.random((30, 3)) @ h + rng.integers(-2, 3, (30, 3)) @ h          # unwrapped positions
        L, rl, R = mod.to_lammps(h, r)
        assert abs(L[0, 1]) + abs(L[0, 2]) + abs(L[1, 2]) < 1e-12 and np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert abs(L[1, 0]) <= 0.5 * L[0, 0] + 1e-9 and abs(L[2, 0]) <= 0.5 * L[0, 0] + 1e-9 and abs(L[2, 1]) <= 0.5 * L[1, 1] + 1e-9
        a, b = (torch.tensor(v) for v in (r, h)); c, e = (torch.tensor(v) for v in (rl, L))
        i, j, s = pair_index(a, b, 6.0); i2, j2, s2 = pair_index(c, e, 6.0)
        d1 = torch.sort(pair_distances(a, b, i, j, s))[0]; d2 = torch.sort(pair_distances(c, e, i2, j2, s2))[0]
        assert d1.shape == d2.shape and torch.allclose(d1, d2, atol=1e-8)


def test_connectivity_gradient_matches_finite_differences():
    atoms, _ = chains([3, 4])
    rng = np.random.default_rng(2)
    atoms.positions += rng.normal(0, 0.12, atoms.positions.shape)
    x, cell, sp = tensors(atoms)
    conn = Connectivity(SYMBOLS, w={"SiO": 0.25}, tau=0.4)       # deliberately soft so that gradients are large
    target = torch.tensor([0.0, 0.2, 0.8, 0.0, 0.0])
    f = lambda xx: ((conn(xx, cell, sp)["q"] - target) ** 2).sum()
    x = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(f(x), x)
    assert grad.abs().max() > 1e-6
    big = torch.nonzero(grad.abs() > 0.3 * grad.abs().max())[:6]
    for a, k in big.tolist():
        h = 1e-5
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[a, k] += h; xm[a, k] -= h
        fd = (f(xp) - f(xm)) / (2 * h)
        assert abs(fd.item() - grad[a, k].item()) < 1e-4 * abs(fd.item()) + 1e-9
