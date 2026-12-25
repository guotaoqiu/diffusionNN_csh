"""Noise on a part of a structure: the rule that finds the main layers, the noise levels per atom in the forward
process, the network and the sampler, and the training tool with --keep-layer."""
import csv
import os

import numpy as np
import pytest
import torch

pytest.importorskip("e3nn")
from e3nn import o3

import mineral_cifs as C
from builders import portlandite, quartz
from cshdiff.denoiser import Denoiser, denoising_loss
from cshdiff.diffusion import add_noise, atom_sigma, random_sigma, sample
from cshdiff.heavy import HEAVY, heavy_item
from cshdiff.minerals import build
from cshdiff.parts import layer_parts
from test_train_tool import run_tool

torch.set_default_dtype(torch.float64)


def item(atoms):
    return heavy_item(atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.cell), dtype=torch.float64)


def mineral(text, seed=0):
    res = build(text, seed=seed)
    return torch.tensor([HEAVY.index(s) for s in res["symbols"]]), torch.tensor(res["pos"]), torch.tensor(res["cell"])


def test_main_layers_of_tobermorite_and_of_other_structures():
    sp, x, cell = mineral(C.TOBERMORITE_14)
    p = layer_parts(sp, x, cell)
    keep = p["keep"]
    # two of three tetrahedra are paired, each with one partner, and there are as many layer Ca as paired tetrahedra
    assert p["n_t"] == int((sp == 1).sum()) and 3 * p["n_paired"] == 2 * p["n_t"] and p["n_partner"] == p["n_paired"]
    assert p["n_layer_ca"] == p["n_paired"] and p["n_ca"] > p["n_layer_ca"]            # this mineral has Ca between the layers
    assert int(keep.sum()) == p["n_paired"] + p["n_layer_ca"] + p["n_layer_o"] and 0.5 < float(keep.double().mean()) < 0.75
    # a bridging tetrahedron has no sheet O, a paired one two; a layer Ca has six sheet O, a Ca between the layers none
    assert p["hist_t"].tolist() == [p["n_t"] - p["n_paired"], 0, p["n_paired"], 0, 0]
    assert p["hist_ca"].tolist() == [p["n_ca"] - p["n_layer_ca"], 0, 0, 0, 0, 0, p["n_layer_ca"], 0, 0]
    # every kept O has a kept Si within the bond length, no other O has one
    d = x[:, None, :] - x[None, :, :]
    f = d @ torch.linalg.inv(cell)
    dist = ((f - torch.round(f)) @ cell).norm(dim=2)
    near = (dist[:, (sp == 1) & keep] < 2.15).any(dim=1)
    assert (near[sp == 3] == keep[sp == 3]).all()
    # the rule reads bonds only: the same atoms in another order, moved and turned, give the same answer
    rot, perm = o3.rand_matrix(), torch.randperm(len(sp))
    q = layer_parts(sp[perm], ((x + torch.tensor([1.3, -0.4, 2.2])) @ rot.T)[perm], cell @ rot.T)
    assert (q["keep"] == keep[perm]).all()
    # small displacements do not change it
    g = torch.Generator().manual_seed(0)
    assert (layer_parts(sp, x + 0.03 * torch.randn(x.shape, generator=g), cell)["keep"] == keep).all()
    # a rule that asks for more sheet O than a layer Ca has finds nothing
    assert int(layer_parts(sp, x, cell, rule=(2, 2, 7))["keep"].sum()) == 0
    # the stricter rule, two sheet O for a paired tetrahedron, finds the same layers in this mineral
    assert (layer_parts(sp, x, cell, rule=(2, 2, 4))["keep"] == keep).all()
    # other structures have no such layer
    for other in (tuple(item(portlandite().repeat((3, 3, 2)))[k] for k in ("species", "x", "cell")),
                  tuple(item(quartz().repeat((2, 2, 2)))[k] for k in ("species", "x", "cell"))):
        none = layer_parts(*other)
        assert int(none["keep"].sum()) == 0 and none["n_paired"] == 0 and none["n_layer_ca"] == 0
    # jennite: nothing with the stricter rule; with the default every tetrahedron has one sheet O and counts as paired,
    # which the counts show: no paired tetrahedron with exactly one partner, fewer layer Ca than paired tetrahedra
    jen = mineral(C.JENNITE)
    none = layer_parts(*jen, rule=(2, 2, 4))
    assert int(none["keep"].sum()) == 0 and none["n_paired"] == 0 and none["n_layer_ca"] == 0
    j = layer_parts(*jen)
    assert j["n_paired"] == j["n_t"] and j["hist_t"].tolist() == [0, j["n_t"], 0, 0, 0]
    assert j["n_partner"] == 0 and 0 < j["n_layer_ca"] < j["n_paired"]


def test_noise_levels_per_atom():
    g = torch.Generator().manual_seed(0)
    q = item(quartz().repeat((2, 2, 2)))
    sp, x0, cell = q["species"], q["x"], q["cell"]
    keep = torch.arange(len(sp)) % 3 != 2                                        # two of three atoms are kept
    assert atom_sigma(1.5, keep, 0.1).tolist() == [0.1 if k else 1.5 for k in keep.tolist()]
    assert atom_sigma(0.05, keep, 0.1).unique().tolist() == [0.05]
    # forward process: the kept atoms move by keep_sigma, the others by sigma, and every target belongs to its own level
    xt, eps = add_noise(x0, cell, 0.4, torch.Generator().manual_seed(7), keep=keep, keep_sigma=0.1)
    f = (xt - x0) @ torch.linalg.inv(cell)
    moved = (f - torch.round(f)) @ cell
    plain = torch.randn(x0.shape, generator=torch.Generator().manual_seed(7))    # the same random numbers as without keep
    assert torch.allclose(moved[keep], 0.1 * plain[keep], atol=1e-9) and torch.allclose(moved[~keep], 0.4 * plain[~keep], atol=1e-9)
    assert torch.allclose(eps[keep], plain[keep], atol=1e-6) and torch.allclose(eps[~keep], plain[~keep], atol=1e-3)
    # at or below keep_sigma nothing differs from the ordinary process
    for a, b in zip(add_noise(x0, cell, 0.08, torch.Generator().manual_seed(7), keep=keep, keep_sigma=0.1),
                    add_noise(x0, cell, 0.08, torch.Generator().manual_seed(7))):
        assert torch.equal(a, b)
    # the network: one level for all atoms given per atom is the ordinary call; other levels on some atoms change the answer
    torch.manual_seed(0)
    model = Denoiser(hidden="16x0e + 8x1o + 4x2e", n_blocks=2, r_cut=4.0)
    for p in list(model.norm.parameters()) + [r for b in model.blocks for r in b.norm.parameters()]:
        torch.nn.init.normal_(p, std=0.3)
    x = x0 + 0.3 * torch.randn(x0.shape, generator=g)
    eps0, logits0 = model(sp, x, cell, 0.7, cond=q["cond"])
    eps1, logits1 = model(sp, x, cell, 0.7, cond=q["cond"], sigma_atom=torch.full((len(sp),), 0.7))
    assert torch.allclose(eps0, eps1, atol=1e-10) and torch.allclose(logits0, logits1, atol=1e-10)
    own = atom_sigma(0.7, keep, 0.1)
    eps2, logits2 = model(sp, x, cell, 0.7, cond=q["cond"], sigma_atom=own)
    assert (eps2 - eps0).abs().max() > 1e-4
    perm = torch.randperm(len(sp), generator=g)
    rot = -o3.rand_matrix()
    eps3, logits3 = model(sp[perm], (x @ rot.T)[perm], cell @ rot.T, 0.7, cond=q["cond"], sigma_atom=own[perm])
    assert torch.allclose(eps3, (eps2 @ rot.T)[perm], atol=1e-8) and torch.allclose(logits3, logits2[perm], atol=1e-8)
    # two structures in one call, each atom with its level, give what they give alone
    p2 = item(portlandite().repeat((3, 3, 2)))
    x2 = p2["x"] + 0.2 * torch.randn(p2["x"].shape, generator=g)
    own2 = torch.full((len(x2),), 0.2)
    both, _ = model(torch.cat([sp, p2["species"]]), torch.cat([x, x2]), torch.stack([cell, p2["cell"]]), torch.tensor([0.7, 0.2]),
                    cond=torch.stack([q["cond"], p2["cond"]]), sigma_atom=torch.cat([own, own2]),
                    batch=torch.cat([torch.zeros(len(sp), dtype=torch.long), torch.ones(len(x2), dtype=torch.long)]))
    assert torch.allclose(both[:len(sp)], eps2, atol=1e-8)
    assert torch.allclose(both[len(sp):], model(p2["species"], x2, p2["cell"], 0.2, cond=p2["cond"])[0], atol=1e-8)
    # the loss: with nothing kept it is the ordinary loss; its parts are the means over the two kinds of atoms
    none = dict(q, keep=torch.zeros(len(sp), dtype=torch.bool))
    l0, parts0 = denoising_loss(model, [q, q], [0.05, 1.2], generator=torch.Generator().manual_seed(3))
    l1, parts1 = denoising_loss(model, [none, none], [0.05, 1.2], generator=torch.Generator().manual_seed(3), keep_sigma=0.1)
    assert torch.allclose(l0, l1, atol=1e-9) and parts1["n_kept"] == 0 and parts1["eps_kept"] != parts1["eps_kept"]
    assert abs(parts1["eps_free"] - parts0["eps"]) < 1e-9
    some = dict(q, keep=keep)
    _, parts2 = denoising_loss(model, [some, some], [0.05, 1.2], generator=torch.Generator().manual_seed(3), keep_sigma=0.1)
    n_k, n_f = parts2["n_kept"], parts2["n_free"]
    assert n_k == 2 * int(keep.sum()) and n_f == 2 * int((~keep).sum())
    assert abs((n_k * parts2["eps_kept"] + n_f * parts2["eps_free"]) / (n_k + n_f) - parts2["eps"]) < 1e-9


def test_kept_atoms_stay_and_the_others_are_put_back():
    """A small model is trained on quartz with noise on a part: all Si and half of the O never get more than 0.1 A,
    the other O any level. It then puts these O back from 1.5 A of noise and from uniform positions."""
    torch.manual_seed(2)
    g = torch.Generator().manual_seed(2)
    q = item(quartz().repeat((2, 2, 2)))
    sp, cell = q["species"], q["cell"]
    is_o = sp == 3
    keep = ~is_o
    keep[torch.nonzero(is_o)[::2, 0]] = True
    q = dict(q, keep=keep)
    model = Denoiser(hidden="16x0e + 8x1o + 4x2e", n_blocks=2, r_cut=4.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first, last = [], []
    for step in range(300):
        loss, parts = denoising_loss(model, [q, q], random_sigma(2, 0.03, 4.0, generator=g), generator=g, keep_sigma=0.1)
        opt.zero_grad(); loss.backward(); opt.step()
        (first if step < 10 else last).append(parts["eps_free"])
    assert np.mean(last[-30:]) < 0.6 * np.mean(first)

    def off(x, part):                                             # distance of every atom of the part from the nearest site of the part
        d = x[part][:, None, :] - q["x"][part][None, :, :]
        f = d @ torch.linalg.inv(cell)
        return ((f - torch.round(f)) @ cell).norm(dim=2).min(dim=1).values

    model.eval()
    seen = []
    out, _ = sample(model, sp, cell, cond=q["cond"], n_steps=60, x_init=q["x"], sigma_start=1.5, keep=keep, keep_sigma=0.1,
                    generator=torch.Generator().manual_seed(5), callback=lambda k, s, x: seen.append((s, x.clone())))
    above = [x for s, x in seen if s >= 0.1]
    assert len(above) > 5 and all(torch.allclose(x[keep], above[0][keep], atol=1e-9) for x in above)   # the kept atoms do not move
    assert (above[-1][~keep] - above[0][~keep]).abs().max() > 0.1                                      # the others do
    assert 0.03 < off(above[0], keep).mean() < 0.3 < 1.0 < off(above[0], ~keep).mean()                 # the starts: 0.1 A and 1.5 A of noise
    assert off(out, keep).mean() < 0.2 and off(out, ~keep).mean() < 0.6 * off(above[0], ~keep).mean()
    # from uniform positions for the other atoms: x_init without a start level
    seen.clear()
    out2, _ = sample(model, sp, cell, cond=q["cond"], n_steps=60, x_init=q["x"], keep=keep, keep_sigma=0.1,
                     generator=torch.Generator().manual_seed(6), callback=lambda k, s, x: seen.append((s, x.clone())))
    assert abs(seen[0][0] - float(torch.exp(torch.linspace(np.log(8.0), np.log(0.03), 61))[1])) < 1e-9   # the whole schedule was run
    assert off(out2, keep).mean() < 0.2 and off(out2, ~keep).mean() < 1.0                            # 1.8 A for random positions
    with pytest.raises(ValueError):
        sample(model, sp, cell, cond=q["cond"], n_steps=10, x_init=q["x"])


def write_tobermorite(folder, n):
    """n cells of tobermorite 14 A (heavy atoms; another choice of the half-occupied sites and small displacements in each)."""
    rng = np.random.default_rng(0)
    for k in range(n):
        res = build(C.TOBERMORITE_14, seed=k)
        sym, cell = np.array(res["symbols"]), np.array(res["cell"])
        pos = np.array(res["pos"]) + rng.normal(0, 0.02, (len(sym), 3))
        with open(os.path.join(folder, "t%02d.vasp" % k), "w") as f:
            f.write("tobermorite %d\n1.0\n" % k + "".join("%.8f %.8f %.8f\n" % tuple(v) for v in cell))
            f.write("Ca Si O\n%d %d %d\nCartesian\n" % tuple((sym == e).sum() for e in ("Ca", "Si", "O")))
            for e in ("Ca", "Si", "O"):
                f.write("".join("%.8f %.8f %.8f\n" % tuple(v) for v in pos[sym == e]))


def test_the_tool_with_noise_on_a_part(tmp_path, monkeypatch, capsys):
    write_tobermorite(str(tmp_path), 6)
    data = ["--poscar", str(tmp_path / "t*.vasp")]
    run = str(tmp_path / "run")
    # what the rule finds, and nothing else
    run_tool(monkeypatch, data + ["--out", str(tmp_path / "stats"), "--layer-stats"])
    said = capsys.readouterr().out
    assert "main layers in the 6 structures of the set" in said and "as many layer Ca as paired tetrahedra in 6 structures" in said
    assert "every paired tetrahedron with one paired partner in 6" in said and "not both checks" not in said
    assert not os.path.exists(str(tmp_path / "stats" / "model.pt"))
    # a short training with noise on a part, stopped and continued; the model file remembers the level of the layers
    common = data + ["--hidden", "8x0e+4x1o", "--blocks", "1", "--batch", "2", "--eval-every", "2", "--eval-n", "1", "--seed", "3",
                     "--steps", "4", "--out", run]
    run_tool(monkeypatch, common + ["--keep-layer", "--keep-sigma", "0.12", "--job-steps", "2"])
    said = capsys.readouterr().out
    assert "noise on a part: the atoms of the main layers never get more than 0.12 A" in said and "main layers in the 6 structures" in said
    saved = torch.load(os.path.join(run, "model.pt"), map_location="cpu")
    assert saved["keep_sigma"] == 0.12 and list(saved["layer_rule"]) == [2, 1, 4]
    run_tool(monkeypatch, common + ["--resume", "--sample", "1", "--guide", "1", "--sample-steps", "6", "--start-sigma", "0.5", "8"])
    said = capsys.readouterr().out
    assert "never get more than 0.12 A" in said and "all 4 steps done" in said
    rows = list(csv.reader(open(os.path.join(run, "train_log.csv"))))
    assert rows[0][-10:] == ["val_%s_%g" % (part, s) for part in ("free", "kept") for s in (0.05, 0.15, 0.5, 1.5, 5.0)]
    assert [r[0] for r in rows[1:]] == ["2", "4"] and all(len(r) == len(rows[0]) and 0 < float(v) < 5 for r in rows[1:] for v in r[-10:])
    assert abs(float(rows[2][-10]) - float(rows[2][4])) < 0.5 and float(rows[2][-2]) < 2.0     # one level for all atoms at 0.05 A
    table = list(csv.DictReader(open(os.path.join(run, "samples.csv"))))
    kinds = [r["kind"] for r in table]
    assert kinds == ["held out", "rattled", "generated", "guided", "noised 0.5", "from 0.5", "guided from 0.5", "noised 8", "from 8",
                     "guided from 8"]
    by = {r["kind"]: r for r in table}
    # the noised starts: the layer atoms moved by 0.12 A at most, so the distance of all atoms is far below that of the others
    assert 0.3 < float(by["noised 0.5"]["dist_free"]) < 0.6 and float(by["noised 0.5"]["dist"]) < 0.8 * float(by["noised 0.5"]["dist_free"])
    assert float(by["noised 8"]["dist_free"]) > 1.0 and "the layer atoms by 0.120 A" in by["noised 8"]["note"]
    for kind in ("generated", "guided", "from 0.5", "guided from 0.5", "from 8", "guided from 8"):
        assert float(by[kind]["dist_free"]) > 0 and "outside the layers" in by[kind]["note"]
    assert "the other atoms start from uniform positions" in said and "Q as held out in" in said
    for name in ("gen_00", "gui_00", "from0.5_00", "gfrom0.5_00", "from8_00", "gfrom8_00", "ref_00"):
        assert os.path.exists(os.path.join(run, "samples", name + ".vasp"))
    # the model is used the way it was trained, also on structures given as files, without the option
    out = str(tmp_path / "restored")
    run_tool(monkeypatch, ["--out", out, "--load", os.path.join(run, "model.pt"), "--restore", str(tmp_path / "t00.vasp"),
                           "--start-sigma", "1", "--sample-steps", "6"])
    said = capsys.readouterr().out
    assert "never get more than 0.12 A" in said and "main layers in the 1 structures of the structures given with --restore" in said
    table = list(csv.DictReader(open(os.path.join(out, "samples.csv"))))
    assert [r["kind"] for r in table] == ["reference", "rattled", "noised 1", "from 1"] and float(table[2]["dist_free"]) > 0.3
    # a level outside the range of the noise is refused
    run_tool(monkeypatch, common + ["--keep-layer", "--keep-sigma", "0.01"], expect=1)
    assert "--keep-sigma must lie between" in capsys.readouterr().out
