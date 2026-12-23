"""The scripts in mace/ as far as they run without MACE: the converter of DFT frames, the comparison of a model
with its labels, the MD driver with its Lennard-Jones stand-in, and the command lines of the training scripts."""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

MACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mace")


def load(name):
    spec = importlib.util.spec_from_file_location("mace_scripts_" + name, os.path.join(MACE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_system(folder, symbols, n_frames, rng, virial=True):
    """A DeePMD npy system with random numbers; returns them."""
    names = list(dict.fromkeys(symbols))
    os.makedirs(os.path.join(folder, "set.000"))
    with open(os.path.join(folder, "type.raw"), "w") as f:
        f.write("\n".join(str(names.index(s)) for s in symbols) + "\n")
    with open(os.path.join(folder, "type_map.raw"), "w") as f:
        f.write("\n".join(names) + "\n")
    n = len(symbols)
    d = dict(box=np.array([np.diag([8.0, 9.0, 10.0]) + 0.2 * rng.normal(size=(3, 3)) for _ in range(n_frames)]),
             coord=rng.uniform(0, 8, (n_frames, n, 3)), energy=rng.normal(-5.0 * n, 1.0, n_frames), force=rng.normal(0, 0.5, (n_frames, n, 3)))
    if virial:
        v = rng.normal(0, 1.0, (n_frames, 3, 3))
        d["virial"] = 0.5 * (v + v.transpose(0, 2, 1))
    for key, value in d.items():
        np.save(os.path.join(folder, "set.000", key + ".npy"), value.reshape(n_frames, -1) if key != "energy" else value)
    return d


def test_deepmd_systems_become_training_files(tmp_path, capsys):
    from ase.io import read
    mod = load("make_extxyz")
    rng = np.random.default_rng(0)
    root = str(tmp_path / "set")
    made = {}
    for k in range(10):
        symbols = ["Ca"] * (2 + k % 3) + ["Si"] * 2 + ["O"] * 8 + ["H"] * (2 + k % 2)
        made["training/s%02d" % k] = (symbols, write_system(os.path.join(root, "training", "s%02d" % k), symbols, 3 + k % 2, rng, virial=k != 4))
    out = str(tmp_path / "data")
    assert mod.main(["--out", out, "--deepmd", root]) == 0
    said = capsys.readouterr().out
    assert "10 groups, 35 frames" in said and "elements: H O Si Ca" in said and '"[1, 8, 14, 20]"' in said
    parts = {name: read(os.path.join(out, name + ".xyz"), index=":") for name in ("train", "valid", "test")}
    assert sum(len(v) for v in parts.values()) == 35
    where = {}
    for name, frames in parts.items():
        for at in frames:
            symbols, d = made[at.info["source"]]
            k = int(at.info["frame"])
            where.setdefault(at.info["source"], set()).add(name)
            assert at.get_chemical_symbols() == symbols and bool(at.pbc.all())
            assert np.allclose(at.get_positions(), d["coord"][k], atol=1e-7) and np.allclose(np.array(at.get_cell()), d["box"][k], atol=1e-7)
            assert abs(at.info["REF_energy"] - d["energy"][k]) < 1e-7 and np.allclose(at.arrays["REF_forces"], d["force"][k], atol=1e-7)
            if "virial" in d:                                           # stress = -virial / volume, the sign of ASE
                assert np.allclose(at.info["REF_stress"], -d["virial"][k] / abs(np.linalg.det(d["box"][k])), atol=1e-9)
            else:
                assert "REF_stress" not in at.info
            assert at.calc is None                                      # nothing under the names that ASE keeps for itself
    assert all(len(v) == 1 for v in where.values())                     # a group is never in two files
    assert sorted(len({at.info["source"] for at in parts[name]}) for name in parts) == [1, 1, 8]
    rows = list(csv.DictReader(open(os.path.join(out, "summary.csv"))))
    assert len(rows) == 10 and sum(int(r["frames"]) for r in rows) == 35 and {r["part"] for r in rows} == {"train", "valid", "test"}
    assert [r["frames_with_stress"] for r in rows if r["group"] == "training/s04"] == ["0"]
    # other ways to split; every second frame; frames with a large force left out
    assert mod.main(["--out", out, "--deepmd", root, "--split", "block", "--valid-fraction", "0.25", "--test-fraction", "0.25"]) == 0
    for name, last in (("test", True), ("train", False)):
        for at in read(os.path.join(out, name + ".xyz"), index=":"):
            n = len(made[at.info["source"]][1]["energy"])
            assert (int(at.info["frame"]) == n - 1) == last
    assert mod.main(["--out", out, "--deepmd", root, "--split", "frame", "--stride", "2", "--valid-fraction", "0.2", "--test-fraction", "0"]) == 0
    assert not os.path.exists(os.path.join(out, "test.xyz"))            # the file of the call before is gone
    kept = read(os.path.join(out, "train.xyz"), index=":") + read(os.path.join(out, "valid.xyz"), index=":")
    assert len(kept) == 20 and all(int(at.info["frame"]) % 2 == 0 for at in kept)
    capsys.readouterr()
    assert mod.main(["--out", out, "--deepmd", root, "--max-force", "1.0"]) == 1 and "no frame is left" in capsys.readouterr().out
    two = str(tmp_path / "two")
    for k in range(2):
        write_system(os.path.join(two, "s%d" % k), ["Si", "O", "O"], 4, rng)
    assert mod.main(["--out", out, "--deepmd", two]) == 1 and "--split block" in capsys.readouterr().out


def test_the_stress_keeps_the_sign_of_ase(tmp_path):
    """Frames with results of an ASE calculator: the stress goes through as it is, it is the strain derivative of the
    energy per volume, and the same frames written as a DeePMD system with virial = -stress x volume give the same file."""
    from ase.build import bulk
    from ase.calculators.lj import LennardJones
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    mod = load("make_extxyz")
    calc = LennardJones(sigma=3.4, epsilon=0.0104, rc=8.5, smooth=True)
    frames = []
    for k in range(4):
        at = bulk("Ar", "fcc", a=4.9 + 0.1 * k, cubic=True).repeat((2, 2, 2))      # below 5.28 A the crystal is squeezed
        at.rattle(0.05, seed=k)
        at.calc = calc
        e, f, s = at.get_potential_energy(), at.get_forces(), at.get_stress()
        at.calc = SinglePointCalculator(at, energy=e, forces=f, stress=s)           # every frame keeps its own numbers, as a file reader gives them
        frames.append(at)
    write(str(tmp_path / "run.extxyz"), frames)
    out = str(tmp_path / "a")
    assert mod.main(["--out", out, "--ase", str(tmp_path / "run.extxyz"), "--split", "block", "--valid-fraction", "0.25", "--test-fraction", "0.25"]) == 0
    got = sorted(sum((read(os.path.join(out, n + ".xyz"), index=":") for n in ("train", "valid", "test")), []), key=lambda a: a.info["frame"])
    assert [a.info["frame"] for a in got] == [0, 1, 2, 3] and len(read(os.path.join(out, "test.xyz"), index=":")) == 1
    for at, ref in zip(got, frames):
        s = ref.get_stress(voigt=False)
        assert abs(at.info["REF_energy"] - ref.get_potential_energy()) < 1e-8 and np.allclose(at.arrays["REF_forces"], ref.get_forces(), atol=1e-8)
        assert np.allclose(at.info["REF_stress"], s, atol=1e-10) and np.trace(s) < 0          # compressed: negative with tension positive
    at = frames[0]
    d, vol, e = 1e-4, frames[0].get_volume(), []
    for sign in (+1, -1):
        b = at.copy()
        eps = np.eye(3); eps[0, 0] += sign * d
        b.set_cell(np.array(at.get_cell()) @ eps, scale_atoms=True)
        b.calc = calc
        e.append(b.get_potential_energy())
    assert abs((e[0] - e[1]) / (2 * d * vol) - got[0].info["REF_stress"][0, 0]) < 1e-6
    folder = str(tmp_path / "npy" / "ar")
    os.makedirs(os.path.join(folder, "set.000"))
    open(os.path.join(folder, "type.raw"), "w").write("\n".join("0" for _ in at) + "\n")
    open(os.path.join(folder, "type_map.raw"), "w").write("Ar\n")
    np.save(os.path.join(folder, "set.000", "coord.npy"), np.array([f.get_positions().reshape(-1) for f in frames]))
    np.save(os.path.join(folder, "set.000", "box.npy"), np.array([np.array(f.get_cell()).reshape(-1) for f in frames]))
    np.save(os.path.join(folder, "set.000", "energy.npy"), np.array([f.get_potential_energy() for f in frames]))
    np.save(os.path.join(folder, "set.000", "force.npy"), np.array([f.get_forces().reshape(-1) for f in frames]))
    np.save(os.path.join(folder, "set.000", "virial.npy"), np.array([(-f.get_stress(voigt=False) * f.get_volume()).reshape(-1) for f in frames]))
    out2 = str(tmp_path / "b")
    assert mod.main(["--out", out2, "--deepmd", str(tmp_path / "npy"), "--split", "frame", "--valid-fraction", "0", "--test-fraction", "0"]) == 0
    for at, ref in zip(read(os.path.join(out2, "train.xyz"), index=":"), got):
        assert np.allclose(at.info["REF_stress"], ref.info["REF_stress"], atol=1e-10) and abs(at.info["REF_energy"] - ref.info["REF_energy"]) < 1e-8


def test_errors_of_a_model_against_its_labels(tmp_path, capsys):
    from ase import Atoms
    from ase.io import write
    mod = load("compare_extxyz")
    rng = np.random.default_rng(1)
    frames = []
    for k in range(6):
        symbols = ["Si"] * (1 + k % 3) + ["O"] * (2 + k)
        at = Atoms(symbols, positions=rng.uniform(0, 6, (len(symbols), 3)), cell=np.diag([6.0, 7.0, 8.0]), pbc=True)
        e, f = float(rng.normal(-20, 1)), rng.normal(0, 1.0, (len(symbols), 3))
        s = rng.normal(0, 0.01, (3, 3)); s = 0.5 * (s + s.T)
        at.info.update(REF_energy=e, REF_stress=s, source="a" if k < 4 else "b",
                       MACE_energy=e + 0.5 * symbols.count("O") - 0.2 * symbols.count("Si"))       # one constant per element
        at.arrays["REF_forces"], at.arrays["MACE_forces"] = f, f + 0.01
        voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        at.info["MACE_stress"] = s + 0.001 * np.eye(3) if k % 2 else voigt + np.array([0.001] * 3 + [0.0] * 3)      # as 3 x 3 and as six numbers
        frames.append(at)
    extra = frames[0].copy()
    del extra.info["MACE_energy"]
    path = str(tmp_path / "out.xyz")
    write(path, frames + [extra], format="extxyz")
    assert mod.main([path, "--by", "source", "--csv", str(tmp_path / "errors.csv")]) == 0
    said = capsys.readouterr().out
    assert "6 of 7 frames have both sets of numbers" in said and "O +0.5000" in said and "Si -0.2000" in said
    rows = {r["name"]: r for r in csv.DictReader(open(str(tmp_path / "errors.csv")))}
    assert set(rows) == {"all", "a", "b"} and rows["all"]["frames"] == "6" and rows["a"]["frames"] == "4"
    r = {k: float(v) for k, v in rows["all"].items() if k != "name"}
    per_atom = np.array([(0.5 * a.get_chemical_symbols().count("O") - 0.2 * a.get_chemical_symbols().count("Si")) / len(a) for a in frames])
    assert abs(r["e_rmse_meV"] - 1e3 * np.sqrt((per_atom ** 2).mean())) < 1e-6 and abs(r["e_mean_meV"] - 1e3 * per_atom.mean()) < 1e-6
    assert r["e_fit_rmse_meV"] < 1e-6                                   # the constants take all of the difference away
    assert abs(r["f_rmse_meV_A"] - 10.0) < 1e-6 and abs(r["f_mae_meV_A"] - 10.0) < 1e-6
    gpa = 0.001 * mod.EV_A3_TO_GPA
    assert abs(r["s_rmse_GPa"] - gpa * np.sqrt(0.5)) < 1e-9 and abs(r["p_rmse_GPa"] - gpa) < 1e-9 and abs(r["p_mean_GPa"] + gpa) < 1e-9
    assert mod.main([path, "--pred", "OTHER_"]) == 1


def run_md(monkeypatch, args, expect=0):
    mod = load("mace_md")
    monkeypatch.setattr(sys, "argv", ["mace_md.py"] + [str(a) for a in args])
    with pytest.raises(SystemExit) as ex:
        mod.main()
    assert ex.value.code == expect


def thermo(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, "thermo.csv"))))
    return np.array([int(r["step"]) for r in rows]), np.array([float(r["T_K"]) for r in rows])


MOCK = ["--mock", "--baro-rate", "0", "--dt", "2", "--tau-t", "20", "--log-every", "5"]


def test_the_md_driver_goes_on_from_its_restart_at_another_temperature(tmp_path, monkeypatch, capsys):
    tiny, run = str(tmp_path / "tiny"), str(tmp_path / "run")
    run_md(monkeypatch, ["tiny", "--mock", "--out", tiny, "--md-steps", "6", "--temp", "30"])
    assert "the stress is consistent with the energy" in capsys.readouterr().out
    common = ["run", "--xyz", os.path.join(tiny, "box.extxyz"), "--out", run, "--relax-steps", "2", "--traj-every", "20", "--restart-every", "20"] + MOCK
    run_md(monkeypatch, common + ["--steps", "40", "--temp", "30"])
    step, temp = thermo(run)
    assert step[-1] == 40 and int(np.load(os.path.join(run, "restart.npz"))["step"]) == 40 and temp[-4:].mean() < 45
    first = open(os.path.join(run, "thermo.csv")).read()
    run_md(monkeypatch, common + ["--steps", "140", "--temp", "90"])           # 100 more steps, hotter
    step, temp = thermo(run)
    assert step.tolist() == list(range(5, 141, 5)) and temp[-4:].mean() > 60
    assert open(os.path.join(run, "thermo.csv")).read().startswith(first)       # the first part of the log is kept
    assert json.load(open(os.path.join(run, "status.json")))["status"] == "done"
    capsys.readouterr()
    run_md(monkeypatch, common + ["--steps", "140", "--temp", "90"])
    assert "all 140 steps were done before" in capsys.readouterr().out and thermo(run)[0][-1] == 140
    run_md(monkeypatch, ["analyse", "--run", run, "--cells", "1", "1"])
    assert abs(json.load(open(os.path.join(run, "analysis.json")))["t_end_ps"] - 0.28) < 1e-9


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_schedule_script_chains_the_runs(tmp_path, monkeypatch):
    tiny, run = str(tmp_path / "tiny"), str(tmp_path / "anneal")
    run_md(monkeypatch, ["tiny", "--mock", "--out", tiny, "--md-steps", "2", "--temp", "30"])
    env = dict(os.environ, XYZ=os.path.join(tiny, "box.extxyz"), OUT=run, SCHEDULE="30:20 90:60 30:20", PYTHON=sys.executable,
               MD_OPTS=" ".join(MOCK + ["--relax-steps", "2", "--traj-every", "20", "--restart-every", "20"]))
    p = subprocess.run(["bash", os.path.join(MACE, "anneal_md.sh")], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "schedule done: 100 steps" in p.stdout, p.stdout + p.stderr
    step, temp = thermo(run)
    assert step[-1] == 100 and temp[12:16].mean() > 60 and os.path.exists(os.path.join(run, "last.extxyz"))
    p = subprocess.run(["bash", os.path.join(MACE, "anneal_md.sh")], env=env, capture_output=True, text=True)       # called again: nothing left
    assert p.returncode == 0 and p.stdout.count("steps were done before") == 3 and thermo(run)[0][-1] == 100
    env["SCHEDULE"] = "30:20 90:60 30:20 20:40"                                 # a longer schedule goes on from the end
    p = subprocess.run(["bash", os.path.join(MACE, "anneal_md.sh")], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "schedule done: 140 steps" in p.stdout and thermo(run)[0][-1] == 140


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_training_scripts_put_the_command_together(tmp_path):
    for name in ("train", "valid", "test"):
        open(str(tmp_path / (name + ".xyz")), "w").write("x\n")

    def dry(script, **env):
        p = subprocess.run(["bash", os.path.join(MACE, script)], env=dict(os.environ, DRY="1", **env), capture_output=True, text=True, cwd=str(tmp_path))
        return p.returncode, [line.strip() for line in p.stdout.splitlines()]

    files = dict(TRAIN="train.xyz", VALID="valid.xyz", TEST="test.xyz")
    rc, plain = dry("finetune_mace.sh", **files)
    assert rc == 0 and plain[1] == "mace_run_train" and "--foundation_model=mh-1" in plain and "--foundation_head=omat_pbe" in plain
    assert "--multiheads_finetuning=False" in plain and "--E0s=estimated" in plain and "--lr=0.001" in plain and "--loss=weighted" in plain
    assert "--train_file=%s" % os.path.join(os.path.realpath(str(tmp_path)), "train.xyz") in [os.path.realpath(a) if a.startswith("/") else
                                                                                           "--train_file=" + os.path.realpath(a.split("=", 1)[1]) if a.startswith("--train_file=") else a for a in plain]
    assert not any(a.startswith("--compute_stress") or a.startswith("--pt_train_file") for a in plain)
    rc, stress = dry("finetune_mace.sh", TRAIN="train.xyz", LOSS="stress", FOUNDATION_HEAD="")
    assert rc == 0 and "--compute_stress=True" in stress and "--valid_fraction=0.1" in stress and not any(a.startswith("--foundation_head") for a in stress)
    rc, replay = dry("finetune_mace.sh", TRAIN="train.xyz", REPLAY="omat", ATOMIC_NUMBERS="[1, 8, 14, 20]")
    assert rc == 0 and "--multiheads_finetuning=True" in replay and "--pt_train_file=omat" in replay and "--atomic_numbers=[1, 8, 14, 20]" in replay
    assert not any(a.startswith("--lr=") or a.startswith("--loss=") for a in replay)
    assert dry("finetune_mace.sh", TRAIN="train.xyz", REPLAY="omat")[0] != 0 and dry("finetune_mace.sh", TRAIN="none.xyz")[0] != 0
    assert dry("finetune_mace.sh", TRAIN="train.xyz", E0S="average")[0] != 0
    rc, scratch = dry("train_mace.sh", EPOCHS="200", **files)
    assert rc == 0 and "--model=MACE" in scratch and "--hidden_irreps=128x0e + 128x1o" in scratch and "--E0s=average" in scratch
    assert "--swa" in scratch and "--start_swa=150" in scratch and not any(a.startswith("--foundation") for a in scratch)
