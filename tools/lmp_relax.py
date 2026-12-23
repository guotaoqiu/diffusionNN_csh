"""Relax structures with a DeePMD model in LAMMPS, stage by stage, and report what every stage changed.

  python lmp_relax.py prepare OUT --pb MODEL.pb [options] ITEM ...
      ITEM is a POSCAR-type file or one frame of a DeePMD npy system (FOLDER:3); "name=ITEM" sets the name.
      Writes OUT/<name>/in.data, in.lmp, meta.json and the list OUT/names.txt.
  (cd OUT/<name> && lmp -in in.lmp -log none -echo none > lmp.out 2>&1)        once per name
  python lmp_relax.py collect OUT
      writes OUT/relax.csv (one row per structure and stage) and OUT/structures/<name>__<stage>.vasp,
      and prints a summary.

Stages; each one ends with a dump of positions and forces:
  raw     the structure as it comes (one force evaluation)
  water   only H and water O move, fixed cell: removes the clashes that brick generators leave. It starts
          with steepest descent in small steps, because the first step of FIRE has no limit on the move
  atoms   all atoms move, fixed cell
  cell    atoms and cell move towards zero stress (all six cell components)
  md      short run at fixed cell and constant temperature, to see whether the relaxed structure holds
With --anneal-steps two more stages follow, for structures that a minimisation leaves in a high minimum:
  anneal  a run at fixed cell at --anneal-temp, then --cool-steps of cooling down to --temp
  quench  all atoms, then atoms and cell minimised again; its energy against the cell stage says what the run gained
Water O are the atoms labelled Ow in a generator file; without labels, O with two or more H and no Si.
Only Ca, Si, O and H are accepted (the published CSH-MLP model has no Al).
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from cshdiff import SYMBOLS  # noqa: E402
from cshdiff.connectivity import R0  # noqa: E402
from cshdiff.geometry import pair_distances, pair_index  # noqa: E402
from cshdiff.io import ALIASES, read_deepmd_npy, read_poscar  # noqa: E402
from cshdiff.reference import count_connectivity  # noqa: E402
from lmp_eval import to_lammps  # noqa: E402

ELEMS = ["Ca", "Si", "O", "H"]
MASS = {"Ca": 40.078, "Si": 28.0855, "O": 15.999, "H": 1.008}
STAGES = ["raw", "water", "atoms", "cell", "md", "anneal", "quench"]
BASE_STAGES = STAGES[:5]
AMU_A3 = 1.66053907          # amu / A^3 in g / cm^3
BAR_GPA = 1.0e-4
DUMP = "id type x y z fx fy fz modify sort id format float %.8f"

TEMPLATE = """# A11: staged relaxation of {name} ({natoms} atoms, {n_mobile} of them H or water O)
units metal
boundary p p p
atom_style atomic
read_data in.data
{pair}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
timer timeout {timeout} every 10
thermo {thermo}
thermo_style custom step temp pe fmax fnorm press vol pxx pyy pzz pxy pxz pyz
thermo_modify flush yes
variable vst equal step
variable vpe equal pe
variable vfm equal fmax
variable vpr equal press
variable vvo equal vol
variable vxx equal pxx
variable vyy equal pyy
variable vzz equal pzz
variable vxy equal pxy
variable vxz equal pxz
variable vyz equal pyz
{groups}
group frame subtract all mobile

print "A11BEGIN raw"
run 0
print "A11END raw ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom raw.dump {dump}

print "A11BEGIN water"
fix hold frame setforce 0.0 0.0 0.0
min_style sd
min_modify norm max dmax {dmax_first}
minimize 0.0 {ftol_water} {n_first} 1000000
min_style fire
timestep {dt_min}
min_modify norm max dmax {dmax}
minimize 0.0 {ftol_water} {n_water} 1000000
unfix hold
run 0
print "A11END water ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom water.dump {dump}

print "A11BEGIN atoms"
minimize 0.0 {ftol} {n_atoms} 1000000
run 0
print "A11END atoms ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom atoms.dump {dump}

print "A11BEGIN cell"
min_style cg
min_modify norm max dmax {dmax}
fix relax all box/relax tri 0.0 vmax {vmax} nreset {nreset}
{cell_rounds}
unfix relax
run 0
print "A11END cell ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom cell.dump {dump}

print "A11BEGIN md"
reset_timestep 0
velocity all create {temp} {seed} mom yes rot yes dist gaussian
fix md all nvt temp {temp} {temp} {tdamp}
timestep {dt_md}
dump trj all custom {dump_every} md_trj.dump id type x y z
dump_modify trj sort id format float %.5f
run {n_md}
undump trj
unfix md
print "A11END md ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom md.dump {dump}
"""

ANNEAL = """
print "A11BEGIN anneal"
reset_timestep 0
velocity all create {t_hot} {seed_hot} mom yes rot yes dist gaussian
thermo {thermo_hot}
timestep {dt_md}
fix md all nvt temp {t_hot} {t_hot} {tdamp}
run {n_hot}
unfix md
fix md all nvt temp {t_hot} {temp} {tdamp}
run {n_cool}
unfix md
print "A11END anneal ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom anneal.dump {dump}

print "A11BEGIN quench"
thermo {thermo}
min_style fire
timestep {dt_min}
min_modify norm max dmax {dmax}
minimize 0.0 {ftol} {n_atoms} 1000000
min_style cg
min_modify norm max dmax {dmax}
fix relax all box/relax tri 0.0 vmax {vmax} nreset {nreset}
{cell_rounds}
unfix relax
run 0
print "A11END quench ${{vst}} ${{vpe}} ${{vfm}} ${{vpr}} ${{vvo}} ${{vxx}} ${{vyy}} ${{vzz}} ${{vxy}} ${{vxz}} ${{vyz}}"
write_dump all custom quench.dump {dump}
"""

DONE = 'print "A11DONE"\n'


# ---------------------------------------------------------------- structures and bonding

def poscar_labels(path):
    """The species labels of a POSCAR-type file, one per atom, as written (Ow, Hw, ...)."""
    with open(path) as f:
        lines = [f.readline() for _ in range(7)]
    out = []
    for lab, c in zip(lines[5].split(), lines[6].split()):
        out += [lab.split("_")[0].split("/")[0]] * int(c)
    return out


def load_item(item):
    """-> name, symbols, labels (or None), positions, cell, source text."""
    name = None
    if "=" in item.split(os.sep)[0]:
        name, item = item.split("=", 1)
    if os.path.isfile(item):
        symbols, pos, cell = read_poscar(item)
        labels = poscar_labels(item)
        name = name or os.path.splitext(os.path.basename(item))[0]
    else:
        folder, _, frame = item.rpartition(":")
        if not folder:
            folder, frame = item, "0"
        symbols, pos, cell = read_deepmd_npy(folder, int(frame))
        labels = None
        name = name or "%s_f%d" % (os.path.basename(os.path.normpath(folder)), int(frame))
    symbols = [ALIASES.get(s, s) for s in symbols]
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name), symbols, labels, np.asarray(pos, float), np.asarray(cell, float), item


def near(pos, cell, rc):
    """Ordered pairs closer than rc (each pair in both directions): i, j, d as NumPy arrays."""
    x, c = torch.as_tensor(np.asarray(pos)).double(), torch.as_tensor(np.asarray(cell)).double()
    i, j, s = pair_index(x, c, rc)
    d = pair_distances(x, c, i, j, s).numpy()
    i, j = i.numpy(), j.numpy()
    return np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, d])


def bonding(symbols, pos, cell, rc=3.2):
    """Per-atom bonding used for the comparison of stages.
    owner: for every atom, the index of the O nearest to it if it is an H (-1 otherwise or if no O within rc);
    sio, cao: sets of (cation, O) pairs inside the counting cutoffs; dmin: shortest distance per pair kind."""
    sym = np.asarray(symbols)
    i, j, d = near(pos, cell, rc)
    n = len(sym)
    owner = np.full(n, -1)
    m = (sym[i] == "H") & (sym[j] == "O")
    order = np.argsort(d[m], kind="stable")
    hi, oj = i[m][order], j[m][order]
    first = np.unique(hi, return_index=True)[1]
    owner[hi[first]] = oj[first]
    pairs = lambda a, b, rcut: {(int(p), int(q)) for p, q in zip(i[(sym[i] == a) & (sym[j] == b) & (d < rcut)],
                                                               j[(sym[i] == a) & (sym[j] == b) & (d < rcut)])}
    dmin = {}
    for a, b in (("H", "H"), ("O", "O"), ("O", "H"), ("Si", "O"), ("Ca", "O"), ("Si", "Si"), ("Ca", "Ca"), ("Ca", "Si"),
                 ("Ca", "H"), ("Si", "H")):
        mm = (sym[i] == a) & (sym[j] == b)
        dmin[a + b] = float(d[mm].min()) if mm.any() else float("nan")
    return dict(owner=owner, sio=pairs("Si", "O", R0["SiO"]), cao=pairs("Ca", "O", R0["CaO"]), dmin=dmin)


def water_oxygen(symbols, pos, cell):
    """Geometric rule: O that owns two or more H (every H belongs to its nearest O) and has no Si."""
    sym = np.asarray(symbols)
    b = bonding(symbols, pos, cell)
    n_h = np.bincount(b["owner"][b["owner"] >= 0], minlength=len(sym))
    with_si = np.zeros(len(sym), dtype=bool)
    with_si[[o for _, o in b["sio"]]] = True
    return (sym == "O") & (n_h >= 2) & ~with_si


def classify(symbols, labels, pos, cell):
    """-> mask of the atoms that move in the water stage (all H and the water O), and how it was decided."""
    sym = np.asarray(symbols)
    geo = water_oxygen(symbols, pos, cell)
    if labels is not None and "Ow" in labels:
        ow = np.asarray(labels) == "Ow"
        how = "labels"
    else:
        ow, how = geo, "geometry"
    return (sym == "H") | ow, how, int(ow.sum()), int(geo.sum())


def cell_parameters(cell):
    a, b, c = (np.linalg.norm(v) for v in cell)
    ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    return float(a), float(b), float(c), ang(cell[1], cell[2]), ang(cell[0], cell[2]), ang(cell[0], cell[1])


def write_poscar(path, title, symbols, pos, cell):
    sym = np.asarray(symbols)
    present = [e for e in ELEMS if (sym == e).any()]
    with open(path, "w") as f:
        f.write("%s\n1.0\n" % title)
        f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in cell))
        f.write(" ".join(present) + "\n" + " ".join(str(int((sym == e).sum())) for e in present) + "\nCartesian\n")
        for e in present:
            f.write("".join("%.10f %.10f %.10f\n" % tuple(v) for v in np.asarray(pos)[sym == e]))


# ---------------------------------------------------------------- prepare

def id_ranges(ids, per_line=12):
    """LAMMPS 'group mobile id ...' lines for a sorted list of atom ids, with runs written as a:b."""
    runs, start, prev = [], None, None
    for k in ids:
        if start is None:
            start = prev = k
        elif k == prev + 1:
            prev = k
        else:
            runs.append((start, prev)); start = prev = k
    if start is not None:
        runs.append((start, prev))
    words = ["%d" % a if a == b else "%d:%d" % (a, b) for a, b in runs]
    return "\n".join("group mobile id " + " ".join(words[k:k + per_line]) for k in range(0, len(words), per_line))


def prepare(args):
    os.makedirs(args.out, exist_ok=True)
    if args.pair_file:
        pair = open(args.pair_file).read().strip()
    else:
        pair = "pair_style deepmd %s\npair_coeff * * %s" % (args.pb, " ".join(ELEMS))
    n_water, n_atoms, n_cell = (int(v) for v in args.steps.split(","))
    names, differ = [], 0
    for item in args.items:
        try:
            name, symbols, labels, pos, cell, src = load_item(item)
            bad = sorted(set(symbols) - set(ELEMS))
            if bad:
                raise ValueError("contains %s; the model has only %s" % (", ".join(bad), ", ".join(ELEMS)))
            if name in names:
                raise ValueError("name used twice")
        except Exception as ex:
            print("SKIPPED %s: %s" % (item, ex))
            continue
        mobile, how, n_ow, n_ow_geo = classify(symbols, labels, pos, cell)
        L, r, R = to_lammps(cell, pos)
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        ty = [ELEMS.index(s) + 1 for s in symbols]
        with open(os.path.join(d, "in.data"), "w") as f:
            f.write("A11 %s\n\n%d atoms\n%d atom types\n\n" % (name, len(ty), len(ELEMS)))
            f.write("0.0 %.10f xlo xhi\n0.0 %.10f ylo yhi\n0.0 %.10f zlo zhi\n" % (L[0, 0], L[1, 1], L[2, 2]))
            f.write("%.10f %.10f %.10f xy xz yz\n\nMasses\n\n" % (L[1, 0], L[2, 0], L[2, 1]))
            f.write("".join("%d %.4f\n" % (k + 1, MASS[e]) for k, e in enumerate(ELEMS)))
            f.write("\nAtoms # atomic\n\n")
            f.write("".join("%d %d %.10f %.10f %.10f\n" % (k + 1, ty[k], r[k, 0], r[k, 1], r[k, 2]) for k in range(len(ty))))
        ids = [k + 1 for k in np.where(mobile)[0]]
        rounds = "\n".join(["minimize 0.0 %s %d 1000000" % (args.ftol, n_cell)] * args.rounds)
        values = dict(name=name, natoms=len(ty), n_mobile=len(ids), pair=pair, timeout=args.timeout,
                      thermo=args.thermo, groups=id_ranges(ids) if ids else "group mobile empty",
                      dump=DUMP, dt_min=args.dt_min, dmax=args.dmax, ftol_water=args.ftol_water, ftol=args.ftol,
                      dmax_first=args.dmax_first, n_first=args.first_steps,
                      n_water=n_water, n_atoms=n_atoms, vmax=args.vmax, nreset=args.nreset, cell_rounds=rounds,
                      temp=args.temp, seed=args.seed + len(names), tdamp=args.tdamp, dt_md=args.dt_md,
                      dump_every=args.dump_every, n_md=args.md_steps, t_hot=args.anneal_temp, n_hot=args.anneal_steps,
                      n_cool=args.cool_steps, thermo_hot=args.thermo_anneal, seed_hot=args.seed + 100003 + len(names))
        anneal = args.anneal_steps > 0
        with open(os.path.join(d, "in.lmp"), "w") as f:
            f.write(TEMPLATE.format(**values) + (ANNEAL.format(**values) if anneal else "") + DONE)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(dict(name=name, source=src, symbols=symbols, mobile=[bool(v) for v in mobile], water_by=how,
                           n_water_o=n_ow, n_water_o_geometry=n_ow_geo, dt_md=args.dt_md, temp=args.temp,
                           stages=STAGES if anneal else BASE_STAGES, anneal_temp=args.anneal_temp,
                           anneal_steps=args.anneal_steps, cool_steps=args.cool_steps), f)
        names.append(name)
        differ += int(n_ow != n_ow_geo)
        print("%-34s %4d atoms  %3d water O (%s; geometry gives %d)  %3d H  cell %s" % (
            name, len(ty), n_ow, how, n_ow_geo, symbols.count("H"), " ".join("%.2f" % v for v in cell_parameters(cell))))
    with open(os.path.join(args.out, "names.txt"), "w") as f:
        f.write("".join(n + "\n" for n in names))
    print("prepared %d structures in %s; water O by labels and by geometry differ in %d of them" % (len(names), args.out, differ))


# ---------------------------------------------------------------- collect

def read_dump(path):
    """The last snapshot of a LAMMPS custom dump -> cell (rows a, b, c), dict of columns sorted by id."""
    with open(path) as f:
        lines = f.read().split("\n")
    starts = [k for k, ln in enumerate(lines) if ln.startswith("ITEM: TIMESTEP")]
    k = starts[-1]
    n = int(lines[k + 3])
    head = lines[k + 4].split()
    b = [[float(v) for v in lines[k + 5 + a].split()] for a in range(3)]
    if "xy" in head:
        xy, xz, yz = b[0][2], b[1][2], b[2][2]
        xlo = b[0][0] - min(0.0, xy, xz, xy + xz); xhi = b[0][1] - max(0.0, xy, xz, xy + xz)
        ylo = b[1][0] - min(0.0, yz); yhi = b[1][1] - max(0.0, yz)
    else:
        xy = xz = yz = 0.0
        xlo, xhi, ylo, yhi = b[0][0], b[0][1], b[1][0], b[1][1]
    zlo, zhi = b[2][0], b[2][1]
    cell = np.array([[xhi - xlo, 0.0, 0.0], [xy, yhi - ylo, 0.0], [xz, yz, zhi - zlo]])
    cols = lines[k + 8].split()[2:]
    data = np.array([ln.split() for ln in lines[k + 9:k + 9 + n]], dtype=float)
    if data.shape != (n, len(cols)):
        raise ValueError("dump %s is incomplete" % path)
    data = data[np.argsort(data[:, cols.index("id")])]
    out = {c: data[:, a] for a, c in enumerate(cols)}
    out["pos"] = np.stack([out["x"] - xlo, out["y"] - ylo, out["z"] - zlo], axis=1)
    if "fx" in out:
        out["force"] = np.stack([out["fx"], out["fy"], out["fz"]], axis=1)
    return cell, out


def read_log(path):
    """Stage records from the LAMMPS screen output: the A11END numbers, steps, stopping criteria, thermo tables."""
    stages, cur, table, header = {}, None, None, None
    info = dict(error="", warnings=0, timeout=False, done=False, wall="")
    if not os.path.exists(path):
        info["error"] = "no LAMMPS output"
        return stages, info
    for line in open(path, errors="replace"):
        s = line.strip()
        if s.startswith("A11BEGIN "):
            cur = dict(iters=0, fevals=0, loop=0.0, stop=[], thermo=[])
            stages[s.split()[1]] = cur
            continue
        if s.startswith("A11END "):
            w = s.split()
            if w[1] in stages:
                v = [float(x) for x in w[2:13]]
                stages[w[1]].update(step=int(v[0]), pe=v[1], fmax=v[2], press=v[3], vol=v[4], pxx=v[5], pyy=v[6], pzz=v[7],
                                    pxy=v[8], pxz=v[9], pyz=v[10], ended=True)
            cur = None
            continue
        if s.startswith("A11DONE"):
            info["done"] = True
        if "ERROR" in s and not info["error"]:
            info["error"] = s[:200]
        if s.startswith("WARNING"):
            info["warnings"] += 1
        if "Wall time limit reached" in s:
            info["timeout"] = True
        if s.startswith("Total wall time"):
            info["wall"] = s.split(":", 1)[1].strip()
        if cur is None:
            continue
        if s.startswith("Step ") and "PotEng" in s:
            header, table = s.split(), []
            continue
        if s.startswith("Loop time of"):
            w = s.split()
            cur["loop"] += float(w[3])
            if table:
                cur["thermo"].append((header, np.array(table)))
            table = None
            continue
        if table is not None:
            w = s.split()
            if len(w) == len(header):
                try:
                    table.append([float(x) for x in w])
                except ValueError:
                    pass
            continue
        m = re.match(r"Stopping criterion = (.*)", s)
        if m:
            cur["stop"].append(m.group(1).strip())
        m = re.match(r"Iterations, force evaluations = (\d+) (\d+)", s)
        if m:
            cur["iters"] += int(m.group(1)); cur["fevals"] += int(m.group(2))
    return stages, info


def moved(ref_pos, ref_cell, pos, cell):
    """Displacement of every atom between two states, cell change taken out (compared in fractional coordinates)."""
    ds = pos @ np.linalg.inv(cell) - ref_pos @ np.linalg.inv(ref_cell)
    ds -= np.round(ds)
    return np.linalg.norm(ds @ cell, axis=1)


def collect_one(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    sym = np.asarray(meta["symbols"])
    mobile = np.asarray(meta["mobile"])
    species = np.array([SYMBOLS.index(s) for s in sym])
    mass = sum(MASS[s] for s in sym)
    log, info = read_log(os.path.join(d, "lmp.out"))
    rows, states, ref = [], {}, None
    heavy = ~mobile
    for st in STAGES:
        p = os.path.join(d, st + ".dump")
        if st not in log or not log[st].get("ended") or not os.path.exists(p):
            continue
        try:
            cell, dump = read_dump(p)
        except Exception as ex:
            info["error"] = info["error"] or "%s: %r" % (st, ex)
            continue
        g, pos, f = log[st], dump["pos"], dump["force"]
        con = count_connectivity(pos, cell, species, SYMBOLS)
        bond = bonding(sym, pos, cell)
        states[st] = (pos, cell)
        a, b, c, al, be, ga = cell_parameters(cell)
        vol = abs(np.linalg.det(cell))
        row = dict(name=meta["name"], stage=st, natoms=len(sym), **{"n_" + e.lower(): int((sym == e).sum()) for e in ELEMS},
                   ca_si=float((sym == "Ca").sum() / max((sym == "Si").sum(), 1)),
                   h_si=float((sym == "H").sum() / max((sym == "Si").sum(), 1)),
                   steps=g["step"] if st in ("md", "anneal") else g["iters"],
                   fevals=g["fevals"], stop="; ".join(sorted(set(g["stop"]))), loop_s=g["loop"],
                   e_per_atom=g["pe"] / len(sym), fmax=g["fmax"], f_norm_max=float(np.linalg.norm(f, axis=1).max()),
                   f_rms=float(np.sqrt((f ** 2).mean())), p_gpa=g["press"] * BAR_GPA,
                   pxx_gpa=g["pxx"] * BAR_GPA, pyy_gpa=g["pyy"] * BAR_GPA, pzz_gpa=g["pzz"] * BAR_GPA,
                   pxy_gpa=g["pxy"] * BAR_GPA, pxz_gpa=g["pxz"] * BAR_GPA, pyz_gpa=g["pyz"] * BAR_GPA,
                   volume=vol, density=mass / vol * AMU_A3, a=a, b=b, c=c, alpha=al, beta=be, gamma=ga,
                   q0=con["q"][0], q1=con["q"][1], q2=con["q"][2], q3=con["q"][3], mcl_from_q=con["mcl_from_q"],
                   n_endless=con["n_endless"], sioh_si=con["sioh_si"], caoh_ca=con["caoh_ca"], h2o_si=con["h2o_si"],
                   cn_ca=con["cn_ca"], cn_si=con["cn_si"], o_h3=int(con["o_h_hist"][3:].sum()),
                   h_multi=con["h_multi"], h_unbonded=con["h_unbonded"],
                   dmin_hh=bond["dmin"]["HH"], dmin_oo=bond["dmin"]["OO"], dmin_sio=bond["dmin"]["SiO"],
                   dmin_cao=bond["dmin"]["CaO"], dmin_cah=bond["dmin"]["CaH"], dmin_sih=bond["dmin"]["SiH"])
        if ref is None:
            ref = dict(pos=pos, cell=cell, e=row["e_per_atom"], vol=vol, bond=bond, nb=con["per_si_bridges"])
        dr = moved(ref["pos"], ref["cell"], pos, cell)
        row.update(de_mev=1e3 * (row["e_per_atom"] - ref["e"]), dvol_pct=100.0 * (vol / ref["vol"] - 1.0),
                   rms_frame=float(np.sqrt((dr[heavy] ** 2).mean())) if heavy.any() else 0.0,
                   max_frame=float(dr[heavy].max()) if heavy.any() else 0.0,
                   rms_mobile=float(np.sqrt((dr[mobile] ** 2).mean())) if mobile.any() else 0.0,
                   h_new_o=int(((bond["owner"] != ref["bond"]["owner"]) & (sym == "H")).sum()),
                   sio_broken=len(ref["bond"]["sio"] - bond["sio"]), sio_formed=len(bond["sio"] - ref["bond"]["sio"]),
                   cao_broken=len(ref["bond"]["cao"] - bond["cao"]), cao_formed=len(bond["cao"] - ref["bond"]["cao"]),
                   si_q_changed=int((con["per_si_bridges"] != ref["nb"]).sum()))
        if st in ("anneal", "quench") and "cell" in states:      # what the annealing moved, against the relaxed structure
            dc = moved(states["cell"][0], states["cell"][1], pos, cell)
            row.update(rms_from_cell=float(np.sqrt((dc[heavy] ** 2).mean())) if heavy.any() else 0.0)
        if st in ("md", "anneal") and g["thermo"]:               # of the anneal stage: the run at the high temperature
            header, tab = g["thermo"][0]
            half = tab[len(tab) // 2:]
            col = lambda k: half[:, header.index(k)]
            row.update(md_ps=float(g["step"] * meta.get("dt_md", 0.0005)), md_t_mean=float(col("Temp").mean()),
                       md_p_mean_gpa=float(col("Press").mean() * BAR_GPA),
                       md_e_mean=float(col("PotEng").mean() / len(sym)),
                       md_t_max=float(max(t[:, h.index("Temp")].max() for h, t in g["thermo"])))
            qtr = len(tab) // 4                                    # is the energy still falling? last quarter against the second
            if qtr:
                pe = tab[:, header.index("PotEng")] / len(sym)
                row.update(md_e_drift_mev=1e3 * float(pe[3 * qtr:].mean() - pe[qtr:2 * qtr].mean()))
        rows.append(row)
        write_poscar(os.path.join(os.path.dirname(d.rstrip("/")), "structures", "%s__%s.vasp" % (meta["name"], st)),
                     "%s %s" % (meta["name"], st), sym, pos, cell)
    return rows, info, meta


def collect(args):
    names = open(os.path.join(args.out, "names.txt")).read().split()
    os.makedirs(os.path.join(args.out, "structures"), exist_ok=True)
    rows, notes = [], []
    for name in names:
        try:
            r, info, meta = collect_one(os.path.join(args.out, name))
        except Exception as ex:
            notes.append("%-34s could not be read: %r" % (name, ex))
            continue
        rows += r
        got = [x["stage"] for x in r]
        if got != meta.get("stages", BASE_STAGES) or info["error"] or info["timeout"] or not info["done"]:
            why = "  TIME LIMIT REACHED" if info["timeout"] else ("  " + info["error"] if info["error"] else "")
            notes.append("%-28s stages %s%s%s  wall %s" % (name, ",".join(got) or "none", "" if info["done"] else "  NOT FINISHED",
                                                         why, info["wall"]))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 6)
    out = args.csv or os.path.join(args.out, "relax.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("relaxation results for %d of %d structures -> %s" % (len({r["name"] for r in rows}), len(names), out))
    if rows:
        report(rows)
    for n in notes:
        print("NOTE " + n)


def group_of(name):
    m = re.search(r"_w(\d+)", name)
    return name.split("_")[0] + (" w" + m.group(1) if m else "")


def report(rows):
    """One line per structure (raw against relaxed), then medians per group of structures and stage."""
    by = {}
    for r in rows:
        by.setdefault(r["name"], {})[r["stage"]] = r
    print("One line per structure. raw: density (g/cm3), largest force component (eV/A), pressure (GPa), H with two O inside")
    print("1.25 A, O with three or more H, shortest H-H and O-O (A). relaxed (atoms, then cell): energy against raw (meV/atom),")
    print("density, volume change (%), force, pressure. raw to relaxed: rms and largest move of Ca, Si and non-water O (A),")
    print("H with a new nearest O, Si-O bonds lost/formed, Si with a new Q, then SiOH/Si, CaOH/Ca and H2O/Si as raw>relaxed.")
    print("run at constant temperature: mean T (K) and P (GPa) of its second half, H with a new nearest O and Si with a new Q against raw.")
    print("%-24s %4s %5s | %5s %7s %6s %3s %3s %4s %4s | %8s %5s %6s %6s %6s | %5s %5s %3s %5s %3s | %-9s %-9s %-9s | %4s %6s %3s %3s" % (
        "structure", "at", "Ca/Si", "dens", "fmax", "P", "H2", "OH3", "dHH", "dOO", "dE", "dens", "dV", "fmax", "P",
        "rms", "max", "Hsw", "SiO", "dQ", "SiOH", "CaOH", "H2O", "T", "P", "Hsw", "dQ"))
    for name, st in by.items():
        raw = st.get("raw")
        fin = st.get("cell") or st.get("atoms") or st.get("water")
        if raw is None:
            continue
        line = "%-24s %4d %5.2f | %5.2f %7.2f %6.2f %3d %3d %4.2f %4.2f |" % (
            name[:24], raw["natoms"], raw["ca_si"], raw["density"], raw["fmax"], raw["p_gpa"], raw["h_multi"], raw["o_h3"],
            raw["dmin_hh"], raw["dmin_oo"])
        if fin is not None:
            line += " %8.1f %5.2f %6.2f %6.3f %6.2f | %5.2f %5.2f %3d %2d/%-2d %3d | %4.2f>%4.2f %4.2f>%4.2f %4.2f>%4.2f |" % (
                fin["de_mev"], fin["density"], fin["dvol_pct"], fin["fmax"], fin["p_gpa"], fin["rms_frame"], fin["max_frame"],
                fin["h_new_o"], fin["sio_broken"], fin["sio_formed"], fin["si_q_changed"], raw["sioh_si"], fin["sioh_si"],
                raw["caoh_ca"], fin["caoh_ca"], raw["h2o_si"], fin["h2o_si"])
            if fin["stage"] != "cell":
                line += " (ended after stage %s)" % fin["stage"]
        md = st.get("md")
        if md is not None and "md_t_mean" in md:
            line += " %4.0f %6.2f %3d %3d" % (md["md_t_mean"], md["md_p_mean_gpa"], md["h_new_o"], md["si_q_changed"])
        print(line)
    if any("quench" in st or "anneal" in st for st in by.values()):
        print("Annealing. Run: mean T (K) of the second half of the run at the high temperature, highest T, length with the cooling (ps),")
        print("potential energy of its last quarter against its second quarter (meV/atom; negative: still falling).")
        print("After the quench, against the cell stage: energy (meV/atom) and volume (%); then density, largest force, pressure;")
        print("against raw: H with a new nearest O, Si-O bonds lost/formed, Si with a new Q; rms move of Ca, Si and non-water O")
        print("against the cell stage (A).")
        print("%-24s | %5s %5s %6s %6s | %7s %6s %5s %6s %6s | %3s %5s %3s | %5s" % (
            "structure", "T", "Tmax", "ps", "drift", "dE", "dV", "dens", "fmax", "P", "Hsw", "SiO", "dQ", "rms"))
        for name, st in by.items():
            an, qu, ce = st.get("anneal"), st.get("quench"), st.get("cell")
            if an is None and qu is None:
                continue
            line = "%-24s |" % name[:24]
            line += " %5.0f %5.0f %6.2f %+6.1f |" % (an["md_t_mean"], an["md_t_max"], an["md_ps"], an.get("md_e_drift_mev", float("nan"))) \
                if an is not None and "md_t_mean" in an else " %25s |" % "run not finished"
            if qu is not None and ce is not None:
                line += " %+7.1f %+6.2f %5.2f %6.3f %6.2f | %3d %2d/%-2d %3d | %5.2f" % (
                    qu["de_mev"] - ce["de_mev"], 100.0 * (qu["volume"] / ce["volume"] - 1.0), qu["density"], qu["fmax"], qu["p_gpa"],
                    qu["h_new_o"], qu["sio_broken"], qu["sio_formed"], qu["si_q_changed"], qu.get("rms_from_cell", float("nan")))
            else:
                line += " no quench"
            print(line)
    print("Medians per group of structures and stage; Hsw, SiO-/+ and dQ are sums over the group, dHH and dOO the shortest")
    print("distances in the group, Q1, Q2 and MCL belong to the group as an ensemble, its = median iterations, s = median")
    print("LAMMPS time of the stage.")
    print("%-9s %-6s %3s %5s %6s %8s %7s %7s %5s %6s | %4s %4s %5s %5s %5s %5s | %4s %4s %4s %4s | %5s %5s | %4s %7s %4s" % (
        "group", "stage", "n", "its", "s", "dE", "fmax", "P", "dens", "dV", "Q1", "Q2", "MCL", "SiOH", "CaOH", "H2O",
        "OH3", "H2", "dHH", "dOO", "rms", "max", "Hsw", "SiO-/+", "dQ"))
    groups = {}
    for r in rows:
        groups.setdefault((group_of(r["name"]), r["stage"]), []).append(r)
    for (g, stage), rr in sorted(groups.items(), key=lambda kv: (kv[0][0], STAGES.index(kv[0][1]))):
        med = lambda k: float(np.median([x[k] for x in rr]))
        tot = lambda k: int(sum(x[k] for x in rr))
        q1, q2 = float(np.mean([x["q1"] for x in rr])), float(np.mean([x["q2"] for x in rr]))
        low = lambda k: min([x[k] for x in rr if x[k] == x[k]], default=float("nan"))
        print("%-9s %-6s %3d %5.0f %6.0f %8.1f %7.3f %7.2f %5.2f %6.2f | %4.2f %4.2f %5.2f %5.2f %5.2f %5.2f | %4.1f %4.1f %4.2f %4.2f | %5.2f %5.2f | %4d %3d/%-3d %4d" % (
            g[:9], stage, len(rr), med("steps"), med("loop_s"), med("de_mev"), med("fmax"), med("p_gpa"), med("density"),
            med("dvol_pct"), q1, q2, min(2.0 * (q1 + q2) / max(q1, 1e-9), 999.0), med("sioh_si"), med("caoh_ca"), med("h2o_si"),
            med("o_h3"), med("h_multi"), low("dmin_hh"), low("dmin_oo"), med("rms_frame"), med("max_frame"), tot("h_new_o"),
            tot("sio_broken"), tot("sio_formed"), tot("si_q_changed")))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out")
    p.add_argument("items", nargs="+")
    p.add_argument("--pb", default=os.environ.get("A11_PB", "CSH-MLP.pb"))
    p.add_argument("--pair-file", default="", help="file with the pair_style and pair_coeff lines to use instead")
    p.add_argument("--steps", default="400,1500,500", help="most iterations: water stage, atoms stage, each cell round")
    p.add_argument("--rounds", type=int, default=3, help="minimisations in the cell stage")
    p.add_argument("--ftol", default="0.03", help="largest force on an atom at which a minimisation stops (eV/A)")
    p.add_argument("--ftol-water", default="0.05")
    p.add_argument("--dmax", default="0.05", help="largest move of an atom per iteration (A)")
    p.add_argument("--dmax-first", default="0.03", help="the same for the steepest-descent start of the water stage")
    p.add_argument("--first-steps", type=int, default=60, help="steepest-descent iterations at the start of the water stage")
    p.add_argument("--dt-min", default="0.0005")
    p.add_argument("--vmax", default="0.002")
    p.add_argument("--nreset", default="50")
    p.add_argument("--md-steps", type=int, default=2000)
    p.add_argument("--dt-md", type=float, default=0.0005)
    p.add_argument("--temp", type=float, default=300.0)
    p.add_argument("--tdamp", default="0.05")
    p.add_argument("--dump-every", type=int, default=200)
    p.add_argument("--anneal-steps", type=int, default=0, help="steps at --anneal-temp after the md stage (0: no annealing)")
    p.add_argument("--anneal-temp", type=float, default=450.0)
    p.add_argument("--cool-steps", type=int, default=0, help="steps of cooling from --anneal-temp to --temp before the quench")
    p.add_argument("--thermo-anneal", type=int, default=200, help="thermo output interval of the annealing run")
    p.add_argument("--thermo", type=int, default=20)
    p.add_argument("--seed", type=int, default=4711)
    p.add_argument("--timeout", default="00:25:00", help="wall time after which LAMMPS skips the remaining stages")
    c = sub.add_parser("collect")
    c.add_argument("out")
    c.add_argument("--csv", default="")
    args = ap.parse_args()
    torch.set_num_threads(1)
    prepare(args) if args.cmd == "prepare" else collect(args)


if __name__ == "__main__":
    main()
