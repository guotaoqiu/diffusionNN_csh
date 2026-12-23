"""Run CASHgen (or pyCSH, --kind pycsh) over a grid of compositions; every run works in its own copy of the generator.

  python make_structures.py --src external/src/CASHgen --out runs/001_cashgen --casi 0.9,1.2,1.5,1.8 \
         --alsi 0,0.1 --wsi 1.0 --shape 2,2,2 --nsamples 3

Collected in OUT/structures: <tag>_<k>.vasp and the generator's <tag>_<k>.log (its own Ca/Si, MCL, ...).

Two properties of the generators are handled here:
  * CASHgen draws the number of Al atoms as floor or floor + 1 with equal chance, so a target Al/Si of 0
    still gives one Al in half of the samples. For Al/Si 0 more samples are requested and only the
    Al-free ones are kept.
  * pyCSH is run as bulk (dpore = 0); with its default slit pore the VASP writer of the current version stops.
A target that the generator cannot meet ("Could not find any structure", for example more water than the
bricks have room for) is reported as "no solution".
"""
import argparse
import glob
import itertools
import os
import shutil
import subprocess
import sys
import time


def al_atoms(path):
    """Number of Al atoms according to the species and count lines of a POSCAR-type file."""
    with open(path) as f:
        head = [f.readline() for _ in range(7)]
    return sum(int(c) for lab, c in zip(head[5].split(), head[6].split()) if lab.split("_")[0] == "Al")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--casi", default="1.5")
    ap.add_argument("--alsi", default="0")
    ap.add_argument("--wsi", default="1.0")
    ap.add_argument("--shape", default="2,2,2")
    ap.add_argument("--nsamples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=23137)
    ap.add_argument("--al", default="0.25,0.25,0.50", help="fractions of four-, five-, six-coordinated Al (CASHgen)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--kind", default="cashgen", choices=["cashgen", "pycsh"])
    args = ap.parse_args()
    fl = lambda s: [float(v) for v in s.split(",")]
    shape = tuple(int(v) for v in args.shape.split(","))
    a4, a5, a6 = fl(args.al)
    os.makedirs(os.path.join(args.out, "structures"), exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    summary = []
    for n, (casi, alsi, wsi) in enumerate(itertools.product(fl(args.casi), fl(args.alsi), fl(args.wsi))):
        tag = "cs%03d_al%03d_w%03d" % (round(casi * 100), round(alsi * 100), round(wsi * 100))
        work = os.path.join(args.out, "work_" + tag)
        if os.path.isdir(work):
            shutil.rmtree(work)
        shutil.copytree(args.src, work, ignore=shutil.ignore_patterns(".git", "output*", "__pycache__"))
        al_free = args.kind == "cashgen" and alsi == 0
        n_req = 2 * args.nsamples + 2 if al_free else args.nsamples
        lines = ["seed = %d" % (args.seed + n), "Ca_Si_ratio = %g" % casi, "W_Si_ratio = %g" % wsi,
                 'prefix = "%s"' % tag, "N_samples = %d" % n_req, "make_independent = True",
                 "offset_gaussian = False", "width_Ca_Si = 0.05", "width_SiOH = 0.05", "width_CaOH = 0.05",
                 "create = True", "write_lammps = False", "write_lammps_erica = False", "write_vasp = True"]
        if args.kind == "cashgen":
            lines += ["shape = %r" % (shape,), "Al_Si_ratio = %g" % alsi, "Al_Four = %g" % a4, "Al_Five = %g" % a5,
                      "Al_Six = %g" % a6, "Al_Five_inter = 0.2", "Al_Six_inter = 0"]
        else:
            lines += ["import numpy as np", "size = %r" % (shape,), "shape = %r" % (shape,), "check = False",
                      "write_siesta = False", "orthogonal = False", "shift = False", "diferentiate = False", "dpore = 0",
                      "guest_ions = False", "saturation = False", "read_structure = False"]
        with open(os.path.join(work, "parameters.py"), "w") as f:
            f.write("\n".join(lines) + "\n")
        t0 = time.time()
        try:
            script = "main_brick.py" if os.path.exists(os.path.join(work, "main_brick.py")) else "main_brick_Y.py"
            p = subprocess.run([sys.executable, script], cwd=work, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=args.timeout, stdin=subprocess.DEVNULL)
            rc, log = p.returncode, p.stdout
        except subprocess.TimeoutExpired as ex:
            rc, log = 124, (ex.stdout or "") + "\nTIMEOUT"
        with open(os.path.join(work, "run.log"), "w") as f:
            f.write(log)
        got = sorted(glob.glob(os.path.join(work, "output*", "*.vasp")))
        n_made = len(got)
        if al_free:
            got = [g for g in got if al_atoms(g) == 0][: args.nsamples]
        note = "no solution" if "Could not find any structure" in log else ""
        if al_free:
            note = (note + "  " if note else "") + "kept %d Al-free of %d" % (len(got), n_made)
        for g in got:
            base = os.path.splitext(os.path.basename(g))[0]
            shutil.copy(g, os.path.join(args.out, "structures", base + ".vasp"))
            if os.path.exists(os.path.splitext(g)[0] + ".log"):
                shutil.copy(os.path.splitext(g)[0] + ".log", os.path.join(args.out, "structures", base + ".log"))
        summary.append((tag, rc, len(got), time.time() - t0))
        print("%-22s exit %d  structures %d  %.0f s  %s| %s" % (tag, rc, len(got), time.time() - t0, note + "  " if note else "",
                                                             log.strip().splitlines()[-1][:90] if log.strip() else ""), flush=True)
    print("done: %d runs, %d structures" % (len(summary), sum(s[2] for s in summary)))


if __name__ == "__main__":
    main()
