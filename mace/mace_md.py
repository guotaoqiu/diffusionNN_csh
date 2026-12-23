#!/usr/bin/env python3
"""mace_md.py - molecular dynamics of a periodic structure with a MACE potential (a foundation model or a
fine-tuned one). Written for layered silicate hydrates; nothing in the run itself depends on that.

Subcommands
  tiny     small water box: checks the calculator, the stress against numerical strain derivatives of the
           energy, and a few MD steps. Light enough for a login node (CPU).
  bench    one setting of the potential on one structure: memory, time per evaluation, a few MD steps.
  run      short relaxation at fixed cell, then MD at fixed temperature with the three cell lengths free
           (BAOAB Langevin thermostat; every few steps each cell vector is scaled by its own factor from the
           mean pressure along its axis, the angles are kept). --baro-rate 0 keeps the cell. Restartable:
           a second call with a larger --steps goes on from OUT/restart.npz, also at another --temp, so a
           heating and cooling schedule is a chain of calls (anneal_md.sh).
  analyse  averages of a run and the bonding in its frames (Si-O network, water, hydroxyl).

The potential: --model is a keyword of mace.calculators.mace_mp (the default mh-1 is MACE-MH-1, which is
downloaded at the first use) or the path of a model file. --head names the head of a model with several
heads; "--head none" leaves the choice to MACE, which is right for a model with one head. D3(BJ)
dispersion for PBE from torch-dftd is added unless --no-d3 is given. --mock replaces the potential by a
Lennard-Jones stand-in, which tests this driver where MACE is not installed.

In the output, d002 is half of the cell height along the normal of the a-b plane: the layer distance of a
cell that holds two layers along c.

Units inside: eV, Angstrom, atomic mass units, ASE time. Stress as ASE gives it (eV/A3, tension positive).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

EV_A3_TO_GPA = 160.21766208
ATM_GPA = 1.01325e-4


def log(*a):
    print(*a, flush=True)


def voigt6(s):
    s = np.asarray(s, dtype=float)
    if s.shape == (3, 3):
        return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    return s.reshape(6).copy()


def cell_numbers(cell):
    cell = np.asarray(cell, dtype=float)
    a, b, c = (float(np.linalg.norm(cell[k])) for k in range(3))
    vol = float(abs(np.linalg.det(cell)))
    beta = math.degrees(math.acos(float(np.dot(cell[0], cell[2])) / (a * c)))
    d002 = vol / float(np.linalg.norm(np.cross(cell[0], cell[1]))) / 2.0
    return a, b, c, beta, vol, d002


# ----------------------------------------------------------------------------------------------- potentials

def make_d3(device, dtype, cutoff, skin=0.0):
    """D3(BJ) for PBE from torch-dftd. With skin > 0 the neighbour list is built out to cutoff + skin and kept
    until an atom pair can have come closer by more than the skin; at each call the kept pairs are cut back to
    the cutoff, so the numbers are those of a list made afresh. This saves the list on the CPU, which is the
    slow part for a cell of this size."""
    import torch
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    from torch_dftd.functions.edge_extraction import calc_edge_index
    tdtype = torch.float32 if dtype == 'float32' else torch.float64
    if not skin or skin <= 0:
        return TorchDFTD3Calculator(device=device, damping='bj', xc='pbe', cutoff=cutoff, dtype=tdtype)

    class CachedD3(TorchDFTD3Calculator):
        def __init__(self, skin=1.0, **kw):
            TorchDFTD3Calculator.__init__(self, **kw)
            self.skin = float(skin)
            self._ref = None
            self.n_build = 0
            self.n_call = 0

        def _preprocess_atoms(self, atoms):
            cell_np = np.asarray(atoms.get_cell(), dtype=float)
            frac = np.linalg.solve(cell_np.T, np.asarray(atoms.get_positions(), dtype=float).T).T
            frac_c = None
            ref = self._ref
            if ref is not None and len(ref['frac']) == len(frac) and np.array_equal(ref['numbers'], atoms.get_atomic_numbers()):
                dfrac = frac - ref['frac']
                dfrac -= np.round(dfrac)
                dmax = float(np.sqrt(((dfrac @ cell_np) ** 2).sum(1).max()))
                strain = float(np.linalg.norm(np.linalg.solve(ref['cell'], cell_np) - np.eye(3)))
                if 2.0 * dmax + strain * (self.cutoff + self.skin) < self.skin:
                    frac_c = ref['frac'] + dfrac
            cell = torch.tensor(cell_np, device=self.device, dtype=self.dtype)
            pbc = torch.tensor(atoms.pbc, device=self.device)
            if frac_c is None:
                frac_c = frac
                pos = torch.tensor(frac_c @ cell_np, device=self.device, dtype=self.dtype)
                edge_index, S = calc_edge_index(pos, cell, pbc, cutoff=self.cutoff + self.skin, bidirectional=self.bidirectional)
                self._ref = ref = {'frac': frac.copy(), 'cell': cell_np.copy(), 'numbers': atoms.get_atomic_numbers().copy(),
                                   'edge_index': edge_index, 'S': S}
                self.n_build += 1
            self.n_call += 1
            pos = torch.tensor(frac_c @ cell_np, device=self.device, dtype=self.dtype)
            Z = torch.tensor(atoms.get_atomic_numbers(), device=self.device)
            ei = ref['edge_index']
            shift = torch.mm(ref['S'], cell)
            d = pos[ei[1]] + shift - pos[ei[0]]
            keep = (d * d).sum(1) <= self.cutoff ** 2
            return dict(pos=pos, Z=Z, cell=cell, pbc=pbc, edge_index=ei[:, keep], shift_pos=shift[keep])

    return CachedD3(skin=skin, device=device, damping='bj', xc='pbe', cutoff=cutoff, dtype=tdtype)


class MacePotential:
    """MACE foundation model, with D3(BJ) dispersion for PBE added if asked for. Evaluated directly."""

    def __init__(self, model, head, dtype, device, cueq=False, d3=True, d3_cutoff=None, d3_skin=1.0):
        import torch
        from mace.calculators import mace_mp
        self.torch = torch
        self.device = device
        kw = dict(model=model, default_dtype=dtype, device=device)
        if head and str(head).lower() != 'none':        # "none": a model with one head needs no name
            kw['head'] = head
        if cueq:
            kw['enable_cueq'] = True
        t0 = time.time()
        self.mace = mace_mp(**kw)
        self.t_load = time.time() - t0
        # MACE falls back to the last head of the model when the name is not one of its heads: say what is used
        self.heads = list(getattr(self.mace, 'available_heads', []) or [])
        self.head = getattr(self.mace, 'head', None)
        self.d3 = None
        self.d3_cutoff = None
        self.d3_skin = d3_skin
        self.dtype = dtype
        if d3:
            self.set_d3(d3_cutoff)
        self.t_mace = 0.0
        self.t_d3 = 0.0
        self.n = 0

    def set_d3(self, d3_cutoff=None, skin=None):
        from ase.units import Bohr
        cut = 40.0 * Bohr if d3_cutoff is None else float(d3_cutoff)
        self.d3 = make_d3(self.device, self.dtype, cut, self.d3_skin if skin is None else skin)
        self.d3_cutoff = cut

    def __call__(self, atoms):
        from ase.calculators.calculator import all_changes
        t0 = time.time()
        self.mace.calculate(atoms, properties=['energy', 'forces', 'stress'], system_changes=all_changes)
        r = self.mace.results
        e1 = float(r['energy'])
        f = np.array(r['forces'], dtype=float)
        s = voigt6(r['stress'])
        t1 = time.time()
        e2 = 0.0
        if self.d3 is not None:
            self.d3.calculate(atoms, properties=['energy', 'forces', 'stress'], system_changes=all_changes)
            r2 = self.d3.results
            e2 = float(r2['energy'])
            f = f + np.array(r2['forces'], dtype=float)
            s = s + voigt6(r2['stress'])
        t2 = time.time()
        self.t_mace += t1 - t0
        self.t_d3 += t2 - t1
        self.n += 1
        return e1 + e2, f, s, e1, e2

    def gpu_mem(self, reset=False):
        t = self.torch
        if self.device.startswith('cuda') and t.cuda.is_available():
            r = t.cuda.max_memory_allocated() / 2.0 ** 30, t.cuda.max_memory_reserved() / 2.0 ** 30
            if reset:
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats()
            return r
        return 0.0, 0.0


class MockPotential:
    """Lennard-Jones stand-in, only to test this driver where the model is not installed."""

    def __init__(self):
        from ase.calculators.lj import LennardJones
        self.calc = LennardJones(sigma=3.4, epsilon=0.0104, rc=8.5, smooth=True)
        self.t_load = 0.0
        self.t_mace = 0.0
        self.t_d3 = 0.0
        self.n = 0
        self.d3 = None
        self.d3_cutoff = None

    def __call__(self, atoms):
        from ase.calculators.calculator import all_changes
        t0 = time.time()
        self.calc.calculate(atoms, properties=['energy', 'forces', 'stress'], system_changes=all_changes)
        r = self.calc.results
        self.t_mace += time.time() - t0
        self.n += 1
        return float(r['energy']), np.array(r['forces'], dtype=float), voigt6(r['stress']), float(r['energy']), 0.0

    def gpu_mem(self, reset=False):
        return 0.0, 0.0


def make_potential(args):
    if args.mock:
        return MockPotential()
    return MacePotential(args.model, args.head, args.dtype, args.device, cueq=args.cueq,
                         d3=not args.no_d3, d3_cutoff=args.d3_cutoff, d3_skin=args.d3_skin)


def ase_calc(pot):
    from ase.calculators.calculator import Calculator, all_changes

    class PotCalc(Calculator):
        implemented_properties = ['energy', 'free_energy', 'forces', 'stress']

        def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            e, f, s, e1, e2 = pot(self.atoms)
            self.results = {'energy': e, 'free_energy': e, 'forces': f, 'stress': s}

    return PotCalc()


# ------------------------------------------------------------------------------------------------- helpers

def d3_eval(calc, atoms):
    from ase.calculators.calculator import all_changes
    calc.calculate(atoms, properties=['energy', 'forces', 'stress'], system_changes=all_changes)
    r = calc.results
    return float(r['energy']), np.array(r['forces'], dtype=float), voigt6(r['stress'])


def check_kept_list(device, dtype, cutoff, skin, atoms, n_moves=8, step=0.25, seed=11):
    """Kept neighbour list against a list made afresh, over random moves, lattice jumps and small strains."""
    rng = np.random.default_rng(seed)
    plain = make_d3(device, dtype, cutoff, 0.0)
    kept = make_d3(device, dtype, cutoff, skin)
    at = atoms.copy()
    worst = np.zeros(3)
    for it in range(n_moves):
        e1, f1, s1 = d3_eval(plain, at)
        e2, f2, s2 = d3_eval(kept, at)
        worst = np.maximum(worst, [abs(e1 - e2), float(np.abs(f1 - f2).max()), float(np.abs(s1 - s2).max()) * EV_A3_TO_GPA])
        cell = at.get_cell().array
        frac = at.get_scaled_positions(wrap=False)
        frac += (step * rng.uniform(-1, 1, frac.shape)) @ np.linalg.inv(cell)
        frac += rng.integers(-1, 2, frac.shape) * (rng.random(frac.shape) < 0.1)
        cell = cell @ (np.eye(3) + 0.002 * rng.uniform(-1, 1, (3, 3)))
        at.set_cell(cell, scale_atoms=False)
        at.set_scaled_positions(frac)
    return worst, kept.n_build, kept.n_call


def wrap_positions(x, cell):
    frac = np.linalg.solve(cell.T, x.T).T
    frac -= np.floor(frac)
    return frac @ cell, frac


def kinetic_numbers(m, v, vol):
    """Kinetic energy (eV) and the diagonal of the kinetic stress (eV/A3, ASE sign)."""
    mv2 = m[:, None] * v * v
    return 0.5 * float(mv2.sum()), -mv2.sum(axis=0) / vol


def static_report(tag, atoms, e, f, s):
    n = len(atoms)
    fn = np.linalg.norm(f, axis=1)
    sg = s * EV_A3_TO_GPA
    a, b, c, beta, vol, d002 = cell_numbers(atoms.get_cell().array)
    log('%s: E %.4f eV (%.5f eV/atom) | force rms %.3f max %.3f eV/A | stress xx %.3f yy %.3f zz %.3f yz %.3f xz %.3f xy %.3f GPa'
        ' | pressure %.3f GPa' % (tag, e, e / n, float(np.sqrt((f ** 2).sum(1).mean())), float(fn.max()),
                                  sg[0], sg[1], sg[2], sg[3], sg[4], sg[5], -float(sg[:3].mean())))
    log('%s: cell a %.3f b %.3f c %.3f A, beta %.2f, volume %.1f A3, d002 %.3f A' % (tag, a, b, c, beta, vol, d002))


def set_masses(atoms, h_mass):
    if h_mass and h_mass > 0:
        m = atoms.get_masses()
        z = atoms.get_atomic_numbers()
        m[z == 1] = float(h_mass)
        atoms.set_masses(m)


def write_frame(path, atoms, step, t_ps, append=True):
    from ase.io import write
    at = atoms.copy()
    at.info = {'step': int(step), 'time_ps': float(t_ps)}
    write(path, at, format='extxyz', append=append)


# ------------------------------------------------------------------------------------------------------ MD

def md_loop(pot, atoms, out, steps, dt_fs, temp, tau_t_fs, baro_rate, baro_every, p0_gpa, seed,
            log_every=10, traj_every=100, restart_every=200, max_seconds=None, fresh_velocities=True,
            v_init=None, step0=0, rng_state=None, quiet=False):
    """BAOAB Langevin MD. If baro_rate > 0, every baro_every steps each cell vector k is scaled by
    1 - baro_rate * (time since the last scaling) * (p0 - mean pressure along axis k); positions follow."""
    from ase import units
    t_start = time.time()
    n = len(atoms)
    m = atoms.get_masses().astype(float)
    dof = 3 * n - 3
    dt = dt_fs * units.fs
    gamma = 1.0 / (tau_t_fs * units.fs)
    c1 = math.exp(-gamma * dt)
    c2 = math.sqrt(1.0 - c1 * c1)
    sig = np.sqrt(units.kB * temp / m)[:, None]
    rng = np.random.default_rng(seed)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    cell = atoms.get_cell().array.astype(float).copy()
    x, _ = wrap_positions(atoms.get_positions().astype(float), cell)
    if v_init is not None:
        v = np.array(v_init, dtype=float)
    else:
        v = sig * rng.standard_normal((n, 3))
        v -= (m[:, None] * v).sum(0) / m.sum()
        ke, _ = kinetic_numbers(m, v, 1.0)
        v *= math.sqrt(temp / (2.0 * ke / (dof * units.kB)))
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_positions(x)
    e, f, s, e1, e2 = pot(atoms)
    thermo_path = os.path.join(out, 'thermo.csv')
    new_file = not os.path.exists(thermo_path) or step0 == 0
    fh = open(thermo_path, 'w' if new_file else 'a', newline='')
    w = csv.writer(fh)
    if new_file:
        w.writerow(['step', 't_ps', 'T_K', 'epot_eV', 'e_model_eV', 'e_d3_eV', 'a_A', 'b_A', 'c_A', 'beta_deg',
                    'vol_A3', 'd002_A', 'pxx_GPa', 'pyy_GPa', 'pzz_GPa', 'syz_GPa', 'sxz_GPa', 'sxy_GPa', 'wall_s'])
    p_acc = np.zeros(3)
    n_acc = 0
    status = 'done'
    step = step0
    vol0 = abs(np.linalg.det(cell))
    max_scale = 0.002
    for step in range(step0 + 1, steps + 1):
        v += 0.5 * dt * f / m[:, None]
        x += 0.5 * dt * v
        v = c1 * v + c2 * sig * rng.standard_normal((n, 3))
        v -= (m[:, None] * v).sum(0) / m.sum()
        x += 0.5 * dt * v
        x, frac = wrap_positions(x, cell)
        if baro_rate > 0 and n_acc >= baro_every:
            p_mean = p_acc / n_acc * EV_A3_TO_GPA
            mu = 1.0 - baro_rate * (n_acc * dt_fs * 1.0e-3) * (p0_gpa - p_mean)
            mu = np.clip(mu, 1.0 - max_scale, 1.0 + max_scale)
            cell = cell * mu[:, None]
            x = frac @ cell
            p_acc[:] = 0.0
            n_acc = 0
        atoms.set_cell(cell, scale_atoms=False)
        atoms.set_positions(x)
        e, f, s, e1, e2 = pot(atoms)
        v += 0.5 * dt * f / m[:, None]
        vol = abs(np.linalg.det(cell))
        ke, skin = kinetic_numbers(m, v, vol)
        p_axes = -(s[:3] + skin)
        p_acc += p_axes
        n_acc += 1
        t_k = 2.0 * ke / (dof * units.kB)
        bad = (not np.isfinite(e)) or (not np.all(np.isfinite(f))) or t_k > 3000.0 or abs(vol / vol0 - 1.0) > 0.4
        if step % log_every == 0 or bad:
            a, b, c, beta, vol, d002 = cell_numbers(cell)
            pg = p_axes * EV_A3_TO_GPA
            mv = m[:, None] * v
            sh = (s[3:] - np.array([(mv[:, 1] * v[:, 2]).sum(), (mv[:, 0] * v[:, 2]).sum(), (mv[:, 0] * v[:, 1]).sum()]) / vol) * EV_A3_TO_GPA
            w.writerow([step, '%.5f' % (step * dt_fs * 1e-3), '%.2f' % t_k, '%.5f' % e, '%.5f' % e1, '%.5f' % e2,
                        '%.5f' % a, '%.5f' % b, '%.5f' % c, '%.4f' % beta, '%.3f' % vol, '%.5f' % d002,
                        '%.4f' % pg[0], '%.4f' % pg[1], '%.4f' % pg[2], '%.4f' % sh[0], '%.4f' % sh[1], '%.4f' % sh[2],
                        '%.1f' % (time.time() - t_start)])
            fh.flush()
        if bad:
            log('  step %d: the run is not stable (T %.0f K, volume ratio %.3f, energy %r): stopped' % (step, t_k, vol / vol0, e))
            status = 'unstable'
            break
        if not quiet and (step % (log_every * 50) == 0 or step == step0 + 1):
            a, b, c, beta, vol, d002 = cell_numbers(cell)
            log('  step %7d  t %7.3f ps  T %6.1f K  Epot %.3f eV  a %.3f b %.3f c %.3f  d002 %.3f A  p %.2f %.2f %.2f GPa  %.0f s'
                % (step, step * dt_fs * 1e-3, t_k, e, a, b, c, d002, *(p_axes * EV_A3_TO_GPA), time.time() - t_start))
        if traj_every and step % traj_every == 0:
            write_frame(os.path.join(out, 'traj.extxyz'), atoms, step, step * dt_fs * 1e-3)
        stop_now = max_seconds is not None and (time.time() - t_start) > max_seconds
        if step % restart_every == 0 or step == steps or stop_now:
            tmp = os.path.join(out, 'restart_tmp.npz')
            np.savez(tmp, step=step, x=x, v=v, cell=cell, numbers=atoms.get_atomic_numbers(), masses=m,
                     rng=json.dumps(rng.bit_generator.state))
            os.replace(tmp, os.path.join(out, 'restart.npz'))
        if stop_now and step < steps:
            log('  the time allowance of %.0f s is used up at step %d of %d: stopped, the run can go on later' % (max_seconds, step, steps))
            status = 'paused'
            break
    fh.close()
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_positions(x)
    return status, step, v


def cmd_run(args):
    from ase.io import read
    from ase import Atoms
    os.makedirs(args.out, exist_ok=True)
    t_all = time.time()
    atoms = read(args.xyz, index=0)
    atoms.calc = None
    set_masses(atoms, args.h_mass)
    log('### run %s -> %s' % (args.xyz, args.out))
    log('settings: %s' % json.dumps({k: v for k, v in vars(args).items() if k != 'func'}, sort_keys=True))
    pot = make_potential(args)
    log('potential loaded in %.1f s' % pot.t_load)
    if getattr(pot, 'heads', None):
        log('heads of the model: %s; in use: %s' % (', '.join(str(h) for h in pot.heads), pot.head))
    restart = os.path.join(args.out, 'restart.npz')
    step0 = 0
    v_init = None
    rng_state = None
    if os.path.exists(restart) and not args.fresh:
        d = np.load(restart, allow_pickle=False)
        step0 = int(d['step'])
        atoms = Atoms(numbers=d['numbers'], positions=d['x'], cell=d['cell'], pbc=True)
        atoms.set_masses(d['masses'])
        v_init = d['v']
        rng_state = json.loads(str(d['rng']))
        log('goes on from step %d of the earlier run' % step0)
    else:
        e, f, s, e1, e2 = pot(atoms)
        static_report('as received', atoms, e, f, s)
        log('  energy parts: model %.4f eV, D3 %.4f eV' % (e1, e2))
        if args.relax_steps > 0:
            from ase.optimize import LBFGS
            atoms.calc = ase_calc(pot)
            opt = LBFGS(atoms, logfile=os.path.join(args.out, 'relax.log'), maxstep=0.1)
            opt.run(fmax=args.relax_fmax, steps=args.relax_steps)
            e2_, f2_, s2_ = atoms.get_potential_energy(), atoms.get_forces(), voigt6(atoms.get_stress())
            atoms.calc = None
            static_report('after %d relaxation steps at fixed cell' % int(getattr(opt, 'nsteps', args.relax_steps)), atoms, e2_, f2_, s2_)
            log('  energy change by the relaxation: %.4f eV/atom' % ((e2_ - e) / len(atoms)))
        write_frame(os.path.join(args.out, 'start.extxyz'), atoms, 0, 0.0, append=False)
        for fn in ('traj.extxyz', 'thermo.csv'):
            p = os.path.join(args.out, fn)
            if os.path.exists(p):
                os.remove(p)
    if step0 >= args.steps:
        log('all %d steps were done before' % args.steps)
        return 0
    left = None
    if args.max_seconds:
        left = max(30.0, args.max_seconds - (time.time() - t_all))
    n0 = pot.n
    t0 = time.time()
    status, step, v = md_loop(pot, atoms, args.out, args.steps, args.dt, args.temp, args.tau_t, args.baro_rate,
                              args.baro_every, args.pressure * ATM_GPA, args.seed, log_every=args.log_every,
                              traj_every=args.traj_every, restart_every=args.restart_every, max_seconds=left,
                              v_init=v_init, step0=step0, rng_state=rng_state)
    dtw = time.time() - t0
    nev = max(1, pot.n - n0)
    log('MD %s at step %d of %d: %.1f s for %d steps, %.3f s per step (model %.3f, D3 %.3f)'
        % (status, step, args.steps, dtw, step - step0, dtw / max(1, step - step0), pot.t_mace / pot.n, pot.t_d3 / pot.n))
    ma, mr = pot.gpu_mem()
    log('GPU memory: %.2f GB in use at most, %.2f GB held' % (ma, mr))
    write_frame(os.path.join(args.out, 'last.extxyz'), atoms, step, step * args.dt * 1e-3, append=False)
    with open(os.path.join(args.out, 'status.json'), 'w') as fh:
        json.dump({'status': status, 'step': int(step), 'steps': int(args.steps), 'dt_fs': args.dt,
                   's_per_step': dtw / max(1, step - step0), 'evaluations': int(nev)}, fh)
    return {'done': 0, 'paused': 0, 'unstable': 3}[status]


# --------------------------------------------------------------------------------------------------- bench

def cmd_bench(args):
    from ase.io import read
    atoms = read(args.xyz, index=0)
    atoms.calc = None
    res = {'xyz': os.path.basename(args.xyz), 'n_atoms': len(atoms), 'dtype': args.dtype, 'cueq': bool(args.cueq),
           'head': args.head, 'device': args.device}
    log('### bench %s: dtype %s, cueq %s, head %s' % (res['xyz'], args.dtype, args.cueq, args.head))
    pot = make_potential(args)
    pot.d3 = None
    res['t_load'] = pot.t_load
    t0 = time.time()
    e, f, s, e1, e2 = pot(atoms)
    res['t_first'] = time.time() - t0
    static_report('model alone, as received', atoms, e, f, s)
    res['model'] = {'energy': e, 'force_rms': float(np.sqrt((f ** 2).sum(1).mean())), 'force_max': float(np.linalg.norm(f, axis=1).max()),
                    'stress_GPa': (s * EV_A3_TO_GPA).tolist()}
    np.save(args.out + '_forces_model.npy', f)
    rng = np.random.default_rng(7)
    x0 = atoms.get_positions()
    ts = []
    for k in range(args.n_eval):
        atoms.set_positions(x0 + 0.01 * rng.standard_normal(x0.shape))
        t0 = time.time()
        pot(atoms)
        ts.append(time.time() - t0)
    atoms.set_positions(x0)
    res['t_model'] = float(np.median(ts))
    ma, mr = pot.gpu_mem(reset=True)
    res['mem_model_GB'] = [ma, mr]
    log('model alone: load %.1f s, first evaluation %.2f s, then %.3f s per evaluation (median of %d); GPU memory %.2f GB in use at most, %.2f GB held'
        % (res['t_load'], res['t_first'], res['t_model'], args.n_eval, ma, mr))
    if not args.mock and not args.no_d3:
        from ase.calculators.calculator import all_changes
        res['d3'] = {}
        for cut in args.d3_cutoffs:
            key = '%.2f' % cut
            try:
                pot.gpu_mem(reset=True)
                r3 = {}
                for label, skin in (('fresh', 0.0), ('kept', args.d3_skin)):
                    calc = make_d3(args.device, args.dtype, cut, skin)
                    atoms.set_positions(x0)
                    t0 = time.time()
                    ed, fd, sd = d3_eval(calc, atoms)
                    tf = time.time() - t0
                    ts = []
                    rngd = np.random.default_rng(5)
                    for k in range(args.n_eval):
                        atoms.set_positions(x0 + 0.01 * rngd.standard_normal(x0.shape))
                        t0 = time.time()
                        el, fl, sl = d3_eval(calc, atoms)
                        ts.append(time.time() - t0)
                    atoms.set_positions(x0)
                    r3[label] = {'energy': ed, 'force_rms': float(np.sqrt((fd ** 2).sum(1).mean())),
                                 'stress_GPa': (sd * EV_A3_TO_GPA).tolist(), 't_first': tf, 't': float(np.median(ts)),
                                 'last': [el, fl, sl]}
                    del calc
                ma, mr = pot.gpu_mem(reset=True)
                dl = [abs(r3['fresh']['last'][0] - r3['kept']['last'][0]), float(np.abs(r3['fresh']['last'][1] - r3['kept']['last'][1]).max()),
                      float(np.abs(r3['fresh']['last'][2] - r3['kept']['last'][2]).max()) * EV_A3_TO_GPA]
                for label in r3:
                    del r3[label]['last']
                res['d3'][key] = {'fresh': r3['fresh'], 'kept': r3['kept'], 'mem_GB': [ma, mr], 'kept_minus_fresh': dl,
                                  't': r3['kept']['t'], 'energy': r3['fresh']['energy']}
                np.save(args.out + '_forces_d3_%s.npy' % key, fd)
                log('D3(BJ) with cutoff %.2f A: E %.4f eV, force rms %.4f eV/A, stress xx %.3f yy %.3f zz %.3f GPa; list made afresh: first %.2f s, then %.3f s '
                    'per evaluation; list kept (skin %.1f A): first %.2f s, then %.3f s; kept against fresh: energy %.1e eV, force %.1e eV/A, stress %.1e GPa; '
                    'GPU memory %.2f GB at most'
                    % (cut, r3['fresh']['energy'], r3['fresh']['force_rms'], *(np.array(r3['fresh']['stress_GPa'])[:3]), r3['fresh']['t_first'],
                       r3['fresh']['t'], args.d3_skin, r3['kept']['t_first'], r3['kept']['t'], dl[0], dl[1], dl[2], ma))
            except Exception as ex:  # an out-of-memory error must not stop the other cutoffs
                res['d3'][key] = {'error': repr(ex)[:300]}
                log('D3(BJ) with cutoff %.2f A failed: %s' % (cut, repr(ex)[:300]))
                pot.gpu_mem(reset=True)
        pot.set_d3(args.d3_cutoffs[-1])
    if args.md_steps > 0:
        out = args.out + '_md'
        os.makedirs(out, exist_ok=True)
        set_masses(atoms, args.h_mass)
        pot.t_mace = pot.t_d3 = 0.0
        pot.n = 0
        t0 = time.time()
        status, step, v = md_loop(pot, atoms, out, args.md_steps, args.dt, args.temp, args.tau_t, args.baro_rate,
                                  args.baro_every, args.pressure * ATM_GPA, args.seed, log_every=5, traj_every=0,
                                  restart_every=10 ** 9, quiet=True)
        dtw = time.time() - t0
        res['md'] = {'status': status, 'steps': int(step), 's_per_step': dtw / max(1, step), 't_model': pot.t_mace / pot.n,
                     't_d3': pot.t_d3 / pot.n, 'd3_cutoff': pot.d3_cutoff}
        log('MD check, %d steps of %.2f fs with D3 cutoff %s: %s, %.3f s per step (model %.3f, D3 %.3f)'
            % (step, args.dt, pot.d3_cutoff, status, res['md']['s_per_step'], res['md']['t_model'], res['md']['t_d3']))
        rows = list(csv.DictReader(open(os.path.join(out, 'thermo.csv'))))
        if rows:
            log('  first logged step: T %s K, d002 %s A; last: T %s K, d002 %s A, p %s %s %s GPa'
                % (rows[0]['T_K'], rows[0]['d002_A'], rows[-1]['T_K'], rows[-1]['d002_A'], rows[-1]['pxx_GPa'], rows[-1]['pyy_GPa'], rows[-1]['pzz_GPa']))
    ma, mr = pot.gpu_mem()
    res['mem_all_GB'] = [ma, mr]
    with open(args.out + '.json', 'w') as fh:
        json.dump(res, fh, indent=1)
    log('bench done: %s.json' % args.out)
    return 0


# ---------------------------------------------------------------------------------------------------- tiny

def water_box(n_side=2, box=6.21, seed=3):
    from ase import Atoms
    from ase.build import molecule
    rng = np.random.default_rng(seed)
    mol = molecule('H2O')
    mol.translate(-mol.get_center_of_mass())
    pos, sym = [], []
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                mm = mol.copy()
                mm.rotate(float(rng.uniform(0, 360)), rng.standard_normal(3))
                shift = (np.array([i, j, k]) + 0.5) * box / n_side + 0.15 * rng.standard_normal(3)
                pos.extend((mm.get_positions() + shift).tolist())
                sym.extend(mm.get_chemical_symbols())
    cell = np.array([[box, 0.0, 0.0], [0.0, box, 0.0], [-0.5, 0.0, box]])
    return Atoms(sym, positions=pos, cell=cell, pbc=True)


def numerical_stress(pot, atoms, d=1e-4):
    """Stress from central differences of the energy with respect to strain (Voigt, eV/A3)."""
    cell0 = atoms.get_cell().array.copy()
    vol = abs(np.linalg.det(cell0))
    st = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            es = []
            for sgn in (+1, -1):
                eps = np.eye(3)
                if i == j:
                    eps[i, i] += sgn * d
                else:
                    eps[i, j] += sgn * d / 2
                    eps[j, i] += sgn * d / 2
                at = atoms.copy()
                at.set_cell(cell0 @ eps, scale_atoms=True)
                es.append(pot(at)[0])
            st[i, j] = st[j, i] = (es[0] - es[1]) / (2 * d * vol)
    return voigt6(st)


def cmd_tiny(args):
    atoms = water_box() if not args.mock else None
    if args.mock:
        from ase.build import bulk
        atoms = bulk('Ar', 'fcc', a=5.3, cubic=True).repeat((3, 3, 3))
        atoms.rattle(0.05, seed=1)
    log('### tiny test: %d atoms, cell volume %.1f A3' % (len(atoms), atoms.get_volume()))
    pot = make_potential(args)
    log('potential loaded in %.1f s' % pot.t_load)
    t0 = time.time()
    e, f, s, e1, e2 = pot(atoms)
    log('first evaluation %.2f s' % (time.time() - t0))
    static_report('tiny', atoms, e, f, s)
    log('  energy parts: model %.5f eV, D3 %.5f eV; sum of the forces %s' % (e1, e2, np.array2string(f.sum(0), precision=5)))
    sn = numerical_stress(pot, atoms)
    log('  stress from the calculator (GPa): %s' % np.array2string(s * EV_A3_TO_GPA, precision=4))
    log('  stress from strain derivatives (GPa): %s' % np.array2string(sn * EV_A3_TO_GPA, precision=4))
    dmax = float(np.abs(s - sn).max() * EV_A3_TO_GPA)
    log('  largest difference %.4f GPa: %s' % (dmax, 'the stress is consistent with the energy' if dmax < 0.02 + 0.01 * float(np.abs(sn).max() * EV_A3_TO_GPA) else 'THE STRESS DOES NOT MATCH THE ENERGY'))
    k = 5
    d = 1e-3
    fn = np.zeros(3)
    for c in range(3):
        ep = []
        for sgn in (+1, -1):
            at = atoms.copy()
            p = at.get_positions()
            p[k, c] += sgn * d
            at.set_positions(p)
            ep.append(pot(at)[0])
        fn[c] = -(ep[0] - ep[1]) / (2 * d)
    log('  force on atom %d: calculator %s, from energy differences %s' % (k, np.array2string(f[k], precision=4), np.array2string(fn, precision=4)))
    out = args.out
    os.makedirs(out, exist_ok=True)
    write_frame(os.path.join(out, 'box.extxyz'), atoms, 0, 0.0, append=False)
    if not args.mock and not args.no_d3:
        for cut in (pot.d3_cutoff, 12.0):
            worst, nb, nc = check_kept_list(args.device, args.dtype, cut, max(args.d3_skin, 0.5), atoms)
            log('  D3 with a kept neighbour list (cutoff %.2f A, skin %.2f A) against a fresh list, %d calls, %d lists made: largest differences '
                'energy %.2e eV, force %.2e eV/A, stress %.2e GPa: %s' % (cut, max(args.d3_skin, 0.5), nc, nb, worst[0], worst[1], worst[2],
                                                                    'the same' if worst[0] < 1e-6 and worst[1] < 1e-6 and worst[2] < 1e-5 else 'THEY DIFFER'))
    set_masses(atoms, args.h_mass)
    status, step, v = md_loop(pot, atoms, out, args.md_steps, args.dt, args.temp, args.tau_t, args.baro_rate, args.baro_every,
                              args.pressure * ATM_GPA, args.seed, log_every=1, traj_every=5, restart_every=10)
    log('MD of %d steps: %s' % (step, status))
    d = np.load(os.path.join(out, 'restart.npz'), allow_pickle=False)
    log('restart file: step %d, %d atoms; thermo lines %d' % (int(d['step']), len(d['x']), sum(1 for _ in open(os.path.join(out, 'thermo.csv'))) - 1))
    log('tiny test done')
    return 0


# ------------------------------------------------------------------------------------------------- analyse

def bonding(at):
    """Bonding from geometry: each H belongs to its nearest O if that is closer than 1.3 A; Si-O bonds below 2.0 A."""
    from ase.neighborlist import neighbor_list
    sym = np.array(at.get_chemical_symbols())
    n = len(at)
    is_si, is_o, is_h = sym == 'Si', sym == 'O', sym == 'H'
    i, j, d = neighbor_list('ijd', at, {('Si', 'O'): 2.0, ('O', 'H'): 1.3, ('H', 'H'): 0.95, ('Si', 'H'): 1.7})
    n_si_of_o = np.zeros(n, int)
    n_o_of_si = np.zeros(n, int)
    n_h_of_o = np.zeros(n, int)
    best = {}
    h2 = 0
    sih = 0
    pairs = []
    for a, b, dd in zip(i, j, d):
        if is_si[a] and is_o[b]:
            n_o_of_si[a] += 1
            n_si_of_o[b] += 1
            pairs.append((a, b))
        elif is_h[a] and is_o[b]:
            if a not in best or dd < best[a][1]:
                best[a] = (b, dd)
        elif is_h[a] and is_h[b] and a < b:
            h2 += 1
        elif is_si[a] and is_h[b]:
            sih += 1
    for a, (b, dd) in best.items():
        n_h_of_o[b] += 1
    qn = np.zeros(n, int)
    for a, b in pairs:
        if n_si_of_o[b] >= 2:
            qn[a] += 1
    si = np.where(is_si)[0]
    oc = {}
    for k in np.where(is_o)[0]:
        key = (min(int(n_si_of_o[k]), 3), min(int(n_h_of_o[k]), 3))
        oc[key] = oc.get(key, 0) + 1
    frac = at.get_scaled_positions(wrap=True)
    ca = sym == 'Ca'
    return {'si_not4': int((n_o_of_si[si] != 4).sum()), 'q3': int((qn[si] == 3).sum()), 'q4': int((qn[si] == 4).sum()),
            'q2': int((qn[si] == 2).sum()), 'n_si': int(len(si)), 'sio_bonds': len(pairs),
            'h2o': oc.get((0, 2), 0), 'sioh': oc.get((1, 1), 0), 'oh_free': oc.get((0, 1), 0), 'h3o': oc.get((0, 3), 0),
            'sioh2': oc.get((1, 2), 0), 'bo_h': oc.get((2, 1), 0), 'o_bare': oc.get((0, 0), 0),
            'h_no_o': int(is_h.sum() - len(best)), 'h2': h2, 'sih': sih,
            'ca_order': float(abs(np.exp(2j * np.pi * 2 * frac[ca, 2]).mean())) if ca.any() else float('nan')}


def cmd_analyse(args):
    from ase.io import read
    out = {}
    rows = list(csv.DictReader(open(os.path.join(args.run, 'thermo.csv'))))
    t = np.array([float(r['t_ps']) for r in rows])
    cols = ['T_K', 'a_A', 'b_A', 'c_A', 'vol_A3', 'd002_A', 'pxx_GPa', 'pyy_GPa', 'pzz_GPa', 'syz_GPa', 'sxz_GPa', 'sxy_GPa', 'epot_eV']
    dat = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    t_end = float(t[-1])
    out['t_end_ps'] = t_end
    log('### analysis of %s: %d logged steps, %.3f ps' % (args.run, len(rows), t_end))
    parts = {'first quarter': (0.0, 0.25), 'second quarter': (0.25, 0.5), 'third quarter': (0.5, 0.75),
             'last quarter': (0.75, 1.0), 'second half': (0.5, 1.0)}
    nx, ny = args.cells
    for name, (lo, hi) in parts.items():
        msk = (t > lo * t_end) & (t <= hi * t_end)
        if msk.sum() < 2:
            continue
        r = {c: (float(dat[c][msk].mean()), float(dat[c][msk].std())) for c in cols}
        out[name] = r
        log('  %-14s T %6.1f K | a %.4f b %.4f A per cell | c %.3f A | d002 %.3f +- %.3f A | volume %.1f A3 | p %.3f %.3f %.3f GPa | shear yz %.3f xz %.3f xy %.3f GPa'
            % (name, r['T_K'][0], r['a_A'][0] / nx, r['b_A'][0] / ny, r['c_A'][0], r['d002_A'][0], r['d002_A'][1], r['vol_A3'][0],
               r['pxx_GPa'][0], r['pyy_GPa'][0], r['pzz_GPa'][0], r['syz_GPa'][0], r['sxz_GPa'][0], r['sxy_GPa'][0]))
    msk = t > 0.5 * t_end
    if msk.sum() > 3:
        slope = float(np.polyfit(t[msk], dat['d002_A'][msk], 1)[0])
        out['d002_slope_A_per_ps'] = slope
        log('  trend of d002 over the second half: %+.4f A per ps' % slope)
    frames = []
    for name in ('start.extxyz', 'traj.extxyz'):
        p = os.path.join(args.run, name)
        if os.path.exists(p):
            frames.extend(read(p, index=':'))
    log('  bonding in %d frames (start, then every stored frame); the first and the last, then the range over the second half' % len(frames))
    bl = [bonding(f) for f in frames]
    keys = ['h2o', 'sioh', 'oh_free', 'h3o', 'sioh2', 'bo_h', 'o_bare', 'h_no_o', 'h2', 'sih', 'si_not4', 'q2', 'q3', 'q4', 'sio_bonds']
    half = bl[len(bl) // 2:]
    for k in keys:
        vals = [b[k] for b in half]
        log('    %-10s start %5d | last %5d | second half: min %5d, max %5d, mean %8.2f' % (k, bl[0][k], bl[-1][k], min(vals), max(vals), float(np.mean(vals))))
    log('    Ca layer order: start %.3f, last %.3f' % (bl[0]['ca_order'], bl[-1]['ca_order']))
    out['bonding_start'] = bl[0]
    out['bonding_last'] = bl[-1]
    out['bonding_second_half_mean'] = {k: float(np.mean([b[k] for b in half])) for k in keys}
    out['bonding_second_half_max'] = {k: int(max(b[k] for b in half)) for k in keys}
    out['bonding_second_half_min'] = {k: int(min(b[k] for b in half)) for k in keys}
    with open(os.path.join(args.run, 'analysis.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return 0


# ---------------------------------------------------------------------------------------------------- main

def add_common(p):
    p.add_argument('--model', default='mh-1', help='keyword of mace_mp (mh-1: MACE-MH-1) or the path of a model file')
    p.add_argument('--head', default='omat_pbe', help='head of a model with several heads; "none" for a model with one head')
    p.add_argument('--dtype', default='float64', choices=['float32', 'float64'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--cueq', action='store_true')
    p.add_argument('--no-d3', action='store_true')
    p.add_argument('--d3-cutoff', type=float, default=None, help='A; default 40 Bohr')
    p.add_argument('--d3-skin', type=float, default=1.0, help='A; 0 makes the D3 neighbour list afresh at every call')
    p.add_argument('--mock', action='store_true', help='Lennard-Jones stand-in, for testing the driver only')
    p.add_argument('--dt', type=float, default=0.5, help='fs')
    p.add_argument('--temp', type=float, default=300.0)
    p.add_argument('--tau-t', type=float, default=100.0, help='fs')
    p.add_argument('--pressure', type=float, default=1.0, help='atm')
    p.add_argument('--baro-rate', type=float, default=0.05, help='strain rate per GPa of pressure difference, 1/(GPa ps); 0 keeps the cell')
    p.add_argument('--baro-every', type=int, default=10)
    p.add_argument('--h-mass', type=float, default=0.0, help='mass for H in amu; 0 keeps 1.008')
    p.add_argument('--seed', type=int, default=20261209)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('tiny')
    add_common(p)
    p.add_argument('--out', required=True)
    p.add_argument('--md-steps', type=int, default=20)
    p.set_defaults(func=cmd_tiny)
    p = sub.add_parser('bench')
    add_common(p)
    p.add_argument('--xyz', required=True)
    p.add_argument('--out', required=True, help='prefix of the output files')
    p.add_argument('--n-eval', type=int, default=5)
    p.add_argument('--d3-cutoffs', type=float, nargs='+', default=[21.167, 12.0])
    p.add_argument('--md-steps', type=int, default=20)
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser('run')
    add_common(p)
    p.add_argument('--xyz', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--relax-steps', type=int, default=100)
    p.add_argument('--relax-fmax', type=float, default=0.05)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--traj-every', type=int, default=100)
    p.add_argument('--restart-every', type=int, default=200)
    p.add_argument('--max-seconds', type=float, default=None)
    p.add_argument('--fresh', action='store_true')
    p.set_defaults(func=cmd_run)
    p = sub.add_parser('analyse')
    p.add_argument('--run', required=True)
    p.add_argument('--cells', type=int, nargs=2, default=[1, 1],
                   help='unit cells along a and b in a supercell: the lengths a and b are then printed per unit cell')
    p.set_defaults(func=cmd_analyse)
    args = ap.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == '__main__':
    main()
