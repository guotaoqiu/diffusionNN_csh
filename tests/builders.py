"""Test structures with known answers."""
import numpy as np
from ase import Atoms
from ase.spacegroup import crystal


def quartz():
    # alpha-quartz, P3_2 21 (No. 154): Si-O 1.604 and 1.613 A, every Si is Q4
    return crystal(["Si", "O"], [(0.4697, 0.0, 2 / 3), (0.4135, 0.2669, 0.1191 + 2 / 3)], spacegroup=154,
                   cellpar=[4.9134, 4.9134, 5.4052, 90, 90, 120])


def portlandite():
    return crystal(["Ca", "O", "H"], [(0, 0, 0), (1 / 3, 2 / 3, 0.2341), (1 / 3, 2 / 3, 0.4248)], spacegroup=164,
                   cellpar=[3.5918, 3.5918, 4.9063, 90, 90, 120])


def corundum():
    return crystal(["Al", "O"], [(0, 0, 0.35216), (0.30624, 0, 0.25)], spacegroup=167,
                   cellpar=[4.7589, 4.7589, 12.991, 90, 90, 120])


def _answers(lengths, al_at, al_extra, convention, n_si):
    """Exact Q fractions, Q(mAl) table and chain sizes. convention "all": every Al is a chain member;
    "IV": an Al with extra ligands (five- or six-coordinated) is not, so it cuts its chain."""
    q = np.zeros(5); q_al = np.zeros((5, 3)); sizes = []
    for c, n in enumerate(lengths):
        kind = []
        for k in range(n):
            if not al_at.get((c, k)):
                kind.append("Si")
            elif convention == "all" or not al_extra.get((c, k)):
                kind.append("Al")
            else:
                kind.append(None)
        for k in range(n):
            if kind[k] != "Si":
                continue
            nbr = [kk for kk in (k - 1, k + 1) if 0 <= kk < n and kind[kk]]
            m = sum(1 for kk in nbr if kind[kk] == "Al")
            q[len(nbr)] += 1; q_al[len(nbr), m] += 1
        seg = []
        for k in range(n + 1):
            if k < n and kind[k]:
                seg.append(kind[k])
            else:
                if "Si" in seg:
                    sizes.append(len(seg))
                seg = []
    return dict(q=q / n_si, q_al=q_al / n_si, mcl_chains=float(np.mean(sizes)), chain_sizes=sorted(sizes, reverse=True))


def chains(lengths, al_at=None, box=60.0, silanol_every=0, n_water=0, n_caoh=0, seed=0, al_extra=None):
    """Straight chains of corner-sharing tetrahedra. lengths: tetrahedra per chain.
    al_at: {(chain, position): True} replaces that tetrahedral site by Al.
    al_extra: {(chain, position): k} gives that Al k more hydroxyl ligands (k = 1: five-, 2: six-coordinated).
    Returns Atoms plus a dict with the exact answers (key "iv": the answers when only four-coordinated
    Al counts as a chain member)."""
    L, yb = 3.10, np.sqrt(1.62 ** 2 - 1.55 ** 2)
    sym, pos = [], []
    al_at = al_at or {}
    al_extra = al_extra or {}
    n_sioh = 0
    for c, n in enumerate(lengths):
        origin = np.array([5.0, 6.0 + 9.0 * (c % 5), 6.0 + 9.0 * (c // 5)])
        for k in range(n):
            t = origin + np.array([k * L, 0, 0])
            sym.append("Al" if al_at.get((c, k)) else "Si"); pos.append(t)
            for sgn in (+1, -1):                                   # two non-bridging O
                o = t + np.array([0, -0.9, sgn * 1.347])
                sym.append("O"); pos.append(o)
                if silanol_every and sgn > 0 and k % silanol_every == 0 and not al_at.get((c, k)):
                    sym.append("H"); pos.append(o + np.array([0, -0.6, 0.762])); n_sioh += 1
            for e in range(al_extra.get((c, k), 0) if al_at.get((c, k)) else 0):   # extra OH on the Al, 1.90 A away
                sgn = 1 - 2 * e
                o = t + np.array([0, 1.52, sgn * 1.14])
                sym += ["O", "H"]; pos += [o, o + np.array([0, 0.6, sgn * 0.762])]
            if k < n - 1:                                          # bridging O to the next tetrahedron
                sym.append("O"); pos.append(t + np.array([L / 2, yb, 0]))
            if k == 0:                                             # terminal O at the chain start
                sym.append("O"); pos.append(t + np.array([-1.2, np.sqrt(1.62 ** 2 - 1.44), 0]))
            if k == n - 1:                                         # terminal O at the chain end
                sym.append("O"); pos.append(t + np.array([+1.2, np.sqrt(1.62 ** 2 - 1.44), 0]))
    rng = np.random.default_rng(seed)
    base = np.array([5.0, 5.0, box - 12.0])
    for w in range(n_water):
        o = base + np.array([4.0 * (w % 10), 4.0 * (w // 10), 0.0])
        sym += ["O", "H", "H"]; pos += [o, o + [0.757, 0.586, 0], o + [-0.757, 0.586, 0]]
    for w in range(n_caoh):
        ca = base + np.array([4.0 * (w % 10), 4.0 * (w // 10), 6.0])
        sym += ["Ca", "O", "H", "O", "H"]
        pos += [ca, ca + [2.35, 0, 0], ca + [3.32, 0, 0], ca + [-2.35, 0, 0], ca + [-3.32, 0, 0]]
    atoms = Atoms(sym, positions=np.array(pos), cell=[box] * 3, pbc=True)
    n_si = sym.count("Si")
    truth = _answers(lengths, al_at, al_extra, "all", n_si)
    truth.update(n_si=n_si, sioh_si=n_sioh / n_si, h2o_si=n_water / n_si, caoh_ca=2.0 if n_caoh else 0.0,
                 iv=_answers(lengths, al_at, al_extra, "IV", n_si))
    return atoms, truth
