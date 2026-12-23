"""Crystal structures of minerals (CIF files) as heavy-atom structures with oxygen labels.

A CIF file gives the cell, the symmetry operations and one line per site: position, element, occupancy and, in
the files that the Crystallography Open Database derives from the American Mineralogist database, the number
of hydrogen atoms attached to an oxygen. This module expands the sites over the cell, builds a supercell,
picks an ordered arrangement where sites are partly occupied, and labels every O as bare, hydroxyl or water:
from the file where it says so, from the H positions where they are given, and from bond valences otherwise.
"""
import re

import numpy as np
import torch

from .elements import MASS
from .geometry import pair_distances, pair_index, perpendicular_widths
from .protonate import assign_labels, charge_balance, neutral_h

HEAVY = ("Ca", "Si", "Al", "O")
# two atoms closer than this cannot both be there (A); used to choose among partly occupied positions
D_MIN = {("Ca", "Ca"): 3.0, ("Ca", "Si"): 2.7, ("Al", "Ca"): 2.7, ("Si", "Si"): 2.5, ("Al", "Si"): 2.5, ("Al", "Al"): 2.5,
         ("Ca", "O"): 2.0, ("O", "Si"): 1.4, ("Al", "O"): 1.5, ("O", "O"): 2.2,
         ("H", "H"): 1.4, ("H", "O"): 0.7, ("Ca", "H"): 2.0, ("H", "Si"): 1.8, ("Al", "H"): 1.8}
# bond valence parameters of Brese and O'Keeffe (1991): s = exp((R0 - d) / 0.37)
BV_R0 = {"Ca": 1.967, "Si": 1.624, "Al": 1.651}
BV_B, BV_RMAX, BV_H, BV_SIGMA = 0.37, 3.2, 0.85, 0.25


def cif_blocks(text):
    """Minimal CIF reader: {name: value} for single items and {name: [values]} for the columns of loops."""
    tokens = []
    lines = text.replace("\r", "").split("\n")
    k = 0
    while k < len(lines):
        ln = lines[k]
        if ln.startswith(";"):
            buf = [ln[1:]]
            k += 1
            while k < len(lines) and not lines[k].startswith(";"):
                buf.append(lines[k])
                k += 1
            tokens.append(("v", "\n".join(buf).strip()))
            k += 1
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'(?=\s|$)|\"(?:[^\"]|\"(?=\S))*\"(?=\s|$)|\S+", ln):
            tok = m.group(0)
            if tok.startswith("#"):
                break
            if tok[0] in "'\"" and len(tok) >= 2 and tok[-1] == tok[0]:
                tokens.append(("v", tok[1:-1]))
            elif tok.lower() == "loop_":
                tokens.append(("loop", ""))
            elif tok.startswith("_"):
                tokens.append(("n", tok.lower()))
            elif tok.lower().startswith("data_"):
                tokens.append(("data", tok))
            else:
                tokens.append(("v", tok))
        k += 1
    out, k = {}, 0
    while k < len(tokens):
        kind, val = tokens[k]
        if kind == "loop":
            k += 1
            names = []
            while k < len(tokens) and tokens[k][0] == "n":
                names.append(tokens[k][1])
                k += 1
            values = []
            while k < len(tokens) and tokens[k][0] == "v":
                values.append(tokens[k][1])
                k += 1
            n = len(names)
            for c, name in enumerate(names):
                out[name] = values[c::n][:len(values) // n] if n else []
        elif kind == "n":
            if k + 1 < len(tokens) and tokens[k + 1][0] == "v":
                out[val] = tokens[k + 1][1]
                k += 2
            else:
                k += 1
        else:
            k += 1
    return out


def number(s, default=None):
    """'1.234(5)' -> 1.234; '?' and '.' give the default."""
    try:
        return float(str(s).split("(")[0])
    except ValueError:
        return default


def parse_symop(text):
    """'1/2+x,-y,z-1/4' -> (3x3 integer matrix, translation)."""
    rot, tr = np.zeros((3, 3)), np.zeros(3)
    parts = text.replace(" ", "").lower().split(",")
    if len(parts) != 3:
        raise ValueError("not a symmetry operation: %r" % text)
    for r, part in enumerate(parts):
        for sign, coef, axis, num, den in re.findall(r"([+-]?)(?:(\d+(?:\.\d+)?)\*?)?([xyz])|([+-]?\d+(?:\.\d+)?)(?:/(\d+))?", part):
            if axis:
                rot[r, "xyz".index(axis)] += (-1.0 if sign == "-" else 1.0) * (float(coef) if coef else 1.0)
            elif num:
                tr[r] += float(num) / (float(den) if den else 1.0)
    return rot, tr


def cell_matrix(a, b, c, alpha, beta, gamma):
    """Rows = cell vectors, a along x, b in the xy plane."""
    al, be, ga = np.radians([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.array([[a, 0.0, 0.0], [b * np.cos(ga), b * np.sin(ga), 0.0], [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]])


ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr
Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb
Bi Po At Rn Fr Ra Ac Th Pa U Np Pu""".split())


def element_of(label, type_symbol=None):
    """Element of a site from its type symbol ('Ca2+', 'O2-') or, failing that, from its label ('Wat3', 'O-H6',
    'Ob2', 'Hw1'). D counts as H."""
    if type_symbol and type_symbol not in ("?", "."):
        m = re.match(r"([A-Z][a-z]?)", type_symbol.strip())
        if m:
            e = m.group(1)
            return "H" if e == "D" else e if e in ELEMENTS else e[0]
    s = (label or "").strip()
    if s.lower().startswith(("wat", "o-h", "oh", "ow")):
        return "O"
    m = re.match(r"([A-Z][a-z]?)", s)
    if not m:
        raise ValueError("no element for site %r" % label)
    e = m.group(1)
    if e == "D" or (e[0] == "D" and e not in ELEMENTS):
        return "H"
    if e in MASS:
        return e
    return e[0] if e[0] in MASS else e if e in ELEMENTS else e[0]


def read_cif(text):
    """-> dict: cell (3x3), ops [(rot, tr)], sites [dict(label, element, frac, occ, n_h)], names (mineral, reference,
    space group), h_from_file (the file gives the H attached to O)."""
    d = cif_blocks(text)
    try:
        par = [number(d["_cell_length_%s" % k]) for k in "abc"] + [number(d["_cell_angle_%s" % k]) for k in ("alpha", "beta", "gamma")]
    except KeyError as ex:
        raise ValueError("no cell in the file (%s)" % ex)
    ops = d.get("_space_group_symop_operation_xyz") or d.get("_symmetry_equiv_pos_as_xyz")
    if isinstance(ops, str):
        ops = [ops]
    if not ops:
        raise ValueError("no symmetry operations in the file")
    if "_atom_site_fract_x" not in d:
        raise ValueError("no atomic sites in the file")
    n = len(d["_atom_site_fract_x"])
    col = lambda name: d.get(name) if isinstance(d.get(name), list) and len(d.get(name)) == n else [None] * n
    labels, types, occ, att = col("_atom_site_label"), col("_atom_site_type_symbol"), col("_atom_site_occupancy"), col("_atom_site_attached_hydrogens")
    sites = []
    for k in range(n):
        frac = [number(d["_atom_site_fract_%s" % a][k]) for a in "xyz"]
        if any(v is None for v in frac):
            continue
        n_h = number(att[k]) if att[k] is not None else None
        sites.append(dict(label=labels[k] or "X%d" % k, element=element_of(labels[k], types[k]), frac=np.array(frac),
                          occ=number(occ[k], 1.0) if occ[k] is not None else 1.0, n_h=None if n_h is None else int(n_h)))
    authors = d.get("_publ_author_name") or [""]
    authors = [authors] if isinstance(authors, str) else authors
    ref = "%s, %s %s, %s (%s)" % (authors[0].split(",")[0], d.get("_journal_name_full", ""), d.get("_journal_volume", ""),
                                  d.get("_journal_page_first", ""), d.get("_journal_year", ""))
    return dict(cell=cell_matrix(*par), ops=[parse_symop(o) for o in ops], sites=sites,
                mineral=str(d.get("_chemical_name_mineral") or d.get("_chemical_name_common") or ""), reference=ref,
                space_group=str(d.get("_symmetry_space_group_name_h-m") or d.get("_space_group_name_h-m_alt") or "").replace(" ", ""),
                h_from_file=any(s["n_h"] for s in sites if s["element"] == "O"))


def expand(cif, tol=0.08):
    """All positions of the unit cell: element, fractional position, occupancy, site index, n_h. Images of one
    site that fall on each other (special positions) are kept once."""
    cell = cif["cell"]
    out = []
    for k, s in enumerate(cif["sites"]):
        kept = []
        for rot, tr in cif["ops"]:
            f = (rot @ s["frac"] + tr) % 1.0
            if any(np.linalg.norm(((f - g + 0.5) % 1.0 - 0.5) @ cell) < tol for g in kept):
                continue
            kept.append(f)
        out += [dict(element=s["element"], frac=f, occ=s["occ"], site=k, n_h=s["n_h"]) for f in kept]
    return out


def choose_supercell(cell, n_heavy, min_length=10.0, min_heavy=100, most=4):
    """Smallest diagonal supercell whose three widths are at least min_length and that holds min_heavy atoms."""
    best = None
    w = perpendicular_widths(torch.as_tensor(cell)).numpy()
    for na in range(1, most + 1):
        for nb in range(1, most + 1):
            for nc in range(1, most + 1):
                n = (na, nb, nc)
                ok = all(w[k] * n[k] >= min_length for k in range(3)) and n_heavy * na * nb * nc >= min_heavy
                lengths = [np.linalg.norm(cell[k]) * n[k] for k in range(3)]
                key = (not ok, na * nb * nc, max(lengths) / min(lengths))
                if best is None or key < best[0]:
                    best = (key, n)
    return best[1]


def supercell(positions, cell, n):
    """Positions of the unit cell (list of dicts) -> arrays for the supercell: elements, Cartesian positions,
    occupancy, site index, n_h (-1 where the file says nothing), and the supercell matrix."""
    shifts = np.array([[i, j, k] for i in range(n[0]) for j in range(n[1]) for k in range(n[2])], dtype=float)
    frac = np.array([p["frac"] for p in positions])
    xyz = ((frac[None, :, :] + shifts[:, None, :]) @ cell).reshape(-1, 3)
    rep = lambda key, dtype: np.tile(np.array([p[key] if p[key] is not None else -1 for p in positions], dtype=dtype), len(shifts))
    big = cell * np.array(n, dtype=float)[:, None]
    return rep("element", object).astype(str), xyz, rep("occ", float), rep("site", int), rep("n_h", int), big


def _pairs(elements, xyz, cell, r_max):
    i, j, s = pair_index(torch.as_tensor(xyz), torch.as_tensor(cell), r_max)
    d = pair_distances(torch.as_tensor(xyz), torch.as_tensor(cell), i, j, s).numpy()
    return i.numpy(), j.numpy(), d


class _Limit(Exception):
    pass


def _search_clash_free(group, target, conflicts, blocked, rng, max_nodes=20000):
    """Depth-first search over the partly occupied positions for an arrangement in which no two atoms are too
    close and every site keeps its number of atoms. group[k] = site of position k, target[g] = atoms of site g,
    conflicts[k] = positions that cannot be occupied together with k, blocked[k] = k is too close to a fully
    occupied position. Returns a boolean array, or None if there is none (or the search was cut off)."""
    n = len(group)
    val = np.full(n, -1)
    members = {g: [k for k in range(n) if group[k] == g] for g in set(group)}
    need = {g: int(target[g]) for g in members}
    free = {g: len(members[g]) for g in members}
    nodes = [0]

    def assign(k, v, trail):
        if val[k] != -1:
            return val[k] == v
        g = group[k]
        val[k] = v
        trail.append(k)
        free[g] -= 1
        if v == 1:
            need[g] -= 1
            if need[g] < 0:
                return False
            for q in conflicts[k]:
                if not assign(q, 0, trail):
                    return False
        return need[g] <= free[g]

    def undo(trail):
        for k in reversed(trail):
            g = group[k]
            if val[k] == 1:
                need[g] += 1
            val[k] = -1
            free[g] += 1

    def forced(trail):
        changed = True
        while changed:
            changed = False
            for g in members:
                if free[g] and (need[g] == free[g] or need[g] == 0):
                    v = 1 if need[g] else 0
                    for k in members[g]:
                        if val[k] == -1:
                            if not assign(k, v, trail):
                                return False
                            changed = True
                if need[g] > free[g]:
                    return False
        return True

    def search():
        nodes[0] += 1
        if nodes[0] > max_nodes:
            raise _Limit()
        open_groups = [g for g in members if free[g]]
        if not open_groups:
            return all(need[g] == 0 for g in members)
        g = min(open_groups, key=lambda q: (free[q] - need[q], rng.random()))
        k = [q for q in members[g] if val[q] == -1][int(rng.integers(free[g]))]
        for v in ((1, 0) if rng.random() < need[g] / free[g] + 0.25 else (0, 1)):
            trail = []
            if assign(k, v, trail) and forced(trail) and search():
                return True
            undo(trail)
        return False

    first = []
    for k in range(n):
        if blocked[k] and not assign(k, 0, first):
            return None
    try:
        return val == 1 if forced(first) and search() else None
    except (_Limit, RecursionError):
        return None


def choose_occupied(elements, xyz, cell, occ, site, seed=0, sweeps=400, restarts=3, tries=40):
    """Which of the partly occupied positions hold an atom. Every site keeps round(occupancy x positions) atoms.
    First a search for an arrangement without any pair closer than D_MIN; if there is none, simulated annealing
    over swaps within a site keeps the number of such pairs small. Returns the mask of occupied positions and a
    dict with n_partial, n_kept, clashes (pairs too close among the occupied positions), rounding (largest
    difference, in atoms, between a site's exact and kept number) and exact (the search succeeded)."""
    keep = occ >= 0.999
    part = np.where(~keep)[0]
    info = dict(n_partial=int(len(part)), n_kept=0, clashes=0, rounding=0.0, exact=True)
    i, j, d = _pairs(elements, xyz, cell, max(D_MIN.values()) + 0.05)
    dmin = np.array([D_MIN.get(tuple(sorted((elements[a], elements[b]))), 1.0) for a, b in zip(i, j)])
    w = np.where(d < dmin, (1.0 - d / dmin) ** 2 + 1e-3, 0.0)
    m = (w > 0) & (i != j)
    i, j, w = i[m], j[m], w[m]
    if len(part):
        local = {int(p): k for k, p in enumerate(part)}
        adj = {int(p): [] for p in part}
        for a, b, v in zip(i, j, w):
            if a in adj:
                adj[int(a)].append((int(b), v))
            if b in adj:
                adj[int(b)].append((int(a), v))
        ids = list(np.unique(site[part]))
        groups = [part[site[part] == g] for g in ids]
        exact = [occ[g].sum() for g in groups]
        target = [int(np.floor(x + 0.5)) for x in exact]
        info["rounding"] = float(max(abs(x - t) for x, t in zip(exact, target)))
        rng = np.random.default_rng(seed)
        args = ([ids.index(site[p]) for p in part], target, [[local[q] for q, _ in adj[int(p)] if q in local] for p in part],
                [any(keep[q] for q, _ in adj[int(p)]) for p in part])
        found = None
        for _ in range(tries):                         # a search that runs into its limit starts again in another order
            found = _search_clash_free(*args, rng, max_nodes=20 * len(part) + 2000)
            if found is not None:
                break
        if found is not None:
            keep = keep.copy()
            keep[part[found]] = True
        else:
            info["exact"] = False
            movable = [k for k, (g, t) in enumerate(zip(groups, target)) if 0 < t < len(g)]
            best, best_e = None, np.inf
            for _ in range(restarts):
                on = keep.copy()
                for g, t in zip(groups, target):
                    on[rng.choice(g, size=t, replace=False)] = True
                cost = lambda p, skip=-1: sum(v for q, v in adj[p] if on[q] and q != skip)
                e = sum(v for a, b, v in zip(i, j, w) if on[a] and on[b])
                steps = sweeps * max(len(part), 5) if movable else 0
                for step in range(steps):
                    g = groups[movable[rng.integers(len(movable))]]
                    a = rng.choice(g[on[g]])
                    b = rng.choice(g[~on[g]])
                    de = cost(int(b), skip=int(a)) - cost(int(a))
                    temp = 0.3 * (0.003 ** (step / max(steps - 1, 1)))
                    if de <= 0 or rng.random() < np.exp(-de / temp):
                        on[a], on[b] = False, True
                        e += de
                if e < best_e - 1e-9:
                    best, best_e = on.copy(), e
            keep = best
        info["n_kept"] = int(keep[part].sum())
    info["clashes"] = int(sum(1 for a, b in zip(i, j) if keep[a] and keep[b]))
    return keep, info


def bond_valence_labels(elements, xyz, cell, given=None):
    """Labels (H per O: 0, 1, 2) from the bond valence that the cations give every O, chosen so that the cell is
    neutral. Returns labels for all atoms (-1 for cations) and the valence sums of the O atoms.

    given: labels from another source (the file, the H positions) that leave the cell charged. They are completed
    and not replaced: where hydrogen is missing every O keeps at least what it was given, where there is too much
    every O keeps at most that, and the difference goes where the bond valences ask for it."""
    el = np.asarray(elements)
    i, j, d = _pairs(el, xyz, cell, BV_RMAX)
    v = np.zeros(len(el))
    for a, b in ((i, j), (j, i)):
        m = (el[a] == "O") & np.isin(el[b], list(BV_R0))
        r0 = np.array([BV_R0[e] for e in el[b][m]])
        np.add.at(v, a[m], np.exp((r0 - d[m]) / BV_B))
    is_o = el == "O"
    c = np.arange(3)[None, :]
    logp = -((v[is_o][:, None] + BV_H * c - 2.0) ** 2) / (2.0 * BV_SIGMA ** 2)
    need = neutral_h(el[el != "H"])
    if given is not None:
        g = np.clip(np.asarray(given)[is_o], 0, 2)
        allowed = (c >= g[:, None]) if g.sum() <= need else (c <= g[:, None])
        logp = np.where(allowed, logp, -1e9)
    lab = np.full(len(el), -1)
    lab[is_o] = assign_labels(logp, need)
    return lab, v[is_o]


def labels_from_h(elements, xyz, cell, r_max=1.3):
    """H per O (capped at 2) from explicit H positions: every H belongs to its nearest O within r_max."""
    el = np.asarray(elements)
    lab = np.where(el == "O", 0, -1)
    i, j, d = _pairs(el, xyz, cell, r_max)
    ii, jj, dd = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, d])
    m = (el[ii] == "H") & (el[jj] == "O")
    order = np.argsort(dd[m], kind="stable")
    hi, oj = ii[m][order], jj[m][order]
    first = np.unique(hi, return_index=True)[1]
    np.add.at(lab, oj[first], 1)
    return np.where(el == "O", np.minimum(lab, 2), -1), int((el == "H").sum() - len(first))


def build(text, n=None, min_length=10.0, min_heavy=100, seed=0, labels="auto"):
    """CIF text -> dict with symbols, pos, cell (heavy atoms of a supercell), labels (H per O, -1 for cations) and
    a report: supercell, label source ('file', 'H sites' or 'bond valence'), agreement of the bond-valence labels
    with the others, charge, density, occupancy choice.

    With labels="auto", labels from the file or from the H positions that leave the cell charged are completed
    with bond valences (source 'file+bv' or 'H sites+bv'; the report counts the changed O atoms in n_completed
    and keeps the charge before in charge_source). Many files name the water but not the hydroxyl groups."""
    cif = read_cif(text)
    unit = expand(cif)
    other = sorted(set(p["element"] for p in unit) - set(HEAVY) - {"H"})
    if other:
        raise ValueError("elements outside Ca, Si, Al, O, H: %s" % " ".join(other))
    n_heavy = sum(p["occ"] for p in unit if p["element"] != "H")
    n = tuple(n) if n else choose_supercell(cif["cell"], n_heavy, min_length, min_heavy)
    el, xyz, occ, site, n_h, cell = supercell(unit, cif["cell"], n)
    has_h_sites = bool((el == "H").any())
    use_file = cif["h_from_file"] and labels in ("auto", "file")
    if use_file or labels == "bond valence":
        m = el != "H"                                  # the H positions are not needed
        el, xyz, occ, site, n_h = el[m], xyz[m], occ[m], site[m], n_h[m]
    keep, info = choose_occupied(el, xyz, cell, occ, site, seed=seed)
    el, xyz, n_h = el[keep], xyz[keep], n_h[keep]
    heavy = el != "H"
    bv, valence = bond_valence_labels(el[heavy], xyz[heavy], cell)
    if use_file:
        lab, source, lost = np.where(el == "O", np.clip(n_h, 0, 2), -1), "file", 0
    elif has_h_sites and labels in ("auto", "H sites"):
        lab, lost = labels_from_h(el, xyz, cell)
        lab, source = lab[heavy], "H sites"
    else:
        lab, source, lost = bv, "bond valence", 0
    el, xyz = el[heavy], xyz[heavy]
    is_o = el == "O"
    charge_source, n_completed = charge_balance(el, lab), 0
    if labels == "auto" and source != "bond valence" and charge_source != 0:
        done = bond_valence_labels(el, xyz, cell, given=lab)[0]
        n_completed, lab, source = int((done != lab).sum()), done, source + "+bv"
    count = {e: int((el == e).sum()) for e in HEAVY}
    h = int(np.clip(lab, 0, None).sum())
    mass = sum(MASS[e] * count[e] for e in HEAVY) + MASS["H"] * h
    report = dict(info, supercell=n, source=source, h_lost=lost, n_heavy=int(len(el)), n_h=h, count=count,
                  charge_source=charge_source, n_completed=n_completed,
                  charge=charge_balance(el, lab), density=mass / abs(np.linalg.det(cell)) * 1.66053907,
                  bv_agree=int((bv[is_o] == lab[is_o]).sum()), n_o=int(is_o.sum()),
                  o_labels=[int((lab[is_o] == k).sum()) for k in range(3)], valence=valence,
                  mineral=cif["mineral"], reference=cif["reference"], space_group=cif["space_group"])
    return dict(symbols=el, pos=xyz, cell=cell, labels=lab, report=report)
