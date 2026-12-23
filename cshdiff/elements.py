"""Element data used by the observables.

X-ray form factors: Waasmaier & Kirfel, Acta Cryst. A51, 416 (1995), five Gaussians plus a constant,
f0(s) = c + sum_i a_i exp(-b_i s^2) with s = sin(theta)/lambda = Q/(4 pi); neutral atoms.
Neutron coherent scattering lengths (fm): Sears, Neutron News 3, 26 (1992).
"""
import math
import torch

Z = {"H": 1, "D": 1, "O": 8, "Al": 13, "Si": 14, "Ca": 20}
MASS = {"H": 1.008, "D": 2.014, "O": 15.999, "Al": 26.9815, "Si": 28.085, "Ca": 40.078}
B_NEUTRON = {"H": -3.7409, "D": 6.6681, "O": 5.8037, "Al": 3.449, "Si": 4.15071, "Ca": 4.70}

# element: (c, [a_i], [b_i])
WK95 = {
    "H": (4.9e-05, [0.413048, 0.294953, 0.187491, 0.080701, 0.023736],
          [15.569946, 32.398468, 5.711404, 61.889874, 1.334118]),
    "O": (0.027014, [2.960427, 2.508818, 0.637853, 0.722838, 1.142756],
          [14.182259, 5.936858, 0.112726, 34.958481, 0.39024]),
    "Al": (0.139509, [4.730796, 2.313951, 1.54198, 1.117564, 3.154754],
           [3.628931, 43.051167, 0.09596, 108.932388, 1.555918]),
    "Si": (0.145073, [5.275329, 3.191038, 1.511514, 1.356849, 2.519114],
           [2.631338, 33.730728, 0.081119, 86.288643, 1.170087]),
    "Ca": (0.196255, [8.593655, 1.477324, 1.436254, 1.182839, 7.113258],
           [10.460644, 0.041891, 81.390381, 169.847839, 0.688098]),
}
WK95["D"] = WK95["H"]

AMU_PER_A3_TO_G_PER_CM3 = 1.66053907


def xray_form_factor(symbol, q):
    """f0(Q) for Q in 1/Angstrom (tensor)."""
    c, a, b = WK95[symbol]
    s2 = (q / (4.0 * math.pi)) ** 2
    f = torch.full_like(q, c)
    for ai, bi in zip(a, b):
        f = f + ai * torch.exp(-bi * s2)
    return f
