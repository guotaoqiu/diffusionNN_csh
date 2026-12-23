"""cshdiff: a diffusion model for the atomic structure of C-S-H and C-A-S-H, with differentiable observables.

In PyTorch: the observables (pair distribution function, silicate Q species, aluminium coordination,
hydroxyl and water, density), an equivariant denoiser for the heavy atoms, the noise process in a fixed
periodic cell with guidance by an observable, the rule that finds the main layers of a tobermorite-like
structure, the placement of hydrogen, and the reading of mineral CIF files.
"""
__version__ = "0.1.0"

SYMBOLS = ("Ca", "Si", "Al", "O", "H")  # project-wide species order
