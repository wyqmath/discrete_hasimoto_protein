"""
Core mathematical library for the discrete Hasimoto framework
applied to protein backbone geometry.

Shared functions used by both Paper 1 and Paper 2.
"""
from .hasimoto_math import (
    parse_pdb,
    compute_geometry,
    compute_beta,
    hasimoto_transform,
    decompose_veff,
    integrability_error,
    compute_veff_direct,
    reconstruct_3d,
    kabsch_rmsd,
    ideal_helix,
    full_analysis,
)

__all__ = [
    'parse_pdb',
    'compute_geometry',
    'compute_beta',
    'hasimoto_transform',
    'decompose_veff',
    'integrability_error',
    'compute_veff_direct',
    'reconstruct_3d',
    'kabsch_rmsd',
    'ideal_helix',
    'full_analysis',
]

