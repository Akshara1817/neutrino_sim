"""Small Lorentz-kinematics helpers shared by the bound-proton models."""

from __future__ import annotations

import math

import numpy as np

from ibd_simulation import M_P, Spectrum


def supernova_spectrum(
    e_min: float = 30.0,
    e_max: float = 80.0,
    n_points: int = 60,
    mean_energy: float = 35.0,
    alpha: float = 2.3,
) -> Spectrum:
    """Return a normalized-shape, pinched supernova-like spectrum."""
    if e_min <= 0 or e_max <= e_min or n_points < 2 or mean_energy <= 0 or alpha <= 0:
        raise ValueError("Invalid supernova spectrum parameters.")
    energy = np.linspace(e_min, e_max, n_points)
    flux = (energy / mean_energy) ** alpha * np.exp(-(alpha + 1.0) * energy / mean_energy)
    flux /= flux.max()
    return Spectrum(energy_mev=energy, relative_flux=flux)


def lorentz_boost(energy: float, momentum: np.ndarray, beta: np.ndarray) -> tuple[float, np.ndarray]:
    """Boost a four-vector (energy, momentum) by velocity beta, with c = 1."""
    beta_squared = float(np.dot(beta, beta))
    if beta_squared < 1e-12:
        return energy, momentum.copy()
    if beta_squared >= 1.0:
        raise ValueError("Lorentz boost velocity must be less than the speed of light.")
    gamma = 1.0 / math.sqrt(1.0 - beta_squared)
    beta_dot_p = float(np.dot(beta, momentum))
    energy_out = gamma * (energy + beta_dot_p)
    momentum_out = momentum + (((gamma - 1.0) / beta_squared) * beta_dot_p + gamma * energy) * beta
    return energy_out, momentum_out


def rotate_to_axis(momentum_magnitude: float, cos_theta: float, phi: float, axis: np.ndarray) -> np.ndarray:
    """Build a vector at (cos_theta, phi) around a given axis."""
    if not -1.0 <= cos_theta <= 1.0:
        raise ValueError("cos_theta must be between -1 and 1.")
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm == 0.0:
        raise ValueError("Rotation axis must be nonzero.")
    unit_axis = axis / axis_norm
    reference = np.array([1.0, 0.0, 0.0]) if abs(unit_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(unit_axis, reference)
    first /= float(np.linalg.norm(first))
    second = np.cross(unit_axis, first)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta**2))
    return momentum_magnitude * (
        sin_theta * math.cos(phi) * first
        + sin_theta * math.sin(phi) * second
        + cos_theta * unit_axis
    )


def proton_beta(proton_momentum: np.ndarray) -> np.ndarray:
    """Return the velocity of an on-shell proton in units of c."""
    proton_energy = math.sqrt(M_P**2 + float(np.dot(proton_momentum, proton_momentum)))
    return proton_momentum / proton_energy
