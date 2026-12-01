"""Fermi-gas bound-proton IBD event generation prototype."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ibd_simulation import (
    Event,
    IBD_THRESHOLD,
    M_E,
    M_N,
    Spectrum,
    _sample_cos_theta,
    positron_energy_mev,
    total_cross_section_cm2,
)
from kinematics import lorentz_boost, proton_beta, rotate_to_axis


@dataclass(frozen=True)
class Event_Fermi(Event):
    fermi_Pep: float
    fermi_Pn: float


def generate_events(
    spectrum: Spectrum,
    event_count: int,
    k_Fermi: float,
    E_binding: float,
    seed: int | None = None,
    max_attempts: int | None = None,
) -> list[Event_Fermi]:
    """Generate Fermi-gas IBD events with a moving initial proton.

    The initial proton momentum is sampled uniformly in a Fermi sphere. The
    neutrino and positron are transformed to and from the proton rest frame,
    and final neutrons below the selected Fermi momentum are Pauli blocked.
    """
    if event_count < 1:
        raise ValueError("event_count must be at least 1.")
    if k_Fermi <= 0 or E_binding < 0:
        raise ValueError("k_Fermi must be positive and E_binding nonnegative.")

    rng = np.random.default_rng(seed)
    cross_sections = np.asarray(
        [total_cross_section_cm2(float(energy)) for energy in spectrum.energy_mev], dtype=float
    )
    weights = spectrum.relative_flux * cross_sections
    if not np.any(weights > 0):
        raise ValueError("The input spectrum contains no energies above IBD threshold.")
    probabilities = weights / weights.sum()

    events: list[Event_Fermi] = []
    attempts = 0
    attempt_limit = max_attempts if max_attempts is not None else event_count * 300
    if attempt_limit < event_count:
        raise ValueError("max_attempts must be at least event_count.")

    while len(events) < event_count and attempts < attempt_limit:
        attempts += 1
        index = int(rng.choice(len(spectrum.energy_mev), p=probabilities))
        neutrino_energy = float(spectrum.energy_mev[index])
        neutrino_momentum = np.array([0.0, 0.0, neutrino_energy])

        proton_magnitude = k_Fermi * float(rng.uniform()) ** (1.0 / 3.0)
        proton_cosine = float(rng.uniform(-1.0, 1.0))
        proton_sine = math.sqrt(max(0.0, 1.0 - proton_cosine**2))
        proton_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        proton_momentum = proton_magnitude * np.array([
            proton_sine * math.cos(proton_phi),
            proton_sine * math.sin(proton_phi),
            proton_cosine,
        ])

        beta = proton_beta(proton_momentum)
        energy_prf, neutrino_momentum_prf = lorentz_boost(
            neutrino_energy, neutrino_momentum, -beta
        )
        effective_energy = energy_prf - E_binding
        if effective_energy <= IBD_THRESHOLD:
            continue

        positron_cosine_prf = _sample_cos_theta(effective_energy, rng)
        positron_energy_prf = positron_energy_mev(effective_energy, positron_cosine_prf)
        if not math.isfinite(positron_energy_prf) or positron_energy_prf <= M_E:
            continue
        positron_momentum_prf = math.sqrt(positron_energy_prf**2 - M_E**2)
        positron_phi_prf = float(rng.uniform(0.0, 2.0 * math.pi))
        positron_vector_prf = rotate_to_axis(
            positron_momentum_prf, positron_cosine_prf, positron_phi_prf,
            neutrino_momentum_prf,
        )
        positron_energy, positron_momentum = lorentz_boost(
            positron_energy_prf, positron_vector_prf, beta
        )
        positron_magnitude = float(np.linalg.norm(positron_momentum))
        if positron_energy <= M_E or positron_magnitude == 0.0:
            continue
        positron_cosine = float(np.clip(positron_momentum[2] / positron_magnitude, -1.0, 1.0))

        neutron_momentum = neutrino_momentum + proton_momentum - positron_momentum
        neutron_magnitude = float(np.linalg.norm(neutron_momentum))
        if neutron_magnitude < k_Fermi:
            continue
        neutron_kinetic = math.sqrt(M_N**2 + neutron_magnitude**2) - M_N

        events.append(Event_Fermi(
            event_id=len(events) + 1,
            neutrino_energy_mev=neutrino_energy,
            cross_section_cm2=float(cross_sections[index]),
            positron_total_energy_mev=positron_energy,
            positron_kinetic_energy_mev=positron_energy - M_E,
            positron_momentum_mev_c=positron_magnitude,
            positron_cos_theta=positron_cosine,
            positron_px_mev_c=float(positron_momentum[0]),
            positron_py_mev_c=float(positron_momentum[1]),
            positron_pz_mev_c=float(positron_momentum[2]),
            neutron_kinetic_energy_mev=neutron_kinetic,
            neutron_px_mev_c=float(neutron_momentum[0]),
            neutron_py_mev_c=float(neutron_momentum[1]),
            neutron_pz_mev_c=float(neutron_momentum[2]),
            fermi_Pep=proton_magnitude,
            fermi_Pn=neutron_magnitude,
        ))

    if len(events) != event_count:
        raise RuntimeError(
            f"Generated {len(events)} of {event_count} events after {attempts} attempts. "
            "Check the spectrum and nuclear parameters."
        )
    return events
