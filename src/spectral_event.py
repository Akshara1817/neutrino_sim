"""Spectral-function bound-proton IBD event generation prototype."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPECTRAL_CSV = PROJECT_ROOT / "data" / "benhar_c12.csv"


@dataclass(frozen=True)
class Event_Spectral(Event):
    spectral_Pep: float
    spectral_Erem: float
    spectral_Pn: float


@dataclass(frozen=True)
class SpectralTable:
    momentum_mev_c: np.ndarray
    removal_energy_mev: np.ndarray
    cdf: np.ndarray
    source_label: str

    def sample(self, rng: np.random.Generator) -> tuple[float, float]:
        index = int(np.searchsorted(self.cdf, rng.random(), side="right"))
        index = min(index, len(self.cdf) - 1)
        return float(self.momentum_mev_c[index]), float(self.removal_energy_mev[index])


def load_spectral_table(path: Path = DEFAULT_SPECTRAL_CSV) -> SpectralTable:
    """Load the supplied C-12 table and sample its binned spectral strength.

    The source table uses momentum_MeV_c, removal_energy_MeV, and
    spectral_function_value_1. The two bin widths are constant in this table,
    so they cancel when the entries are normalized into sampling weights.
    """
    momenta: list[float] = []
    removal_energies: list[float] = []
    strengths: list[float] = []
    required = {
        "momentum_MeV_c",
        "removal_energy_MeV",
        "spectral_function_value_1",
    }
    try:
        with path.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(
                    "Benhar CSV must include momentum_MeV_c, removal_energy_MeV, "
                    "and spectral_function_value_1 columns."
                )
            for row_number, row in enumerate(reader, start=2):
                try:
                    momentum = float(row["momentum_MeV_c"])
                    removal_energy = float(row["removal_energy_MeV"])
                    strength = float(row["spectral_function_value_1"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric spectral data on row {row_number}.") from exc
                if not all(math.isfinite(value) for value in (momentum, removal_energy, strength)):
                    raise ValueError(f"Non-finite spectral data on row {row_number}.")
                if momentum < 0 or removal_energy < 0 or strength < 0:
                    raise ValueError(f"Negative spectral data on row {row_number}.")
                momenta.append(momentum)
                removal_energies.append(removal_energy)
                strengths.append(strength)
    except OSError as exc:
        raise ValueError(f"Could not read spectral-function CSV: {path}") from exc

    p_values = np.asarray(momenta, dtype=float)
    e_values = np.asarray(removal_energies, dtype=float)
    weights = np.asarray(strengths, dtype=float)
    if p_values.size == 0 or not np.any(weights > 0):
        raise ValueError("Spectral-function CSV must contain positive spectral strength.")
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    return SpectralTable(p_values, e_values, cdf, f"Benhar C-12 table ({path.name})")


def generate_events(
    spectrum: Spectrum,
    event_count: int,
    k_Fermi: float,
    seed: int | None = None,
    spectral_table: SpectralTable | None = None,
    max_attempts: int | None = None,
) -> list[Event_Spectral]:
    """Generate IBD events using sampled C-12 momentum/removal-energy pairs."""
    if event_count < 1:
        raise ValueError("event_count must be at least 1.")
    if k_Fermi <= 0:
        raise ValueError("k_Fermi must be positive.")

    rng = np.random.default_rng(seed)
    table = spectral_table if spectral_table is not None else load_spectral_table()
    cross_sections = np.asarray(
        [total_cross_section_cm2(float(energy)) for energy in spectrum.energy_mev], dtype=float
    )
    weights = spectrum.relative_flux * cross_sections
    if not np.any(weights > 0):
        raise ValueError("The input spectrum contains no energies above IBD threshold.")
    probabilities = weights / weights.sum()

    events: list[Event_Spectral] = []
    attempts = 0
    attempt_limit = max_attempts if max_attempts is not None else event_count * 400
    if attempt_limit < event_count:
        raise ValueError("max_attempts must be at least event_count.")

    while len(events) < event_count and attempts < attempt_limit:
        attempts += 1
        index = int(rng.choice(len(spectrum.energy_mev), p=probabilities))
        neutrino_energy = float(spectrum.energy_mev[index])
        neutrino_momentum = np.array([0.0, 0.0, neutrino_energy])

        proton_magnitude, removal_energy = table.sample(rng)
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
        effective_energy = energy_prf - removal_energy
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

        events.append(Event_Spectral(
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
            spectral_Pep=proton_magnitude,
            spectral_Erem=removal_energy,
            spectral_Pn=neutron_magnitude,
        ))

    if len(events) != event_count:
        raise RuntimeError(
            f"Generated {len(events)} of {event_count} events after {attempts} attempts. "
            "Check the spectrum and nuclear parameters."
        )
    return events
