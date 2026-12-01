from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import scipy.stats as stats

from fermi_event import Event_Fermi, generate_events as generate_fermi_events
from spectral_event import Event_Spectral, generate_events as generate_spectral_events
from ibd_simulation import load_spectrum, Spectrum, Event


@dataclass(frozen=True)
class KinematicCuts:
    """Phase-space kinematic selection thresholds."""
    min_positron_ke: float = 0.0
    max_positron_ke: float = float("inf")
    min_neutron_ke: float = 0.0
    max_neutron_ke: float = float("inf")
    min_positron_cost: float = -1.0
    max_positron_cost: float = 1.0


def apply_cuts(events: Sequence[Event], cuts: KinematicCuts) -> list[Event]:
    """Filter generated events according to the defined phase-space criteria."""
    filtered: list[Event] = []
    for ev in events:
        if not (cuts.min_positron_ke <= ev.positron_kinetic_energy_mev <= cuts.max_positron_ke):
            continue
        if not (cuts.min_neutron_ke <= ev.neutron_kinetic_energy_mev <= cuts.max_neutron_ke):
            continue
        if not (cuts.min_positron_cost <= ev.positron_cos_theta <= cuts.max_positron_cost):
            continue
        filtered.append(ev)
    return filtered


def compute_statistical_delta(
    fermi_filtered: Sequence[Event_Fermi],
    spectral_filtered: Sequence[Event_Spectral],
    fermi_total_generated: int,
    spectral_total_generated: int,
) -> dict[str, dict[str, float] | float]:
    """
    Computes statistical divergence (KS test and Chi-Square distance)
    and phase-space cut efficiencies for Fermi vs. Spectral Function models.
    """
    # 1. Kinematic arrays
    fermi_e_ke = np.array([e.positron_kinetic_energy_mev for e in fermi_filtered])
    spectral_e_ke = np.array([e.positron_kinetic_energy_mev for e in spectral_filtered])
    
    fermi_cost = np.array([e.positron_cos_theta for e in fermi_filtered])
    spectral_cost = np.array([e.positron_cos_theta for e in spectral_filtered])
    
    fermi_n_ke = np.array([e.neutron_kinetic_energy_mev for e in fermi_filtered])
    spectral_n_ke = np.array([e.neutron_kinetic_energy_mev for e in spectral_filtered])

    # 2. Two-sample Kolmogorov-Smirnov Tests
    ks_results = {
        "positron_ke": stats.ks_2samp(fermi_e_ke, spectral_e_ke),
        "positron_cost": stats.ks_2samp(fermi_cost, spectral_cost),
        "neutron_ke": stats.ks_2samp(fermi_n_ke, spectral_n_ke),
    }

    # 3. Binned Chi-Square Distance for Positron Kinetic Energy
    min_val = min(fermi_e_ke.min(), spectral_e_ke.min()) if len(fermi_e_ke) and len(spectral_e_ke) else 0.0
    max_val = max(fermi_e_ke.max(), spectral_e_ke.max()) if len(fermi_e_ke) and len(spectral_e_ke) else 10.0
    bins = np.linspace(min_val, max_val, 31)

    hist_fermi, _ = np.histogram(fermi_e_ke, bins=bins)
    hist_spectral, _ = np.histogram(spectral_e_ke, bins=bins)

    # Chi-square distance: 0.5 * sum((P - Q)^2 / (P + Q + eps))
    denom = hist_fermi + hist_spectral
    valid_bins = denom > 0
    chi2_dist = 0.5 * np.sum(
        ((hist_fermi[valid_bins] - hist_spectral[valid_bins]) ** 2) / denom[valid_bins]
    )

    # 4. Selection efficiencies
    fermi_eff = len(fermi_filtered) / fermi_total_generated if fermi_total_generated > 0 else 0.0
    spectral_eff = len(spectral_filtered) / spectral_total_generated if spectral_total_generated > 0 else 0.0

    return {
        "cut_efficiency": {
            "fermi": fermi_eff,
            "spectral": spectral_eff,
            "fermi_retained_events": len(fermi_filtered),
            "spectral_retained_events": len(spectral_filtered),
        },
        "ks_tests": {
            "positron_ke_stat": float(ks_results["positron_ke"].statistic),
            "positron_ke_pvalue": float(ks_results["positron_ke"].pvalue),
            "positron_cost_stat": float(ks_results["positron_cost"].statistic),
            "positron_cost_pvalue": float(ks_results["positron_cost"].pvalue),
            "neutron_ke_stat": float(ks_results["neutron_ke"].statistic),
            "neutron_ke_pvalue": float(ks_results["neutron_ke"].pvalue),
        },
        "chi2_distance_e_ke": float(chi2_dist),
    }


