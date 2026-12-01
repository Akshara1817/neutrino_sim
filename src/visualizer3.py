import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import awkward as ak
from pathlib import Path

from ibd_simulation import load_spectrum, Spectrum
from fermi_event import generate_events as gen_fermi
from spectral_event import generate_events as gen_spec
from comparator import KinematicCuts, apply_cuts, compute_statistical_delta


# -------------------------------------------------------------------------
# 1. Headless Data Processing (Awkward-Array Backend)
# -------------------------------------------------------------------------

def events_to_awkward(events: list) -> ak.Array:
    return ak.Array([ev.__dict__ for ev in events])


def compute_spatial_vertices(
    ak_events: ak.Array, detector_radius_cm: float = 200.0, seed: int = 42
) -> dict:
    n_events = len(ak_events)
    if n_events == 0:
        return {}

    rng = np.random.default_rng(seed)
    r = detector_radius_cm * (rng.uniform(0, 1, n_events) ** (1 / 3))
    costheta = rng.uniform(-1, 1, n_events)
    phi = rng.uniform(0, 2 * np.pi, n_events)
    sintheta = np.sqrt(1 - costheta**2)

    prompt_x = r * sintheta * np.cos(phi)
    prompt_y = r * sintheta * np.sin(phi)
    prompt_z = r * costheta

    drift_distance = np.asarray(ak_events.neutron_kinetic_energy_mev) * 5.0
    nx = np.asarray(ak_events.neutron_px_mev_c)
    ny = np.asarray(ak_events.neutron_py_mev_c)
    nz = np.asarray(ak_events.neutron_pz_mev_c)

    p_mag = np.sqrt(nx**2 + ny**2 + nz**2)
    safe_p_mag = np.where(p_mag == 0, 1e-10, p_mag)

    delayed_x = prompt_x + (nx / safe_p_mag) * drift_distance
    delayed_y = prompt_y + (ny / safe_p_mag) * drift_distance
    delayed_z = prompt_z + (nz / safe_p_mag) * drift_distance

    return {
        "prompt_x": prompt_x, "prompt_y": prompt_y, "prompt_z": prompt_z,
        "delayed_x": delayed_x, "delayed_y": delayed_y, "delayed_z": delayed_z,
        "delta_r": drift_distance,
    }


def _add_3d_traces(fig: go.Figure, spatial: dict, max_delta_r: float, col: int, show_legend: bool):
    if not spatial:
        return
    mask = spatial["delta_r"] <= max_delta_r
    px, py, pz = spatial["prompt_x"][mask], spatial["prompt_y"][mask], spatial["prompt_z"][mask]
    dx, dy, dz = spatial["delayed_x"][mask], spatial["delayed_y"][mask], spatial["delayed_z"][mask]

    link_x = np.empty(len(px) * 3)
    link_x[0::3], link_x[1::3], link_x[2::3] = px, dx, None
    link_y = np.empty(len(py) * 3)
    link_y[0::3], link_y[1::3], link_y[2::3] = py, dy, None
    link_z = np.empty(len(pz) * 3)
    link_z[0::3], link_z[1::3], link_z[2::3] = pz, dz, None

    fig.add_trace(
        go.Scatter3d(
            x=link_x, y=link_y, z=link_z, mode="lines",
            line=dict(color="gray", width=1, dash="dot"),
            name="Correlation (ΔR)", showlegend=show_legend, hoverinfo="none",
        ),
        row=1, col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=px, y=py, z=pz, mode="markers",
            marker=dict(size=3, color="#1f77b4"),
            name="Prompt Flash (e+)", showlegend=show_legend,
        ),
        row=1, col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=dx, y=dy, z=dz, mode="markers",
            marker=dict(size=3, color="#d62728"),
            name="Delayed Flash (n)", showlegend=show_legend,
        ),
        row=1, col=col,
    )


# --- Initialization ---
print("Initializing Comparative Physics Engine...")
spectrum_path = Path("tests/data/u235_spectrum.csv")
if spectrum_path.exists():
    spec = load_spectrum(spectrum_path)
else:
    energies = np.linspace(1.9, 9.0, 50)
    spec = Spectrum(energy_mev=energies, relative_flux=np.exp(-energies / 2.0))

TOTAL_EVENTS = 2000
raw_fermi = gen_fermi(spec, TOTAL_EVENTS, k_Fermi=225.0, E_binding=25.0, seed=42)
raw_spec = gen_spec(spec, TOTAL_EVENTS, k_Fermi=225.0, seed=42)


# -------------------------------------------------------------------------
# 2. Dash UI Application
# -------------------------------------------------------------------------

app = dash.Dash(__name__)

app.layout = html.Div(
    style={"fontFamily": "Arial, sans-serif", "display": "flex", "minHeight": "100vh"},
    children=[
        # Left Sidebar
        html.Div(
            style={
                "width": "360px",
                "padding": "20px",
                "backgroundColor": "#f8f9fa",
                "borderRight": "1px solid #ddd",
                "flexShrink": 0,
            },
            children=[
                html.H3("Fermi vs. Spectral Comparator"),
                html.Hr(),

                html.Label("Positron Kinetic Energy (MeV):"),
                dcc.RangeSlider(
                    id="ke-slider",
                    min=0.0, max=10.0, step=0.1,
                    value=[1.5, 6.0],
                    marks={0: "0", 2: "2", 4: "4", 6: "6", 8: "8", 10: "10"},
                ),
                html.Br(),

                html.Label("Positron Scattering Angle cos(θ):"),
                dcc.RangeSlider(
                    id="cost-slider",
                    min=-1.0, max=1.0, step=0.05,
                    value=[-0.8, 0.8],
                    marks={-1: "-1", -0.5: "-0.5", 0: "0", 0.5: "0.5", 1: "1"},
                ),
                html.Br(),

                html.Label("Max Correlation Distance ΔR (cm):"),
                dcc.Slider(
                    id="delta-r-slider",
                    min=10, max=300, step=10,
                    value=150,
                    marks={10: "10", 100: "100", 200: "200", 300: "300"},
                ),
                html.Br(),

                html.Div(
                    id="stats-panel",
                    style={"padding": "15px", "backgroundColor": "#e9ecef", "borderRadius": "5px", "fontSize": "14px"},
                ),
                html.Br(),

                html.Button(
                    "Export Sliced Models to Parquet",
                    id="export-btn",
                    n_clicks=0,
                    style={
                        "width": "100%", "padding": "10px",
                        "backgroundColor": "#007bff", "color": "white",
                        "border": "none", "cursor": "pointer",
                    },
                ),
                html.Div(id="export-status", style={"marginTop": "10px", "color": "green", "fontSize": "13px"}),
            ],
        ),

        # Right Main Area
        html.Div(
            style={"flexGrow": 1, "padding": "10px", "display": "flex", "flexDirection": "column", "gap": "10px"},
            children=[
                dcc.Graph(id="3d-comparison-plot", style={"height": "55vh"}),
                dcc.Graph(id="hist-comparison-plot", style={"height": "42vh"}),
            ],
        ),
    ],
)


# -------------------------------------------------------------------------
# 3. Callbacks
# -------------------------------------------------------------------------

@app.callback(
    [
        Output("3d-comparison-plot", "figure"),
        Output("hist-comparison-plot", "figure"),
        Output("stats-panel", "children"),
    ],
    [
        Input("ke-slider", "value"),
        Input("cost-slider", "value"),
        Input("delta-r-slider", "value"),
    ],
)
def update_dashboard(ke_range, cost_range, max_delta_r):
    cuts = KinematicCuts(
        min_positron_ke=ke_range[0],
        max_positron_ke=ke_range[1],
        min_positron_cost=cost_range[0],
        max_positron_cost=cost_range[1],
    )

    fermi_sliced = apply_cuts(raw_fermi, cuts)
    spec_sliced = apply_cuts(raw_spec, cuts)

    if not fermi_sliced or not spec_sliced:
        empty = go.Figure()
        return empty, empty, html.P("No events survived cuts in one or both models.")

    # 1. Quantitative Stats via comparator.py
    metrics = compute_statistical_delta(fermi_sliced, spec_sliced, TOTAL_EVENTS, TOTAL_EVENTS)
    eff = metrics["cut_efficiency"]
    ks = metrics["ks_tests"]

    stats_html = [
        html.H5("Live Quantitative Delta", style={"marginTop": 0}),
        html.P(f"Fermi Retained: {eff['fermi_retained_events']} ({eff['fermi']*100:.2f}%)"),
        html.P(f"Spectral Retained: {eff['spectral_retained_events']} ({eff['spectral']*100:.2f}%)"),
        html.Hr(),
        html.P(f"Positron KE KS: {ks['positron_ke_stat']:.4f} (p={ks['positron_ke_pvalue']:.2e})"),
        html.P(f"Positron cos(θ) KS: {ks['positron_cost_stat']:.4f} (p={ks['positron_cost_pvalue']:.2e})"),
        html.P(f"Neutron KE KS: {ks['neutron_ke_stat']:.4f} (p={ks['neutron_ke_pvalue']:.2e})"),
        html.P(f"Positron KE χ² Dist: {metrics['chi2_distance_e_ke']:.3f}", style={"fontWeight": "bold"}),
    ]

    # 2. Side-by-Side 3D Dual-Vertex Comparison
    fermi_spatial = compute_spatial_vertices(events_to_awkward(fermi_sliced), seed=42)
    spec_spatial = compute_spatial_vertices(events_to_awkward(spec_sliced), seed=43)

    fig_3d = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Fermi Gas (Dual-Vertex)", "Spectral Function (Dual-Vertex)"),
    )
    _add_3d_traces(fig_3d, fermi_spatial, max_delta_r, col=1, show_legend=True)
    _add_3d_traces(fig_3d, spec_spatial, max_delta_r, col=2, show_legend=False)

    scene_cfg = dict(xaxis_title="X (cm)", yaxis_title="Y (cm)", zaxis_title="Z (cm)", aspectmode="cube")
    fig_3d.update_layout(
        scene=scene_cfg,
        scene2=scene_cfg,
        margin=dict(l=0, r=0, b=0, t=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # 3. Overlaid 1x3 Kinematic Histograms
    fig_hist = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Positron KE (MeV)", "Positron cos(θ)", "Neutron KE (MeV)"),
    )
    observables = [
        ([e.positron_kinetic_energy_mev for e in fermi_sliced],
         [e.positron_kinetic_energy_mev for e in spec_sliced]),
        ([e.positron_cos_theta for e in fermi_sliced],
         [e.positron_cos_theta for e in spec_sliced]),
        ([e.neutron_kinetic_energy_mev for e in fermi_sliced],
         [e.neutron_kinetic_energy_mev for e in spec_sliced]),
    ]

    for col_idx, (f_vals, s_vals) in enumerate(observables, start=1):
        show_leg = col_idx == 1
        fig_hist.add_trace(
            go.Histogram(
                x=f_vals, name="Fermi Gas", opacity=0.6,
                marker_color="#1f77b4", histnorm="probability density",
                nbinsx=40, showlegend=show_leg,
            ),
            row=1, col=col_idx,
        )
        fig_hist.add_trace(
            go.Histogram(
                x=s_vals, name="Spectral Function", opacity=0.6,
                marker_color="#ff7f0e", histnorm="probability density",
                nbinsx=40, showlegend=show_leg,
            ),
            row=1, col=col_idx,
        )

    fig_hist.update_layout(
        barmode="overlay",
        margin=dict(l=30, r=20, b=30, t=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
    )

    return fig_3d, fig_hist, stats_html


@app.callback(
    Output("export-status", "children"),
    Input("export-btn", "n_clicks"),
    [State("ke-slider", "value"), State("cost-slider", "value")],
)
def export_to_parquet(n_clicks, ke_range, cost_range):
    if n_clicks > 0:
        cuts = KinematicCuts(
            min_positron_ke=ke_range[0],
            max_positron_ke=ke_range[1],
            min_positron_cost=cost_range[0],
            max_positron_cost=cost_range[1],
        )
        fermi_sliced = apply_cuts(raw_fermi, cuts)
        spec_sliced = apply_cuts(raw_spec, cuts)

        if not fermi_sliced or not spec_sliced:
            return "Export skipped: one or both filtered sets are empty."

        ak.to_parquet(events_to_awkward(fermi_sliced), "filtered_fermi_comp.parquet")
        ak.to_parquet(events_to_awkward(spec_sliced), "filtered_spectral_comp.parquet")
        return f"Exported {len(fermi_sliced)} Fermi & {len(spec_sliced)} Spectral events to Parquet."
    return ""


if __name__ == "__main__":
    app.run(debug=True, port=8052)