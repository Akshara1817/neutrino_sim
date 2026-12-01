"""Unified local Dash interface for the model comparison prototypes."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
from dash import Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

from fermi_event import generate_events as fermi
from spectral_event import generate_events as spectral
from ibd_simulation import Spectrum, load_spectrum

MODELS = ["Fermi gas", "Spectral function"]
COMPARE = "Compare models"
COUNT = 2000
GREEN, COPPER = "#245843", "#a46135"
OBSERVABLES = [
    ("positron_kinetic_energy_mev", "Positron energy (MeV)"),
    ("positron_cos_theta", "Positron cos(θ)"),
    ("neutron_kinetic_energy_mev", "Neutron energy (MeV)"),
]


@lru_cache(maxsize=2)
def sample(model):
    path = Path("tests/data/u235_spectrum.csv")
    energies = np.linspace(1.9, 9, 50)
    spectrum = load_spectrum(path) if path.exists() else Spectrum(energies, np.exp(-energies / 2))
    if model == MODELS[0]:
        events = fermi(spectrum, COUNT, k_Fermi=225, E_binding=25, seed=42)
    else:
        events = spectral(spectrum, COUNT, k_Fermi=225, seed=42)
    rng = np.random.default_rng(42 + MODELS.index(model))
    directions = rng.normal(size=(COUNT, 3))
    prompt = directions / np.linalg.norm(directions, axis=1)[:, None]
    prompt *= (200 * rng.random(COUNT) ** (1 / 3))[:, None]
    return events, prompt


def selected(view, energy, angle, distance):
    groups = {}
    for model in MODELS if view == COMPARE else [view]:
        events, prompt = sample(model)
        indices = [i for i, e in enumerate(events)
                   if energy[0] <= e.positron_kinetic_energy_mev <= energy[1]
                   and angle[0] <= e.positron_cos_theta <= angle[1]
                   and 5 * e.neutron_kinetic_energy_mev <= distance]
        groups[model] = ([events[i] for i in indices], prompt[indices])
    return groups


def vertex_plot(events, prompt):
    momentum = np.array([[e.neutron_px_mev_c, e.neutron_py_mev_c, e.neutron_pz_mev_c]
                         for e in events])
    distance = np.array([5 * e.neutron_kinetic_energy_mev for e in events])
    delayed = prompt + momentum * (distance / np.maximum(np.linalg.norm(momentum, axis=1), 1e-10))[:, None]
    lines = np.stack([prompt, delayed, np.full_like(prompt, np.nan)], axis=1).reshape(-1, 3)
    fig = go.Figure()
    fig.add_scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2], mode="lines",
                      line=dict(width=1, color="#b5b9aa"), showlegend=False, hoverinfo="skip")
    for points, label, color in [(prompt, "Prompt", GREEN), (delayed, "Delayed", COPPER)]:
        fig.add_scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], name=label,
                          mode="markers", marker=dict(size=2.7, color=color))
    fig.update_layout(scene=dict(xaxis_title="x (cm)", yaxis_title="y (cm)", zaxis_title="z (cm)",
                                 aspectmode="data"), uirevision="vertex")
    return graph(fig)


def graph(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="#fffdf6", plot_bgcolor="#fffdf6",
                      font=dict(color="#244437"), margin=dict(l=42, r=15, t=40, b=46),
                      legend=dict(orientation="h", y=1.11), height=360, autosize=True)
    return dcc.Graph(figure=fig, responsive=True, style={"height": 360},
                     config={"displaylogo": False, "scrollZoom": False})


def distributions(groups):
    fig = make_subplots(rows=1, cols=3)
    for col, (field, label) in enumerate(OBSERVABLES, 1):
        for model, (events, _) in groups.items():
            fig.add_histogram(x=[getattr(e, field) for e in events], name=model,
                              legendgroup=model, showlegend=col == 1, nbinsx=40,
                              histnorm="probability density", opacity=.65,
                              marker_color=[GREEN, COPPER][MODELS.index(model)], row=1, col=col)
        fig.update_xaxes(title_text=label, row=1, col=col)
    fig.update_layout(barmode="overlay")
    return graph(fig)


app = Dash(__name__, title="Neutrino Observatory")
controls = [Input("view", "value"), Input("energy", "value"), Input("angle", "value"), Input("distance", "value")]
app.layout = html.Main([
    html.Header([html.Strong("Neutrino Observatory"), html.Span("Event analysis")]),
    html.H1("Nuclear model explorer"),
    dcc.Tabs(id="view", value=MODELS[0], children=[
        dcc.Tab(label=name, value=name, className="tab", selected_className="active")
        for name in [*MODELS, COMPARE]]),
    html.Div(className="workspace", children=[
        html.Aside([html.H2("Event selection"), html.H3("Positron kinetic energy (MeV)"),
                    dcc.RangeSlider(0, 10, .1, value=[1.5, 8], marks={i:str(i) for i in range(0,11,2)}, id="energy"),
                    html.H3("Scattering angle · cos(θ)"),
                    dcc.RangeSlider(-1, 1, .05, value=[-1,1], marks={-1:"−1",0:"0",1:"1"}, id="angle"),
                    html.H3("Maximum separation (cm)"),
                    dcc.Slider(10, 300, 10, value=150, marks={10:"10",150:"150",300:"300"}, id="distance"),
                    html.Button("Download selection", id="export"), dcc.Download(id="file")]),
        dcc.Loading(html.Section(id="display"), color=GREEN)
    ])
])


@app.callback(Output("display", "children"), *controls)
def render(view, energy, angle, distance):
    groups = selected(view, energy, angle, distance)
    cards = []
    for model, (events, prompt) in groups.items():
        cards.append(html.Article([html.H2(model), html.P(f"{len(events):,} of {COUNT:,} events selected"),
                                   vertex_plot(events, prompt) if events else html.P("No events match the filters.")]))
    content = [html.Div(cards, className="cards"), html.Small("Prompt and delayed positions use an estimated neutron displacement of 5 cm per MeV.")]
    if view == COMPARE and all(events for events, _ in groups.values()):
        from comparator import compute_statistical_delta

        metrics = compute_statistical_delta(*(groups[m][0] for m in MODELS), COUNT, COUNT)
        ks = metrics["ks_tests"]
        rows = [html.Tr([html.Td(label), html.Td(f"{ks[key+'_stat']:.3f}"), html.Td(f"{ks[key+'_pvalue']:.3g}")])
                for key, label in [("positron_ke","Positron kinetic energy"), ("positron_cost","Positron angle"),
                                   ("neutron_ke","Neutron kinetic energy")]]
        content += [html.H2("Kinematic distributions"), distributions(groups), html.H2("Sample statistics"),
                    html.Table([html.Thead(html.Tr([html.Th(v) for v in ["Observable","KS statistic","p-value"]])), html.Tbody(rows)]),
                    html.P(f"Positron energy χ² distance  {metrics['chi2_distance_e_ke']:.3f}")]
    return content


@app.callback(Output("file", "data"), Input("export", "n_clicks"),
              *[State(c.component_id, c.component_property) for c in controls], prevent_initial_call=True)
def download(clicks, view, energy, angle, distance):
    groups = selected(view, energy, angle, distance)
    tables = []
    for model, (events, _) in groups.items():
        if events:
            tables.append(pa.Table.from_pylist([dict(model=model, **vars(e)) for e in events]))
    if not tables:
        raise PreventUpdate
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.concat_tables(tables, promote_options="default"), buffer)
    return dcc.send_bytes(buffer.getvalue().to_pybytes(), "selected_events.parquet")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
