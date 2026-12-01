"""Unified local Dash interface for the model comparison prototypes."""
from functools import lru_cache
import csv
from io import StringIO

import numpy as np
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
from dash import Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

from fermi_event import generate_events as fermi
from spectral_event import generate_events as spectral
from kinematics import supernova_spectrum
from spectral_event import load_spectral_table
from surrogate import TARGET_NAMES, get_trained_surrogate

MODELS = ["Fermi gas", "Spectral function"]
COMPARE = "Compare models"
SURROGATE = "ML surrogate"
COUNT = 500
GREEN, COPPER = "#245843", "#a46135"
OBSERVABLES = [
    ("positron_kinetic_energy_mev", "Positron energy (MeV)"),
    ("positron_cos_theta", "Positron cos(θ)"),
    ("neutron_kinetic_energy_mev", "Neutron energy (MeV)"),
]


@lru_cache(maxsize=2)
def sample(model):
    spectrum = supernova_spectrum()
    if model == MODELS[0]:
        events = fermi(spectrum, COUNT, k_Fermi=225, E_binding=25, seed=42)
    else:
        events = spectral(
            spectrum, COUNT, k_Fermi=225, seed=42,
            spectral_table=load_spectral_table(),
        )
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


app = Dash(__name__, title="Neutrino Observatory", suppress_callback_exceptions=True)
controls = [Input("view", "value"), Input("energy", "value"), Input("angle", "value"), Input("distance", "value")]
app.layout = html.Main([
    html.Header([html.Strong("Neutrino Observatory"), html.Span("Event analysis")]),
    html.H1("Nuclear model explorer"),
    dcc.Tabs(id="view", value=MODELS[0], children=[
        dcc.Tab(label=name, value=name, className="tab", selected_className="active")
        for name in [*MODELS, COMPARE, SURROGATE]]),
    html.Div(className="workspace", children=[
        html.Aside([html.H2("Event selection"), html.H3("Positron kinetic energy (MeV)"),
                    dcc.RangeSlider(0, 80, .5, value=[0, 80], marks={i: str(i) for i in range(0, 81, 20)}, id="energy"),
                    html.H3("Scattering angle · cos(θ)"),
                    dcc.RangeSlider(-1, 1, .05, value=[-1,1], marks={-1:"−1",0:"0",1:"1"}, id="angle"),
                    html.H3("Maximum separation (cm)"),
                    dcc.Slider(10, 300, 10, value=150, marks={10:"10",150:"150",300:"300"}, id="distance"),
                    html.Button("Download selection", id="export"), dcc.Download(id="file"),
                    dcc.Store(id="surrogate-data", storage_type="memory")]),
        dcc.Loading(html.Section(id="display"), color=GREEN)
    ])
])


@app.callback(Output("display", "children"), Output("export", "children"), *controls)
def render(view, energy, angle, distance):
    if view == SURROGATE:
        return html.Div(className="surrogate-view", children=[
            html.P("Predict event-summary statistics from the Fermi-gas or spectral-function simulation."),
            html.P("This model is trained on simulation outputs over 30–80 MeV and 180–260 MeV/c."),
            html.Div(className="surrogate-controls", children=[
                html.Label("Antineutrino energy (MeV)"),
                dcc.Slider(30, 80, 1, value=55, marks={30: "30", 40: "40", 50: "50", 60: "60", 70: "70", 80: "80"}, id="surrogate-energy"),
                html.Label("Fermi momentum kF (MeV/c)"),
                dcc.Slider(180, 260, 5, value=225, marks={180: "180", 200: "200", 225: "225", 240: "240", 260: "260"}, id="surrogate-kf"),
                html.Label("Compute backend"),
                dcc.Dropdown(
                    id="surrogate-backend", clearable=False, value="auto",
                    options=[{"label": "Automatic", "value": "auto"},
                             {"label": "CPU", "value": "cpu"},
                             {"label": "GPU", "value": "gpu"}],
                ),
                html.Button("Train and predict", id="surrogate-run", n_clicks=0),
            ]),
            html.Small("Run a prediction first, then download its values and validation metrics as CSV."),
            dcc.Loading(html.Div(id="surrogate-results"), color=GREEN),
        ]), "Download predictions"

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
        content += [html.H2("Kinematic distributions"), distributions(groups),
                    html.H2("Sample statistics"),
                    html.Table([html.Thead(html.Tr([html.Th(v) for v in ["Observable","KS statistic","p-value"]])), html.Tbody(rows)]),
                    html.P(f"Positron energy χ² distance  {metrics['chi2_distance_e_ke']:.3f}")]
    return content, "Download selection"


@app.callback(
    Output("surrogate-results", "children"),
    Output("surrogate-data", "data"),
    Input("surrogate-run", "n_clicks"),
    State("surrogate-energy", "value"),
    State("surrogate-kf", "value"),
    State("surrogate-backend", "value"),
    prevent_initial_call=True,
)
def predict_with_surrogate(clicks, energy, kf, backend):
    try:
        model, metrics = get_trained_surrogate(backend)
        predictions = {
            label: model.predict(float(energy), float(kf), label)
            for label in MODELS
        }
    except (OSError, ValueError, RuntimeError) as exc:
        return html.P(f"Could not train or query the surrogate: {exc}", className="error"), None

    prediction_rows = []
    for target in TARGET_NAMES:
        fermi_value = predictions[MODELS[0]][target]
        spectral_value = predictions[MODELS[1]][target]
        prediction_rows.append(html.Tr([
            html.Td(target),
            html.Td(f"{fermi_value:.4f}"),
            html.Td(f"{spectral_value:.4f}"),
            html.Td(f"{spectral_value - fermi_value:+.4f}"),
        ]))

    validation_rows = [html.Tr([
        html.Td(target),
        html.Td(f"{r2:.3f}"),
        html.Td(f"{mae:.4f}"),
    ]) for target, r2, mae in zip(TARGET_NAMES, metrics["r2_by_target"], metrics["mae_by_target"])]
    held_out_text = ", ".join(f"{value:g}" for value in metrics["held_out_energies"])
    result_view = html.Div(className="surrogate-results", children=[
        html.H2(f"Predictions at Eν = {float(energy):.1f} MeV, kF = {float(kf):.0f} MeV/c"),
        html.P(f"Compute backend: {model.backend_name}"),
        html.Table([
            html.Thead(html.Tr([html.Th("Predicted quantity"), html.Th("Fermi gas"), html.Th("Spectral function"), html.Th("Spectral − Fermi")])),
            html.Tbody(prediction_rows),
        ]),
        html.H2("Held-out simulator validation"),
        html.P(f"Validation used energy slices at {held_out_text} MeV. The model was then refit on the full grid."),
        html.Table([
            html.Thead(html.Tr([html.Th("Quantity"), html.Th("R²"), html.Th("MAE")])),
            html.Tbody(validation_rows),
        ]),
        html.Small("These scores measure emulation of generated simulation summaries. They do not validate the physics against experimental data."),
    ])

    export_data = {
        "energy_mev": float(energy),
        "fermi_momentum_mev_c": float(kf),
        "backend": model.backend_name,
        "predictions": predictions,
        "r2_by_target": metrics["r2_by_target"].tolist(),
        "mae_by_target": metrics["mae_by_target"].tolist(),
        "held_out_energies_mev": metrics["held_out_energies"].tolist(),
    }
    return result_view, export_data


@app.callback(Output("file", "data"), Input("export", "n_clicks"),
              *[State(c.component_id, c.component_property) for c in controls],
              State("surrogate-data", "data"), prevent_initial_call=True)
def download(clicks, view, energy, angle, distance, surrogate_data):
    if view == SURROGATE:
        if not surrogate_data:
            raise PreventUpdate
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=[
            "energy_mev", "fermi_momentum_mev_c", "compute_backend", "model",
            "quantity", "prediction", "held_out_r2", "held_out_mae",
            "validation_energy_slices_mev",
        ])
        writer.writeheader()
        held_out = ";".join(map(str, surrogate_data["held_out_energies_mev"]))
        for index, target in enumerate(TARGET_NAMES):
            for model in MODELS:
                writer.writerow({
                    "energy_mev": surrogate_data["energy_mev"],
                    "fermi_momentum_mev_c": surrogate_data["fermi_momentum_mev_c"],
                    "compute_backend": surrogate_data["backend"],
                    "model": model,
                    "quantity": target,
                    "prediction": surrogate_data["predictions"][model][target],
                    "held_out_r2": surrogate_data["r2_by_target"][index],
                    "held_out_mae": surrogate_data["mae_by_target"][index],
                    "validation_energy_slices_mev": held_out,
                })
        return dcc.send_string(
            output.getvalue(),
            f"surrogate_E{surrogate_data['energy_mev']:g}_kF{surrogate_data['fermi_momentum_mev_c']:g}.csv",
        )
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
