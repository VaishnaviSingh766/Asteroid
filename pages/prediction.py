"""Page 2: predict one asteroid with the saved Model A or Model B."""

import math
from html import escape

import streamlit as st

from utils import charts, ui
from utils.config import (
    COLOR_MODEL_A,
    COLOR_MODEL_B,
    FIELDS,
    H,
    LABEL,
    MOID,
    NASA_H_LIMIT,
    NASA_MOID_LIMIT,
    short_label,
)
from utils.data import modelling_rows
from utils.models import predict, validate_inputs

MODEL_LABELS = {
    "model_a": "Model A · Random Forest",
    "model_b": "Model B · Decision Tree",
}
ICON_HAZARD = ui.svg_img(
    '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24" fill="none" '
    'stroke="#F08ABB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3 2.5 20h19L12 3z"/><path d="M12 10v4.5M12 17.5v.01"/></svg>',
    size=30,
)
ICON_SAFE = ui.svg_img(
    '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24" fill="none" '
    'stroke="#7CC4F5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="9.5"/><path d="m7.5 12.5 3 3 6-6.5"/></svg>',
    size=30,
)

df = ui.get_data()
bundle = ui.get_bundle()
m = bundle.metrics
all_features = list(dict.fromkeys(bundle.features("model_b") + bundle.features("model_a")))
train_like = modelling_rows(df, all_features)
ranges = train_like[all_features].agg(["min", "max"])
typical = {f: float(train_like[f].median()) for f in all_features}

# Input values live in a plain dict so they survive switching model or page.
values = st.session_state.setdefault("pred_values", dict(typical))


def push_to_widgets() -> None:
    for f in all_features:
        st.session_state[f"in_{f}"] = st.session_state["pred_values"][f]


def clean(value, field):
    """A CSV value as a form value: None when missing or outside the accepted range."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    value = float(value)
    return value if field.min_value <= value <= field.max_value else None


def on_pick_asteroid() -> None:
    name = st.session_state.get("pred_source")
    if not name:
        return
    row = df[df["name"] == name]
    if row.empty:
        return
    st.session_state["pred_values"] = {f: clean(row.iloc[0][f], FIELDS[f]) for f in all_features}
    st.session_state.pop("pred_result", None)
    push_to_widgets()


def on_reset() -> None:
    st.session_state["pred_values"] = dict(typical)
    st.session_state["pred_source"] = None
    st.session_state.pop("pred_result", None)
    push_to_widgets()


for f in all_features:
    st.session_state.setdefault(f"in_{f}", values[f])

ui.page_header(
    "Asteroid prediction",
    "Predict a single asteroid",
    "Enter an asteroid's values, pick a model, and the saved model classifies it. "
    "Nothing is retrained and no result is hardcoded: the answer comes from the model file on disk.",
)

form_col, result_col = st.columns([5, 7], gap="large")

with form_col:
    model_key = st.radio(
        "Model",
        options=list(MODEL_LABELS),
        format_func=MODEL_LABELS.get,
        horizontal=True,
        key="pred_model",
        help="Model A uses 8 orbit and close-approach features. Model B uses only MOID and H.",
    )
    features = bundle.features(model_key)

    st.selectbox(
        "Start from a real asteroid (optional)",
        options=df["name"].tolist(),
        index=None,
        placeholder="Type a name, e.g. Apophis",
        key="pred_source",
        on_change=on_pick_asteroid,
        help="Fills the form with this asteroid's values from asteroids.csv. You can still edit them.",
    )
    source = st.session_state.get("pred_source")
    if source and any(values.get(f) is None for f in features):
        empty = ", ".join(short_label(f).lower() for f in features if values.get(f) is None)
        st.info(
            f"{source} has no value for {empty} in the dataset (no recorded close approach to Earth). "
            "Enter values to score it with this model, or switch to Model B.",
            icon=":material/info:",
        )

    with st.form("predict_form", border=True):
        st.markdown(f"**Inputs for {MODEL_LABELS[model_key]}**")
        grid = st.columns(2) if len(features) > 2 else [st.container(), st.container()]
        for i, f in enumerate(features):
            field = FIELDS[f]
            with grid[i % 2]:
                st.number_input(
                    field.axis,
                    min_value=field.min_value,
                    max_value=field.max_value,
                    step=field.step,
                    format=field.fmt,
                    key=f"in_{f}",
                    help=field.help,
                    placeholder="Enter a value",
                )
        submitted = st.form_submit_button("Predict", type="primary", width="stretch", icon=":material/rocket_launch:")

    st.button("Reset to typical values", on_click=on_reset, icon=":material/restart_alt:",
              help="Fills every input with the median of the modelling dataset.")

if submitted:
    current = {f: st.session_state.get(f"in_{f}") for f in features}
    values.update(current)
    errors, warnings = validate_inputs(current, features, ranges)
    if errors:
        st.session_state["pred_result"] = {"model": model_key, "errors": errors}
    else:
        try:
            result = predict(bundle, model_key, current)
        except Exception as exc:  # a model failure should never show a traceback to the user
            st.session_state["pred_result"] = {
                "model": model_key,
                "errors": [f"The model could not score these inputs ({type(exc).__name__}: {exc})."],
            }
        else:
            result["warnings"] = warnings
            # Attach NASA's label only when the inputs are still exactly that asteroid's values.
            row = df[df["name"] == source] if source else df.iloc[0:0]
            if not row.empty and all(
                isinstance(row.iloc[0][f], float) and math.isclose(row.iloc[0][f], current[f], rel_tol=1e-9, abs_tol=1e-12)
                for f in features
            ):
                result["source"] = {"name": source, "label": bool(row.iloc[0][LABEL])}
            st.session_state["pred_result"] = result


def fmt(feature: str, value: float) -> str:
    field = FIELDS[feature]
    return (field.fmt % value) + (f" {field.unit}" if field.unit else "")


def show_result(result: dict) -> None:
    key = result["model"]
    info = m[key]
    hazardous = result["hazardous"]

    title = "Potentially hazardous" if hazardous else "Not hazardous"
    st.html(
        f'<div class="verdict {"hazard" if hazardous else "safe"}">'
        f'<div class="verdict-kicker">{escape(MODEL_LABELS[key])} · prediction</div>'
        f'<div class="verdict-title">{ICON_HAZARD if hazardous else ICON_SAFE}{title}</div>'
        f'<p class="verdict-sub">Predicted class: <b>{"Hazardous" if hazardous else "Non-hazardous"}</b> '
        f"(<code>{LABEL} = {hazardous}</code>)</p></div>"
    )

    for warning in result.get("warnings", []):
        st.warning(warning, icon=":material/warning:")

    if key == "model_a":
        st.markdown(f"**Hazardous probability from the forest: {result['p_hazard']:.1%}**")
        st.caption(
            f"The average over all {info['params']['n_estimators']} trees. The forest predicts hazardous "
            "when this is above 50%."
        )
    else:
        path = result["path"]
        st.markdown(f"**Hazardous share in this leaf of the tree: {path['leaf_hazard_share']:.1%}**")
        st.caption(
            f"{path['leaf_samples']:,} training asteroids ended in the same leaf, and "
            f"{path['leaf_hazard_share']:.1%} of them were hazardous."
        )
    ui.chart(charts.hazard_gauge(result["p_hazard"], hazardous), key="pred_gauge")

    if key == "model_b":
        show_tree_path(result)

    rows = "".join(
        f"<tr><td>{escape(FIELDS[f].label)}</td><td>{escape(fmt(f, v))}</td></tr>"
        for f, v in result["values"].items()
    )
    ui.card(f'<h4>Input values used</h4><p class="tagline">Exactly what was passed to the model.</p><table class="kv">{rows}</table>')

    src = result.get("source")
    if src:
        agrees = src["label"] == hazardous
        st.html(
            '<div class="note">'
            f"<b>NASA's label for {escape(src['name'])}: {'hazardous' if src['label'] else 'not hazardous'}.</b> "
            f"The model {'agrees' if agrees else 'disagrees'}. "
            "This asteroid may have been in the training set, so a match here is not evidence of accuracy."
            "</div>"
        )

    if key == "model_a":
        ui.note(
            f"<b>How far to trust Model A.</b> On the {m['test_size']:,} test asteroids it was right "
            f"{info['precision']:.0%} of the time when it predicted hazardous, and it caught "
            f"{info['recall']:.0%} of the truly hazardous ones. It never sees MOID or size, so treat "
            "its answer as a rough signal."
        )
    else:
        ui.note(
            f"<b>How far to trust Model B.</b> On the {m['test_size']:,} test asteroids its precision was "
            f"{info['precision']:.3f} and its recall {info['recall']:.3f}. This is a statistical "
            "classification of NASA's label, not an impact-risk assessment."
        )


def show_tree_path(result: dict) -> None:
    steps = result["path"]["steps"]
    hazardous = result["hazardous"]
    blocks = []
    for n, step in enumerate(steps, start=1):
        field = FIELDS[step["feature"]]
        name = short_label(step["feature"])
        unit = f" {field.unit}" if field.unit and field.unit != "mag" else ""
        op = "≤" if step["below"] else ">"
        last = n == len(steps)
        outcome = (
            f"so the tree stops here and predicts <b>{'hazardous' if hazardous else 'not hazardous'}</b>"
            if last else "so the tree moves on to the next question"
        )
        blocks.append(
            f'<div class="step"><div class="step-n">{n}</div><div>'
            f'<div class="step-rule">Is {escape(name)} ≤ {step["threshold"]:.4f}{unit}?'
            f'<span class="pill">{"Yes" if step["below"] else "No"}</span></div>'
            f'<div class="step-out">Your value is {escape(fmt(step["feature"], step["value"]))}, which is '
            f'{op} {step["threshold"]:.4f}, {outcome}.</div></div></div>'
        )
    decisive = steps[-1]
    op = "≤" if decisive["below"] else ">"
    summary = (
        f"<b>Threshold that decided it:</b> {escape(short_label(decisive['feature']))} "
        f"{op} {decisive['threshold']:.4f}."
    )
    if hazardous:
        summary += " Both of the tree's conditions had to hold for a hazardous prediction, and both did."
    ui.card(
        f'<h4><span class="dot" style="background:{COLOR_MODEL_B}"></span>Decision path through the tree</h4>'
        '<p class="tagline">Read from the fitted tree, not from a hand-written rule.</p>'
        + "".join(blocks)
        + f'<p style="margin-top:12px">{summary}</p>'
    )

    v = result["values"]
    rule = v[MOID] <= NASA_MOID_LIMIT and v[H] <= NASA_H_LIMIT
    ui.note(
        f"<b>NASA's own rule</b> (MOID ≤ {NASA_MOID_LIMIT} au and H ≤ {NASA_H_LIMIT:g}) would call these "
        f"values <b>{'hazardous' if rule else 'not hazardous'}</b>. "
        + ("The tree agrees." if rule == hazardous else
           "The tree disagrees because its learned thresholds are slightly different from NASA's.")
    )


with result_col:
    result = st.session_state.get("pred_result")
    if result and result["model"] == model_key:
        if result.get("errors"):
            st.error("**These inputs can't be scored yet.**\n\n" + "\n".join(f"- {e}" for e in result["errors"]),
                     icon=":material/error:")
        else:
            show_result(result)
    else:
        accent = COLOR_MODEL_A if model_key == "model_a" else COLOR_MODEL_B
        ui.card(
            f'<h4><span class="dot" style="background:{accent}"></span>Awaiting inputs</h4>'
            '<p class="tagline">The prediction appears here.</p>'
            "<p>The form starts with the median value of each feature in the modelling dataset. "
            "Change any value, or pick a real asteroid to fill the form, then press <b>Predict</b>.</p>"
            + (
                "<p>Model A answers from orbit shape and close-approach history only. "
                "It was not shown MOID, H or diameter.</p>"
                if model_key == "model_a" else
                "<p>Model B asks at most two questions, one about MOID and one about H. "
                "After predicting you will see which thresholds your asteroid crossed.</p>"
            )
        )
