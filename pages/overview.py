"""Page 1: headline numbers, class distribution and model scores."""

import streamlit as st

from utils import charts, ui
from utils.config import COLOR_HAZARD, COLOR_MODEL_A, COLOR_MODEL_B, COLOR_SAFE, LABEL
from utils.data import modelling_rows
from utils.models import derived_scores

df = ui.get_data()
bundle = ui.get_bundle()
m = bundle.metrics

ui.page_header(
    "Near-Earth object analysis",
    "Asteroid Hazard Prediction System",
    "Two machine-learning models trained on NASA near-Earth asteroid data. One tries to spot "
    "hazardous asteroids from their orbit and close approaches alone. The other is given the "
    "two numbers NASA uses in its definition, to see whether it rediscovers the rule.",
    hero=True,
)
ui.stale_warning(df, bundle)

total = len(df)
hazardous = int(df[LABEL].sum())
safe = total - hazardous

ui.kpi_row(
    [
        {"label": "Total asteroids analyzed", "value": f"{total:,}",
         "sub": "Rows in asteroids.csv", "accent": "#8B5CF6"},
        {"label": "Hazardous", "value": f"{hazardous:,}",
         "sub": "Flagged potentially hazardous by NASA", "accent": COLOR_HAZARD},
        {"label": "Non-hazardous", "value": f"{safe:,}",
         "sub": "Not flagged", "accent": COLOR_SAFE},
        {"label": "Hazardous share", "value": f"{hazardous / total:.1%}",
         "sub": "Of the full dataset", "accent": "#06A5C2"},
    ]
)

all_features = bundle.features("model_a") + bundle.features("model_b")
used = modelling_rows(df, all_features)
dropped = total - len(used)
ui.note(
    f"<b>{len(used):,} of the {total:,} asteroids were used for modelling.</b> "
    f"The other {dropped:,} have no recorded close approach to Earth, so two of Model A's "
    "inputs are empty for them. Both models are trained and tested on the same asteroids."
)

ui.section("Class distribution", "How many asteroids carry NASA's hazardous flag, and whether that share holds across the data used for training and testing.")

left, right = st.columns([5, 7], gap="medium")
with left:
    ui.chart(charts.class_donut(hazardous, safe), key="overview_donut")
with right:
    cm = m["model_b"]["confusion_matrix"]  # same test set for both models
    test_haz, test_safe = cm["fn"] + cm["tp"], cm["tn"] + cm["fp"]
    groups = [
        (f"Full dataset ({total:,})", hazardous, safe),
        (f"Modelling set ({m['rows_complete']:,})", m["hazardous"], m["not_hazardous"]),
        (f"Training set ({m['train_size']:,})", m["hazardous"] - test_haz, m["not_hazardous"] - test_safe),
        (f"Test set ({m['test_size']:,})", test_haz, test_safe),
    ]
    ui.chart(charts.class_share_bars(groups), key="overview_shares")

ui.section("Model performance", f"Scored on the {m['test_size']:,} held-out test asteroids. Precision and recall are for the hazardous class.")


def model_card(key: str, label: str, color: str, tagline: str) -> str:
    info = m[key]
    extra = derived_scores(info["confusion_matrix"])
    stats = [
        ("Precision", info["precision"]),
        ("Recall", info["recall"]),
        ("F1 score", extra["f1"]),
        ("Accuracy", extra["accuracy"]),
    ]
    tiles = "".join(
        f'<div class="stat"><div class="stat-k">{k}</div><div class="stat-v">{v:.3f}</div></div>'
        for k, v in stats
    )
    return (
        f'<h4><span class="dot" style="background:{color}"></span>{label}: {info["name"]}</h4>'
        f'<p class="tagline">{tagline}</p><div class="stat-grid">{tiles}</div>'
    )


col_a, col_b = st.columns(2, gap="medium")
with col_a:
    ui.card(model_card("model_a", "Model A", COLOR_MODEL_A,
                       f"{len(m['model_a']['features'])} orbit and close-approach features. No MOID, H or diameter."))
with col_b:
    ui.card(model_card("model_b", "Model B", COLOR_MODEL_B,
                       "Depth-2 decision tree on MOID and absolute magnitude H only."))

ui.note(
    "<b>How to read these.</b> Precision is how often a hazardous prediction is right. "
    "Recall is the share of truly hazardous asteroids the model catches. Accuracy looks high "
    "for both models partly because most asteroids are not hazardous, so precision and recall "
    "are the fairer comparison. See <b>Model Comparison</b> for the confusion matrices."
)
