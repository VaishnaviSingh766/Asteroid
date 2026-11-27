"""Page 3: Random Forest vs Decision Tree on the shared test set."""

import pandas as pd
import streamlit as st
from utils import charts, ui
from utils.config import COLOR_MODEL_A, COLOR_MODEL_B, H, LABEL, MOID, NASA_H_LIMIT, NASA_MOID_LIMIT, short_label
from utils.models import derived_scores

df = ui.get_data()
bundle = ui.get_bundle()
rule = (df[MOID] <= NASA_MOID_LIMIT) & (df[H] <= NASA_H_LIMIT)
disagree = int((rule != df[LABEL]).sum())
m = bundle.metrics
a, b = m["model_a"], m["model_b"]
extra_a, extra_b = derived_scores(a["confusion_matrix"]), derived_scores(b["confusion_matrix"])
name_a, name_b = f"Model A: {a['name']}", f"Model B: {b['name']}"

ui.page_header(
    "Model comparison",
    "Random Forest vs Decision Tree",
    f"Both models were trained on the same {m['train_size']:,} asteroids and scored on the same "
    f"{m['test_size']:,}, so every difference below comes from the features each one was given.",
)

ui.kpi_row(
    [
        {"label": "Model A precision", "value": f"{a['precision']:.3f}",
         "sub": "Right a little over half the time when it flags one" if a["precision"] < 0.7 else "Of its hazardous calls are right",
         "accent": COLOR_MODEL_A},
        {"label": "Model A recall", "value": f"{a['recall']:.3f}",
         "sub": "Share of hazardous asteroids it catches", "accent": COLOR_MODEL_A},
        {"label": "Model B precision", "value": f"{b['precision']:.3f}",
         "sub": "Of its hazardous calls are right", "accent": COLOR_MODEL_B},
        {"label": "Model B recall", "value": f"{b['recall']:.3f}",
         "sub": "Share of hazardous asteroids it catches", "accent": COLOR_MODEL_B},
    ]
)

ui.section("Scores side by side", "Precision, recall and F1 are for the hazardous class. Accuracy counts both classes.")
left, right = st.columns([7, 5], gap="medium")
with left:
    rows = [
        ("Precision", a["precision"], b["precision"]),
        ("Recall", a["recall"], b["recall"]),
        ("F1 score", extra_a["f1"], extra_b["f1"]),
        ("Accuracy", extra_a["accuracy"], extra_b["accuracy"]),
    ]
    ui.chart(charts.metric_bars(rows, name_a, name_b), key="cmp_metrics")
with right:
    ui.chart(charts.error_bars(a["confusion_matrix"], b["confusion_matrix"], name_a, name_b), key="cmp_errors")

ui.section("Confusion matrices", f"Each cell counts test asteroids. Rows are NASA's label, columns are the model's prediction. Total {m['test_size']:,} per matrix.")
left, right = st.columns(2, gap="medium")
with left:
    ui.chart(charts.confusion_heatmap(a["confusion_matrix"], COLOR_MODEL_A, name_a), key="cmp_cm_a")
with right:
    ui.chart(charts.confusion_heatmap(b["confusion_matrix"], COLOR_MODEL_B, name_b), key="cmp_cm_b")

with st.expander("Show the numbers as a table"):
    table = pd.DataFrame(
        {
            "Measure": ["Precision", "Recall", "F1 score", "Accuracy",
                        "Correctly cleared (TN)", "False alarms (FP)", "Missed hazards (FN)", "Correctly flagged (TP)"],
            name_a: [f"{a['precision']:.3f}", f"{a['recall']:.3f}", f"{extra_a['f1']:.3f}", f"{extra_a['accuracy']:.3f}",
                     *(f"{a['confusion_matrix'][k]:,}" for k in ("tn", "fp", "fn", "tp"))],
            name_b: [f"{b['precision']:.3f}", f"{b['recall']:.3f}", f"{extra_b['f1']:.3f}", f"{extra_b['accuracy']:.3f}",
                     *(f"{b['confusion_matrix'][k]:,}" for k in ("tn", "fp", "fn", "tp"))],
        }
    )
    st.dataframe(table, hide_index=True)

ui.section("Why they differ", "The two models answer different questions.")
left, right = st.columns(2, gap="medium")
splits = {s["feature"]: s["threshold"] for s in b.get("splits", [])}
split_text = " and ".join(f"{short_label(f)} ≤ {t:.4f}" for f, t in splits.items())
top = sorted(a["feature_importances"].items(), key=lambda kv: kv[1], reverse=True)[:3]
top_text = ", ".join(f"{short_label(k).lower()} ({v:.2f})" for k, v in top)

with left:
    ui.card(
        f'<h4><span class="dot" style="background:{COLOR_MODEL_A}"></span>Model A: Random Forest</h4>'
        '<p class="tagline">Can you spot a hazardous asteroid without the numbers that define one?</p>'
        f"<p>An ensemble of {a['params']['n_estimators']} decision trees that vote, with class weights "
        f"balanced so the rarer hazardous class is not ignored. It sees {len(a['features'])} features: "
        + ", ".join(short_label(f).lower() for f in a["features"]) + ".</p>"
        "<p>MOID, H and diameter are deliberately held back. The model leans most on "
        f"{top_text}. A small recorded miss distance hints at a small MOID, which is why it works at all.</p>"
        "<p>Its ceiling is low for a structural reason: half of NASA's definition is size, and "
        "nothing in these features says how big the asteroid is.</p>"
    )
with right:
    ui.card(
        f'<h4><span class="dot" style="background:{COLOR_MODEL_B}"></span>Model B: Decision Tree</h4>'
        '<p class="tagline">Given the defining numbers, does a tiny tree rediscover the rule?</p>'
        f"<p>A single tree limited to depth {b['params']['max_depth']}, given only MOID and absolute "
        "magnitude H. It can ask at most two yes/no questions.</p>"
        f"<p>The splits it learned are {split_text}. NASA's definition is MOID ≤ 0.05 au and H ≤ 22, "
        "so the tree recovered the rule from the data almost exactly.</p>"
        f"<p>It still makes {b['confusion_matrix']['fp'] + b['confusion_matrix']['fn']} test errors. "
        f"Across the full dataset, {disagree:,} of NASA's labels disagree with the rule applied to the "
        "published MOID and H values, so no rule on these two numbers can be perfect.</p>"
    )

with st.expander("Model B's full decision tree"):
    st.code(b.get("tree_text", ""), language="text")

ui.note(
    "<b>Takeaway.</b> Model B is not a better algorithm than Model A. A random forest is the more "
    "powerful method, but features matter more than the model: two informative numbers and two "
    "questions beat eight indirect features and 300 trees."
)
