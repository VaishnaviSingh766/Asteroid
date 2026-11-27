"""Train and evaluate the two hazard models and save the plots.

Model A: random forest on close-approach + orbit-shape features only.
Model B: depth-2 decision tree on MOID and H only (the rule check).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
PINK = "#E8447A"
INK = "#3A1C2B"
SEED = 42

LABEL = "is_potentially_hazardous"
MOID = "minimum_orbit_intersection"
H = "absolute_magnitude_h"

FEATURES_A = [
    "closest_miss_distance_au",
    "fastest_relative_velocity_km_s",
    "eccentricity",
    "inclination",
    "semi_major_axis",
    "perihelion_distance",
    "aphelion_distance",
    "orbital_period",
]
FEATURES_B = [MOID, H]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    print(f"\n{name} - test set, hazardous class")
    print(f"  precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"  recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print("  confusion matrix:")
    print("                       pred safe  pred hazardous")
    print(f"    actual safe        {tn:9d}  {fp:14d}")
    print(f"    actual hazardous   {fn:9d}  {tp:14d}")


def main():
    df = pd.read_csv(ROOT / "asteroids.csv")
    before = len(df)
    df = df.dropna(subset=FEATURES_A + FEATURES_B + [LABEL]).reset_index(drop=True)
    y = df[LABEL].astype(bool)

    print(f"asteroids: {before} loaded, {len(df)} with complete features")
    print("\nClass balance")
    counts = y.value_counts()
    for value, label in [(False, "not hazardous"), (True, "hazardous")]:
        n = int(counts.get(value, 0))
        print(f"  {label:14s} {n:5d}  ({n / len(df):.1%})")

    # One stratified 80/20 split, shared by both models so they are scored on the same asteroids.
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.2, stratify=y, random_state=SEED
    )
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    print(f"\nsplit: {len(train_idx)} train / {len(test_idx)} test (stratified)")

    # Model A
    forest = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    forest.fit(df.loc[train_idx, FEATURES_A], y_train)
    report(
        "Model A (random forest, no MOID / H / diameter)",
        y_test,
        forest.predict(df.loc[test_idx, FEATURES_A]),
    )

    # Model B
    tree = DecisionTreeClassifier(max_depth=2, random_state=SEED)
    tree.fit(df.loc[train_idx, FEATURES_B], y_train)
    report(
        "Model B (decision tree, depth 2, MOID + H)",
        y_test,
        tree.predict(df.loc[test_idx, FEATURES_B]),
    )

    print("\nModel B split thresholds")
    t = tree.tree_
    for node in range(t.node_count):
        if t.children_left[node] != -1:
            print(f"  node {node}: {FEATURES_B[t.feature[node]]} <= {t.threshold[node]:.4f}")
    print("\nModel B tree")
    print(export_text(tree, feature_names=FEATURES_B, decimals=4))

    plot_moid_vs_h(df, y)
    plot_importance(forest)
    save_artifacts(df, y, before, train_idx, test_idx, forest, tree)


def model_summary(model, features, df, y, test_idx):
    """Test-set scores for one fitted model, in a JSON-friendly shape."""
    y_test = y.loc[test_idx]
    y_pred = model.predict(df.loc[test_idx, features])
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[False, True]).ravel()
    return {
        "features": features,
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_artifacts(df, y, loaded, train_idx, test_idx, forest, tree):
    """Save the fitted models and their test-set scores for the dashboard (app.py).

    Nothing here changes training: it only writes what main() already fitted.
    """
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(forest, MODELS_DIR / "model_a_random_forest.joblib", compress=3)
    joblib.dump(tree, MODELS_DIR / "model_b_decision_tree.joblib")

    summary_a = model_summary(forest, FEATURES_A, df, y, test_idx)
    summary_a["name"] = "Random Forest"
    summary_a["params"] = {"n_estimators": 300, "class_weight": "balanced"}
    summary_a["feature_importances"] = {
        f: float(v) for f, v in zip(FEATURES_A, forest.feature_importances_)
    }

    summary_b = model_summary(tree, FEATURES_B, df, y, test_idx)
    summary_b["name"] = "Decision Tree"
    summary_b["params"] = {"max_depth": 2}
    t = tree.tree_
    summary_b["splits"] = [
        {"node": int(n), "feature": FEATURES_B[t.feature[n]], "threshold": float(t.threshold[n])}
        for n in range(t.node_count)
        if t.children_left[n] != -1
    ]
    summary_b["tree_text"] = export_text(tree, feature_names=FEATURES_B, decimals=4)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "label": LABEL,
        "rows_loaded": int(loaded),
        "rows_complete": int(len(df)),
        "hazardous": int(y.sum()),
        "not_hazardous": int((~y).sum()),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "model_a": summary_a,
        "model_b": summary_b,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved models and metrics.json to {MODELS_DIR.name}/")


def plot_moid_vs_h(df, y):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    groups = [
        (~y, INK, 0.35, f"Not hazardous ({int((~y).sum()):,})"),
        (y, PINK, 0.75, f"Hazardous ({int(y.sum()):,})"),
    ]
    for mask, color, alpha, label in groups:
        ax.scatter(
            df.loc[mask, MOID], df.loc[mask, H],
            s=12, color=color, alpha=alpha, linewidths=0, label=label,
        )
    ax.set_xscale("log")
    ax.axvline(0.05, color=INK, linestyle="--", linewidth=1)
    ax.axhline(22, color=INK, linestyle="--", linewidth=1)
    ax.annotate("MOID = 0.05 au", xy=(0.05, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", fontsize=9)
    ax.annotate("H = 22", xy=(1, 22), xycoords=("axes fraction", "data"),
                xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=9)
    ax.set_xlabel("Minimum orbit intersection distance, MOID (au, log scale)")
    ax.set_ylabel("Absolute magnitude H (lower = larger)")
    ax.set_title("Hazardous asteroids sit in one corner: MOID ≤ 0.05 au and H ≤ 22")
    legend = ax.legend(frameon=False, loc="lower left", markerscale=2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.savefig(ROOT / "moid_vs_h.png")
    plt.close(fig)
    print("saved moid_vs_h.png")


def plot_importance(forest):
    imp = pd.Series(forest.feature_importances_, index=FEATURES_A).sort_values()
    labels = {
        "closest_miss_distance_au": "Closest miss distance",
        "fastest_relative_velocity_km_s": "Fastest relative velocity",
        "eccentricity": "Eccentricity",
        "inclination": "Inclination",
        "semi_major_axis": "Semi-major axis",
        "perihelion_distance": "Perihelion distance",
        "aphelion_distance": "Aphelion distance",
        "orbital_period": "Orbital period",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh([labels[f] for f in imp.index], imp.values, color=PINK, height=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9, color=INK)
    ax.set_xlabel("Feature importance (mean decrease in impurity)")
    ax.set_title("Model A: what the random forest relies on")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.08)
    fig.savefig(ROOT / "feature_importance.png")
    plt.close(fig)
    print("saved feature_importance.png")


if __name__ == "__main__":
    main()
