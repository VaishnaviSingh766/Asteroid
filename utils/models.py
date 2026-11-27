"""Loading the trained models saved by train_models.py and predicting with them.

Nothing is trained here. If the saved files are missing, the pages show how to
create them instead of fitting anything behind the user's back.
"""

import json
import math
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import FIELDS, METRICS_PATH, MODEL_A_PATH, MODEL_B_PATH

TRAIN_COMMAND = r".\venv\Scripts\python.exe train_models.py"
ORBIT_TRIPLE = ("perihelion_distance", "semi_major_axis", "aphelion_distance")


class ArtifactError(Exception):
    """The saved models or metrics are missing or unusable."""


@dataclass(frozen=True)
class Bundle:
    forest: object
    tree: object
    metrics: dict

    def model(self, key: str):
        return self.forest if key == "model_a" else self.tree

    def features(self, key: str) -> list[str]:
        return list(self.metrics[key]["features"])


@st.cache_resource(show_spinner="Loading trained models…")
def _load(mtimes: tuple) -> Bundle:
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        forest = joblib.load(MODEL_A_PATH)
        tree = joblib.load(MODEL_B_PATH)
    except Exception as exc:
        raise ArtifactError(
            f"The saved models could not be loaded ({type(exc).__name__}: {exc}). "
            "They may have been saved with a different scikit-learn version. "
            f"Re-create them with: {TRAIN_COMMAND}"
        ) from exc

    for key, model in (("model_a", forest), ("model_b", tree)):
        expected = metrics.get(key, {}).get("features")
        actual = list(getattr(model, "feature_names_in_", []))
        if not expected or expected != actual:
            raise ArtifactError(
                f"metrics.json and the saved {key} disagree about feature columns. "
                f"Re-create them with: {TRAIN_COMMAND}"
            )
    return Bundle(forest=forest, tree=tree, metrics=metrics)


def load_bundle() -> Bundle:
    paths = (MODEL_A_PATH, MODEL_B_PATH, METRICS_PATH)
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise ArtifactError(
            f"Trained model files are missing from models/: {', '.join(missing)}. "
            f"Create them once with: {TRAIN_COMMAND}"
        )
    return _load(tuple(p.stat().st_mtime for p in paths))


def derived_scores(cm: dict) -> dict:
    """Accuracy and F1 computed from a saved confusion matrix (hazardous = positive)."""
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tn + tp) / total if total else 0.0, "f1": f1}


def validate_inputs(values: dict, features: list[str], ranges: pd.DataFrame | None):
    """Return (errors, warnings) for one set of form values."""
    errors, warnings = [], []
    for name in features:
        field = FIELDS[name]
        value = values.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            errors.append(f"{field.label} is empty. Enter a value.")
            continue
        if not math.isfinite(value):
            errors.append(f"{field.label} must be a finite number.")
            continue
        if not field.min_value <= value <= field.max_value:
            unit = f" {field.unit}" if field.unit else ""
            errors.append(
                f"{field.label} must be between {field.min_value:g} and {field.max_value:g}{unit}."
            )
            continue
        if ranges is not None and name in ranges.columns:
            low, high = ranges.loc["min", name], ranges.loc["max", name]
            if value < low or value > high:
                warnings.append(
                    f"{field.label} = {value:g} is outside the range in the training data "
                    f"({low:.4g} to {high:.4g}), so this prediction is an extrapolation."
                )
    if errors:
        return errors, warnings

    if all(k in features for k in ORBIT_TRIPLE):
        q, a, big_q = (values[k] for k in ORBIT_TRIPLE)
        if not q <= a <= big_q:
            warnings.append(
                "These orbit values are not physically consistent: perihelion should be "
                "≤ semi-major axis ≤ aphelion. The model still returns an answer, but "
                "no real orbit looks like this."
            )
    return errors, warnings


def predict(bundle: Bundle, key: str, values: dict) -> dict:
    """Run the saved model on one asteroid. Returns the class and the hazardous share."""
    features = bundle.features(key)
    model = bundle.model(key)
    row = pd.DataFrame([[float(values[f]) for f in features]], columns=features)
    predicted = bool(model.predict(row)[0])
    proba = model.predict_proba(row)[0]
    classes = [bool(c) for c in model.classes_]
    p_hazard = float(proba[classes.index(True)]) if True in classes else 0.0
    result = {
        "model": key,
        "hazardous": predicted,
        "p_hazard": p_hazard,
        "values": {f: float(values[f]) for f in features},
    }
    if key == "model_b":
        result["path"] = tree_path(model, row, features)
    return result


def tree_path(tree, row: pd.DataFrame, features: list[str]) -> dict:
    """The split nodes this asteroid passed through in the fitted decision tree."""
    t = tree.tree_
    nodes = tree.decision_path(row).indices.tolist()
    steps = []
    for node, next_node in zip(nodes[:-1], nodes[1:]):
        feature = features[t.feature[node]]
        steps.append(
            {
                "feature": feature,
                "threshold": float(t.threshold[node]),
                "value": float(row.iloc[0][feature]),
                # True means the value was <= threshold (the left branch).
                "below": bool(next_node == t.children_left[node]),
            }
        )
    leaf = nodes[-1]
    counts = np.asarray(t.value[leaf][0], dtype=float)
    share = counts / counts.sum() if counts.sum() else counts
    classes = [bool(c) for c in tree.classes_]
    return {
        "steps": steps,
        "leaf_samples": int(t.n_node_samples[leaf]),
        "leaf_hazard_share": float(share[classes.index(True)]) if True in classes else 0.0,
    }
