"""Paths, column metadata and colours shared by every dashboard page."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "asteroids.csv"
MODELS_DIR = ROOT / "models"
MODEL_A_PATH = MODELS_DIR / "model_a_random_forest.joblib"
MODEL_B_PATH = MODELS_DIR / "model_b_decision_tree.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
ASSETS_DIR = ROOT / "assets"
MOID_PLOT = ROOT / "moid_vs_h.png"
IMPORTANCE_PLOT = ROOT / "feature_importance.png"

LABEL = "is_potentially_hazardous"
MOID = "minimum_orbit_intersection"
H = "absolute_magnitude_h"

# NASA's published definition of a potentially hazardous asteroid.
NASA_MOID_LIMIT = 0.05
NASA_H_LIMIT = 22.0

# Chart colours. Both pairs were checked for colour-blind separation on the dark surface.
COLOR_SAFE = "#2F9CE8"
COLOR_HAZARD = "#E2569A"
COLOR_MODEL_A = "#8B5CF6"
COLOR_MODEL_B = "#06A5C2"
SURFACE = "#0F1530"
GRID = "#222A50"
INK = "#E6E9F5"
INK_2 = "#A9B1D1"
INK_3 = "#7B84A8"

CLASS_NAMES = {False: "Not hazardous", True: "Hazardous"}
CLASS_COLORS = {"Not hazardous": COLOR_SAFE, "Hazardous": COLOR_HAZARD}


@dataclass(frozen=True)
class Field:
    label: str
    unit: str
    help: str
    min_value: float
    max_value: float
    step: float
    fmt: str

    @property
    def axis(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


# min_value / max_value are the physically valid input range, not the training range.
FIELDS = {
    MOID: Field(
        "Minimum orbit intersection distance (MOID)", "au",
        "Smallest distance between the asteroid's orbit and Earth's orbit.",
        0.0, 10.0, 0.001, "%.5f",
    ),
    H: Field(
        "Absolute magnitude (H)", "mag",
        "Brightness at a standard distance. Lower H means a larger asteroid.",
        0.0, 40.0, 0.1, "%.2f",
    ),
    "closest_miss_distance_au": Field(
        "Closest miss distance", "au",
        "Smallest recorded miss distance over the asteroid's close approaches to Earth.",
        0.0, 10.0, 0.001, "%.5f",
    ),
    "fastest_relative_velocity_km_s": Field(
        "Fastest relative velocity", "km/s",
        "Highest speed relative to Earth over the same close approaches.",
        0.0, 150.0, 0.1, "%.3f",
    ),
    "eccentricity": Field(
        "Eccentricity", "",
        "Orbit shape: 0 is a circle, values near 1 are very elongated.",
        0.0, 0.9999, 0.01, "%.4f",
    ),
    "inclination": Field(
        "Inclination", "deg",
        "Tilt of the orbit relative to the plane of Earth's orbit.",
        0.0, 180.0, 0.5, "%.3f",
    ),
    "semi_major_axis": Field(
        "Semi-major axis", "au",
        "Half the longest diameter of the orbit.",
        0.01, 100.0, 0.01, "%.4f",
    ),
    "perihelion_distance": Field(
        "Perihelion distance", "au",
        "Closest distance to the Sun.",
        0.001, 100.0, 0.01, "%.4f",
    ),
    "aphelion_distance": Field(
        "Aphelion distance", "au",
        "Farthest distance from the Sun.",
        0.01, 200.0, 0.01, "%.4f",
    ),
    "orbital_period": Field(
        "Orbital period", "days",
        "Time to complete one orbit around the Sun.",
        1.0, 200000.0, 1.0, "%.2f",
    ),
    "diameter_km_min": Field("Estimated diameter, min", "km", "", 0.0, 1000.0, 0.01, "%.3f"),
    "diameter_km_max": Field("Estimated diameter, max", "km", "", 0.0, 1000.0, 0.01, "%.3f"),
}


def short_label(column: str) -> str:
    """Compact label for tables and chart ticks."""
    return {
        MOID: "MOID",
        H: "Absolute magnitude H",
    }.get(column, FIELDS[column].label if column in FIELDS else column)
