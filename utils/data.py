"""Loading asteroids.csv for the dashboard. The CSV is only ever read, never written."""

import pandas as pd
import streamlit as st

from utils.config import CSV_PATH, FIELDS, LABEL


class DataError(Exception):
    """The dataset is missing or not in the expected shape."""


REQUIRED_COLUMNS = ["id", "name", LABEL, *FIELDS]


@st.cache_data(show_spinner="Loading asteroid dataset…")
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"asteroids.csv is missing expected columns: {', '.join(missing)}")
    if df.empty:
        raise DataError("asteroids.csv has no rows.")

    for column in FIELDS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[LABEL].dtype != bool:
        mapped = (
            df[LABEL].astype(str).str.strip().str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )
        df = df[mapped.notna()].copy()
        df[LABEL] = mapped[mapped.notna()].astype(bool)

    df["id"] = df["id"].astype(str)
    df["name"] = df["name"].astype(str)
    return df.reset_index(drop=True)


def load_asteroids() -> pd.DataFrame:
    """Every asteroid in the CSV, including rows with missing close-approach values."""
    if not CSV_PATH.exists():
        raise DataError(
            "asteroids.csv was not found in the project folder. "
            "Run fetch_data.py to build it (the first download needs a NASA API key)."
        )
    try:
        return _read_csv(str(CSV_PATH), CSV_PATH.stat().st_mtime)
    except DataError:
        raise
    except Exception as exc:  # unreadable or corrupt file
        raise DataError(f"asteroids.csv could not be read: {exc}") from exc


def modelling_rows(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rows with every model feature present: the same filter train_models.py applies."""
    return df.dropna(subset=[*features, LABEL])
