"""Page 5: search and filter the asteroid dataset."""

import streamlit as st

from utils import ui
from utils.config import COLOR_HAZARD, COLOR_SAFE, FIELDS, H, LABEL, MOID

df = ui.get_data()

ui.page_header(
    "Dataset explorer",
    "Browse the asteroid dataset",
    "Every row of asteroids.csv. Search by name or ID, filter by class and by range, "
    "sort by clicking a column header, and download what you see.",
)

DEFAULT_COLUMNS = ["name", LABEL, H, MOID, "diameter_km_min", "diameter_km_max",
                   "closest_miss_distance_au", "fastest_relative_velocity_km_s"]
ALL_COLUMNS = ["id", "name", LABEL, *FIELDS]
CLASS_OPTIONS = ["All", "Hazardous", "Non-hazardous"]


def bounds(column: str) -> tuple[float, float]:
    return float(df[column].min()), float(df[column].max())


h_min, h_max = bounds(H)
moid_min, moid_max = bounds(MOID)


DEFAULTS = {
    "exp_search": "",
    "exp_class": "All",
    "exp_h": (h_min, h_max),
    "exp_moid": (moid_min, moid_max),
    "exp_approach": False,
    "exp_columns": DEFAULT_COLUMNS,
}


def reset_filters() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


# Widget values come from session state only, so "Reset filters" can set them.
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


with st.container(border=True):
    c1, c2 = st.columns([6, 6], vertical_alignment="bottom")
    with c1:
        search = st.text_input("Search", placeholder="Name or ID, e.g. Eros or 2000433", key="exp_search",
                               help="Matches any part of the name or ID. Not case sensitive.")
    with c2:
        klass = st.segmented_control("Class", CLASS_OPTIONS, key="exp_class",
                                     help="NASA's potentially hazardous flag.")
    c3, c4 = st.columns(2)
    with c3:
        h_range = st.slider("Absolute magnitude H (lower = larger)", h_min, h_max,
                            step=0.1, format="%.1f", key="exp_h")
    with c4:
        moid_range = st.slider("MOID (au)", moid_min, moid_max,
                               step=0.005, format="%.3f", key="exp_moid")
    c5, c6, c7 = st.columns([6, 4, 2], vertical_alignment="bottom")
    with c5:
        columns = st.multiselect("Columns", ALL_COLUMNS, key="exp_columns",
                                 format_func=lambda c: {"id": "ID", "name": "Name", LABEL: "Hazardous"}.get(c) or FIELDS[c].label)
    with c6:
        only_approach = st.toggle("Only with an Earth close approach", key="exp_approach",
                                  help="Hides rows whose close-approach columns are empty. These are the rows the models were trained on.")
    with c7:
        st.button("Reset filters", on_click=reset_filters, icon=":material/filter_alt_off:", width="stretch")

view = df
query = (search or "").strip()
if query:
    view = view[
        view["name"].str.contains(query, case=False, regex=False)
        | view["id"].str.contains(query, case=False, regex=False)
    ]
klass = klass or "All"  # a segmented control can be deselected
if klass == "Hazardous":
    view = view[view[LABEL]]
elif klass == "Non-hazardous":
    view = view[~view[LABEL]]
# Compare against the slider ends with a small tolerance so the full range keeps every row.
if h_range[0] > h_min + 1e-9 or h_range[1] < h_max - 1e-9:
    view = view[view[H].between(h_range[0] - 1e-9, h_range[1] + 1e-9)]
if moid_range[0] > moid_min + 1e-12 or moid_range[1] < moid_max - 1e-12:
    view = view[view[MOID].between(moid_range[0] - 1e-12, moid_range[1] + 1e-12)]
if only_approach:
    view = view.dropna(subset=["closest_miss_distance_au", "fastest_relative_velocity_km_s"])

n = len(view)
n_haz = int(view[LABEL].sum())
ui.kpi_row(
    [
        {"label": "Asteroids shown", "value": f"{n:,}", "sub": f"of {len(df):,} in the dataset", "accent": "#8B5CF6"},
        {"label": "Hazardous", "value": f"{n_haz:,}",
         "sub": f"{n_haz / n:.1%} of those shown" if n else "No rows match", "accent": COLOR_HAZARD},
        {"label": "Non-hazardous", "value": f"{n - n_haz:,}",
         "sub": f"{(n - n_haz) / n:.1%} of those shown" if n else "No rows match", "accent": COLOR_SAFE},
        {"label": "Median H", "value": f"{view[H].median():.2f}" if n else "–",
         "sub": "Lower means larger asteroids", "accent": "#06A5C2"},
    ]
)

if not columns:
    st.info("Choose at least one column to show the table.", icon=":material/view_column:")
elif n == 0:
    st.info("No asteroids match these filters. Widen a range or clear the search.", icon=":material/search_off:")
else:
    number = st.column_config.NumberColumn
    column_config = {
        "id": st.column_config.TextColumn("ID"),
        "name": st.column_config.TextColumn("Name", width="medium", pinned=True),
        LABEL: st.column_config.CheckboxColumn("Hazardous", help="NASA's potentially hazardous flag"),
        H: number("H (mag)", format="%.2f", help=FIELDS[H].help),
        MOID: number("MOID (au)", format="%.5f", help=FIELDS[MOID].help),
        "diameter_km_min": number("Diameter min (km)", format="%.3f"),
        "diameter_km_max": number("Diameter max (km)", format="%.3f"),
        "closest_miss_distance_au": number("Closest miss (au)", format="%.5f",
                                           help=FIELDS["closest_miss_distance_au"].help),
        "fastest_relative_velocity_km_s": number("Fastest velocity (km/s)", format="%.2f",
                                                 help=FIELDS["fastest_relative_velocity_km_s"].help),
        "eccentricity": number("Eccentricity", format="%.4f", help=FIELDS["eccentricity"].help),
        "inclination": number("Inclination (deg)", format="%.2f", help=FIELDS["inclination"].help),
        "semi_major_axis": number("Semi-major axis (au)", format="%.4f", help=FIELDS["semi_major_axis"].help),
        "perihelion_distance": number("Perihelion (au)", format="%.4f", help=FIELDS["perihelion_distance"].help),
        "aphelion_distance": number("Aphelion (au)", format="%.4f", help=FIELDS["aphelion_distance"].help),
        "orbital_period": number("Orbital period (days)", format="%.1f", help=FIELDS["orbital_period"].help),
    }
    ordered = [c for c in ALL_COLUMNS if c in columns]
    st.dataframe(view[ordered], hide_index=True, height=560, column_config=column_config)

    left, right = st.columns([3, 9], vertical_alignment="center")
    with left:
        st.download_button(
            "Download these rows (CSV)",
            data=view[ordered].to_csv(index=False).encode("utf-8"),
            file_name="asteroids_filtered.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    with right:
        st.caption(
            "Empty cells in the close-approach columns mean the asteroid has no recorded close approach "
            "to Earth. The download is a copy; asteroids.csv itself is never modified."
        )
