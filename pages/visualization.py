"""Page 4: the saved plots from train_models.py plus interactive versions."""

import streamlit as st

from utils import charts, ui
from utils.config import FIELDS, H, IMPORTANCE_PLOT, LABEL, MOID, MOID_PLOT, NASA_H_LIMIT, NASA_MOID_LIMIT, short_label

df = ui.get_data()
bundle = ui.get_bundle()
m = bundle.metrics

ui.page_header(
    "Data visualization",
    "See why the models behave as they do",
    "Interactive charts built from asteroids.csv and the saved models, next to the two "
    "figures that train_models.py writes. Hover any point or bar for exact values.",
)


def saved_plot(path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{path.name} was not found. Run train_models.py to create it.", icon=":material/image:")


tab_moid, tab_imp, tab_dist, tab_pair = st.tabs(
    ["MOID vs H", "Feature importance", "Feature distributions", "Compare two features"]
)

with tab_moid:
    in_corner = df[(df[MOID] <= NASA_MOID_LIMIT) & (df[H] <= NASA_H_LIMIT)]
    corner_haz = int(in_corner[LABEL].sum())
    outside_haz = int(df[LABEL].sum()) - corner_haz
    ui.kpi_row(
        [
            {"label": "Asteroids in the corner", "value": f"{len(in_corner):,}",
             "sub": f"MOID ≤ {NASA_MOID_LIMIT} au and H ≤ {NASA_H_LIMIT:g}", "accent": "#8B5CF6"},
            {"label": "Of those, hazardous", "value": f"{corner_haz:,}",
             "sub": f"{corner_haz / len(in_corner):.1%} of the corner" if len(in_corner) else "", "accent": "#E2569A"},
            {"label": "Hazardous outside it", "value": f"{outside_haz:,}",
             "sub": "Labels that do not follow the rule", "accent": "#06A5C2"},
        ]
    )
    ui.chart(charts.moid_h_scatter(df, m["model_b"].get("splits", [])), key="viz_moid_h")
    ui.note(
        "<b>What this shows.</b> Each dot is one asteroid. MOID is how close its orbit comes to "
        "Earth's orbit, on a log scale because values span five orders of magnitude. H is brightness, "
        "which stands in for size: lower H means a larger asteroid. The dashed lines are the two "
        "thresholds Model B learned. Almost every hazardous asteroid falls in the lower-left box they form. "
        "Drag to zoom, double-click to reset, click a legend entry to hide a class."
    )
    with st.expander("Original figure from train_models.py (moid_vs_h.png)", expanded=True):
        saved_plot(MOID_PLOT, "moid_vs_h.png, as saved by train_models.py. Dashed lines mark NASA's rule: MOID = 0.05 au and H = 22.")

with tab_imp:
    importances = m["model_a"]["feature_importances"]
    left, right = st.columns([7, 5], gap="medium")
    with left:
        ui.chart(charts.importance_bars(importances), key="viz_importance")
    with right:
        ranked = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
        first, second = ranked[0], ranked[1]
        ui.card(
            "<h4>Reading the chart</h4>"
            '<p class="tagline">Importances are read from the saved random forest and sum to 1.</p>'
            f"<p><b>{short_label(first[0])}</b> matters most ({first[1]:.2f}), followed by "
            f"<b>{short_label(second[0]).lower()}</b> ({second[1]:.2f}).</p>"
            "<p>An asteroid can never pass closer to Earth than its MOID, so a small recorded miss "
            "distance is indirect evidence of a small MOID. That is the signal Model A picks up.</p>"
            "<p>Importance measures how much each feature reduced impurity across the trees. It says "
            "what the model relied on, not what causes an asteroid to be hazardous, and it can be "
            "shared unevenly between correlated features such as semi-major axis and orbital period.</p>"
        )
    with st.expander("Original figure from train_models.py (feature_importance.png)", expanded=True):
        saved_plot(IMPORTANCE_PLOT, "feature_importance.png, as saved by train_models.py.")

with tab_dist:
    numeric = list(FIELDS)
    c1, c2, c3 = st.columns([5, 2, 3], vertical_alignment="bottom")
    with c1:
        feature = st.selectbox("Feature", numeric, format_func=lambda f: FIELDS[f].label, key="viz_dist_feature")
    with c2:
        log_x = st.toggle("Log scale", value=feature == MOID, key=f"viz_dist_log_{feature}",
                          help="Useful for features that span several orders of magnitude.")
    with c3:
        normalise = st.toggle("Compare as share of class", value=True, key="viz_dist_norm",
                              help="Each class is scaled to 100% so the smaller hazardous class is not flattened.")
    missing = int(df[feature].isna().sum())
    ui.chart(charts.feature_hist(df, feature, log_x, normalise), key="viz_dist")
    summary = (
        df.dropna(subset=[feature]).groupby(df[LABEL].map({False: "Not hazardous", True: "Hazardous"}))[feature]
        .agg(Asteroids="count", Median="median", Mean="mean", Minimum="min", Maximum="max")
        .rename_axis("Class").reset_index()
    )
    st.dataframe(summary, hide_index=True)
    ui.note(
        f"<b>{FIELDS[feature].label}.</b> {FIELDS[feature].help or 'Estimated from absolute magnitude.'} "
        "Where the two outlines sit apart, the feature helps separate the classes. Where they overlap, it does not."
        + (f" {missing:,} asteroids have no value for this feature and are left out." if missing else "")
    )

with tab_pair:
    c1, c2, c3, c4 = st.columns([4, 4, 2, 2], vertical_alignment="bottom")
    with c1:
        x = st.selectbox("Horizontal axis", numeric, index=numeric.index("closest_miss_distance_au"),
                         format_func=lambda f: FIELDS[f].label, key="viz_pair_x")
    with c2:
        y = st.selectbox("Vertical axis", numeric, index=numeric.index("perihelion_distance"),
                         format_func=lambda f: FIELDS[f].label, key="viz_pair_y")
    with c3:
        pair_log_x = st.toggle("Log X", value=False, key="viz_pair_logx")
    with c4:
        pair_log_y = st.toggle("Log Y", value=False, key="viz_pair_logy")
    if x == y:
        st.warning("Pick two different features to compare.", icon=":material/warning:")
    else:
        shown = df.dropna(subset=[x, y])
        ui.chart(
            charts.class_scatter(df, x, y, pair_log_x, pair_log_y,
                                 title=f"{short_label(y)} against {short_label(x)}"),
            key="viz_pair",
        )
        corr = shown[x].corr(shown[y])
        ui.note(
            f"<b>{len(shown):,} asteroids plotted.</b> Correlation between the two features: {corr:.2f}. "
            "The default view shows Model A's two most useful inputs: hazardous asteroids cluster at "
            "small miss distances, but they overlap heavily with non-hazardous ones, which is why Model A "
            "makes many more mistakes than Model B."
            + (f" {len(df) - len(shown):,} asteroids with a missing value are left out." if len(shown) < len(df) else "")
        )
