"""Plotly figures for the dashboard. Every figure is built from the CSV or metrics.json."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.config import (
    CLASS_COLORS,
    COLOR_HAZARD,
    COLOR_MODEL_A,
    COLOR_MODEL_B,
    COLOR_SAFE,
    FIELDS,
    GRID,
    H,
    INK,
    INK_2,
    INK_3,
    LABEL,
    MOID,
    NASA_H_LIMIT,
    NASA_MOID_LIMIT,
    SURFACE,
    short_label,
)

FONT = "Inter, Segoe UI, system-ui, sans-serif"


def style(fig: go.Figure, title: str = "", height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top",
                   font=dict(size=15, color=INK, family=FONT)),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12.5, color=INK_2),
        margin=dict(l=56, r=24, t=96 if legend else 56, b=60),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.0, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(color=INK_2, size=12)),
        hoverlabel=dict(bgcolor="#151C3D", bordercolor="#3A4480",
                        font=dict(color=INK, family=FONT, size=12.5)),
        bargap=0.3,
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#3A4480", tickfont=dict(color=INK_3),
                title_font=dict(color=INK_2, size=12.5))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def class_donut(hazardous: int, safe: int) -> go.Figure:
    total = hazardous + safe
    fig = go.Figure(
        go.Pie(
            labels=["Not hazardous", "Hazardous"],
            values=[safe, hazardous],
            hole=0.68,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[COLOR_SAFE, COLOR_HAZARD], line=dict(color=SURFACE, width=3)),
            textinfo="percent",
            textposition="outside",
            textfont=dict(color=INK, size=13),
            hovertemplate="<b>%{label}</b><br>%{value:,} asteroids (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(text=f"<b>{total:,}</b>", x=0.5, y=0.54, showarrow=False,
                       font=dict(size=30, color=INK, family="Space Grotesk, " + FONT))
    fig.add_annotation(text="asteroids", x=0.5, y=0.41, showarrow=False, font=dict(size=13, color=INK_3))
    style(fig, "Hazardous vs non-hazardous, full dataset", height=380)
    fig.update_layout(margin=dict(l=24, r=24, t=84, b=30))
    return fig


def class_share_bars(groups: list[tuple[str, int, int]]) -> go.Figure:
    """groups: (name, hazardous, safe). One 100% bar per group so shares compare directly."""
    names = [g[0] for g in groups]
    fig = go.Figure()
    for label, idx, color in (("Not hazardous", 2, COLOR_SAFE), ("Hazardous", 1, COLOR_HAZARD)):
        counts = [g[idx] for g in groups]
        shares = [g[idx] / (g[1] + g[2]) * 100 for g in groups]
        fig.add_bar(
            y=names, x=shares, name=label, orientation="h",
            marker=dict(color=color, line=dict(color=SURFACE, width=2), cornerradius=4),
            text=[f"{s:.1f}%" for s in shares], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=12.5),
            customdata=counts,
            hovertemplate="<b>%{y}</b><br>" + label + ": %{customdata:,} (%{x:.1f}%)<extra></extra>",
        )
    style(fig, "Class share in each slice of the data", height=380)
    fig.update_layout(barmode="stack", bargap=0.42)
    fig.update_xaxes(title_text="Share of asteroids (%)", range=[0, 100], ticksuffix="%")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK_2, size=12.5))
    fig.update_layout(margin=dict(l=150, r=24, t=84, b=52))
    return fig


def metric_bars(rows: list[tuple[str, float, float]], name_a: str, name_b: str) -> go.Figure:
    """rows: (metric name, Model A value, Model B value)."""
    labels = [r[0] for r in rows]
    fig = go.Figure()
    for name, idx, color in ((name_a, 1, COLOR_MODEL_A), (name_b, 2, COLOR_MODEL_B)):
        values = [r[idx] for r in rows]
        fig.add_bar(
            x=labels, y=values, name=name,
            marker=dict(color=color, line=dict(color=SURFACE, width=2), cornerradius=4),
            text=[f"{v:.3f}" for v in values], textposition="outside",
            textfont=dict(color=INK, size=12.5), cliponaxis=False,
            hovertemplate="<b>" + name + "</b><br>%{x}: %{y:.3f}<extra></extra>",
        )
    style(fig, "Test-set scores, hazardous class", height=420)
    fig.update_layout(barmode="group", bargap=0.34, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.12], title_text="Score (0 to 1)", tickformat=".1f")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=INK_2, size=13))
    return fig


def error_bars(cm_a: dict, cm_b: dict, name_a: str, name_b: str) -> go.Figure:
    labels = ["False alarms<br>(safe flagged hazardous)", "Misses<br>(hazardous called safe)"]
    fig = go.Figure()
    for name, cm, color in ((name_a, cm_a, COLOR_MODEL_A), (name_b, cm_b, COLOR_MODEL_B)):
        values = [cm["fp"], cm["fn"]]
        fig.add_bar(
            x=labels, y=values, name=name,
            marker=dict(color=color, line=dict(color=SURFACE, width=2), cornerradius=4),
            text=[f"{v:,}" for v in values], textposition="outside",
            textfont=dict(color=INK, size=12.5), cliponaxis=False,
            hovertemplate="<b>" + name + "</b><br>%{y:,} asteroids<extra></extra>",
        )
    style(fig, "Mistakes on the test set", height=420)
    fig.update_layout(barmode="group", bargap=0.34, bargroupgap=0.08)
    fig.update_yaxes(title_text="Asteroids", rangemode="tozero")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=INK_2, size=12.5))
    return fig


def confusion_heatmap(cm: dict, color: str, title: str) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    kinds = [["Correctly cleared", "False alarm"], ["Missed hazard", "Correctly flagged"]]
    total = sum(map(sum, z))
    text = [[f"<b>{z[r][c]:,}</b><br>{kinds[r][c]}" for c in range(2)] for r in range(2)]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted safe", "Predicted hazardous"],
            y=["Actually safe", "Actually hazardous"],
            colorscale=[[0, "#131A3A"], [1, color]],
            zmin=0, zmax=max(map(max, z)),
            showscale=False, xgap=4, ygap=4,
            text=text, texttemplate="%{text}", textfont=dict(color="#FFFFFF", size=14),
            customdata=[[z[r][c] / total * 100 for c in range(2)] for r in range(2)],
            hovertemplate="%{y}, %{x}<br><b>%{z:,}</b> asteroids (%{customdata:.1f}% of test set)<extra></extra>",
        )
    )
    style(fig, title, height=360, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK_2, size=12.5))
    fig.update_xaxes(side="bottom", showgrid=False, tickfont=dict(color=INK_2, size=12.5))
    fig.update_layout(margin=dict(l=130, r=24, t=56, b=44))
    return fig


def _scatter_trace(df: pd.DataFrame, x: str, y: str, label: str, opacity: float) -> go.Scattergl:
    fx, fy = FIELDS[x], FIELDS[y]
    return go.Scattergl(
        x=df[x], y=df[y], mode="markers", name=f"{label} ({len(df):,})",
        marker=dict(color=CLASS_COLORS[label], size=5.5, opacity=opacity, line=dict(width=0)),
        customdata=np.stack([df["name"].to_numpy()], axis=-1) if len(df) else None,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            f"{short_label(x)}: %{{x:.5g}} {fx.unit}<br>"
            f"{short_label(y)}: %{{y:.5g}} {fy.unit}<extra>{label}</extra>"
        ),
    )


def class_scatter(df: pd.DataFrame, x: str, y: str, log_x: bool = False, log_y: bool = False,
                  title: str = "", height: int = 520) -> go.Figure:
    data = df.dropna(subset=[x, y])
    if log_x:
        data = data[data[x] > 0]
    if log_y:
        data = data[data[y] > 0]
    fig = go.Figure()
    # Majority class first so the hazardous points draw on top.
    fig.add_trace(_scatter_trace(data[~data[LABEL]], x, y, "Not hazardous", 0.45))
    fig.add_trace(_scatter_trace(data[data[LABEL]], x, y, "Hazardous", 0.85))
    style(fig, title, height=height)
    fig.update_xaxes(title_text=FIELDS[x].axis + (", log scale" if log_x else ""),
                     type="log" if log_x else "linear")
    fig.update_yaxes(title_text=FIELDS[y].axis + (", log scale" if log_y else ""),
                     type="log" if log_y else "linear")
    fig.update_layout(legend=dict(itemsizing="constant"))
    _log_ticks(fig, log_x, log_y)
    return fig


def moid_h_scatter(df: pd.DataFrame, splits: list[dict]) -> go.Figure:
    fig = class_scatter(df, MOID, H, log_x=True,
                        title="Hazardous asteroids sit in one corner: small MOID and low H", height=540)
    line = dict(color="#C9B8FF", width=1.4, dash="dash")
    for split in splits:
        value = split["threshold"]
        if split["feature"] == MOID:
            fig.add_vline(x=value, line=line)
            fig.add_annotation(x=np.log10(value), y=1, yref="paper", xanchor="left", yanchor="top",
                               text=f" Model B split: MOID ≤ {value:.4f} au", showarrow=False,
                               font=dict(color="#D9CEFF", size=12))
        elif split["feature"] == H:
            fig.add_hline(y=value, line=line)
            fig.add_annotation(x=1, xref="paper", y=value, xanchor="right", yanchor="bottom",
                               text=f"Model B split: H ≤ {value:.3f} ", showarrow=False,
                               font=dict(color="#D9CEFF", size=12))
    fig.update_yaxes(title_text="Absolute magnitude H (lower = larger asteroid)")
    return fig


def importance_bars(importances: dict) -> go.Figure:
    items = sorted(importances.items(), key=lambda kv: kv[1])
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items], y=[short_label(k) for k, _ in items], orientation="h",
            marker=dict(color=COLOR_MODEL_A, cornerradius=4),
            text=[f"{v:.3f}" for _, v in items], textposition="outside",
            textfont=dict(color=INK, size=12.5), cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    style(fig, "Model A: what the random forest relies on", height=420, legend=False)
    fig.update_xaxes(title_text="Feature importance (mean decrease in impurity)",
                     range=[0, max(v for _, v in items) * 1.18])
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK_2, size=12.5))
    fig.update_layout(margin=dict(l=190, r=30, t=56, b=52), bargap=0.38)
    return fig


def feature_hist(df: pd.DataFrame, feature: str, log_x: bool, normalise: bool) -> go.Figure:
    data = df.dropna(subset=[feature])
    if log_x:
        data = data[data[feature] > 0]
    values = np.log10(data[feature]) if log_x else data[feature]
    edges = np.histogram_bin_edges(values, bins=40) if len(values) else np.array([0.0, 1.0])
    centres = (edges[:-1] + edges[1:]) / 2
    left, right = (10 ** edges[:-1], 10 ** edges[1:]) if log_x else (edges[:-1], edges[1:])
    field = FIELDS[feature]
    fig = go.Figure()
    for label, mask in (("Not hazardous", ~data[LABEL]), ("Hazardous", data[LABEL])):
        counts, _ = np.histogram(values[mask], bins=edges)
        n = int(mask.sum())
        heights = counts / n * 100 if normalise and n else counts
        fig.add_trace(
            go.Scatter(
                x=10 ** centres if log_x else centres, y=heights, name=f"{label} ({n:,})",
                mode="lines", line=dict(color=CLASS_COLORS[label], width=2, shape="hvh"),
                fill="tozeroy", fillcolor=_rgba(CLASS_COLORS[label], 0.22),
                customdata=np.stack([left, right, counts], axis=-1),
                hovertemplate=(
                    f"<b>{label}</b><br>%{{customdata[0]:.4g}} to %{{customdata[1]:.4g}} {field.unit}"
                    "<br>%{customdata[2]:,} asteroids"
                    + ("<br>%{y:.1f}% of this class" if normalise else "")
                    + "<extra></extra>"
                ),
            )
        )
    style(fig, f"Distribution of {short_label(feature)} by class", height=440)
    fig.update_xaxes(title_text=field.axis + (", log scale" if log_x else ""),
                     type="log" if log_x else "linear")
    fig.update_yaxes(title_text="Share of class (%)" if normalise else "Asteroids", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    _log_ticks(fig, log_x, False)
    return fig


def hazard_gauge(p_hazard: float, hazardous: bool) -> go.Figure:
    """Single 0-100% bar for the model's hazardous share, with the 50% decision line."""
    color = COLOR_HAZARD if hazardous else COLOR_SAFE
    fig = go.Figure()
    fig.add_bar(x=[100], y=[""], orientation="h", marker=dict(color="#1A2148", cornerradius=6),
                hoverinfo="skip", showlegend=False)
    fig.add_bar(x=[p_hazard * 100], y=[""], orientation="h", marker=dict(color=color, cornerradius=6),
                hovertemplate="Hazardous share: %{x:.1f}%<extra></extra>", showlegend=False)
    fig.add_vline(x=50, line=dict(color=INK_2, width=1.2, dash="dot"))
    fig.add_annotation(x=50, y=1.02, yref="paper", yanchor="bottom", text="decision line 50%",
                       showarrow=False, font=dict(color=INK_3, size=11))
    style(fig, "", height=120, legend=False)
    fig.update_layout(barmode="overlay", margin=dict(l=24, r=36, t=30, b=30), bargap=0.25)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False, tickvals=[0, 25, 50, 75, 100])
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig


def _log_ticks(fig: go.Figure, log_x: bool, log_y: bool) -> None:
    """One labelled tick per power of ten, written as plain powers."""
    ticks = dict(dtick=1, exponentformat="power", showexponent="all")
    if log_x:
        fig.update_xaxes(**ticks)
    if log_y:
        fig.update_yaxes(**ticks)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
