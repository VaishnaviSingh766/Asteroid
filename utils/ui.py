"""Page furniture: CSS, headers, KPI tiles, and guarded loading of data and models."""

import base64
from html import escape

import streamlit as st

from utils.config import ASSETS_DIR
from utils.data import DataError, load_asteroids
from utils.models import ArtifactError, Bundle, load_bundle

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

ASTEROID_ICON = """
<svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 40 40" fill="none">
  <defs><linearGradient id="bg1" x1="0" y1="0" x2="40" y2="40">
    <stop stop-color="#8B5CF6"/><stop offset="1" stop-color="#06A5C2"/></linearGradient></defs>
  <ellipse cx="20" cy="20" rx="18" ry="7" transform="rotate(-24 20 20)" stroke="url(#bg1)" stroke-width="1.4" opacity=".8"/>
  <path d="M13 15l5-4 7 1 4 6-2 7-7 3-6-3-2-5z" fill="url(#bg1)"/>
  <circle cx="18" cy="17" r="1.6" fill="#060A18" opacity=".45"/>
  <circle cx="23" cy="22" r="2.1" fill="#060A18" opacity=".4"/>
</svg>
"""

HERO_ART = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 260" fill="none">
  <defs>
    <radialGradient id="planet" cx="38%" cy="34%" r="70%">
      <stop stop-color="#5BB8F0"/><stop offset=".6" stop-color="#2B4FA8"/><stop offset="1" stop-color="#141B46"/>
    </radialGradient>
    <linearGradient id="rock" x1="0" y1="0" x2="1" y2="1">
      <stop stop-color="#C9B8FF"/><stop offset="1" stop-color="#6D4BD8"/>
    </linearGradient>
  </defs>
  <ellipse cx="130" cy="130" rx="120" ry="44" transform="rotate(-22 130 130)" stroke="#8B5CF6" stroke-opacity=".55" stroke-width="1.2" stroke-dasharray="3 6"/>
  <ellipse cx="130" cy="130" rx="86" ry="86" stroke="#06A5C2" stroke-opacity=".35" stroke-width="1"/>
  <circle cx="130" cy="130" r="34" fill="url(#planet)"/>
  <path d="M112 118c10-6 22-3 30 2M108 136c14 6 30 6 42-2" stroke="#BFE6FF" stroke-opacity=".35" stroke-width="2" stroke-linecap="round"/>
  <path d="M214 76l12-7 13 4 6 12-6 13-14 3-11-8-3-13z" fill="url(#rock)"/>
  <circle cx="224" cy="82" r="2.6" fill="#1B1147" opacity=".5"/>
  <circle cx="232" cy="92" r="3.4" fill="#1B1147" opacity=".45"/>
  <path d="M44 176l7-4 8 3 3 7-4 7-8 2-6-5-2-6z" fill="#4CC9E0" opacity=".85"/>
  <circle cx="60" cy="60" r="1.6" fill="#fff" opacity=".8"/>
  <circle cx="196" cy="206" r="1.4" fill="#fff" opacity=".7"/>
  <circle cx="92" cy="226" r="1.1" fill="#fff" opacity=".6"/>
  <circle cx="176" cy="34" r="1.2" fill="#fff" opacity=".7"/>
</svg>
"""


def svg_img(svg: str, css_class: str = "", size: int | None = None) -> str:
    """Inline SVG as an <img>, because st.html strips raw <svg> markup."""
    data = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    dims = f' width="{size}" height="{size}"' if size else ""
    return f'<img class="{css_class}" alt="" src="data:image/svg+xml;base64,{data}"{dims}>'


def setup_page() -> None:
    """Inject the stylesheet and sidebar brand. Called once per run from app.py."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")
    with st.sidebar:
        st.html(
            f'<div class="brand">{svg_img(ASTEROID_ICON, size=38)}<div>'
            '<div class="brand-name">Asteroid Hazard<br>Prediction System</div>'
            '<div class="brand-sub">NASA NeoWs data</div></div></div>'
        )


def sidebar_footer(bundle: Bundle | None) -> None:
    with st.sidebar:
        if bundle is None:
            return
        m = bundle.metrics
        trained = str(m.get("trained_at", ""))[:10]
        st.html(
            '<div class="side-note">'
            f"<b>Models loaded from disk</b><br>Trained {escape(trained)} on "
            f"{m['train_size']:,} asteroids, scored on {m['test_size']:,}.<br>"
            f"scikit-learn {escape(str(m.get('sklearn_version', '')))}"
            "</div>"
        )


def page_header(eyebrow: str, title: str, sub: str, hero: bool = False) -> None:
    head = (
        '<div class="page-head">'
        f'<div class="eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="page-title">{escape(title)}</h1>'
        f'<p class="page-sub">{sub}</p></div>'
    )
    st.html(f'<div class="hero">{head}{svg_img(HERO_ART, "hero-art")}</div>' if hero else head)


def section(title: str, desc: str = "") -> None:
    body = f"<p>{desc}</p>" if desc else ""
    st.html(f'<div class="section"><h3>{escape(title)}</h3>{body}</div>')


def kpi_row(items: list[dict]) -> None:
    """items: [{label, value, sub, accent}]"""
    tiles = "".join(
        f'<div class="kpi" style="--accent:{i.get("accent", "#8B5CF6")}">'
        f'<div class="kpi-label">{escape(i["label"])}</div>'
        f'<div class="kpi-value">{escape(str(i["value"]))}</div>'
        f'<div class="kpi-sub">{i.get("sub", "")}</div></div>'
        for i in items
    )
    st.html(f'<div class="kpi-row">{tiles}</div>')


def note(html: str) -> None:
    st.html(f'<div class="note">{html}</div>')


def card(html: str) -> None:
    st.html(f'<div class="card">{html}</div>')


def chart(fig, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key)


def get_data():
    """Dataset, or a readable error and a stopped page."""
    try:
        return load_asteroids()
    except DataError as exc:
        st.error(f"**Dataset problem.** {exc}", icon=":material/error:")
        st.stop()


def get_bundle() -> Bundle:
    """Trained models and metrics, or a readable error and a stopped page."""
    try:
        return load_bundle()
    except ArtifactError as exc:
        st.error(f"**Trained models are not available.** {exc}", icon=":material/error:")
        st.code(r".\venv\Scripts\python.exe train_models.py", language="powershell")
        st.caption("Training takes a few seconds and does not need a NASA API key. Then reload this page.")
        st.stop()


def stale_warning(df, bundle: Bundle) -> None:
    """Flag when the CSV no longer matches what the saved models were trained on."""
    if len(df) != bundle.metrics.get("rows_loaded"):
        st.warning(
            f"asteroids.csv now has {len(df):,} rows, but the saved models were trained when it had "
            f"{bundle.metrics.get('rows_loaded'):,}. Re-run train_models.py to bring the models and "
            "metrics up to date.",
            icon=":material/sync_problem:",
        )
