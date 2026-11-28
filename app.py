"""Asteroid Hazard Prediction System: Streamlit dashboard.

Launch from the project folder:
    .\\venv\\Scripts\\python.exe -m streamlit run app.py

The dashboard reads asteroids.csv and the models saved by train_models.py.
It never calls the NASA API and never retrains.
"""

import streamlit as st

from utils import ui
from utils.models import ArtifactError, load_bundle

st.set_page_config(
    page_title="Asteroid Hazard Prediction System",
    page_icon=":material/planet:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/prediction.py", title="Asteroid Prediction", icon=":material/target:"),
    st.Page("pages/comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("pages/visualization.py", title="Data Visualization", icon=":material/scatter_plot:"),
    st.Page("pages/explorer.py", title="Dataset Explorer", icon=":material/table_view:"),
    st.Page("pages/live_nasa.py", title="Live NASA View", icon=":material/public:"),
]

# The built-in menu is hidden so the brand can sit above the page links.
page = st.navigation(PAGES, position="hidden")

ui.setup_page()
with st.sidebar:
    for p in PAGES:
        st.page_link(p)

try:
    ui.sidebar_footer(load_bundle())
except ArtifactError:
    pass  # each page that needs the models explains what is missing

page.run()
