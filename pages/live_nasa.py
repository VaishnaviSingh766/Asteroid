"""Extra page: NASA's Eyes on Asteroids, with our hazard prediction in its panel.

NASA's app is served through a small local proxy (utils/eyes_proxy.py) so that
clicking an asteroid adds a "Hazard prediction" row, from our saved Decision
Tree, right under NASA's own distance and velocity. Needs an internet connection.
"""

import streamlit as st

from utils import ui
from utils.eyes_proxy import EyesProxy, Predictor

NASA_URL = "https://eyes.nasa.gov/apps/asteroids/#/home"

df = ui.get_data()
bundle = ui.get_bundle()


@st.cache_resource(show_spinner="Starting the NASA Eyes proxy…")
def start_proxy(_bundle, trained_at: str) -> EyesProxy:
    return EyesProxy(Predictor(_bundle, df))


ui.page_header(
    "Live from NASA",
    "Eyes on Asteroids",
    "NASA's real-time 3D view of the asteroids and comets near Earth. Drag to rotate, scroll to "
    "zoom, and click any asteroid: under NASA's distance and velocity, the panel's "
    "<b>Hazard prediction</b> row shows what our Decision Tree (Model B) predicts for it. "
    "Needs an internet connection.",
)

try:
    proxy = start_proxy(bundle, str(bundle.metrics.get("trained_at")))
except OSError as exc:
    st.error(f"The local NASA Eyes proxy could not start: {exc}", icon=":material/error:")
    st.iframe(NASA_URL, height=760, alt="NASA Eyes on Asteroids live 3D view")
    st.stop()

if proxy.patched is False:
    st.warning(
        "NASA has updated their app, so the Hazard prediction row could not be added to its panel. "
        "The view below still works, without our prediction.",
        icon=":material/sync_problem:",
    )

st.iframe(f"http://localhost:{proxy.port}/apps/asteroids/#/home", height=760,
          alt="NASA Eyes on Asteroids live 3D view, with our hazard prediction")

st.caption(
    "The prediction uses the asteroid's MOID and absolute magnitude H, taken from asteroids.csv "
    "when it is in our dataset and otherwise from JPL's Small-Body Database. NASA's own app is "
    "passed through unchanged apart from that one row."
)
st.link_button("Open NASA's original in a new tab", NASA_URL, icon=":material/open_in_new:")
