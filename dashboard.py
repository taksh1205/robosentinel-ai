"""Inspect a generated synthetic experiment report locally."""

import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="RoboSentinel AI", layout="wide")
st.title("RoboSentinel AI | Research workbench")
st.warning("Experimental synthetic evidence only. Not a robot control system.")
p = Path(__file__).resolve().parent / "results/neural_demo/report.json"
if not p.exists():
    st.info("Run python scripts/neural_demo.py first.")
    st.stop()
r = json.loads(p.read_text())
cols = st.columns(3)
for c, k in zip(cols, ["precision", "recall", "f1"]):
    c.metric(k, r[k])
st.subheader("Object scores and review queue")
st.dataframe(r["review_queue"])
st.subheader("Attention evidence")
st.json(r["predictions"][0]["evidence"])
st.download_button("Download experiment report", p.read_bytes(), "report.json")
st.download_button(
    "Download hypothetical SDF", p.with_name("scenario.sdf").read_bytes(), "scenario.sdf"
)
