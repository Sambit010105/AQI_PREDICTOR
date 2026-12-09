"""Streamlit frontend for the AQI prediction API."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".aqi_python_packages"))

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Siliguri AQI Predictor", page_icon="🌫️", layout="centered")
st.markdown(
    """
    <style>
      .block-container {max-width: 900px; padding-top: 2.2rem;}
      .hero {padding: 1.4rem 1.6rem; border-radius: 18px;
             background: linear-gradient(120deg,#102a43,#1f6b68); color: white;}
      .hero h1 {margin: 0 0 .3rem 0; color: white;}
      .result {padding: 1rem 1.2rem; border-radius: 14px; background:#f0f7f5;
               border:1px solid #c9e4dc; margin-top:1rem; color:#000 !important;}
      .result * {color:#000 !important;}
      .caption {color:#52616b; font-size:.92rem;}
    </style>
    <div class="hero">
      <h1>🌫️ Siliguri AQI Predictor</h1>
      <div>Estimate the AQI category from pollutant readings</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
st.markdown(
    '<p class="caption">Model trained on April 2025 hourly Siliguri data. '
    "Enter pollutant readings for the same hour to classify its AQI category. "
    "This pilot does not forecast a future hour or day.</p>",
    unsafe_allow_html=True,
)

with st.form("pollutants"):
    st.subheader("Pollutant readings")
    left, right = st.columns(2)
    with left:
        pm25 = st.number_input("PM2.5", min_value=0.0, value=35.0, step=1.0)
        no2 = st.number_input("NO2", min_value=0.0, value=20.0, step=1.0)
        co = st.number_input("CO", min_value=0.0, value=40.0, step=1.0)
        o3 = st.number_input("O3", min_value=0.0, value=20.0, step=1.0)
    with right:
        pm10 = st.number_input("PM10", min_value=0.0, value=55.0, step=1.0)
        nh3 = st.number_input("NH3", min_value=0.0, value=10.0, step=1.0)
        so2 = st.number_input("SO2", min_value=0.0, value=12.0, step=1.0)

    submitted = st.form_submit_button("Predict AQI category", type="primary", use_container_width=True)

if submitted:
    payload = {
        "PM2.5": pm25,
        "PM10": pm10,
        "NO2": no2,
        "NH3": nh3,
        "CO": co,
        "SO2": so2,
        "O3": o3,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.markdown(
            f'<div class="result"><strong>Predicted category:</strong> '
            f'<span style="font-size:1.35rem">{result["predicted_category"]}</span><br>'
            f'<strong>Model confidence:</strong> {result["confidence"]:.1%}</div>',
            unsafe_allow_html=True,
        )
        st.caption(result["note"])
    except requests.RequestException as exc:
        st.error(f"Could not reach the prediction API at {API_URL}. Start the backend first. Details: {exc}")

with st.expander("About this project"):
    st.write(
        "This is a final-year-project prototype. It uses a Random Forest trained on "
        "623 complete hourly records from one month in Siliguri. Performance on this "
        "small dataset should not be treated as evidence of accuracy across India."
    )
    st.code("POST http://127.0.0.1:8000/predict  |  API docs: http://127.0.0.1:8000/docs")
