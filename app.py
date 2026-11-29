import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sri Lanka Solar Forecast", page_icon="☀️", layout="centered")

TYPICAL_ERROR = 0.66   # MAE of the model on the 2023-2025 test period (kWh/m2/day)
DATA_FILE = "sri_lanka_solar_clean.csv"


@st.cache_resource
def load_model():
    model = joblib.load("solar_xgb_model.joblib")
    meta = json.load(open("model_meta.json"))
    return model, meta


@st.cache_data
def load_data():
    d = pd.read_csv(DATA_FILE, parse_dates=["date"])
    d = d.sort_values(["location", "date"]).reset_index(drop=True)
    if "rain_log" not in d:
        d["rain_log"] = np.log1p(d["PRECTOTCORR"])
    return d


def make_row(meta, city, date, ghi1, ghi2, ghi3, ghi7, temp, rh, rain_mm):
    doy = pd.Timestamp(date).dayofyear
    row = {
        "ghi_lag1": ghi1, "ghi_lag2": ghi2, "ghi_lag3": ghi3, "ghi_lag7": ghi7,
        "temp_prev": temp, "rh_prev": rh, "rain_prev": float(np.log1p(rain_mm)),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "loc_code": meta["cities"][city],
    }
    return pd.DataFrame([row])[meta["features"]]


def show_result(pred, actual, kwp, pr):
    pred = max(float(pred), 0.0)
    kwh = pred * kwp * pr
    low = max(pred - TYPICAL_ERROR, 0) * kwp * pr
    high = (pred + TYPICAL_ERROR) * kwp * pr
    c1, c2 = st.columns(2)
    c1.metric("Forecast sunlight", f"{pred:.2f} kWh/m²/day")
    c2.metric("Estimated rooftop output", f"{kwh:.1f} kWh")
    st.caption(f"Typical range: {low:.1f} to {high:.1f} kWh (the model's average error is about "
               f"±{TYPICAL_ERROR} kWh/m²/day).")
    if actual is not None:
        st.info(f"Actual sunlight on that day: {actual:.2f} kWh/m²/day "
                f"(error {abs(pred - actual):.2f})")


model, meta = load_model()
data = load_data()
cities = sorted(meta["cities"])

st.title("☀️ Sri Lanka Rooftop Solar Forecast")
st.write("Forecasts **next-day solar irradiance** with a machine learning model trained on NASA POWER "
         "data (2001 to 2025) and converts it into an **estimated rooftop solar output**.")

with st.sidebar:
    st.header("Your system")
    city = st.selectbox("Location", cities)
    kwp = st.number_input("System size (kWp)", 0.5, 100.0, 3.0, 0.5)
    pr = st.slider("Performance ratio", 0.50, 0.95, 0.75, 0.01,
                   help="Share of the ideal output you actually get after heat, wiring and dust losses. "
                        "0.75 is an assumption, not a measurement.")

tab1, tab2 = st.tabs(["Pick a past date", "Enter recent weather"])

with tab1:
    st.write("Choose a day from the test period (2023 to 2025). The model sees only the days before it, "
             "then we compare its forecast with what really happened.")
    cd = data[data["location"] == city].reset_index(drop=True)
    cd = cd[cd["date"] >= "2023-01-08"]
    day = st.date_input("Day to forecast", value=pd.Timestamp("2024-06-15"),
                        min_value=cd["date"].min().date(), max_value=cd["date"].max().date())
    full = data[data["location"] == city].set_index("date")
    d = pd.Timestamp(day)
    try:
        prev = lambda k, col: float(full.loc[d - pd.Timedelta(days=k), col])
        X = make_row(meta, city, d, prev(1, "ALLSKY_SFC_SW_DWN"), prev(2, "ALLSKY_SFC_SW_DWN"),
                     prev(3, "ALLSKY_SFC_SW_DWN"), prev(7, "ALLSKY_SFC_SW_DWN"),
                     prev(1, "T2M"), prev(1, "RH2M"), prev(1, "PRECTOTCORR"))
        pred = model.predict(X)[0]
        show_result(pred, float(full.loc[d, "ALLSKY_SFC_SW_DWN"]), kwp, pr)
        window = full.loc[d - pd.Timedelta(days=14): d, "ALLSKY_SFC_SW_DWN"]
        st.line_chart(window.rename("Actual sunlight (last 14 days to the chosen day)"))
    except KeyError:
        st.warning("Not enough history for that date. Pick a later day.")

with tab2:
    st.write("Enter what you know about the last few days to forecast tomorrow. "
             "Sunlight values are in kWh/m²/day (a bright day is about 6 to 7, a very cloudy day is about 1 to 3).")
    c1, c2 = st.columns(2)
    g1 = c1.number_input("Sunlight yesterday", 0.0, 10.0, 5.5, 0.1)
    g2 = c1.number_input("Sunlight 2 days ago", 0.0, 10.0, 5.5, 0.1)
    g3 = c1.number_input("Sunlight 3 days ago", 0.0, 10.0, 5.5, 0.1)
    g7 = c1.number_input("Sunlight 7 days ago", 0.0, 10.0, 5.5, 0.1)
    t = c2.number_input("Yesterday's temperature (°C)", 10.0, 45.0, 27.0, 0.5)
    h = c2.number_input("Yesterday's humidity (%)", 0.0, 100.0, 80.0, 1.0)
    r = c2.number_input("Yesterday's rainfall (mm)", 0.0, 300.0, 2.0, 0.5)
    fdate = st.date_input("Date being forecast", value=pd.Timestamp.today().date(), key="fdate")
    if st.button("Forecast"):
        X = make_row(meta, city, fdate, g1, g2, g3, g7, t, h, r)
        show_result(model.predict(X)[0], None, kwp, pr)

with st.expander("About this tool and its limits"):
    st.markdown(
        "- Data: NASA POWER satellite/reanalysis estimates (coarse grid), not ground measurements.\n"
        "- Model: XGBoost, trained 2001 to 2022 and tested on 2023 to 2025.\n"
        "- Output uses an assumed performance ratio and has not been checked against real installations.\n"
        "- The model smooths out sudden storm days, so very cloudy days are often over-predicted.\n"
        "- Estimates only. Do not use for financial or engineering decisions."
    )
