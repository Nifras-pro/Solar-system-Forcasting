import json
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Sri Lanka Solar Forecast", page_icon="☀️", layout="centered")

TYPICAL_ERROR = 0.66   # MAE of the model on the 2023-2025 test period (kWh/m2/day)
DATA_FILE = "sri_lanka_solar_clean.csv"
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "PRECTOTCORR"]

# IMPORTANT: these must be the same coordinates used when the training data was downloaded.
COORDS = {
    "Colombo":      (6.9271, 79.8612),
    "Kandy":        (7.2906, 80.6337),
    "Anuradhapura": (8.3114, 80.4037),
    "Hambantota":   (6.1246, 81.1185),
    "Jaffna":       (9.6615, 80.0255),
}


@st.cache_resource
def load_model():
    model = joblib.load("solar_xgb_model.joblib")
    meta = json.load(open("model_meta.json"))
    return model, meta


@st.cache_data
def load_data():
    d = pd.read_csv(DATA_FILE, parse_dates=["date"])
    d = d.sort_values(["location", "date"]).reset_index(drop=True)
    return d


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_recent(city, end_day):
    """Download the last ~20 days for one city from NASA POWER. Returns a DataFrame or raises."""
    lat, lon = COORDS[city]
    last_err = None
    for lag in (0, 5):                         # try up to today, then a safer earlier end date
        end = end_day - timedelta(days=lag)
        start = end - timedelta(days=20)
        try:
            r = requests.get(NASA_URL, timeout=30, params={
                "parameters": ",".join(PARAMS), "community": "RE",
                "latitude": lat, "longitude": lon,
                "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"),
                "format": "JSON"})
            r.raise_for_status()
            par = r.json()["properties"]["parameter"]
            df = pd.DataFrame(par)
            df.index = pd.to_datetime(df.index, format="%Y%m%d")
            return df.replace(-999, np.nan).sort_index()
        except Exception as e:                 # noqa: BLE001
            last_err = e
    raise RuntimeError(f"NASA POWER request failed: {last_err}")


def latest_usable_day(df):
    """Latest day X where we can build all clues to forecast X+1 (needs X, X-1, X-2, X-6)."""
    for x in sorted(df.index, reverse=True):
        need_g = [x, x - timedelta(days=1), x - timedelta(days=2), x - timedelta(days=6)]
        if all(n in df.index and not np.isnan(df.loc[n, "ALLSKY_SFC_SW_DWN"]) for n in need_g) \
                and not df.loc[x, ["T2M", "RH2M", "PRECTOTCORR"]].isna().any():
            return x
    return None


def make_row(meta, city, date_forecast, ghi1, ghi2, ghi3, ghi7, temp, rh, rain_mm):
    doy = pd.Timestamp(date_forecast).dayofyear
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
        st.info(f"Actual sunlight on that day: {actual:.2f} kWh/m²/day (error {abs(pred - actual):.2f})")


model, meta = load_model()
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

tab_live, tab_past, tab_manual = st.tabs(["Latest forecast", "Test on a past date", "Manual input"])

# ---------------- Tab 1: live forecast from NASA POWER ----------------
with tab_live:
    st.write("Pick your location in the sidebar and press the button. The app downloads the most recent "
             "days from NASA POWER and forecasts the next day. You don't need to type any weather data.")
    if st.button("Get latest forecast", type="primary"):
        try:
            with st.spinner("Downloading recent data from NASA POWER..."):
                recent = fetch_recent(city, date.today())
            x = latest_usable_day(recent)
            if x is None:
                st.warning("NASA POWER did not return enough recent days. Try again later "
                           "or use the 'Manual input' tab.")
            else:
                d = lambda k: x - timedelta(days=k)
                target_day = x + timedelta(days=1)
                X = make_row(meta, city, target_day,
                             recent.loc[x, "ALLSKY_SFC_SW_DWN"], recent.loc[d(1), "ALLSKY_SFC_SW_DWN"],
                             recent.loc[d(2), "ALLSKY_SFC_SW_DWN"], recent.loc[d(6), "ALLSKY_SFC_SW_DWN"],
                             recent.loc[x, "T2M"], recent.loc[x, "RH2M"], recent.loc[x, "PRECTOTCORR"])
                st.success(f"Latest data available: **{x.date()}**. Forecast is for **{target_day.date()}**.")
                if target_day.date() < date.today():
                    st.caption("NASA POWER publishes daily data with a delay of a few days, so the forecast "
                               "is for the first day after the latest available data.")
                show_result(model.predict(X)[0], None, kwp, pr)
                st.write("Recent data used (from NASA POWER):")
                st.dataframe(recent.loc[:x].tail(8).rename(columns={
                    "ALLSKY_SFC_SW_DWN": "Sunlight (kWh/m²/day)", "T2M": "Temp (°C)",
                    "RH2M": "Humidity (%)", "PRECTOTCORR": "Rain (mm)"}).round(2))
        except Exception:                                   # noqa: BLE001
            st.error("Could not reach NASA POWER right now. Please try again, or use the 'Manual input' tab.")

# ---------------- Tab 2: test on a past date ----------------
with tab_past:
    st.write("Choose a day from the test period (2023 to 2025). The model sees only the days before it, "
             "then we compare its forecast with what really happened.")
    data = load_data()
    full = data[data["location"] == city].set_index("date")
    day = st.date_input("Day to forecast", value=pd.Timestamp("2024-06-15"),
                        min_value=pd.Timestamp("2023-01-08").date(), max_value=full.index.max().date())
    d0 = pd.Timestamp(day)
    try:
        prev = lambda k, col: float(full.loc[d0 - pd.Timedelta(days=k), col])
        X = make_row(meta, city, d0, prev(1, "ALLSKY_SFC_SW_DWN"), prev(2, "ALLSKY_SFC_SW_DWN"),
                     prev(3, "ALLSKY_SFC_SW_DWN"), prev(7, "ALLSKY_SFC_SW_DWN"),
                     prev(1, "T2M"), prev(1, "RH2M"), prev(1, "PRECTOTCORR"))
        show_result(model.predict(X)[0], float(full.loc[d0, "ALLSKY_SFC_SW_DWN"]), kwp, pr)
        st.line_chart(full.loc[d0 - pd.Timedelta(days=14): d0, "ALLSKY_SFC_SW_DWN"]
                      .rename("Actual sunlight, 14 days to the chosen day"))
    except KeyError:
        st.warning("Not enough history for that date. Pick a later day.")

# ---------------- Tab 3: manual ----------------
with tab_manual:
    st.write("Use this if the live download is unavailable. Sunlight values are in kWh/m²/day "
             "(bright day about 6 to 7, very cloudy day about 1 to 3).")
    c1, c2 = st.columns(2)
    g1 = c1.number_input("Sunlight yesterday", 0.0, 10.0, 5.5, 0.1)
    g2 = c1.number_input("Sunlight 2 days ago", 0.0, 10.0, 5.5, 0.1)
    g3 = c1.number_input("Sunlight 3 days ago", 0.0, 10.0, 5.5, 0.1)
    g7 = c1.number_input("Sunlight 7 days ago", 0.0, 10.0, 5.5, 0.1)
    t = c2.number_input("Yesterday's temperature (°C)", 10.0, 45.0, 27.0, 0.5)
    h = c2.number_input("Yesterday's humidity (%)", 0.0, 100.0, 80.0, 1.0)
    r = c2.number_input("Yesterday's rainfall (mm)", 0.0, 300.0, 2.0, 0.5)
    fdate = st.date_input("Date being forecast", value=date.today(), key="fdate")
    if st.button("Forecast", key="manual_btn"):
        show_result(model.predict(make_row(meta, city, fdate, g1, g2, g3, g7, t, h, r))[0], None, kwp, pr)

with st.expander("About this tool and its limits"):
    st.markdown(
        "- Data: NASA POWER satellite/reanalysis estimates (coarse grid), not ground measurements.\n"
        "- Model: XGBoost, trained 2001 to 2022 and tested on 2023 to 2025.\n"
        "- It forecasts one day ahead from the last few days of weather. It does not see clouds or storms coming.\n"
        "- NASA POWER daily data arrives with a delay of a few days, so the latest forecast may be for a day "
        "that has just passed.\n"
        "- Output uses an assumed performance ratio and has not been checked against real installations.\n"
        "- Estimates only. Do not use for financial or engineering decisions."
    )
