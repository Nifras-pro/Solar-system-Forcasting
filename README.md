Forecasting Daily Solar Irradiance and Rooftop Solar Output in Sri Lanka Using Machine Learning

A browser-based app that forecasts next-day solar irradiance for five Sri Lankan locations and converts it into an estimated rooftop solar output.

Final-year project, Data Science and AI, ICBT Campus. Author: [Your full name] · Supervisor: [Supervisor name]

Live app: [paste your streamlit.app link here]

App screenshot

What it does
Forecasts tomorrow's solar irradiance (kWh/m²/day) for Colombo, Kandy, Anuradhapura, Hambantota and Jaffna.
Converts the forecast into estimated daily output: irradiance × system size (kWp) × performance ratio.
Two ways to use it: pick a past day (2023 to 2025) and compare the forecast with what really happened, or type in recent weather to forecast tomorrow.
Data
Source: NASA POWER, daily data, 1 January 2001 to 31 December 2025, five locations (45,655 rows).
Variables: all-sky surface shortwave irradiance (ALLSKY_SFC_SW_DWN), temperature at 2 m (T2M), relative humidity at 2 m (RH2M), corrected precipitation (PRECTOTCORR).
NASA POWER values are satellite and reanalysis estimates on a coarse grid, not ground measurements.
Licence: CC BY 4.0. Please credit NASA POWER (NASA Langley Research Center, https://power.larc.nasa.gov/) if you reuse the data.
Method
Cleaning: checked missing values (including the -999 code), duplicates, date gaps and physical limits. No rows needed removing.
Outliers: detected with the IQR rule per city. Kept, because they are real weather extremes. Rainfall was log-transformed (log(1 + rain)) to reduce skew.
Features: sunlight 1, 2, 3 and 7 days earlier; yesterday's temperature, humidity and rainfall; time of year (sine and cosine of day of year); location.
Split by time: trained on 2001 to 2022, tested on 2023 to 2025 (never shuffled).
Models: Linear Regression, Random Forest, XGBoost, compared with two baselines: persistence ("tomorrow = today") and the monthly average.
Results (test period 2023 to 2025, all five locations)
Model	MAE	RMSE
XGBoost	0.660	0.892
Random Forest	0.675	0.905
Linear Regression	0.679	0.915
Persistence (tomorrow = today)	0.739	1.047
Monthly average	0.818	1.083

Units are kWh/m²/day. Lower is better. XGBoost's RMSE is about 15% lower than persistence. The three models are close to each other, so the gain over the baselines matters more than the differences between models.

Limitations
Satellite-based data on a coarse grid, not ground measurements.
The performance ratio (default 0.75) is an assumption and has not been tested on real installations.
Five locations and daily steps only. The model smooths out sudden storm days, so very cloudy days are often over-predicted.
Estimates only. Not for financial or engineering decisions.
Run it locally
bash
pip install -r requirements.txt
streamlit run app.py

Files needed in the same folder: app.py, requirements.txt, solar_xgb_model.joblib, model_meta.json, sri_lanka_solar_clean.csv.

Repository files
File	Purpose
app.py	Streamlit app
requirements.txt	Python packages
solar_xgb_model.joblib	Trained XGBoost model
model_meta.json	Feature order and city codes used by the model
sri_lanka_solar_clean.csv	Cleaned NASA POWER dataset
Tools

Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit.
