# 🚦 Riyadh City Trip Planner — Traffic Prediction & Route Optimisation

**Capstone project — SDAIA × Tuwaiq Academy T5 Data Science & AI Bootcamp (Congestion Management track), Riyadh, 2024**

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://riyadh-traffic-route-optimizer-yhaqd85gsvbks9bqqjksi6.streamlit.app/) **[▶ Try the live demo](https://riyadh-traffic-route-optimizer-yhaqd85gsvbks9bqqjksi6.streamlit.app/)**

Urban congestion in Riyadh costs time and fuel and makes daily schedules unpredictable. This project collects **real-time traffic data for Riyadh**, learns congestion patterns, and uses the forecasts to recommend the **least-congested route** and the **best order to visit several destinations**.

## 👥 Team
Abdullah Hafiz · Khalid Alasker · Abdulmalik Faden · Taher Mutanbak

## 🔄 Pipeline
1. **Data collection:** HERE Traffic API, one week of readings every 2 minutes (5,040 requests) for 91 Riyadh streets, about **2 million records** with 12 attributes (speed, free-flow speed, jamFactor, confidence, …).
2. **EDA:** rush-hour peaks (morning and evening, stronger on weekdays), the most congested and slowest streets, and outliers.
3. **Forecasting:** a 2-layer LSTM (original model), ARIMA baselines per street, and a corrected, leakage-free gradient-boosting forecaster (v2).
4. **Routing:** HERE routing and road-network data, decoded polylines, congestion-weighted route scoring, and stop ordering for multiple destinations, shown on interactive Folium/Leaflet maps.
5. **Web demo:** a simple Leaflet route-optimizer page.

## 📂 Repository
| Path | Content |
|---|---|
| `notebooks/01_data_collection_and_routing.ipynb` | HERE API collection, maps, A→B and multi-stop routing |
| `notebooks/02_eda_and_lstm_model.ipynb` | EDA on about 2M records and the original LSTM model |
| `notebooks/03_arima_2h_forecast_top5_streets.ipynb` | ARIMA 2-hour forecast for the 5 busiest streets |
| `notebooks/04_leakage_free_forecasting.ipynb` | **v2:** corrected forecasting with time-based validation (re-run on real data) |
| `notebooks/05_street_coordinates_osm.ipynb` | Street coordinates from OpenStreetMap for the app's map (78 of 91 streets matched) |
| `app/` | Streamlit demo: street forecasts and departure planner |
| `web/route_optimizer.html` | Leaflet route-optimizer demo |
| `data/` | 20-minute aggregated traffic data (91 streets, 13–17 Sep 2024) |
| `models/congestion_lstm.keras` | Trained LSTM from notebook 02 |
| `docs/` | Final presentation and report |

## 🖥️ Interactive demo (Streamlit)
**Live:** https://riyadh-traffic-route-optimizer-yhaqd85gsvbks9bqqjksi6.streamlit.app/

`app/` contains a Streamlit app built on the leakage-free forecaster:
- **Overview:** a congestion map of Riyadh, city-wide congestion over time and the most congested streets at a chosen moment
- **Street forecast:** forecast for the next 2 hours on any of the 91 streets, plotted against what actually happened, plus a forecast map for all streets
- **Departure planner:** pick the streets on your route and get the best time to leave in the next 2 hours

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```
The demo replays the final recorded day, which the model never saw during training, so every forecast can be compared with reality.

## 📈 Results — congestion forecasting (v2, test day = last 24 h)
| Horizon | MAE "no change" baseline | MAE model | Improvement |
|---|---|---|---|
| 20 min | 0.712 | 0.601 | 16% |
| 1 hour | 0.862 | 0.633 | 27% |
| 2 hours | 1.060 | 0.635 | **40%** |

*jamFactor ranges from 0 (free flow) to 10 (standstill).*

**Lesson learned:** a review of the original LSTM notebook found **target leakage**: `Diff_jamFactor` plus `jamFactor_lag_1` adds up to the target itself. Notebook 04 rebuilds the forecaster using **only past information** and a **time-based split**, and compares it with a persistence baseline. The corrected model still beats the baseline clearly, and its advantage grows with the forecast horizon.

## ▶️ Run
```bash
pip install -r requirements.txt
```
Notebooks 01 and 02 call the HERE API. Get a free key at <https://developer.here.com> and replace `YOUR_HERE_API_KEY`. Never commit real keys.

## 🛠️ Stack
`Python` · `Pandas` · `scikit-learn` · `TensorFlow/Keras` · `statsmodels` · `NetworkX` · `Folium` · `Leaflet` · `HERE Traffic & Routing APIs`
