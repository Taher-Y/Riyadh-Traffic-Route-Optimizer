"""Riyadh City Trip Planner — interactive congestion forecasting demo.

Run:  streamlit run app/app.py
"""
import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from forecast import CongestionForecaster, load_coordinates, load_grid

st.set_page_config(page_title="Riyadh City Trip Planner", page_icon="🚦", layout="wide")


@st.cache_resource(show_spinner="Training forecasting models on Riyadh traffic data…")
def get_forecaster():
    return CongestionForecaster(load_grid())


fc = get_forecaster()
coords = load_coordinates()
times = fc.demo_times()[:-6]          # keep 2 h after each choice so forecasts can be checked
fmt = lambda t: t.strftime("%a %d %b · %H:%M")

st.sidebar.title("🚦 Riyadh City Trip Planner")
page = st.sidebar.radio("Page", ["Overview", "Street forecast", "Departure planner", "About"])
st.sidebar.markdown("---")
now = st.sidebar.select_slider("Current time (replay of the last recorded day)", options=times,
                               value=times[len(times) // 2], format_func=fmt)
st.sidebar.caption("The model was trained on the earlier days only; this day was never seen in "
                   "training, so forecasts can be compared with what actually happened.")


def jam_color(v):
    """green → yellow → red on the 0–10 jamFactor scale"""
    v = max(0.0, min(float(v), 10.0)) / 10
    return [int(255 * min(1, 2 * v)), int(200 * min(1, 2 * (1 - v))), 60, 200]


def congestion_map(values, title):
    """Map of street points coloured by a jamFactor series indexed by street name."""
    d = coords.merge(values.rename("jam").rename_axis("location").reset_index(), on="location")
    if d.empty:
        return
    d["color"] = d["jam"].map(jam_color)
    d["jam_txt"] = d["jam"].round(1).astype(str)
    layer = pdk.Layer("ScatterplotLayer", d, get_position=["lon", "lat"], get_fill_color="color",
                      get_radius=180, pickable=True)
    view = pdk.ViewState(latitude=d["lat"].mean(), longitude=d["lon"].mean(), zoom=11.3)
    st.subheader(title)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None,
                             tooltip={"text": "{location}\njamFactor: {jam_txt}"}))
    st.caption(f"{len(d)} of {len(fc.streets)} streets have map coordinates (matched from OpenStreetMap). "
               "🟢 free flow → 🔴 severe congestion.")


def jam_label(v):
    return "🟢 free flow" if v < 2 else "🟡 moderate" if v < 4 else "🟠 heavy" if v < 7 else "🔴 severe"


# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Riyadh traffic — overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Streets monitored", len(fc.streets))
    c2.metric("Period", f"{fc.grid.index.min():%d %b} – {fc.grid.index.max():%d %b %Y}")
    c3.metric("City average now", f"{fc.grid.loc[now].mean():.2f}", help="jamFactor 0 (free) – 10 (standstill)")

    city = fc.grid.mean(axis=1).rename("jamFactor").reset_index().rename(columns={"slot": "time"})
    line = alt.Chart(city).mark_line().encode(x="time:T", y=alt.Y("jamFactor:Q", title="average jamFactor"))
    rule = alt.Chart(pd.DataFrame({"time": [now]})).mark_rule(color="red").encode(x="time:T")
    st.subheader("City-wide average congestion (20-minute slots)")
    st.altair_chart(line + rule, use_container_width=True)

    congestion_map(fc.grid.loc[now], f"Congestion map at {fmt(now)}")

    st.subheader(f"Most congested streets at {fmt(now)}")
    top = fc.grid.loc[now].sort_values(ascending=False).head(10).rename("jamFactor").reset_index()
    top.columns = ["street", "jamFactor"]
    st.altair_chart(alt.Chart(top).mark_bar().encode(
        x=alt.X("jamFactor:Q", scale=alt.Scale(domain=[0, 10])),
        y=alt.Y("street:N", sort="-x", title=None)), use_container_width=True)

# ---------------------------------------------------------------- Street forecast
elif page == "Street forecast":
    st.title("Street congestion forecast — next 2 hours")
    default = fc.grid.mean().idxmax()
    street = st.selectbox("Street", fc.streets, index=fc.streets.index(default))

    f = fc.forecast(now, [street])[street]
    hist = fc.actual(now, [street])[street]
    fc_df = pd.DataFrame({"time": [now + pd.Timedelta(minutes=m) for m in f.index], "jamFactor": f.values,
                          "series": "forecast"})
    fc_df = pd.concat([pd.DataFrame({"time": [now], "jamFactor": [hist.loc[now]], "series": ["forecast"]}), fc_df])
    act = hist.rename("jamFactor").reset_index().rename(columns={"slot": "time"}).assign(series="actual")
    data = pd.concat([act, fc_df])

    chart = alt.Chart(data).mark_line(point=True).encode(
        x="time:T", y=alt.Y("jamFactor:Q", scale=alt.Scale(domain=[0, 10])),
        color=alt.Color("series:N", scale=alt.Scale(domain=["actual", "forecast"], range=["#4C72B0", "#DD8452"])),
        strokeDash=alt.condition(alt.datum.series == "forecast", alt.value([6, 3]), alt.value([0])))
    rule = alt.Chart(pd.DataFrame({"time": [now]})).mark_rule(color="gray").encode(x="time:T")
    st.altair_chart(chart + rule, use_container_width=True)

    horizon = st.radio("Show forecast map for", list(f.index), horizontal=True, format_func=lambda m: f"+{m} min")
    congestion_map(fc.forecast(now).loc[horizon], f"Forecast for all streets, {horizon} minutes after {fmt(now)}")

    cols = st.columns(len(f))
    for col, (m, v) in zip(cols, f.items()):
        col.metric(f"+{m} min", f"{v:.1f}", help=jam_label(v))
    st.caption("Blue = what actually happened · orange dashed = forecast made at the grey line using "
               "only data available at that moment.")

# ---------------------------------------------------------------- Departure planner
elif page == "Departure planner":
    st.title("When should I leave?")
    st.write("Pick the streets on your route. The planner forecasts their congestion for each possible "
             "departure time in the next 2 hours and recommends the least congested option.")
    busiest = list(fc.grid.mean().sort_values(ascending=False).index[:3])
    route = st.multiselect("Streets on your route", fc.streets, default=busiest)
    if not route:
        st.info("Select at least one street.")
    else:
        opts = fc.best_departure(now, route)
        best = int(opts.idxmin())
        df = opts.reset_index()
        df["departure"] = df["leave_in_min"].map(lambda m: "now" if m == 0 else f"in {m} min")
        df["best"] = df["leave_in_min"] == best
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("departure:N", sort=None, title="departure"),
            y=alt.Y("avg_jamFactor:Q", title="expected average jamFactor on route"),
            color=alt.condition(alt.datum.best, alt.value("#55A868"), alt.value("#8DA0CB"))),
            use_container_width=True)
        saving = opts.iloc[0] - opts.min()
        if best == 0:
            st.success(f"✅ Leave **now** — congestion on your route is expected to rise ({jam_label(opts.iloc[0])}).")
        else:
            st.success(f"✅ Best option: leave **in {best} minutes** "
                       f"(expected jamFactor {opts.min():.1f} vs {opts.iloc[0]:.1f} now, −{saving:.1f}).")

# ---------------------------------------------------------------- About
else:
    st.title("About this demo")
    st.markdown("""
**Capstone project — SDAIA × Tuwaiq Academy T5 Data Science & AI Bootcamp (2024).**

- **Data:** HERE Traffic API readings for 91 Riyadh streets, aggregated to 20-minute slots (13–17 Sep 2024).
- **Model:** one gradient-boosting regressor per horizon (20 → 120 min). Inputs are the street's last 2 hours
  of jamFactor, the time of day and weekday of the target time, and the street identity. **No future
  information is used** (an earlier LSTM version was found to leak the target and was replaced).
- **Validation:** trained on the earlier days, tested on the final 24 hours.

| Horizon | MAE "no change" baseline | MAE model | Improvement |
|---|---|---|---|
| 20 min | 0.712 | 0.601 | 16% |
| 1 hour | 0.862 | 0.633 | 27% |
| 2 hours | 1.060 | 0.635 | 40% |

**Limitations:** the demo replays the last recorded day rather than calling the live API, and about 4 days
of data cannot capture weekly patterns. A production version would stream live HERE data and retrain on
several weeks of history.
""")
