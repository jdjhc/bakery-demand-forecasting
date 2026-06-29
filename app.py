"""
Bakery Production Planning — Interactive Dashboard
==================================================
A live, point-and-click version of the forecasting tool: change the
service level, horizon, and products, and the demand forecast and daily
production plan update instantly.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""
import io
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

import forecast_bakery as fb

st.set_page_config(page_title="Bakery Production Planner",
                   page_icon="🥖", layout="wide")


# --------------------------------------------------------------------------
# Cached compute
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load():
    raw, daily, per, closed = fb.load_daily(fb.DATA_FILE)
    return daily, per, closed


@st.cache_data(show_spinner=False)
def best_cfg(daily):
    return fb.select_best_config(daily)


@st.cache_data(show_spinner=False)
def accuracy(daily, cfg):
    hw = fb.rolling_cv_mape(daily, cfg)
    bl = fb.rolling_cv_mape(daily, baseline=True)
    return hw, bl


@st.cache_data(show_spinner=False)
def forecast_series(series, horizon, cfg):
    """Return (forecast, residual_std) for one series."""
    _, fc = fb.holt_winters_forecast(series, horizon, cfg=cfg)
    idx = pd.date_range(series.index.max() + pd.Timedelta(days=1),
                        periods=horizon, freq="D")
    fc.index = idx
    # residual std from a last-window holdout, for the safety buffer
    tr, te = series[:-fb.BACKTEST_DAYS], series[-fb.BACKTEST_DAYS:]
    try:
        _, hw = fb.holt_winters_forecast(tr, fb.BACKTEST_DAYS, cfg=cfg)
        rstd = float(np.std(te.values - hw.values))
    except Exception:
        rstd = float(series.std())
    return fc, rstd


# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
daily, per, closed = load()
cfg = best_cfg(daily)

st.sidebar.header("⚙️ Planning controls")
service = st.sidebar.slider(
    "Service level", 0.50, 0.99, 0.80, 0.01,
    help="Higher = bake more to avoid running out (less stockout, more "
         "potential waste). Lower = leaner production.")
horizon = st.sidebar.slider("Forecast horizon (days)", 7, 21, 14)
all_items = [c for c in fb.BAKERY_ITEMS if c in per.columns]
items = st.sidebar.multiselect("Products to plan", all_items,
                               default=all_items)
st.sidebar.caption(f"Model auto-selected by rolling backtest:\n\n`{cfg}`")
st.sidebar.caption(f"Data: {daily.index.min():%Y-%m-%d} → "
                   f"{daily.index.max():%Y-%m-%d} ({len(daily)} days)")


# --------------------------------------------------------------------------
# Header + KPIs
# --------------------------------------------------------------------------
st.title("🥖 Bakery Production Planner")
st.caption("Turn historical POS sales into a daily *how much to bake* plan — "
           "to cut waste and avoid running out.")

hw_mape, bl_mape = accuracy(daily, cfg)
fc_total, rstd = forecast_series(daily, horizon, cfg)
target_total, buf, z = fb.production_plan(fc_total, rstd, service)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg items / day", f"{daily.mean():.0f}")
c2.metric("Busiest day",
          daily.groupby(daily.index.day_name()).mean().idxmax())
c3.metric("Forecast error (MAPE)", f"{hw_mape:.1f}%",
          f"{hw_mape - bl_mape:+.1f} pts vs baseline",
          delta_color="inverse")
c4.metric("Safety buffer", f"+{buf:.0f}/day", f"{int(service*100)}% service")


# --------------------------------------------------------------------------
# Chart 1: history + forecast + production
# --------------------------------------------------------------------------
st.subheader("Sales history, forecast & recommended production")

hist_df = pd.DataFrame({"date": daily.index, "items": daily.values,
                        "series": "Historical sales"})
fc_df = pd.DataFrame({"date": fc_total.index,
                      "items": fc_total.round().values,
                      "series": "Forecast"})
prod_df = pd.DataFrame({"date": target_total.index,
                        "items": target_total.values,
                        "series": "Recommended production"})
combo = pd.concat([hist_df, fc_df, prod_df], ignore_index=True)

colors = alt.Scale(domain=["Historical sales", "Forecast",
                           "Recommended production"],
                   range=["#4C72B0", "#DD8452", "#55A868"])
line = alt.Chart(combo).mark_line(point=False).encode(
    x=alt.X("date:T", title=None),
    y=alt.Y("items:Q", title="Items"),
    color=alt.Color("series:N", scale=colors, title=None),
    strokeDash=alt.condition(
        alt.datum.series == "Recommended production",
        alt.value([6, 4]), alt.value([0])),
).properties(height=340)
st.altair_chart(line, use_container_width=True)


# --------------------------------------------------------------------------
# Two columns: weekday pattern + backtest
# --------------------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Weekly pattern")
    dow = (daily.to_frame("v").assign(d=daily.index.day_name())
           .groupby("d")["v"].mean().reindex(fb.WEEK_ORDER).round(0)
           .reset_index())
    dow.columns = ["Day", "Avg items"]
    dow["Day"] = pd.Categorical(dow["Day"], categories=fb.WEEK_ORDER,
                                ordered=True)
    bar = alt.Chart(dow).mark_bar().encode(
        x=alt.X("Day:N", sort=fb.WEEK_ORDER, title=None),
        y=alt.Y("Avg items:Q"),
        color=alt.condition(alt.datum["Avg items"] == dow["Avg items"].max(),
                            alt.value("#C44E52"), alt.value("#4C72B0")),
        tooltip=["Day", "Avg items"],
    ).properties(height=300)
    st.altair_chart(bar, use_container_width=True)

with right:
    st.subheader(f"Backtest (last {fb.BACKTEST_DAYS} days)")
    bt = fb.backtest(daily, cfg)
    bt_df = pd.concat([
        pd.DataFrame({"date": bt["test"].index, "items": bt["test"].values,
                      "series": "Actual"}),
        pd.DataFrame({"date": bt["hw"].index, "items": bt["hw"].round().values,
                      "series": "Holt-Winters"}),
        pd.DataFrame({"date": bt["baseline"].index,
                      "items": bt["baseline"].round().values,
                      "series": "Baseline"}),
    ], ignore_index=True)
    btc = alt.Chart(bt_df).mark_line(point=True).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("items:Q", title="Items"),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(
                            domain=["Actual", "Holt-Winters", "Baseline"],
                            range=["#333333", "#DD8452", "#AAAAAA"])),
    ).properties(height=300)
    st.altair_chart(btc, use_container_width=True)


# --------------------------------------------------------------------------
# Production plan table + download
# --------------------------------------------------------------------------
st.subheader("📋 Production plan — bake this many")

plan = pd.DataFrame(index=fc_total.index)
plan["Date"] = [d.strftime("%Y-%m-%d") for d in fc_total.index]
plan["Day"] = [d.strftime("%a") for d in fc_total.index]
plan["Forecast (total)"] = fc_total.round().astype(int).values
plan["PRODUCE (total)"] = target_total.values
for item in items:
    fc_i, rstd_i = forecast_series(per[item], horizon, fb.HW_CONFIGS[1])
    tgt_i, _, _ = fb.production_plan(fc_i, rstd_i, service)
    plan[item] = tgt_i.values

show = plan.reset_index(drop=True)


def highlight_weekend(row):
    return ["background-color: #E2EFDA" if row["Day"] in ("Sat", "Sun")
            else "" for _ in row]


st.dataframe(show.style.apply(highlight_weekend, axis=1),
             use_container_width=True, hide_index=True)

csv = show.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download plan as CSV", csv,
                   "production_plan.csv", "text/csv")

st.caption("Built by Mingqi Li · Holt-Winters demand forecasting with a "
           "service-level production buffer · data: The Bread Basket (Kaggle)")
