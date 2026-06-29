"""
Bakery Production Planning — Demand Forecasting Demo
===================================================
Takes historical point-of-sale data and turns it into a daily
production recommendation for each key bakery product.

Pipeline:
    1. Load & clean raw POS transactions
    2. Aggregate to daily sales (total + per product)
    3. Explore patterns (day-of-week, trend, peaks)
    4. Forecast demand with Holt-Winters (weekly seasonality)
    5. Convert forecast -> production target with a service-level buffer
       (so we trade off waste vs. running out)
    6. Backtest accuracy vs. a simple day-of-week baseline
    7. Export a clean Excel report + charts

Goal (mirrors the brief): reduce waste, improve availability,
keep it SIMPLE and actually usable.

Author: Mingqi Li
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DATA_FILE        = "bread basket.csv"
HORIZON          = 14          # days to forecast forward
BACKTEST_DAYS    = 21          # days held out to measure accuracy
SERVICE_LEVEL    = 0.80        # 80% -> rarely run out, modest over-production
SEASON           = 7           # weekly seasonality
# Products we actually bake (drinks like Coffee/Tea are excluded from production plan)
BAKERY_ITEMS     = ["Bread", "Cake", "Pastry", "Medialuna",
                    "Sandwich", "Cookies", "Muffin", "Brownie"]
WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
              "Friday", "Saturday", "Sunday"]


# --------------------------------------------------------------------------
# 1. Load & clean
# --------------------------------------------------------------------------
def load_daily(path):
    df = pd.read_csv(path)
    df = df[df["Item"].str.upper() != "NONE"]                 # drop junk rows
    df["dt"] = pd.to_datetime(df["date_time"], format="%d-%m-%Y %H:%M")
    df["date"] = pd.to_datetime(df["dt"].dt.date)

    # daily total items sold
    daily_total = df.groupby("date").size().rename("items_sold")

    # daily per-product
    per_item = (df[df["Item"].isin(BAKERY_ITEMS)]
                .groupby(["date", "Item"]).size()
                .unstack(fill_value=0))

    # reindex to a continuous calendar; fill closure days (holidays) by
    # day-of-week interpolation so the time-series model has no gaps
    full_idx = pd.date_range(daily_total.index.min(),
                             daily_total.index.max(), freq="D")
    closed = full_idx.difference(daily_total.index)
    daily_total = daily_total.reindex(full_idx)
    daily_total = daily_total.interpolate().round().astype(int)
    per_item = per_item.reindex(full_idx).interpolate().round().fillna(0).astype(int)

    return df, daily_total, per_item, closed


# --------------------------------------------------------------------------
# 2. Forecasting
# --------------------------------------------------------------------------
# candidate Holt-Winters configurations to auto-select from
HW_CONFIGS = [
    dict(trend="add", damped_trend=True,  seasonal="mul"),
    dict(trend="add", damped_trend=True,  seasonal="add"),
    dict(trend=None,  damped_trend=False, seasonal="mul"),
    dict(trend=None,  damped_trend=False, seasonal="add"),
    dict(trend="add", damped_trend=False, seasonal="add"),
]


def _fit_hw(series, cfg, horizon):
    if cfg["seasonal"] == "mul" and (series <= 0).any():
        raise ValueError("multiplicative needs positive values")
    model = ExponentialSmoothing(
        series, seasonal_periods=SEASON,
        initialization_method="estimated", **cfg
    ).fit()
    return model, model.forecast(horizon).clip(lower=0)


def _mape(actual, pred):
    a = actual.values.astype(float)
    return np.mean(np.abs(a - pred.values) / np.where(a == 0, 1, a)) * 100


def rolling_cv_mape(series, cfg=None, baseline=False, folds=4, h=7):
    """Rolling-origin cross-validation: average MAPE over `folds`
    successive `h`-day-ahead forecasts. More reliable than one split."""
    errs = []
    for k in range(folds, 0, -1):
        cut = len(series) - k * h
        if cut < 2 * SEASON:
            continue
        tr, te = series[:cut], series[cut:cut + h]
        if len(te) < h:
            continue
        try:
            if baseline:
                f = dow_baseline_forecast(tr, h); f.index = te.index
            else:
                _, f = _fit_hw(tr, cfg, h); f.index = te.index
        except Exception:
            return np.inf
        errs.append(_mape(te, f))
    return np.mean(errs) if errs else np.inf


def select_best_config(series):
    """Pick the HW config with the lowest rolling-CV MAPE for THIS series."""
    best, best_mape = None, np.inf
    for cfg in HW_CONFIGS:
        m = rolling_cv_mape(series, cfg)
        if m < best_mape:
            best, best_mape = cfg, m
    return best or HW_CONFIGS[1]


def holt_winters_forecast(series, horizon, cfg=None):
    """Fit Holt-Winters; auto-selects the best config if none given."""
    if cfg is None:
        cfg = select_best_config(series)
    try:
        return _fit_hw(series, cfg, horizon)
    except Exception:
        return _fit_hw(series, dict(trend="add", damped_trend=True,
                                    seasonal="add"), horizon)


def dow_baseline_forecast(series, horizon):
    """Naive baseline: average of the last 4 occurrences of each weekday."""
    s = series.copy()
    last = s.index[-1]
    future = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    dow_means = (s.to_frame("v").assign(dow=s.index.dayofweek)
                 .groupby("dow")["v"].apply(lambda x: x.tail(4).mean()))
    return pd.Series([dow_means[d.dayofweek] for d in future], index=future)


def backtest(series, cfg):
    """Headline metrics = 4-fold rolling CV (robust).
    Also produce a single last-window holdout for the visual chart."""
    # rolling CV headline numbers
    hw_mape = rolling_cv_mape(series, cfg)
    bl_mape = rolling_cv_mape(series, baseline=True)

    # last-window holdout (for the chart + MAE + residual std)
    train, test = series[:-BACKTEST_DAYS], series[-BACKTEST_DAYS:]
    _, hw = holt_winters_forecast(train, BACKTEST_DAYS, cfg=cfg)
    hw.index = test.index
    base = dow_baseline_forecast(train, BACKTEST_DAYS); base.index = test.index
    hw_mae = np.mean(np.abs(test.values - hw.values))
    bl_mae = np.mean(np.abs(test.values - base.values))
    resid_std = np.std(test.values - hw.values)        # for the safety buffer
    return {
        "test": test, "hw": hw, "baseline": base,
        "hw_mae": hw_mae, "hw_mape": hw_mape,
        "bl_mae": bl_mae, "bl_mape": bl_mape,
        "resid_std": resid_std,
    }


def production_plan(forecast, resid_std, service_level=SERVICE_LEVEL):
    """forecast -> production target with a safety buffer.

    We bake a bit above the point forecast so we hit the chosen service
    level. Buffer = z * forecast-error-std. Higher service level = fewer
    stockouts but more potential waste.
    """
    from scipy.stats import norm
    z = norm.ppf(service_level)
    buffer = z * resid_std
    target = np.ceil(forecast + buffer).clip(lower=0)
    return target.astype(int), round(buffer, 1), round(z, 2)


# --------------------------------------------------------------------------
# 3. Charts
# --------------------------------------------------------------------------
def make_charts(daily_total, per_item, bt, fc_total, target_total):
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.3})

    # (a) sales history + forecast + production plan
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_total.index, daily_total.values, color="#4C72B0",
            lw=1, label="Historical sales")
    ax.plot(fc_total.index, fc_total.values, color="#DD8452",
            lw=2, marker="o", ms=3, label="Forecast (Holt-Winters)")
    ax.plot(target_total.index, target_total.values, color="#55A868",
            lw=2, ls="--", marker="s", ms=3, label="Recommended production")
    ax.set_title("Daily items sold — history, forecast & production plan")
    ax.set_ylabel("Items"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig("chart_forecast.png"); plt.close(fig)

    # (b) day-of-week pattern
    dow = (daily_total.to_frame("v").assign(d=daily_total.index.day_name())
           .groupby("d")["v"].mean().reindex(WEEK_ORDER))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(7), dow.values, color="#4C72B0")
    bars[int(np.argmax(dow.values))].set_color("#C44E52")
    ax.set_xticks(range(7)); ax.set_xticklabels([d[:3] for d in WEEK_ORDER])
    ax.set_title("Average items sold by day of week")
    ax.set_ylabel("Avg items")
    for i, v in enumerate(dow.values):
        ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig("chart_weekday.png"); plt.close(fig)

    # (c) backtest accuracy (last-window holdout for visualisation)
    win_hw = _mape(bt["test"], bt["hw"])
    win_bl = _mape(bt["test"], bt["baseline"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(bt["test"].index, bt["test"].values, color="#333",
            lw=2, marker="o", ms=3, label="Actual")
    ax.plot(bt["hw"].index, bt["hw"].values, color="#DD8452",
            lw=1.5, marker="^", ms=3, label=f"Holt-Winters (MAPE {win_hw:.1f}%)")
    ax.plot(bt["baseline"].index, bt["baseline"].values, color="#999",
            lw=1.5, ls=":", label=f"Day-of-week baseline (MAPE {win_bl:.1f}%)")
    ax.set_title(f"Backtest on last {BACKTEST_DAYS} days — model vs. actual")
    ax.set_ylabel("Items"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig("chart_backtest.png"); plt.close(fig)

    # (d) top products
    fig, ax = plt.subplots(figsize=(7, 4))
    totals = per_item.sum().sort_values(ascending=True)
    ax.barh(totals.index, totals.values, color="#8172B3")
    ax.set_title("Total units sold by product (period)")
    for i, v in enumerate(totals.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig("chart_products.png"); plt.close(fig)

    return ["chart_forecast.png", "chart_weekday.png",
            "chart_backtest.png", "chart_products.png"]


# --------------------------------------------------------------------------
# 4. Excel report
# --------------------------------------------------------------------------
def build_excel(path, daily_total, per_item, bt, plan_df, charts,
                closed, prod_buffers):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils.dataframe import dataframe_to_rows
    from openpyxl.drawing.image import Image as XLImage

    wb = Workbook()
    HEAD = PatternFill("solid", fgColor="4C72B0")
    SUB  = PatternFill("solid", fgColor="DCE6F1")
    HL   = PatternFill("solid", fgColor="E2EFDA")
    WHITE = Font(color="FFFFFF", bold=True, size=11)
    BOLD  = Font(bold=True)
    thin = Side(style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_header(ws, row, ncol):
        for c in range(1, ncol + 1):
            cell = ws.cell(row=row, column=c)
            cell.fill = HEAD; cell.font = WHITE
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = border

    # ---- Sheet 1: Summary ----
    ws = wb.active; ws.title = "Summary"
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 22
    ws["A1"] = "Bakery Production Planning — Demand Forecast"
    ws["A1"].font = Font(bold=True, size=15, color="4C72B0")
    ws["A2"] = "Turning historical POS sales into daily production targets"
    ws["A2"].font = Font(italic=True, color="666666")

    rows = [
        ("", ""),
        ("DATA", ""),
        ("Source", "Bread Basket — real bakery POS"),
        ("Date range", f"{daily_total.index.min():%Y-%m-%d} to {daily_total.index.max():%Y-%m-%d}"),
        ("Days of history", f"{len(daily_total)}"),
        ("Closure days (holidays)", ", ".join(d.strftime('%Y-%m-%d') for d in closed) or "None"),
        ("Avg items sold / day", f"{daily_total.mean():.0f}"),
        ("Busiest weekday", daily_total.groupby(daily_total.index.day_name()).mean().idxmax()),
        ("", ""),
        ("MODEL ACCURACY (4-fold rolling backtest)", ""),
        ("Holt-Winters  MAPE", f"{bt['hw_mape']:.1f}%"),
        ("Holt-Winters  MAE", f"{bt['hw_mae']:.0f} items/day"),
        ("Day-of-week baseline MAPE", f"{bt['bl_mape']:.1f}%"),
        ("Improvement over baseline", f"{bt['bl_mape']-bt['hw_mape']:+.1f} pts"),
        ("", ""),
        ("PRODUCTION POLICY", ""),
        ("Service level", f"{int(SERVICE_LEVEL*100)}%  (avoid running out)"),
        ("Safety buffer (total)", f"+{prod_buffers['total_buf']:.0f} items/day"),
        ("Forecast horizon", f"{HORIZON} days"),
    ]
    r = 4
    for k, v in rows:
        ws.cell(row=r, column=1, value=k)
        ws.cell(row=r, column=2, value=v)
        if v == "" and k:                      # section header
            ws.cell(row=r, column=1).font = WHITE
            ws.cell(row=r, column=1).fill = HEAD
            ws.cell(row=r, column=2).fill = HEAD
        elif k:
            ws.cell(row=r, column=1).font = BOLD
        r += 1
    img = XLImage("chart_forecast.png"); img.width=560; img.height=224
    ws.add_image(img, "D4")

    # ---- Sheet 2: Production Plan (the deliverable) ----
    ws2 = wb.create_sheet("Production Plan")
    plan_df.insert(0, "Date", [d.strftime("%Y-%m-%d") for d in plan_df.index])
    plan_df.insert(1, "Weekday", [d.strftime("%a") for d in plan_df.index])
    for j, col in enumerate(plan_df.columns, 1):
        ws2.cell(row=1, column=j, value=col)
    style_header(ws2, 1, len(plan_df.columns))
    for i, (_, row) in enumerate(plan_df.iterrows(), 2):
        for j, col in enumerate(plan_df.columns, 1):
            c = ws2.cell(row=i, column=j, value=row[col]); c.border = border
            if col == "Weekday" and row[col] in ("Sat", "Sun"):
                c.fill = HL
    ws2.column_dimensions["A"].width = 12
    ws2.column_dimensions["B"].width = 9
    for col in "CDEFGHIJKLM"[:len(plan_df.columns)-2]:
        ws2.column_dimensions[col].width = 14
    ws2.freeze_panes = "C2"

    # ---- Sheet 3: Day-of-week analysis ----
    ws3 = wb.create_sheet("Weekday Pattern")
    dow = (daily_total.to_frame("Avg items").assign(d=daily_total.index.day_name())
           .groupby("d")["Avg items"].mean().reindex(WEEK_ORDER).round(0))
    ws3.append(["Weekday", "Avg items sold", "vs. daily average"])
    style_header(ws3, 1, 3)
    avg = daily_total.mean()
    for d in WEEK_ORDER:
        ws3.append([d, int(dow[d]), f"{(dow[d]/avg-1)*100:+.0f}%"])
    ws3.column_dimensions["A"].width = 14
    ws3.column_dimensions["B"].width = 16
    ws3.column_dimensions["C"].width = 18
    img2 = XLImage("chart_weekday.png"); img2.width=430; img2.height=246
    ws3.add_image(img2, "E1")

    # ---- Sheet 4: Daily history ----
    ws4 = wb.create_sheet("Daily History")
    hist = daily_total.to_frame("items_sold")
    hist.insert(0, "weekday", [d.strftime("%a") for d in hist.index])
    ws4.append(["Date", "Weekday", "Items sold"])
    style_header(ws4, 1, 3)
    for d, row in hist.iterrows():
        ws4.append([d.strftime("%Y-%m-%d"), row["weekday"], int(row["items_sold"])])
    ws4.column_dimensions["A"].width = 12
    ws4.column_dimensions["B"].width = 9
    ws4.column_dimensions["C"].width = 12
    ws4.freeze_panes = "A2"

    # ---- Sheet 5: Accuracy / charts ----
    ws5 = wb.create_sheet("Model Accuracy")
    ws5["A1"] = "How accurate is the model? (held-out backtest)"
    ws5["A1"].font = Font(bold=True, size=12, color="4C72B0")
    img3 = XLImage("chart_backtest.png"); img3.width=620; img3.height=248
    ws5.add_image(img3, "A3")
    img4 = XLImage("chart_products.png"); img4.width=430; img4.height=246
    ws5.add_image(img4, "A20")

    wb.save(path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print("Loading data ...")
    raw, daily_total, per_item, closed = load_daily(DATA_FILE)
    print(f"  {len(daily_total)} days, "
          f"{daily_total.index.min():%Y-%m-%d} -> {daily_total.index.max():%Y-%m-%d}")

    print("Selecting best model (rolling CV) ...")
    cfg = select_best_config(daily_total)
    print(f"  chosen: {cfg}")

    print("Backtesting ...")
    bt = backtest(daily_total, cfg)
    print(f"  Holt-Winters MAPE {bt['hw_mape']:.1f}%  |  "
          f"baseline MAPE {bt['bl_mape']:.1f}%  (4-fold rolling)")

    print("Forecasting next %d days ..." % HORIZON)
    _, fc_total = holt_winters_forecast(daily_total, HORIZON, cfg=cfg)
    fut_idx = pd.date_range(daily_total.index.max() + pd.Timedelta(days=1),
                            periods=HORIZON, freq="D")
    fc_total.index = fut_idx
    target_total, total_buf, z = production_plan(fc_total, bt["resid_std"])

    # per-product production plan
    plan = pd.DataFrame(index=fut_idx)
    plan["Forecast (total)"]   = fc_total.round().astype(int).values
    plan["PRODUCE (total)"]    = target_total.values
    for item in [c for c in BAKERY_ITEMS if c in per_item.columns]:
        s = per_item[item]
        try:
            _, fc_i = holt_winters_forecast(s, HORIZON)
        except Exception:
            fc_i = dow_baseline_forecast(s, HORIZON)
        fc_i.index = fut_idx
        # per-item buffer scaled by its own backtest residual std
        tr, te = s[:-BACKTEST_DAYS], s[-BACKTEST_DAYS:]
        try:
            _, hw_i = holt_winters_forecast(tr, BACKTEST_DAYS)
            r_std = np.std(te.values - hw_i.values)
        except Exception:
            r_std = s.std()
        tgt_i, _, _ = production_plan(fc_i, r_std)
        plan[f"{item}"] = tgt_i.values

    print("Building charts ...")
    charts = make_charts(daily_total, per_item, bt, fc_total, target_total)

    print("Writing Excel report ...")
    build_excel("Bakery_Production_Plan.xlsx", daily_total, per_item, bt,
                plan.copy(), charts, closed, {"total_buf": total_buf})

    print("\nDone.  ->  Bakery_Production_Plan.xlsx")
    print("\nNext 7 days production preview (total items):")
    prev = plan[["Forecast (total)", "PRODUCE (total)"]].head(7).copy()
    prev.index = [d.strftime("%a %m-%d") for d in prev.index]
    print(prev.to_string())


if __name__ == "__main__":
    main()

