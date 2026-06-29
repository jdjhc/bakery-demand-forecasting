# Bakery Production Planning — Demand Forecasting

Turning a bakery's historical point-of-sale data into a simple, daily
**"how much should we bake?"** recommendation — to cut waste and avoid running out.

> Built as a working prototype: take messy sales data → clean it → find the
> patterns → forecast demand → output a production plan a shop can actually use.

## The problem

A bakery sells fresh product daily. Bake too much → waste. Bake too little →
empty shelves and lost sales. The goal is to use past sales to recommend a
sensible production quantity for each day and each product.

## What this does

1. **Loads & cleans** real POS transactions (~20,500 line items, 9,465
   transactions, Oct 2016 – Apr 2017).
2. **Aggregates** to daily sales — total and per product — and fills the 3
   holiday-closure days (Christmas, Boxing Day, 2 Jan).
3. **Finds the patterns**: Saturday is the clear peak (~200 items vs ~100 on
   weekdays); mild upward trend.
4. **Forecasts** the next 14 days with **Holt-Winters exponential smoothing**
   (weekly seasonality). The script auto-selects the best configuration using a
   **4-fold rolling backtest**.
5. **Converts forecast → production target** by adding a **service-level buffer**
   (default 80%): bake slightly above the forecast so we rarely run out, without
   over-producing. This is the waste-vs-availability trade-off, made explicit.
6. **Exports** a clean Excel report with charts.

![Sales history, forecast and recommended production](chart_forecast.png)

The blue line is past sales; orange is the demand forecast; the green dashed
line is the recommended amount to bake (forecast + safety buffer).

## Does it work?

Measured with a 4-fold rolling backtest (each fold forecasts 7 days it has
never seen):

| Model | MAPE (lower = better) |
|---|---|
| Day-of-week average (simple baseline) | 16.1% |
| **Holt-Winters (this tool)** | **15.2%** |

The model beats a naive baseline while staying simple and explainable. On a
short, noisy single-shop dataset, ~15% average error is a solid, usable result.

![Backtest: model vs. actual](chart_backtest.png)

### The weekly pattern it picks up

![Average items sold by day of week](chart_weekday.png)

Saturday is the clear peak — about double a typical weekday. The plan bakes
accordingly.

## Output

![Production plan table](chart_plan_table.png)

`Bakery_Production_Plan.xlsx` — 5 tabs:

- **Summary** — data overview, accuracy, production policy, headline chart
- **Production Plan** — the deliverable: per-day, per-product "bake this many"
- **Weekday Pattern** — average sales by day of week
- **Daily History** — full cleaned daily series
- **Model Accuracy** — backtest chart + product mix

## Interactive dashboard

There's also a live, point-and-click version (`app.py`). Move the **service
level**, **horizon**, and **product** controls and the forecast and production
plan update instantly — handy for "what if we accept a bit more risk to cut
waste?" conversations with the business.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy it free in a few clicks via [Streamlit Community Cloud](https://share.streamlit.io)
(point it at this repo and `app.py`).

## Run the batch report

```bash
pip install -r requirements.txt
python forecast_bakery.py
```

Swap in any other POS export by pointing `DATA_FILE` at it (same columns).
Tune `SERVICE_LEVEL`, `HORIZON`, and `BAKERY_ITEMS` at the top of the script.

## Tech

Python · pandas · statsmodels (Holt-Winters) · scipy · matplotlib · openpyxl

## Note on data

Dataset: "The Bread Basket" — a real bakery's transaction log (public, Kaggle).
Used here purely to demonstrate the method end-to-end.
