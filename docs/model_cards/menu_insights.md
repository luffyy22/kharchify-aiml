# Model card: menu performance and demand forecast (`menu_insights_1.0.0`)

**Input:** daily item sales (`item_sales_daily`) + menu catalogue; no customer identity needed. Code: `src/models/menu_insights.py`, thresholds in `configs/default.yaml → menu`.
**Intended use:** show owners what sells, what does not and how demand varies by weekday; plan preparation with an honest uncertainty range.
**Out of scope:** profitability (no item costs), price optimisation (no price variation in the supplied data), stock ordering, anything customer-level.

## Performance
Units, revenue (quantity × unit price), revenue share, ABC class by cumulative revenue (A ≤ 80%, B ≤ 95%; class is decided where an item *starts* on the curve), price tier within category (budget/mid/premium terciles), a **price-based** popularity-vs-price quadrant (star/plowhorse/puzzle/dog — *not* a margin analysis), categories, slow movers and never-sold dishes, weekday pattern with observations per weekday.
**Trend flag:** last 7 days vs the previous 7; "rising"/"falling" only if the change is ≥ 30% **and** a Poisson-style z ≥ 2 and ≥ 10 units; otherwise "stable"/"insufficient_data".

## Forecast
Rolling-origin backtest (one-day-ahead, only earlier data) of: overall mean (baseline), trailing 7-day mean, weekday mean (last 4 same weekdays), weekday mean shrunk to the overall mean. A seasonal method is served **only if its WAPE beats the baseline by ≥ 3%**; otherwise the baseline is served and the response says so. Intervals = empirical 10-90% of relative backtest errors (omitted with < 12 points).
**Gates:** ≥ 21 observed trading days; per-item forecasts need ≥ 10 selling days; horizon ≤ 14; stale data returns `stale_features`; unobserved calendar days are missing, never zero.
**Evidence (supplied files):** weekday mean WAPE 6.8% vs 16.8% baseline (see `docs/data_findings_sales_dishes.md`).
**Limitations:** short histories cannot support monthly/seasonal effects; holidays, promotions, weather, stock-outs and menu changes are not modelled; intervals assume the recent error distribution continues.
