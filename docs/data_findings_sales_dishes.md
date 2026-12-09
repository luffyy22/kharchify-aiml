# Findings from the supplied files: `sales.csv` and `dishes.csv`

Files: `data/samples/sales.csv`, `data/samples/dishes.csv` (events generated from them: `data/samples/events/tenant_csv_demo.jsonl`).
Reproduce everything below with:
```bash
python scripts/import_sales_csv.py --dishes data/samples/dishes.csv --sales data/samples/sales.csv --tenant tenant_csv_demo --out data/samples/events/tenant_csv_demo.jsonl
python scripts/menu_report.py --events data/samples/events --tenant tenant_csv_demo --as-of 2026-11-18T00:00:00Z
```

## What the files contain

| | `sales.csv` | `dishes.csv` |
| --- | --- | --- |
| Columns | `date, item, quantity, price` | `dish_name, category` |
| Rows | 937 (one per date × dish) | 130 dishes |
| Coverage | 2026-10-20 to 2026-11-17, **29 consecutive trading days, no gaps** | 6 categories: Starter 25, Main Course 25, Dessert 20, Bread 20, Rice 20, Beverage 20 |
| Integrity | no nulls, no duplicate (date, item) rows, one price per item (so `price` is a **unit price**), quantity 1-13 | no duplicate names; all 129 sold dishes are on the menu; **Chicken Tikka was never sold** |
| Totals | 2,255 units, ₹309,530 revenue (quantity × price) | |

## What it is NOT (this decides what can be built)

There is **no customer ID, order ID, timestamp-of-sale, outlet or consent** in either file. It is aggregated daily item sales for one (unnamed) outlet.
Therefore these capabilities **cannot** be built from these files and the service says so (`insufficient_data` + `GET /v1/ops/data-capabilities/{tenant}`):
customer segments, churn risk, personalised recommendations, reward ranking, campaign audience scoring, uplift, basket co-occurrence ("often ordered together").
To unlock them export order-level data (see `docs/data_contract.md`): `order_id`, completed timestamp, `outlet_id`, pseudonymous `customer_id`, line items.

## What was built because of these files

| Capability | Endpoint / code | Status on your data |
| --- | --- | --- |
| CSV import adapter (validated, idempotent, corrections supersede) | `src/ingestion/csv_adapter.py`, `scripts/import_sales_csv.py` | 1,068 events accepted, 0 rejected |
| Daily item-sales event stream | `item_sales_daily` in `src/ingestion/contracts.py` | tenant-scoped, point-in-time by receipt time |
| Menu performance (units, revenue, ABC, price tier, price-based quadrant, trend, slow movers, categories, weekday pattern) | `POST /v1/menu/performance` | works |
| Daily demand forecast with rolling backtest and baseline comparison | `POST /v1/menu/forecast` | works (stale unless `as_of` is near the data, see below) |
| Popularity recommendations (recency-weighted, from item sales) | `POST /v1/products/affinity` | works, labelled non-personalised |
| Item questions in the insights assistant (best sellers, revenue by category, busiest weekday) | `POST /v1/insights/query` | works, numbers grounded |
| "What data unlocks what" report | `GET /v1/ops/data-capabilities/{tenant}`, data-health | works |

## What the data says (28 trading days, 2026-10-21 to 2026-11-17; ₹ revenue = quantity × price)

* **Revenue ₹300,345 on 2,192 units; 129 of 130 dishes sold.**
* **Best sellers by units:** Tandoori Roti 92, Butter Naan 81, Garlic Naan 71, Masala Chai 68, Sweet Lassi 68 (cheap breads and drinks drive volume).
* **Best sellers by revenue:** Butter Chicken ₹16,320 (5.4%), Veg Biryani ₹14,720 (4.9%), Chicken Biryani ₹14,210 (4.7%), Dal Makhani ₹13,650 (4.5%), Kadai Paneer ₹12,750 (4.3%).
* **Categories by revenue:** Main Course 34.2% (₹102,840), Rice 21.2%, Starter 16.9%, Dessert 9.5%, Beverage 9.3%, Bread 8.9%. Bread has the **most units (492) but the lowest revenue share** (average price ₹59 vs ₹250 for mains).
* **The revenue curve is flat, not Pareto-like:** it takes 57 of 129 sold dishes to reach 80% of revenue (class A 57, B 38, C 34). There is no small "hero" set; the long tail is small items such as Mineral Water (4 units), Cutting Chai (5), Gajar Halwa (1), Green Tea (4), Filter Coffee (4).
* **Weekends are clearly busier:** Saturday 99.8 and Sunday 99.2 units per day vs 65.0-72.8 on weekdays (daily standard deviation 14.8; 4 observations per weekday).
* **Movement in the last 7 days vs the 7 before (flagged only when statistically distinguishable):** rising — Tandoori Roti 13→35, Amritsari Kulcha 0→10; falling — Butter Naan 25→4, Fresh Orange Juice 16→0. The cause is not in the data (substitution, menu change or stock-out are all possible); verify with the kitchen.
* **Chicken Tikka sold zero units** in the period: check whether it is actually on the menu.

## Forecast quality (honest backtest)

Rolling one-day-ahead forecasts using only earlier data (15 backtest days):

| Method | WAPE | MAE (units/day) |
| --- | --- | --- |
| overall mean (baseline) | 16.8% | 13.1 |
| trailing 7-day mean | 16.9% | 13.2 |
| **weekday mean (selected)** | **6.8%** | **5.3** |
| weekday mean shrunk to overall | 9.2% | 7.2 |

The weekday method beats the baseline by 59%, clearing the 3% rule, so it is served with a 10-90% interval from backtest errors (e.g. Saturday ≈ 100 units, interval ≈ 90-111). Caveats: only 29 days of history (about 4 observations per weekday), no holidays/promotions/stock-outs in the model, and per-dish forecasts are refused below 10 selling days.

## Assumptions to confirm
1. `price` is the unit selling price before tax and discounts. 2. `date` is the outlet's local trading date; the importer assumes `Asia/Kolkata`, one outlet id `out_main`, currency INR (all overridable). 3. A date with no rows would be missing, not zero (none occur in this file). 4. Which outlet/restaurant this is, and whether the export lists only items with sales.
**Data freshness:** the data ends on 2026-11-17, so with today's date the service reports `stale_features` for forecasts (by design: it will not forecast forward from old data). Pass `as_of: "2026-11-18T00:00:00Z"` for a historical view, or send fresh files.
