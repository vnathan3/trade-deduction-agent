# Generated dataset summary

Seed `42`. Regenerate with `uv run generate --seed 42 --n-deductions 500`.

## World

| Table | Rows |
|---|---|
| customers | 10 |
| products | 100 |
| promotions | 150 |
| invoices | 260 |
| invoice_lines | 1510 |
| deliveries | 1510 |
| payments | 260 |
| sales | 20800 |
| deductions | 500 |

## Deductions by status

| Status | Count | Share |
|---|---|---|
| valid | 350 | 70.0% |
| partial | 75 | 15.0% |
| invalid | 75 | 15.0% |

Claimed $459,258.35 in total, of which $388,279.45 is owed (84.5%).

## Deductions by error type

| Error type | Count | Share |
|---|---|---|
| none | 350 | 70.0% |
| overclaim | 25 | 5.0% |
| wrong_rate | 25 | 5.0% |
| partial_window | 25 | 5.0% |
| outside_window | 20 | 4.0% |
| no_matching_promo | 20 | 4.0% |
| duplicate | 20 | 4.0% |
| late_early_pay | 15 | 3.0% |

## Status by reason code

| Reason code | valid | partial | invalid | Total |
|---|---|---|---|---|
| off_invoice | 50 | 14 | 9 | 73 |
| scan_down | 36 | 29 | 37 | 102 |
| feature_display | 34 | 7 | 9 | 50 |
| lump_sum | 26 | 0 | 5 | 31 |
| damaged_goods | 52 | 9 | 0 | 61 |
| shortage | 51 | 6 | 0 | 57 |
| pricing_discrepancy | 50 | 5 | 0 | 55 |
| early_pay_discount | 51 | 5 | 15 | 71 |
