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

Documents: 0 of 500 are messy LLM-written text (`uv run messify`); the rest are plain templates.

## Deductions by status

| Status | Count | Share |
|---|---|---|
| valid | 350 | 70.0% |
| partial | 75 | 15.0% |
| invalid | 75 | 15.0% |

Claimed $434,499.43 in total, of which $388,279.45 is owed (89.4%).

## Deductions by error type

| Error type | Count | Share |
|---|---|---|
| none | 350 | 70.0% |
| overclaim | 25 | 5.0% |
| wrong_rate | 25 | 5.0% |
| partial_window | 25 | 5.0% |
| outside_window | 15 | 3.0% |
| no_matching_promo | 15 | 3.0% |
| duplicate | 20 | 4.0% |
| late_early_pay | 10 | 2.0% |
| no_supporting_record | 15 | 3.0% |

## Status by reason code

| Reason code | valid | partial | invalid | Total |
|---|---|---|---|---|
| off_invoice | 50 | 14 | 7 | 71 |
| scan_down | 36 | 29 | 25 | 90 |
| feature_display | 34 | 7 | 5 | 46 |
| lump_sum | 26 | 0 | 3 | 29 |
| damaged_goods | 52 | 9 | 7 | 68 |
| shortage | 51 | 6 | 7 | 64 |
| pricing_discrepancy | 50 | 5 | 8 | 63 |
| early_pay_discount | 51 | 5 | 13 | 69 |
