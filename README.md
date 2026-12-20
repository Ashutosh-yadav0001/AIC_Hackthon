# Navapur Food Delivery Time Prediction

**AI Confluence 2026 Hackathon — IIT Guwahati** · Solo participant: Ashutosh Yadav

Predict `delivery_minutes` for 33,061 test orders from 77,382 training orders.
Scoring is RMSE (lower is better). Deadline: 26 December 2026, 10:00 IST.

## Result so far

| Approach | RMSE |
| --- | --- |
| Predicting the mean for every order | ~18.5 |
| Starter notebook | ~17.9 |
| **This solution (3-fold CV)** | **7.16** |

## Key discovery: three partner systems

The problem statement says the data was merged from several delivery
partners. The partners are identifiable from recording style:

| Partner | `order_time` format | Coordinate precision | Category style | Mean delivery |
| --- | --- | --- | --- | --- |
| A | `28-01-2027 10:55` (DD-MM-YYYY) | 5 decimals | Mixed case, `EV` | 39.8 min |
| B | `2027-01-21 08:17:26` | 6 decimals | Mixed case | 38.0 min |
| C | `2026-10-14T08:23:54Z` (ISO, UTC) | 4 decimals | ALL CAPS | **51.8 min** |

Partner C records systematically longer delivery times (~+13 minutes at the
same distance), and its timestamps are UTC, so they are shifted +5:30 to IST
before extracting hour features. Partner A is also the only source with
missing `rider_age` (25% missing). Partner identity is therefore a feature,
and raw category labels are kept alongside normalised ones because the label
style itself carries partner signal.

Other findings:

- Distance (haversine restaurant → drop) is the strongest single signal
  (correlation 0.54); median delivery rises from 27 min under 1 km to 61 min
  beyond 6 km.
- Cuisine matters a lot: Biryani averages 48.9 min vs Fast Food 34.9 min
  (preparation time).
- Higher rider rating → faster delivery (correlation −0.18).
- Payment/vehicle label variants (`UPI`/`upi`, `COD`/`cash`/
  `CASH_ON_DELIVERY`, `Bike`/`motorcycle`, `Scooty`/`scooter`,
  `EV`/`electric_scooter`/`E-SCOOTER`, `Cycle`/`bicycle`) are normalised to
  one vocabulary.

## Method

LightGBM gradient-boosted trees, 3-fold cross-validation with early
stopping, fold predictions averaged for the test set.

Features: partner id, haversine/Manhattan distance, latitude/longitude
deltas and bearing, hour (cyclic sin/cos), day of week, weekend, month,
cuisine, normalised + raw payment and vehicle, restaurant/rider ratings,
rider age with missing flag, items count, order value and value per item.

## Reproduce

```bash
pip install -r requirements.txt
# place the participant files as data/train.csv and data/test.csv
python train.py   # writes submission.csv
```

`notebook.ipynb` contains the same pipeline in notebook form for reviewers.
`submission.csv` in this repo is the current prediction file
(33,061 rows, one per test id).
