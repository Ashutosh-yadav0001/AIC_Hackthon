"""Navapur delivery time prediction - AI Confluence 2026.
Key discovery: data merged from 3 partners, identifiable by order_time format
(and coordinate precision / category casing). Partner C (ISO 'Z' timestamps)
records systematically longer delivery times (~+13 min), so partner id is a
feature, and its timestamps are UTC -> converted to IST (+5:30).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

PAY = {"upi": "upi", "cod": "cod", "cash": "cod", "cash_on_delivery": "cod",
       "card": "card", "wallet": "wallet"}
VEH = {"motorcycle": "motorcycle", "bike": "motorcycle",
       "scooter": "scooter", "scooty": "scooter",
       "ev": "electric", "electric_scooter": "electric", "e-scooter": "electric",
       "bicycle": "bicycle", "cycle": "bicycle"}


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def features(df):
    d = df.copy()
    fmt = np.where(d.order_time.str.contains("T"), "C",
                   np.where(d.order_time.str[4] == "-", "B", "A"))
    d["partner"] = fmt
    t = pd.to_datetime(d.order_time, format="mixed", dayfirst=True, utc=True)
    # Partner C timestamps are UTC (Z); others are local IST already.
    t = t + pd.to_timedelta(np.where(fmt == "C", 5.5, 0), unit="h")
    d["hour"] = t.dt.hour + t.dt.minute / 60
    d["dow"] = t.dt.day_of_week
    d["month"] = t.dt.month
    d["day"] = t.dt.day
    d["weekend"] = (d.dow >= 5).astype(int)
    d["hour_sin"] = np.sin(2 * np.pi * d.hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d.hour / 24)
    d["dist_km"] = haversine(d.restaurant_lat, d.restaurant_lon, d.drop_lat, d.drop_lon)
    d["dlat"] = (d.drop_lat - d.restaurant_lat).abs()
    d["dlon"] = (d.drop_lon - d.restaurant_lon).abs()
    d["manhattan"] = d.dlat * 111 + d.dlon * 106
    d["bearing"] = np.arctan2(d.drop_lon - d.restaurant_lon, d.drop_lat - d.restaurant_lat)
    d["value_per_item"] = d.order_value / d.items_count
    d["log_value"] = np.log1p(d.order_value)
    d["age_missing"] = d.rider_age.isna().astype(int)
    d["rating_diff"] = d.rider_rating - d.restaurant_rating
    d["payment"] = d.payment_method.str.lower().map(PAY)
    d["vehicle"] = d.rider_vehicle.str.lower().map(VEH)
    # raw labels also carry partner-specific signal
    d["payment_raw"] = d.payment_method
    d["vehicle_raw"] = d.rider_vehicle
    cats = ["partner", "cuisine", "payment", "vehicle", "payment_raw", "vehicle_raw"]
    for c in cats:
        d[c] = d[c].astype("category")
    drop = ["id", "order_time", "payment_method", "rider_vehicle"]
    return d.drop(columns=[c for c in drop + ["delivery_minutes"] if c in d])


def main():
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test.csv")
    X, y = features(tr), tr.delivery_minutes.values
    Xte = features(te)
    for c in X.select_dtypes("category").columns:
        Xte[c] = pd.Categorical(Xte[c], categories=X[c].cat.categories)
    params = dict(objective="regression", metric="rmse", learning_rate=0.08,
                  num_leaves=63, min_data_in_leaf=40, feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=42, num_threads=4)
    kf = KFold(3, shuffle=True, random_state=42)
    oof = np.zeros(len(X)); pred = np.zeros(len(Xte))
    for fold, (a, b) in enumerate(kf.split(X)):
        m = lgb.train(params, lgb.Dataset(X.iloc[a], y[a]),
                      num_boost_round=2500,
                      valid_sets=[lgb.Dataset(X.iloc[b], y[b])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[b] = m.predict(X.iloc[b], num_iteration=m.best_iteration)
        pred += m.predict(Xte, num_iteration=m.best_iteration) / 3
        print(f"fold {fold} best_iter {m.best_iteration} rmse {np.sqrt(np.mean((oof[b]-y[b])**2)):.4f}")
    print(f"OOF RMSE {np.sqrt(np.mean((oof-y)**2)):.4f}  (mean-baseline {y.std():.2f}, starter ~17.9)")
    imp = pd.Series(m.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    print(imp.head(15).round(0))
    pred = np.clip(pred, 5, 200)
    pd.DataFrame({"id": te.id, "delivery_minutes": pred.round(2)}).to_csv("submission.csv", index=False)
    print("submission.csv written", len(pred), "rows, pred mean", pred.mean().round(2))


if __name__ == "__main__":
    main()
