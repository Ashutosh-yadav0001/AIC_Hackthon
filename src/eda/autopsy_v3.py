"""Deep systematic residual autopsy on oof_v3_fourier to detect ALL remaining hidden signals."""
import pickle
import numpy as np
import pandas as pd
from scipy import stats

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p = np.load(ARTIFACTS_DIR / "oof_v3_fourier.npy")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    r = y - p
    tr = tr.copy()
    tr["pred"] = p
    tr["res"] = r
    tr["log_res"] = np.log(y) - np.log(np.clip(p, 1.0, None))
    tr["rel_res"] = r / np.clip(p, 1.0, None)

    print(f"=== OVERALL v3_fourier OOF RMSE = {np.sqrt(np.mean(r**2)):.5f} ===")
    print(f"  mean={r.mean():+.4f}, std={r.std():.4f}, skew={stats.skew(r):.3f}, kurt={stats.kurtosis(r):.3f}")
    print(f"  log_res: mean={tr['log_res'].mean():+.4f}, std={tr['log_res'].std():.4f}, skew={stats.skew(tr['log_res']):.3f}, kurt={stats.kurtosis(tr['log_res']):.3f}")

    # 1. Exact partner / vehicle / cuisine / payment / items / dow breakdown
    print("\n=== 1. GROUP BIAS & RMSE ===")
    for col in ["partner", "vehicle", "cuisine", "payment", "is_p2_missing_age", "dow"]:
        g = tr.groupby(col)["res"].agg(n="size", mean="mean", std="std", rmse=lambda s: np.sqrt(np.mean(s**2)))
        print(f"-- {col} --\n{g.round(3).to_string()}")

    # 2. Check rain days flag (19 full-day rain + 6 evening festival)
    rain_dates = {
        "2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19",
        "2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27",
        "2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15",
    }
    fest_dates = {"2026-10-20","2026-12-25","2026-10-25","2026-12-31","2026-11-22","2026-11-07"}
    tr["regime"] = np.where(tr["date_str"].isin(rain_dates), "RAIN", np.where(tr["date_str"].isin(fest_dates), "FEST", "CLEAR"))
    print("\n=== 2. REGIME x VEHICLE & REGIME x HOUR ===")
    print("Mean res (regime x vehicle):")
    print(tr.pivot_table(index="regime", columns="vehicle", values="res", aggfunc="mean").round(3).to_string())
    print("RMSE (regime x vehicle):")
    print(tr.pivot_table(index="regime", columns="vehicle", values="res", aggfunc=lambda s: np.sqrt(np.mean(s**2))).round(3).to_string())
    print("Mean res (regime x hour_int):")
    print(tr.pivot_table(index="regime", columns="hour_int", values="res", aggfunc="mean").round(2).to_string())
    print("Mean res (regime x cuisine):")
    print(tr.pivot_table(index="regime", columns="cuisine", values="res", aggfunc="mean").round(2).to_string())

    # 3. Check EV / rider cumulative orders & km today! (Battery drain hypothesis!)
    print("\n=== 3. RIDER FATIGUE / EV BATTERY DRAIN TEST ===")
    full_dt = tr[["id", "rider_id", "date_str", "dt_ist", "dist_clean_km", "vehicle", "res"]].sort_values(["rider_id", "date_str", "dt_ist"])
    full_dt["ord_num_today"] = full_dt.groupby(["rider_id", "date_str"]).cumcount()
    full_dt["cum_km_today"] = full_dt.groupby(["rider_id", "date_str"])["dist_clean_km"].cumsum() - full_dt["dist_clean_km"]
    for v in ["motorcycle", "scooter", "ev", "bicycle"]:
        sub = full_dt[full_dt["vehicle"] == v]
        print(f"  {v:10s}: corr(res, ord_num_today)={sub['res'].corr(sub['ord_num_today']):+.4f}, corr(res, cum_km_today)={sub['res'].corr(sub['cum_km_today']):+.4f}")
    # Also check same-rider consecutive order time gap (<30m batching!)
    ts_m = full_dt["dt_ist"].astype("int64") / 6e10
    full_dt["prev_gap"] = ts_m.groupby(full_dt["rider_id"]).diff()
    print("  P1_YMD rider batching gap vs res:")
    p1_g = full_dt.join(tr["partner"], on=None)
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 120), (120, 1e9)]:
        m = (full_dt["prev_gap"] >= lo) & (full_dt["prev_gap"] < hi)
        if m.sum() > 20:
            print(f"    gap [{lo:3.0f}, {hi:4.0f}): n={m.sum():5d}, mean_res={full_dt.loc[m, 'res'].mean():+.3f}, rmse={np.sqrt(np.mean(full_dt.loc[m, 'res']**2)):.3f}")

    # 4. CHECK RIDER BIMODALITY / COLLISION (high kurtosis or high std/mean!)
    print("\n=== 4. RIDER RELATIVE RESIDUAL VARIANCE (SPOT COLLISIONS / MULTI-RIDER TUPLES!) ===")
    rg = tr.groupby(["partner", "rider_id", "vehicle", "rider_age", "rider_rating"], dropna=False).agg(
        n=("id", "size"), my=("delivery_minutes", "mean"),
        sr=("res", "std"), slr=("log_res", "std"), sk=("log_res", lambda s: stats.skew(s)),
    ).query("n>=40").sort_values("slr", ascending=False)
    print(rg.head(15).round(3).to_string())
    print("  Median slr by partner:", rg.groupby("partner")["slr"].median().round(4).to_dict())
    print("  P2_DMY slr missing vs present age:", tr[tr["partner"]=="P2_DMY"].groupby("is_p2_missing_age")["log_res"].std().round(4).to_dict())

    # 5. CHECK KITCHEN QUEUE EXACT NON-LINEARITY & INTERACTIONS!
    print("\n=== 5. KITCHEN QUEUE RESIDUAL SCAN ===")
    for col in ["pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_20m", "pq_prev_30m", "pq_same_ts", "rq_prev_15m", "pq_next_15m", "rq_next_15m"]:
        g = tr.groupby(tr[col].clip(0, 5).astype(int))["res"].agg(n="size", m="mean")
        print(f"  {col:14s}: {g['m'].round(2).to_dict()}")
    print("  Queue (pq_prev_15m >= 2) mean res by regime:", tr[tr["pq_prev_15m"] >= 2].groupby("regime")["res"].agg(["size", "mean"]).round(2).to_dict())
    print("  Queue (rq_prev_15m >= 2) mean res by partner:", tr[tr["rq_prev_15m"] >= 2].groupby("partner")["res"].agg(["size", "mean"]).round(2).to_dict())

    # 6. CHECK RESTAURANT-SPECIFIC VARIANCE & RESIDUAL CORRELATIONS (rest × hour, rest × dist, rest × rain!)
    print("\n=== 6. RESTAURANT RESIDUAL ANOMALY SCAN (n>=40) ===")
    rs = tr.groupby(["rest_id", "partner", "cuisine"]).agg(
        n=("id", "size"), lat=("r_lat_c", "first"), lon=("r_lon_c", "first"),
        my=("delivery_minutes", "mean"), mr=("res", "mean"), sr=("res", "std"), slr=("log_res", "std"),
    ).query("n>=40").sort_values("slr", ascending=False)
    print("Top 12 highest log_res std restaurants:")
    print(rs.head(12).round(3).to_string())
    # Check F-test-like variance of rest×hour, rest×regime, rider×regime!
    for key_cols, name in [
        (["rest_id", "is_evening"], "rest_id × evening"),
        (["rest_id", "regime"], "rest_id × regime"),
        (["rider_id", "regime"], "rider_id × regime"),
        (["rider_id", "is_evening"], "rider_id × evening"),
        (["day_idx_int", "hour_int"], "date × hour"),
        (["rest_id", "day_idx_int"], "rest_id × date"),
        (["rest_id", "vehicle"], "rest_id × vehicle"),
        (["drop_id", "is_evening"], "drop_id × evening"),
        (["drop_id", "payment"], "drop_id × payment"),
        (["drop_id", "regime"], "drop_id × regime"),
    ]:
        g = tr.groupby(key_cols)["res"].agg(n="size", m="mean")
        gb = g[g["n"] >= 15]
        if len(gb) >= 20:
            iid_std = tr["res"].std() / np.sqrt(gb["n"].median())
            print(f"  {name:22s} (k={len(gb):4d}, med_n={gb['n'].median():4.0f}): mean_std={gb['m'].std():.3f} vs iid≈{iid_std:.3f} (ratio={gb['m'].std()/iid_std:.2f}x)")

    # 7. CHECK EXACT DROP_ID, ORDER_VALUE, DIST, ITEMS, RATING RESIDUALS!
    print("\n=== 7. BINNED RESIDUAL CURVES ===")
    for col in ["dist_clean_km", "items_count", "order_value", "restaurant_rating", "rider_rating", "rider_age", "city_dh_vol_ratio", "city_day_vol_ratio", "r_rad_km", "d_rad_km"]:
        if tr[col].nunique() > 10:
            b = pd.qcut(tr[col], 8, duplicates="drop")
        else:
            b = tr[col]
        g = tr.groupby(b, observed=True)["res"].agg(n="size", m="mean", s="std")
        print(f"  {col:20s}: mean_range=[{g['m'].min():+.2f}, {g['m'].max():+.2f}] | std_range=[{g['s'].min():.2f}, {g['s'].max():.2f}]")

    # 8. CHECK RIVER BANK PROXIMITY (|lon - lon_river(lat)|) AND INTERACTIONS!
    print("\n=== 8. 2D ERROR HOTSPOTS (0.02° pickup & drop grid) ===")
    tr["rlat_b"] = (tr["r_lat_c"] * 50).round() / 50.0
    tr["rlon_b"] = (tr["r_lon_c"] * 50).round() / 50.0
    h = tr.groupby(["rlat_b", "rlon_b"])["res"].agg(n="size", m="mean", rmse=lambda s: np.sqrt(np.mean(s**2))).query("n>=100")
    print("Top 8 worst pickup 0.02° cells by RMSE (n>=100):")
    print(h.sort_values("rmse", ascending=False).head(8).round(2).to_string())

    # 9. CHECK IF LightGBM CAN FIND ANY SIGNAL LEFT IN `res`!
    print("\n=== 9. LIGHTGBM RESIDUAL SPY (Fold 0: can trees beat 0.0 on res?) ===")
    import lightgbm as lgb
    feats = [
        "restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon",
        "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "dist_clean_km", "dist_km",
        "delta_x_km", "delta_y_km", "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos",
        "restaurant_rating", "rider_rating", "rider_age", "is_p2_missing_age",
        "items_count", "order_value", "hour_float", "dow", "is_weekend", "day_idx_int",
        "city_vol_pm15m", "city_vol_pm30m", "city_vol_pm60m",
        "city_day_vol", "city_day_hour_vol", "city_day_pm_vol",
        "city_day_vol_ratio", "city_dh_vol_ratio", "partner_day_vol",
        "rest_cnt", "phys_rest_cnt", "rider_cnt", "drop_cnt",
        "pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_20m", "pq_prev_30m", "pq_prev_60m",
        "pq_same_ts", "pq_prev_items_15m", "pq_exp_q5", "pq_exp_q10", "pq_exp_q20", "pq_exp_items_10", "pq_gap_prev_min", "pq_next_15m",
        "rq_prev_5m", "rq_prev_15m", "rq_same_ts", "rq_exp_q10", "rq_next_15m",
        "pred",
    ]
    cat_cols = ["partner", "cuisine", "vehicle", "payment", "rest_id", "rider_id"]
    X = tr[feats + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    m_tr, m_va = folds != 0, folds == 0
    base_va = np.sqrt(np.mean(r[m_va] ** 2))
    gbm = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=5.0, reg_lambda=20.0,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    gbm.fit(X.iloc[m_tr], r[m_tr], eval_set=[(X.iloc[m_va], r[m_va])], callbacks=[lgb.early_stopping(80, verbose=False)])
    rp = gbm.predict(X.iloc[m_va])
    new_va = np.sqrt(np.mean((r[m_va] - rp) ** 2))
    print(f"  Fold 0 residual RMSE: v3_fourier={base_va:.4f} -> +LGBM_spy={new_va:.4f} (gain={new_va-base_va:+.4f}, best_iter={gbm.best_iteration_})")
    imp = pd.Series(gbm.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("  Top 20 residual-spy features (by split count):")
    print(imp.head(20).to_string())


if __name__ == "__main__":
    main()
