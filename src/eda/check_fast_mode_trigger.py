"""Check if the 0.30x vs 1.00x bimodal riders have ANY observable trigger (id, time, gap, rest, drop, zone, trajectory)."""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, TARGET_COL
from ..structural_v5 import CUI_LIST, PART_LIST, VEH_LIST, NavapurPhysicsV5, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)

    st = torch.load(ARTIFACTS_DIR / "state_f0_v5_mse_noss.pt", weights_only=True)
    m = NavapurPhysicsV5(meta["n_rest"], meta["n_drop"], meta["n_rider"], meta["n_days"], 12, use_spike_slab=False, use_hetero_var=False)
    m.load_state_dict(st); m.eval()
    with torch.no_grad():
        out = m.forward_components(b_all, soft_cross=False)
        pred = out["pred"].numpy()
        travel = out["travel"].numpy()
        rp = m.rider_log_pace.numpy()[tr["rider_id"].to_numpy()]
        rb = m.rider_bias.numpy()[tr["rider_id"].to_numpy()]

    tr = tr.copy()
    tr["travel_base"] = travel * np.exp(-rp)
    tr["prep_other"] = pred - travel - rb
    tr["y_minus_prep"] = y - tr["prep_other"]
    tr["imp_pace"] = np.log(np.clip(tr["y_minus_prep"] / np.maximum(2.0, tr["travel_base"]), 0.02, 10.0))
    tr["is_fast"] = (tr["imp_pace"] < -0.60).astype(int)
    tr["sec"] = tr["dt_ist"].dt.second
    tr["minute"] = tr["dt_ist"].dt.minute
    tr["val_per_item"] = tr["order_value"] / tr["items_count"]
    tr["cross"] = out["cross"].numpy()

    # Check ALL 13 pure bimodal riders pooled (exclude collided 40, 50 first for pure trigger search!)
    pure_bi = [15, 16, 41, 42, 43, 49, 110, 111, 147, 148, 149, 179]
    s = tr[(tr["rider_id"].isin(pure_bi)) & (tr["travel_base"] > 8.0)].copy()
    print(f"=== POOLED 12 PURE BIMODAL RIDERS (n={len(s)}, fast_frac={s['is_fast'].mean():.3f}) ===")
    cols = [
        "id", "day_idx_int", "dow", "is_weekend", "hour_float", "minute", "sec",
        "dist_clean_km", "dist_km", "items_count", "order_value", "val_per_item",
        "restaurant_rating", "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c",
        "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos",
        "cross", "travel_base", "prep_other",
        "pq_prev_15m", "pq_gap_prev_min", "city_day_vol_ratio", "city_dh_vol_ratio",
        "drop_cnt", "rest_cnt",
    ]
    cs = {c: round(float(s["is_fast"].corr(s[c])), 4) for c in cols if s[c].std() > 1e-6}
    print("Top corrs with is_fast:")
    for k, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:15]:
        print(f"  {k:22s}: {v:+.4f}")

    # Check rider's own consecutive order gap & prev/next `is_fast`!
    s_t = s.sort_values(["rider_id", "dt_ist"]).copy()
    s_t["prev_fast"] = s_t.groupby("rider_id")["is_fast"].shift(1)
    s_t["prev_gap_m"] = s_t.groupby("rider_id")["dt_ist"].diff().dt.total_seconds() / 60.0
    s_t["next_gap_m"] = -s_t.groupby("rider_id")["dt_ist"].diff(-1).dt.total_seconds() / 60.0
    print("\nBy prev_gap_m (same rider):")
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 120), (120, 1e9)]:
        m_g = (s_t["prev_gap_m"] >= lo) & (s_t["prev_gap_m"] < hi)
        if m_g.sum() > 10:
            print(f"  [{lo:3.0f}, {hi:4.0f}): n={m_g.sum():4d}, fast_frac={s_t.loc[m_g, 'is_fast'].mean():.3f}")
    print("corr(is_fast, prev_fast):", round(float(s_t["is_fast"].corr(s_t["prev_fast"])), 4))
    print("corr(is_fast, prev_fast | gap<60m):", round(float(s_t.loc[s_t["prev_gap_m"]<60, "is_fast"].corr(s_t.loc[s_t["prev_gap_m"]<60, "prev_fast"])), 4))

    # Check id % 2, 3, 4, 5, 10, sec % 2, payment, cuisine, partner, hour_int, rest_id, drop_id!
    print("\nBy payment:", s.groupby("payment")["is_fast"].mean().round(3).to_dict())
    print("By cuisine:", s.groupby("cuisine")["is_fast"].mean().round(3).to_dict())
    print("By id%2:", s.groupby(s["id"] % 2)["is_fast"].mean().round(3).to_dict())
    print("By dow:", s.groupby("dow")["is_fast"].mean().round(3).to_dict())
    print("By hour_int:", s.groupby("hour_int")["is_fast"].mean().round(2).to_dict())
    print("By month:", s.groupby(s["date_str"].str[:7])["is_fast"].mean().round(3).to_dict())
    # Check F-test on rest_id, drop_id, date_str!
    for col in ["rest_id", "drop_id", "date_str", "rider_id"]:
        g = s.groupby(col)["is_fast"].agg(n="size", m="mean")
        gb = g[g["n"] >= 10]
        if len(gb) >= 5:
            p0 = s["is_fast"].mean()
            iid = np.sqrt(p0 * (1 - p0) / gb["n"].median())
            print(f"  {col:10s} (k={len(gb):3d}, med_n={gb['n'].median():3.0f}): std={gb['m'].std():.3f} vs iid={iid:.3f} (ratio={gb['m'].std()/iid:.2f}x)")

    # Check LightGBM classifier predicting `is_fast` inside those 12 riders!
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    feats = cols + ["rider_id", "rest_id"]
    X = s[feats].copy()
    X["rider_id"] = X["rider_id"].astype("category")
    X["rest_id"] = X["rest_id"].astype("category")
    yy = s["is_fast"].to_numpy()
    oof_p = np.zeros(len(s))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for ti, vi in skf.split(X, yy):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, random_state=42, verbose=-1)
        clf.fit(X.iloc[ti], yy[ti])
        oof_p[vi] = clf.predict_proba(X.iloc[vi])[:, 1]
    print(f"\nLGBM classifier predicting `is_fast` on 12 pure bimodal riders: AUC = {roc_auc_score(yy, oof_p):.4f} (0.50 = pure random!)")
    # Also check specifically on `is_rain`!
    rain_d = {"2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19","2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27","2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15"}
    print("By is_rain:", s.groupby(s["date_str"].isin(rain_d))["is_fast"].mean().round(3).to_dict())

    # Check ALL 12 + 2 (40, 50) + check `rider 40` & `rider 50` exact (r_lat, r_lon, day_idx) AUC!
    s40 = tr[(tr["rider_id"] == 40) & (tr["travel_base"] > 8.0)].copy()
    print(f"\nRIDER 40 exact date_str AUC via LGBM (r_lat, r_lon, d_lat, d_lon, day_idx):")
    X40 = s40[["r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "day_idx_int", "hour_float", "dist_clean_km"]]
    y40 = s40["is_fast"].to_numpy()
    p40 = np.zeros(len(s40))
    for ti, vi in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X40, y40):
        clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=15, random_state=42, verbose=-1)
        clf.fit(X40.iloc[ti], y40[ti])
        p40[vi] = clf.predict_proba(X40.iloc[vi])[:, 1]
    print(f"  RIDER 40 AUC = {roc_auc_score(y40, p40):.4f}")

    # CHECK ALL 300 RIDERS: WHICH RIDERS HAVE `AUC > 0.65` FOR `is_fast` OR `rider_res`?!
    # That immediately catches EVERY collided `(partner, veh, age, vrat)` tuple in the ENTIRE dataset (P1, P2, P3)!!
    print("\n=== SCANNING ALL 300 RIDERS FOR HIDDEN COLLISIONS (spatial/temporal R2 on residual!) ===")
    tr["res"] = y - pred
    cols_col = []
    for rid, g in tr.groupby("rider_id"):
        if len(g) < 60:
            continue
        # Quick Ridge/tree? Use correlation with r_lat, r_lon, d_lat, d_lon, day_idx!
        r_vec = g["res"].to_numpy()
        best_c = 0.0; best_col = ""
        for c in ["r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "day_idx_int", "hour_float"]:
            if g[c].std() > 1e-6:
                cc = abs(float(np.corrcoef(r_vec, g[c].to_numpy())[0, 1]))
                if cc > best_c:
                    best_c = cc; best_col = c
        if best_c > 0.14 or g["res"].std() > 7.5:
            cols_col.append((rid, g["partner"].iloc[0], g["vehicle"].iloc[0], g["rider_age"].iloc[0], g["rider_rating"].iloc[0], len(g), round(float(g["res"].std()), 2), round(best_c, 3), best_col))
    print(f"Flagged riders ({len(cols_col)}):")
    for row in sorted(cols_col, key=lambda x: -x[7])[:20]:
        print(" ", row)


if __name__ == "__main__":
    main()
