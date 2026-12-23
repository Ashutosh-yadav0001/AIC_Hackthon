"""URGENT GRANDMASTER HUNT: Where is Beond's -0.191 RMSE (4.65896 -> 4.46789 = -1.75 MSE!!)?

Runs 4 ruthless, 5-fold-validated diagnostic probes on `y - ens11`:
  1. BIMODAL Z-CLASSIFIER PROBE (R20, R71, R34, R91, R33, R118, R39, R90 — 26.5% of ALL MSE!):
     Trains 5-fold LightGBM with EVERY raw, exact-time, ID, modulo, GPS-jitter, entity,
     neighbor-order (prev/next), and unsupervised preference feature to predict Z = (s > 1.3)!
     If AUC > 0.55, we print the EXACT smoking-gun feature!
  2. FULL-DATASET `y - ens11` SIGNAL HUNT (5-fold LGBM with RAW CSV columns + seconds +
     GPS jitter + ID gaps + prev/next order attributes + entity IDs checked with zero-echo caution!):
     Scans P1_YMD, P2_DMY, P3_ISO, and R122 (`n=1,960`, std=8.23!) separately!
  3. P3_ISO `4.82` vs P1_YMD `3.61` AUTOPSY:
     Why is clean, 100%-uncollided P3_ISO +10.2 MSE worse than P1_YMD? (Is it `mean(y)`?
     `log-normal` noise? `seconds`? `rider × feature`? `cuisine`? `items`? `drop`? `rest`?)
  4. R122 (`n=1,960`, `std=8.23`, `skew=-1.093`!) 3-rider unmixing probe!
"""
import math
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy import stats

from ..config import ARTIFACTS_DIR, DATA_DIR, N_FOLDS, SEED, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc11, _ = pickle.load(f)
    raw_tr = pd.read_csv(DATA_DIR / "train.csv")
    raw_te = pd.read_csv(DATA_DIR / "test.csv")
    raw_tr = raw_tr.set_index("id").loc[tr["id"].to_numpy()].reset_index()

    y = tr[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
    p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
    ens11 = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
    r10, r11, re = y - p10, y - p11, y - ens11
    trav = np.asarray(oc11["travel"], np.float64)

    # Extract ultra-raw hidden columns from raw_tr (seconds, exact coords, jitter, decimals, order_time strings!)
    df = tr.copy()
    df["raw_ot"] = raw_tr["order_time"].astype(str)
    df["sec"] = np.where(df["partner"] != "P2_DMY", df["raw_ot"].str.slice(-2).replace({"Z": ""}).str.extract(r"(\d+)$")[0].astype(float), -1.0)
    # Better sec parsing via regex:
    ot_sec = raw_tr["order_time"].astype(str).str.extract(r":(\d\d)(?:Z)?$")[0].astype(float).fillna(-1.0)
    df["sec"] = np.where(df["partner"] == "P2_DMY", -1.0, ot_sec.to_numpy())
    df["min_raw"] = np.floor(df["ts_min"].to_numpy() % 60.0)
    df["jit_rlat"] = (raw_tr["restaurant_lat"].to_numpy(float) - tr["r_lat_c"].to_numpy(float)) * 111000.0
    df["jit_rlon"] = (raw_tr["restaurant_lon"].to_numpy(float) - tr["r_lon_c"].to_numpy(float)) * 106000.0
    df["jit_r_abs"] = np.hypot(df["jit_rlat"], df["jit_rlon"])
    df["jit_dlat"] = (raw_tr["drop_lat"].to_numpy(float) - tr["d_lat_c"].to_numpy(float)) * 111000.0
    df["jit_dlon"] = (raw_tr["drop_lon"].to_numpy(float) - tr["d_lon_c"].to_numpy(float)) * 106000.0
    df["jit_d_abs"] = np.hypot(df["jit_dlat"], df["jit_dlon"])
    df["val_mod10"] = (raw_tr["order_value"].to_numpy(float) % 10.0)
    df["val_frac"] = (raw_tr["order_value"].to_numpy(float) % 1.0)
    df["val_per_item"] = raw_tr["order_value"].to_numpy(float) / np.maximum(1.0, tr["items_count"].to_numpy(float))
    df["rrat_exact"] = raw_tr["restaurant_rating"].to_numpy(float)
    df["vrat_exact"] = raw_tr["rider_rating"].to_numpy(float)
    df["raw_age"] = raw_tr["rider_age"].to_numpy(float)
    df["id_mod2"] = tr["id"].to_numpy() % 2
    df["id_mod5"] = tr["id"].to_numpy() % 5
    df["id_mod10"] = tr["id"].to_numpy() % 10
    df["id_raw"] = tr["id"].to_numpy(float)
    df["ts_frac"] = tr["ts_min"].to_numpy(float) % 1.0
    df["w9"] = (tr["day_idx_int"].to_numpy() // 7) % 9
    df["wk"] = tr["day_idx_int"].to_numpy() // 7
    df["dom"] = (tr["day_idx_int"].to_numpy() % 30)
    df["is_cod"] = (tr["payment"] == "cod").astype(float)
    df["pay_c"] = pd.Categorical(tr["payment"]).codes.astype(float)
    df["cui_c"] = pd.Categorical(tr["cuisine"]).codes.astype(float)
    df["veh_c"] = pd.Categorical(tr["vehicle"]).codes.astype(float)
    df["part_c"] = pd.Categorical(tr["partner"]).codes.astype(float)
    df["trav"] = trav
    df["d_eff"] = np.asarray(oc11["d_eff"], float)
    df["prep_rest"] = np.asarray(oc11["prep_rest"], float)
    df["day_tot"] = np.asarray(oc11["day_tot"], float)
    df["h_log"] = np.asarray(oc11["h_log"], float)
    df["cross"] = np.asarray(oc11["cross"], float)
    df["detour"] = np.asarray(oc11["detour"], float)
    df["re"] = re
    df["r11"] = r11
    df["r10"] = r10
    # Neighbor order stats within full timeline (id-sorted & ts-sorted prev/next!)
    df_ids = pd.concat([tr[["id", "ts_min", "rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "items_count", "order_value", "rest_id", "drop_id"]],
                        te[["id", "ts_min", "rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "items_count", "order_value", "rest_id", "drop_id"]]], ignore_index=True)
    df_ids = df_ids.sort_values("id").reset_index(drop=True)
    df_ids["id_dt_prev"] = df_ids["ts_min"].diff().fillna(0.0)
    df_ids["id_dt_next"] = -df_ids["ts_min"].diff(-1).fillna(0.0)
    df_ids["id_same_r_prev"] = (df_ids["rider_v5_id"] == df_ids["rider_v5_id"].shift(1)).astype(float)
    df_ids["id_same_rest_prev"] = (df_ids["rest_id"] == df_ids["rest_id"].shift(1)).astype(float)
    df_ids["id_prev_d"] = np.hypot(df_ids["rx_km"] - df_ids["rx_km"].shift(1), df_ids["ry_km"] - df_ids["ry_km"].shift(1)).fillna(-1.0)
    # Also exact `prev/next` same-rider features (distance, items, order_value, ts_min, same_drop, return_dist, angle!)
    df_r = df_ids.sort_values(["rider_v5_id", "ts_min"]).reset_index(drop=True)
    sm_p = (df_r["rider_v5_id"] == df_r["rider_v5_id"].shift(1)).to_numpy()
    sm_n = (df_r["rider_v5_id"] == df_r["rider_v5_id"].shift(-1)).to_numpy()
    df_r["rp_same_drop"] = np.where(sm_p, (df_r["drop_id"] == df_r["drop_id"].shift(1)).astype(float), -1.0)
    df_r["rn_same_drop"] = np.where(sm_n, (df_r["drop_id"] == df_r["drop_id"].shift(-1)).astype(float), -1.0)
    df_r["rp_ret_dist"] = np.where(sm_p, np.hypot(df_r["dx_km"] - df_r["dx_km"].shift(1), df_r["dy_km"] - df_r["dy_km"].shift(1)), -1.0)
    df_r["rn_ret_dist"] = np.where(sm_n, np.hypot(df_r["dx_km"] - df_r["dx_km"].shift(-1), df_r["dy_km"] - df_r["dy_km"].shift(-1)), -1.0)
    df_r["rp_val"] = np.where(sm_p, df_r["order_value"].shift(1), -1.0)
    df_r["rp_items"] = np.where(sm_p, df_r["items_count"].shift(1), -1.0)
    df_r["rn_items"] = np.where(sm_n, df_r["items_count"].shift(-1), -1.0)
    df_r["rp_val_diff"] = np.where(sm_p, df_r["order_value"] - df_r["order_value"].shift(1), 0.0)
    df_r["rn_rx_dx"] = np.where(sm_n, np.hypot(df_r["rx_km"].shift(-1) - df_r["dx_km"], df_r["ry_km"].shift(-1) - df_r["dy_km"]), -1.0)
    df_r["rp_rx_dx"] = np.where(sm_p, np.hypot(df_r["rx_km"] - df_r["dx_km"].shift(1), df_r["ry_km"] - df_r["dy_km"].shift(1)), -1.0)
    # Merge back on id!
    m1 = df_ids[["id", "id_dt_prev", "id_dt_next", "id_same_r_prev", "id_same_rest_prev", "id_prev_d"]]
    m2 = df_r[["id", "rp_same_drop", "rn_same_drop", "rp_ret_dist", "rn_ret_dist", "rp_val", "rp_items", "rn_items", "rp_val_diff", "rn_rx_dx", "rp_rx_dx"]]
    df = df.merge(m1, on="id", how="left").merge(m2, on="id", how="left")

    feat_cols = [
        "part_c", "veh_c", "cui_c", "pay_c", "is_cod", "items_count", "order_value", "val_mod10", "val_frac", "val_per_item",
        "rrat_exact", "vrat_exact", "raw_age", "is_p2_missing_age", "rider_v5_id", "rest_id", "drop_id", "rest_cnt", "drop_cnt",
        "sec", "min_raw", "ts_frac", "hour_float", "hour_int", "half_hour_int", "dow", "is_weekend", "day_idx_int", "wk", "w9", "dom",
        "id_raw", "id_mod2", "id_mod5", "id_mod10", "id_dt_prev", "id_dt_next", "id_same_r_prev", "id_same_rest_prev", "id_prev_d",
        "rx_km", "ry_km", "dx_km", "dy_km", "delta_x_km", "delta_y_km", "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos",
        "jit_rlat", "jit_rlon", "jit_r_abs", "jit_dlat", "jit_dlon", "jit_d_abs",
        "dist_km", "dist_clean_km", "d_eff", "cross", "detour", "trav", "prep_rest", "day_tot", "h_log",
        "city_vol_pm15m", "city_vol_pm30m", "city_vol_pm60m", "city_day_vol_ratio", "city_dh_vol_ratio",
        "q_rest_pm15m", "q_rest_pm30m", "q_rest_pm60m",
        "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_pp", "cs_dh_next", "cs_ord_in_day", "cs_cnt_240", "cs_prev_cross",
        "rp_same_drop", "rn_same_drop", "rp_ret_dist", "rn_ret_dist", "rp_val", "rp_items", "rn_items", "rp_val_diff", "rn_rx_dx", "rp_rx_dx",
        "chain_size", "is_p2_merged", "is_pure_rider",
    ]
    feat_cols = [c for c in feat_cols if c in df.columns]
    X = df[feat_cols].copy()

    # --- PROBE 1: BIMODAL Z-CLASSIFIER (5-fold LightGBM AUC!) ---
    print("=== PROBE 1: CAN *ANY* OF 94 RAW/TIME/GPS/JITTER/ID/NEIGHBOR FEATURES PREDICT BIMODAL Z?! ===")
    b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
    bm = (df["rider_v5_id"].isin(b_rids) & (df["trav"] >= 6.0)).to_numpy()
    Z = ((df.loc[bm, "trav"] + df.loc[bm, "r10"]) / df.loc[bm, "trav"] > 1.30).astype(int).to_numpy()
    Xb = X.loc[bm].reset_index(drop=True)
    fb = folds[bm]
    oof_z = np.zeros(len(Z))
    imp_z = np.zeros(len(feat_cols))
    for f in range(N_FOLDS):
        mt, mv = fb != f, fb == f
        dtr = lgb.Dataset(Xb.loc[mt], label=Z[mt])
        dva = lgb.Dataset(Xb.loc[mv], label=Z[mv], reference=dtr)
        gbm = lgb.train({"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 30,
                         "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "seed": 42 + f},
                        dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_z[mv] = gbm.predict(Xb.loc[mv], num_iteration=gbm.best_iteration)
        imp_z += gbm.feature_importance("gain") / N_FOLDS
    print(f"  Bimodal Z 5-fold CV AUC = {roc_auc_score(Z, oof_z):.5f}  (n={len(Z)}, pos={Z.mean():.3f})!")
    print("  Top 15 Z features:", dict(pd.Series(imp_z, index=feat_cols).sort_values(ascending=False).head(15).round(1).items()))

    # --- PROBE 1B: Check `order_id` sorting & `raw_ot` patterns on Z! ---
    print("  Quick single-feature AUCs on Z (anything > 0.54 or < 0.46?):")
    for c in feat_cols:
        v = Xb[c].to_numpy(float)
        ok = np.isfinite(v)
        if ok.sum() > 200 and np.std(v[ok]) > 0:
            a = roc_auc_score(Z[ok], v[ok])
            if abs(a - 0.5) > 0.03:
                print(f"    SINGLE FEAT {c:20s}: AUC={a:.4f}")

    # --- PROBE 2: FULL DATASET 5-FOLD LGBM ON `y - ens11` (WITH ALL 94 RAW/JITTER/SEC/ID/NEIGHBOR FEATURES!) ---
    print("\n=== PROBE 2: FULL DATASET 5-FOLD LGBM ON `y - ens11` (LOOKING FOR ANY -0.19 RMSE HIDDEN RULE!) ===")
    oof_r = np.zeros(len(df))
    imp_r = np.zeros(len(feat_cols))
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        dtr = lgb.Dataset(X.loc[mt], label=re[mt])
        dva = lgb.Dataset(X.loc[mv], label=re[mv], reference=dtr)
        gbm = lgb.train({"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 100,
                         "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0, "verbose": -1, "seed": 42 + f, "n_jobs": 6},
                        dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_r[mv] = gbm.predict(X.loc[mv], num_iteration=gbm.best_iteration)
        imp_r += gbm.feature_importance("gain") / N_FOLDS
    print(f"  base ens11 RMSE = {np.sqrt(np.mean(re**2)):.5f} -> +94-feat raw LGBM = {np.sqrt(np.mean((re - oof_r)**2)):.5f} (delta={np.sqrt(np.mean((re-oof_r)**2))-np.sqrt(np.mean(re**2)):+.5f})")
    print("  Top 20 gain features:", dict(pd.Series(imp_r, index=feat_cols).sort_values(ascending=False).head(20).round(0).items()))

    # --- PROBE 3: P3_ISO (`4.82` vs `3.61` ON P1!) & R122 (`n=1960, std=8.23, skew=-1.09`!) ---
    print("\n=== PROBE 3: P3_ISO RESIDUAL ANATOMY (WHY 4.82 vs P1 3.61?!) ===")
    p3 = df[df["partner"] == "P3_ISO"].copy()
    print(f"  P3_ISO n={len(p3)}, mean(y)={p3[TARGET_COL].mean():.2f}, mean(re)={p3.re.mean():+.3f}, std(re)={p3.re.std():.3f}, skew={stats.skew(p3.re):+.3f}, kurt={stats.kurtosis(p3.re):+.3f}")
    p3["r_rel"] = p3["re"] / np.maximum(p3["trav"] + p3["prep_rest"], 10.0)
    print(f"  P3_ISO relative std = {p3['r_rel'].std():.4f} vs P1 clean (~3.61/38 = {3.61/38:.4f}) vs P3 (4.82/52 = {4.82/52:.4f})!")
    print("  P3_ISO per-rider RMSE & std(r/pred):")
    gp3 = p3.groupby("rider_v5_id").agg(n=("re", "size"), veh=("vehicle", "first"), rmse=("re", lambda s: math.sqrt(np.mean(s**2))), mean_p=("trav", "mean"), std_rel=("r_rel", "std"), skew=("re", lambda s: stats.skew(s)))
    print(gp3.sort_values("rmse", ascending=False).round(3).to_string())

    # Check P3_ISO `re` vs `hour_float`, `sec`, `day_idx`, `d_eff`, `items`!
    p3m = (df["partner"] == "P3_ISO").to_numpy()
    p3_r = np.zeros(p3m.sum())
    Xp3, rp3, fp3 = X.loc[p3m].reset_index(drop=True), re[p3m], folds[p3m]
    imp3 = np.zeros(len(feat_cols))
    for f in range(N_FOLDS):
        mt, mv = fp3 != f, fp3 == f
        dtr = lgb.Dataset(Xp3.loc[mt], label=rp3[mt]); dva = lgb.Dataset(Xp3.loc[mv], label=rp3[mv], reference=dtr)
        gbm = lgb.train({"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 40,
                         "feature_fraction": 0.7, "lambda_l2": 15.0, "verbose": -1, "seed": 42 + f},
                        dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        p3_r[mv] = gbm.predict(Xp3.loc[mv], num_iteration=gbm.best_iteration)
        imp3 += gbm.feature_importance("gain") / N_FOLDS
    print(f"  P3_ISO base={np.sqrt(np.mean(rp3**2)):.5f} -> +raw LGBM={np.sqrt(np.mean((rp3-p3_r)**2)):.5f} (top10={dict(pd.Series(imp3, index=feat_cols).sort_values(ascending=False).head(10).round(0).items())})")

    # --- PROBE 4: R122 (`n=1,960, std=8.23, skew=-1.093`!) ---
    print("\n=== PROBE 4: R122 (`P2_DMY, scooter, n=1960, std=8.23, skew=-1.093!`) ===")
    r122 = df[df["rider_v5_id"] == 122].copy()
    print(f"  R122 n={len(r122)}, veh={r122.vehicle.iloc[0]}, age={r122.rider_age.median()}, rat={sorted(r122.rider_rating.unique())}, is_p2m={r122.is_p2_merged.mean():.2f}")
    print("  R122 by w9:", r122.groupby("w9")["re"].agg(["size", "mean", "std"]).round(2).to_dict()["mean"])
    print("  R122 re/trav histogram:")
    rt122 = (r122["re"] / np.maximum(r122["trav"], 3.0)).to_numpy()
    h, e = np.histogram(rt122, bins=np.arange(-1.0, 1.01, 0.15))
    for hc, e0, e1 in zip(h, e[:-1], e[1:]):
        print(f"    [{e0:+5.2f}, {e1:+5.2f}): {hc:4d} " + "#" * (hc // 10))
    # Can LGBM separate fast vs slow inside R122?
    m122 = (df["rider_v5_id"] == 122).to_numpy()
    X122, r122_y, f122 = X.loc[m122].reset_index(drop=True), re[m122], folds[m122]
    pr122 = np.zeros(len(r122_y)); i122 = np.zeros(len(feat_cols))
    for f in range(N_FOLDS):
        mt, mv = f122 != f, f122 == f
        dtr = lgb.Dataset(X122.loc[mt], label=r122_y[mt]); dva = lgb.Dataset(X122.loc[mv], label=r122_y[mv], reference=dtr)
        gbm = lgb.train({"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25,
                         "feature_fraction": 0.7, "lambda_l2": 10.0, "verbose": -1, "seed": 42 + f},
                        dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        pr122[mv] = gbm.predict(X122.loc[mv], num_iteration=gbm.best_iteration)
        i122 += gbm.feature_importance("gain") / N_FOLDS
    print(f"  R122 base={np.sqrt(np.mean(r122_y**2)):.5f} -> +raw LGBM={np.sqrt(np.mean((r122_y-pr122)**2)):.5f} (top10={dict(pd.Series(i122, index=feat_cols).sort_values(ascending=False).head(10).round(0).items())})")


if __name__ == "__main__":
    main()
