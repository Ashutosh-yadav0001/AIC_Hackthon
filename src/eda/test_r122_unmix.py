"""Fast 5-fold CV test: HOW MUCH of R122 (n=2954, RMSE=7.121, 8.65% of ALL MSE!) is predictable from X?"""
import math
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL

with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
    tr, te, _ = pickle.load(f)
with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
    oc11, _ = pickle.load(f)
y = tr[TARGET_COL].to_numpy(float)
p = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
r = y - p
folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
trav = np.asarray(oc11["travel"], float)

# Build 100% unsupervised chain-level spatial/temporal summary from train+test!
full = pd.concat([tr[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "rest_id", "drop_id", "day_idx_int", "cs_dt_prev", "cs_dh_pd", "dist_clean_km"]],
                  te[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "rest_id", "drop_id", "day_idx_int", "cs_dt_prev", "cs_dh_pd", "dist_clean_km"]]], ignore_index=True)
full_r122 = full[full["rider_v5_id"] == 122].copy()
ch_agg = full_r122.groupby("chain_id").agg(
    ch_n=("id", "size"), ch_rx=("rx_km", "mean"), ch_ry=("ry_km", "mean"),
    ch_dx=("dx_km", "mean"), ch_dy=("dy_km", "mean"), ch_hf=("hour_float", "mean"),
    ch_hf_min=("hour_float", "min"), ch_hf_max=("hour_float", "max"),
    ch_d_m=("dist_clean_km", "mean"), ch_dh_m=("cs_dh_pd", lambda s: np.median(s[s >= 0]) if (s >= 0).any() else -1.0),
)
# Also compute exact UNSUPERVISED P(sf_rest) via leave-one-out in-fold rest_id & drop_id encoding!
m122 = (tr["rider_v5_id"] == 122).to_numpy()
df = tr.loc[m122].copy().reset_index(drop=True)
df["r"] = r[m122]; df["trav"] = trav[m122]; df["f"] = folds[m122]
df["w9"] = (df["day_idx_int"] // 7) % 9
df = df.merge(ch_agg, on="chain_id", how="left")
df["rat"] = (df["trav"] + df["r"]) / np.maximum(df["trav"], 3.0)
print(f"R122 base RMSE = {math.sqrt(np.mean(df.r**2)):.5f} (n={len(df)})")

# 1. Check `sf` (rat < 0.45) 5-fold CV AUC using (rx, ry, dx, dy, ch_*, w9, hour, in-fold rest/drop TE)!
feats = ["rx_km", "ry_km", "dx_km", "dy_km", "ch_n", "ch_rx", "ch_ry", "ch_dx", "ch_dy", "ch_hf", "ch_hf_min", "ch_hf_max", "ch_d_m", "ch_dh_m", "hour_float", "w9", "dist_clean_km", "trav", "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_next", "cs_ord_in_day", "rest_te", "drop_te", "ch_rest_te"]
# Compute strictly in-fold LOO target-encoded `sf_rate(rest_id)`, `sf_rate(drop_id)`, and `mean_rat(rest_id)`!
sf_all = ((df["trav"] >= 6.0) & (df["rat"] < 0.48)).astype(float).to_numpy()
oof_p = np.zeros(len(df)); oof_d = np.zeros(len(df))
for f in range(N_FOLDS):
    mt, mv = df["f"].to_numpy() != f, df["f"].to_numpy() == f
    # In-fold rest/drop sf & rat encodings (strictly inside mt, smoothed!)
    g_rest = df.loc[mt].assign(sf=sf_all[mt], rt=df.loc[mt, "rat"]).groupby("rest_id").agg(n=("sf", "size"), s=("sf", "sum"), sr=("rt", "sum"))
    pr0 = sf_all[mt].mean(); rt0 = float(df.loc[mt, "rat"].mean())
    rest_lut = (g_rest["s"] + 8.0 * pr0) / (g_rest["n"] + 8.0)
    rest_rt_lut = (g_rest["sr"] + 8.0 * rt0) / (g_rest["n"] + 8.0)
    g_drop = df.loc[mt].assign(sf=sf_all[mt]).groupby("drop_id").agg(n=("sf", "size"), s=("sf", "sum"))
    drop_lut = (g_drop["s"] + 8.0 * pr0) / (g_drop["n"] + 8.0)
    # Build X with LOO for train!
    def mk(sub_df, is_tr=False):
        out = sub_df.copy()
        r_m = out["rest_id"].map(rest_lut).fillna(pr0).to_numpy()
        d_m = out["drop_id"].map(drop_lut).fillna(pr0).to_numpy()
        rr_m = out["rest_id"].map(rest_rt_lut).fillna(rt0).to_numpy()
        if is_tr:
            rn = out["rest_id"].map(g_rest["n"]).fillna(0).to_numpy()
            dn = out["drop_id"].map(g_drop["n"]).fillna(0).to_numpy()
            r_m = ((r_m * (rn + 8.0)) - sf_all[mt]) / np.maximum(1.0, rn + 7.0)
            d_m = ((d_m * (dn + 8.0)) - sf_all[mt]) / np.maximum(1.0, dn + 7.0)
            rr_m = ((rr_m * (rn + 8.0)) - sub_df["rat"].to_numpy()) / np.maximum(1.0, rn + 7.0)
        out["rest_te"] = r_m; out["drop_te"] = d_m; out["rest_rt_te"] = rr_m
        # Average `rest_te` across orders in the SAME chain (100% label-free w.r.t. val row? Only map rest_lut!)
        ch_rte = out.groupby("chain_id")["rest_te"].transform("mean")
        out["ch_rest_te"] = ch_rte
        return out[feats + ["rest_rt_te"]]
    Xtr_f = mk(df.loc[mt], is_tr=True)
    Xva_f = mk(df.loc[mv], is_tr=False)
    # Predict `sf` probability!
    gbm = lgb.train({"objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25,
                     "feature_fraction": 0.7, "lambda_l2": 10.0, "verbose": -1, "seed": 42 + f},
                    lgb.Dataset(Xtr_f, label=sf_all[mt]), num_boost_round=300,
                    valid_sets=[lgb.Dataset(Xva_f, label=sf_all[mv])], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_p[mv] = gbm.predict(Xva_f, num_iteration=gbm.best_iteration)
    # Also directly predict `r` (scaled by trav!) -> exact `delta_r`!
    gbm2 = lgb.train({"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 25,
                      "feature_fraction": 0.7, "lambda_l2": 15.0, "verbose": -1, "seed": 42 + f},
                     lgb.Dataset(Xtr_f, label=df.loc[mt, "r"].to_numpy()), num_boost_round=400,
                     valid_sets=[lgb.Dataset(Xva_f, label=df.loc[mv, "r"].to_numpy())], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_d[mv] = gbm2.predict(Xva_f, num_iteration=gbm2.best_iteration)

ev = df["trav"].to_numpy() >= 6.0
print(f"  R122 `sf` 5-fold AUC = {roc_auc_score(sf_all[ev], oof_p[ev]):.4f}!!")
new_r = df["r"].to_numpy() - oof_d
print(f"  R122 RMSE: {math.sqrt(np.mean(df.r**2)):.5f} -> {math.sqrt(np.mean(new_r**2)):.5f} (R122 delta={math.sqrt(np.mean(new_r**2))-math.sqrt(np.mean(df.r**2)):+.5f}!!)")
glob_mse_save = (np.sum(df.r**2) - np.sum(new_r**2)) / len(tr)
print(f"  GLOBAL 77,382-row RMSE impact = {math.sqrt(22.3843 - glob_mse_save) - 4.73120:+.5f}!! (saved MSE={glob_mse_save:.4f})")

# Print `R122` exact top `rest_id`s where `sf` lives! (Maybe a specific cluster of restaurants!)
print("\n  Top 10 R122 rest_id by `sf` rate (n>=12, trav>=6):")
ge = df[ev].assign(sf=sf_all[ev]).groupby("rest_id").agg(n=("sf","size"), sf=("sf","mean"), rx=("rx_km","mean"), ry=("ry_km","mean"), m_r=("r","mean"))
print(ge[ge.n >= 12].sort_values("sf", ascending=False).head(10).round(2).to_string())
print("  Bottom 6 R122 rest_id by `sf` rate:")
print(ge[ge.n >= 12].sort_values("sf", ascending=True).head(6).round(2).to_string())
