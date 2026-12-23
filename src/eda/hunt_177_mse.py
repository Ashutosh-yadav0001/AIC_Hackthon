"""10-second championship hunt for the exact -1.77 MSE (4.65896 -> 4.46789):
  1. Spatio-temporal in-fold `r_j` KNN/GP rider-speed unmixing on R122 (+ all 10 merged P2_DMY + R38/R39!)
  2. Full-city continuous `±5..±120 min` temporal residual kernel (is there intra-day rain/surge waves v11 missed?!)
  3. Cross-partner `exact` duplicate check (just in case!)
  4. Exact `R20..R90` `ac` by `rx,ry` proximity & `dt` (in case `2` riders share `R20` with zero `rating` difference!)
  5. Exact `drop_id` / `rest_id` × `partner` & `hour` residual check!
"""
import math
import pickle
import numpy as np
import pandas as pd
from scipy import stats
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
ts = tr["ts_min"].to_numpy(float)
rx, ry, dx, dy = tr["rx_km"].to_numpy(float), tr["ry_km"].to_numpy(float), tr["dx_km"].to_numpy(float), tr["dy_km"].to_numpy(float)
rid = tr["rider_v5_id"].to_numpy()
day = tr["day_idx_int"].to_numpy()

# 1. SPATIO-TEMPORAL IN-FOLD `r_j / trav_j` KERNEL ON `R122`, ALL 10 MERGED P2, `R38/R39`, AND `BIMODAL_8`!
print("=== 1. STRICTLY IN-FOLD SPATIO-TEMPORAL `r_j` KERNEL (SEPARATES MERGED RIDERS?!) ===")
def eval_st_kernel(rids, sig_t=45.0, sig_d=2.5, causal_only=False, mult=True, label=""):
    oof_adj = np.zeros(len(tr))
    m_grp = np.isin(rid, rids)
    for f in range(N_FOLDS):
        for rv in rids:
            mt = np.where((folds != f) & (rid == rv))[0]
            mv = np.where((folds == f) & (rid == rv))[0]
            if len(mv) == 0 or len(mt) == 0: continue
            # Same-day vectorized kernel between val `i` and train `j`!
            # Use pickup->drop AND drop->pickup symmetric Markov distance!
            r_mt = r[mt]; t_mt = ts[mt]; d_mt = day[mt]
            tr_mt = np.maximum(trav[mt], 2.0)
            rx_t, ry_t, dx_t, dy_t = rx[mt], ry[mt], dx[mt], dy[mt]
            for i in mv:
                same_d = d_mt == day[i]
                if not same_d.any(): continue
                dt = ts[i] - t_mt[same_d]  # >0 means train order BEFORE val order (causal!)
                if causal_only:
                    ok = dt > 0.0
                    if not ok.any(): continue
                    dt = dt[ok]
                    r_j = r_mt[same_d][ok]; tr_j = tr_mt[same_d][ok]
                    d_p = np.hypot(rx[i] - dx_t[same_d][ok], ry[i] - dy_t[same_d][ok])
                    d_q = np.hypot(rx[i] - rx_t[same_d][ok], ry[i] - ry_t[same_d][ok])
                else:
                    r_j = r_mt[same_d]; tr_j = tr_mt[same_d]
                    d_p = np.where(dt >= 0, np.hypot(rx[i] - dx_t[same_d], ry[i] - dy_t[same_d]),
                                            np.hypot(rx_t[same_d] - dx[i], ry_t[same_d] - dy[i]))
                    d_q = np.hypot(rx[i] - rx_t[same_d], ry[i] - ry_t[same_d])
                d_m = np.minimum(d_p, 1.15 * d_q)
                w = np.exp(-0.5 * (dt / sig_t) ** 2 - 0.5 * (d_m / sig_d) ** 2)
                if w.sum() < 0.05: continue
                if mult:
                    # Shrink predicted speed ratio `s_hat - 1 = sum(w * r_j / tr_j) / (sum(w) + lam)`!
                    # Downweight huge ratios softly? No, exact MSE optimal shrinkage!
                    s_d = np.sum(w * (r_j / tr_j)) / (np.sum(w) + 2.0)
                    oof_adj[i] = float(np.clip(s_d, -0.8, 1.2) * max(trav[i], 2.0))
                else:
                    oof_adj[i] = float(np.sum(w * r_j) / (np.sum(w) + 2.5))
    b_rmse = math.sqrt(np.mean(r[m_grp] ** 2))
    n_rmse = math.sqrt(np.mean((r[m_grp] - oof_adj[m_grp]) ** 2))
    glob_d = math.sqrt(np.mean((r - oof_adj) ** 2)) - math.sqrt(np.mean(r ** 2))
    print(f"  {label:30s}: grp {b_rmse:.5f} -> {n_rmse:.5f} (grp d={n_rmse-b_rmse:+.5f}) | GLOBAL d={glob_d:+.5f}!")

eval_st_kernel([122], sig_t=60, sig_d=2.2, causal_only=False, mult=True,  label="R122 sym  (60m,2.2km) mult")
eval_st_kernel([122], sig_t=120, sig_d=2.2, causal_only=False, mult=True, label="R122 sym (120m,2.2km) mult")
eval_st_kernel([122], sig_t=90, sig_d=2.5, causal_only=True, mult=True,   label="R122 causal(90m,2.5km) mult")
eval_st_kernel([38, 39], sig_t=90, sig_d=2.5, causal_only=False, mult=True, label="R38/39 sym (90m,2.5km) mult")
p2m_all = sorted(tr.loc[tr["is_p2_merged"] == 1, "rider_v5_id"].unique().tolist())
eval_st_kernel(p2m_all, sig_t=60, sig_d=2.2, causal_only=False, mult=True, label="ALL 10 P2m sym mult")
b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
eval_st_kernel(b_rids, sig_t=60, sig_d=2.2, causal_only=False, mult=True, label="BIMODAL_8 sym mult")
# Also check `R20..R90` with `sig_t = 300m, sig_d = 1.5km` (in case 2 riders in R20 have different home-zones!)
eval_st_kernel(b_rids, sig_t=300, sig_d=1.5, causal_only=False, mult=True, label="BIMODAL_8 sym(300m,1.5km)")

# 2. FULL-CITY CONTINUOUS TEMPORAL WEATHER KERNEL (5m, 15m, 30m, 60m, 180m) IN-FOLD!
print("\n=== 2. FULL-CITY INTRA-DAY CONTINUOUS WEATHER / SURGE KERNEL (STRICTLY IN-FOLD!) ===")
ord_ts = np.argsort(ts)
ts_s, r_s, f_s = ts[ord_ts], r[ord_ts], folds[ord_ts]
for bw in (10.0, 25.0, 60.0, 180.0):
    pred_w = np.zeros(len(tr))
    for f in range(N_FOLDS):
        # Fast O(N) bidirectional EMA kernel over sorted timestamps using train rows only!
        w_tr = (f_s != f).astype(np.float64)
        yr = r_s * w_tr
        nf = np.zeros(len(tr)); df_ = np.zeros(len(tr))
        nb = np.zeros(len(tr)); db_ = np.zeros(len(tr))
        a = 0.0; b = 0.0
        for i in range(1, len(tr)):
            dec = math.exp(-(ts_s[i] - ts_s[i - 1]) / bw)
            a = a * dec + yr[i - 1]; b = b * dec + w_tr[i - 1]
            nf[i], df_[i] = a, b
        a = 0.0; b = 0.0
        for i in range(len(tr) - 2, -1, -1):
            dec = math.exp(-(ts_s[i + 1] - ts_s[i]) / bw)
            a = a * dec + yr[i + 1]; b = b * dec + w_tr[i + 1]
            nb[i], db_[i] = a, b
        mv = f_s == f
        pred_w[ord_ts[mv]] = (nf[mv] + nb[mv]) / (df_[mv] + db_[mv] + 8.0)
    print(f"  City EMA bw={bw:5.0f}m: corr(pred_w, r)={stats.pearsonr(pred_w, r)[0]:+.4f} | RMSE {math.sqrt(np.mean(r**2)):.5f} -> {math.sqrt(np.mean((r-pred_w)**2)):.5f}!")

# 3. Check `cross-partner` exact order duplicates / near-duplicates!
print("\n=== 3. NEAR-DUPLICATE CHECK (same rest_id, drop_id, |dt|<=10m) ===")
tr_d = tr[["id", "partner", "rest_id", "drop_id", "ts_min", "rider_v5_id"]].assign(r=r).sort_values(["rest_id", "drop_id", "ts_min"])
same_rd = (tr_d["rest_id"].to_numpy()[1:] == tr_d["rest_id"].to_numpy()[:-1]) & (tr_d["drop_id"].to_numpy()[1:] == tr_d["drop_id"].to_numpy()[:-1])
dt_rd = np.diff(tr_d["ts_min"].to_numpy())[same_rd]
m10 = dt_rd <= 10.0
print(f"  Same (rest, drop) within 10 min: n={m10.sum()} (corr={stats.pearsonr(tr_d['r'].to_numpy()[:-1][same_rd][m10], tr_d['r'].to_numpy()[1:][same_rd][m10])[0] if m10.sum()>10 else 0:+.4f})")

# 4. CHECK `rest_id` & `drop_id` BIAS IN `y - ens11` (`BIMODAL` EXCLUDED) + `order_value` NON-LINEAR!
cl = ~np.isin(rid, b_rids)
print("\n=== 4. NON-LINEAR `order_value`, `items_count`, `minute`, `rider_age`, `id` ON CLEAN ROWS ===")
for c in ["order_value", "items_count", "rider_age", "restaurant_rating", "rider_rating"]:
    v = tr.loc[cl, c].to_numpy(float)
    ok = np.isfinite(v)
    q = pd.DataFrame({"v": v[ok], "r": r[cl][ok]}).groupby(pd.qcut(v[ok], 6, duplicates="drop"), observed=False)["r"].mean().round(3).to_dict()
    print(f"  {c:18s}:", q)
