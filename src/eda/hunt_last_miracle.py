"""10-second miracle hunt: (1) Exact MLE `s_hat` kernel on R122/P2m/R38/BIMODAL_8,
(2) `id`-sorted autocorr, (3) `Z` chi2 scan on BIMODAL_8 across day_idx, bridge, hour, cs_ord,
(4) `R20..R90` EXACT `P(Z=1)` vs `restaurant_id`, `drop_id`, `date`, `prev_order`, `city_vol`,
(5) `CLEAN` exact residual variance check vs `id`, `partner`, `bridge`, `day`, `hour`, `items`!"""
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

# 1. EXACT MLE `s_hat = sum(w * T_j * r_j) / (sum(w * T_j^2) + lam)` (fixes short-trip blowup!)
print("=== 1. EXACT MLE MULTIPLICATIVE KERNEL ON R122 / ALL P2m / R38-39 / BIMODAL_8 ===")
def eval_mle_st(rids, sig_t=90.0, sig_d=2.5, lam=400.0, causal_only=False, label=""):
    oof_adj = np.zeros(len(tr))
    m_grp = np.isin(rid, rids)
    for f in range(N_FOLDS):
        for rv in rids:
            mt = np.where((folds != f) & (rid == rv))[0]
            mv = np.where((folds == f) & (rid == rv))[0]
            if len(mv) == 0 or len(mt) == 0: continue
            r_mt, t_mt, d_mt, tr_mt = r[mt], ts[mt], day[mt], np.maximum(trav[mt], 1.0)
            rx_t, ry_t, dx_t, dy_t = rx[mt], ry[mt], dx[mt], dy[mt]
            for i in mv:
                sd = d_mt == day[i]
                if not sd.any(): continue
                dt = ts[i] - t_mt[sd]
                if causal_only:
                    ok = dt > 0.0
                    if not ok.any(): continue
                    dt, r_j, tr_j = dt[ok], r_mt[sd][ok], tr_mt[sd][ok]
                    d_p = np.hypot(rx[i] - dx_t[sd][ok], ry[i] - dy_t[sd][ok])
                    d_q = np.hypot(rx[i] - rx_t[sd][ok], ry[i] - ry_t[sd][ok])
                else:
                    r_j, tr_j = r_mt[sd], tr_mt[sd]
                    d_p = np.where(dt >= 0, np.hypot(rx[i] - dx_t[sd], ry[i] - dy_t[sd]),
                                            np.hypot(rx_t[sd] - dx[i], ry_t[sd] - dy[i]))
                    d_q = np.hypot(rx[i] - rx_t[sd], ry[i] - ry_t[sd])
                d_m = np.minimum(d_p, 1.1 * d_q)
                w = np.exp(-0.5 * (dt / sig_t) ** 2 - 0.5 * (d_m / sig_d) ** 2)
                num = float(np.sum(w * tr_j * r_j))
                den = float(np.sum(w * tr_j * tr_j)) + lam
                oof_adj[i] = np.clip(num / den, -0.75, 0.90) * max(trav[i], 1.0)
    b_rmse = math.sqrt(np.mean(r[m_grp] ** 2))
    n_rmse = math.sqrt(np.mean((r[m_grp] - oof_adj[m_grp]) ** 2))
    glob_d = math.sqrt(np.mean((r - oof_adj) ** 2)) - math.sqrt(np.mean(r ** 2))
    print(f"  {label:32s}: grp {b_rmse:.5f} -> {n_rmse:.5f} (d={n_rmse-b_rmse:+.5f}) | GLOBAL d={glob_d:+.5f}!")

for lam in (400, 1200, 3000):
    eval_mle_st([122], 90, 2.5, lam, False, f"R122 sym(90m,2.5km) lam={lam}")
eval_mle_st([122], 180, 3.0, 1200, False, "R122 sym(180m,3km) lam=1200")
eval_mle_st([122], 120, 2.5, 1200, True, "R122 causal(120m,2.5km) l=1200")
eval_mle_st([38, 39], 120, 2.5, 1500, False, "R38/39 sym lam=1500")
p2m_all = sorted(tr.loc[tr["is_p2_merged"] == 1, "rider_v5_id"].unique().tolist())
eval_mle_st(p2m_all, 90, 2.5, 2500, False, "ALL 10 P2m sym lam=2500")
b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
eval_mle_st(b_rids, 90, 2.5, 2500, False, "BIMODAL_8 sym lam=2500")

# 2. `id`-SORTED AUTOCORRELATION & `BIMODAL_8` LAGS 1..5!
print("\n=== 2. `id`-SORTED AUTOCORRELATION & `BIMODAL_8` `Z` DEEP CHI2 / LAGS SCAN ===")
ord_id = np.argsort(tr["id"].to_numpy())
r_id = r[ord_id]
print("  Global `id`-sorted lag 1..3:", [round(float(np.corrcoef(r_id[:-k], r_id[k:])[0, 1]), 4) for k in (1, 2, 3)])
bm = np.isin(rid, b_rids) & (trav >= 6.0)
Z = ((trav[bm] + r[bm]) / trav[bm] > 1.30).astype(float)
tr_b = tr.loc[bm].copy(); tr_b["Z"] = Z; tr_b["r"] = r[bm]; tr_b["trav"] = trav[bm]
# Check `Z` vs `day_idx_int`, `rider_v5_id * day`, `chain_size`, `cs_ord_in_day`, `hour_int`, `cross`, `is_weekend`, `city_day_vol_ratio`!
tr_b["cross"] = (np.asarray(oc11["cross"], float)[bm] > 0.5).astype(int)
tr_b["is_cod"] = (tr_b["payment"] == "cod").astype(int)
tr_b["rain_day"] = (np.asarray(oc11["day_tot"], float)[bm] > 0.15).astype(int)
tr_b["fest_day"] = (np.asarray(oc11["fest_add"], float)[bm] > 0.5).astype(int)
for col in ["chain_size", "cs_ord_in_day", "hour_int", "dow", "is_weekend", "cross", "is_cod", "rain_day", "fest_day", "rider_v5_id"]:
    ct = pd.crosstab(tr_b[col], tr_b["Z"])
    chi2, pv, _, _ = stats.chi2_contingency(ct)
    if pv < 0.10 or col in ("rider_v5_id", "rain_day", "fest_day", "cross", "is_cod", "chain_size"):
        print(f"  Z chi2({col:14s}): chi2={chi2:6.2f} p={pv:.2e}")
# Check `Z` by `rider` `lag 1..5`!
tr_bs = tr_b.sort_values(["rider_v5_id", "ts_min"])
for k in (1, 2, 3, 5):
    sm = tr_bs["rider_v5_id"].to_numpy()[k:] == tr_bs["rider_v5_id"].to_numpy()[:-k]
    print(f"  BIMODAL_8 Z same-rider lag-{k}: r={stats.pearsonr(tr_bs['Z'].to_numpy()[:-k][sm], tr_bs['Z'].to_numpy()[k:][sm])[0]:+.4f}")
# Check `Z` by `day_idx_int` ANOVA (is there a "slow day" for bimodal riders?!)
gd = tr_b.groupby("day_idx_int")["Z"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
gd = gd[gd["n"] >= 15]
nt, kc = int(gd["n"].sum()), len(gd)
msb = float(np.sum(gd["n"] * (gd["m"] - gd["m"].mean())**2) / (kc - 1)); msw = float(gd["ss"].sum() / (nt - kc))
print(f"  BIMODAL_8 Z by day_idx_int (n>=15): K={kc} F={msb/msw:.4f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})")
# Check `BIMODAL_8` `Z` by `drop_id` (n>=10) & `rest_id` (n>=10)!
for ec in ("rest_id", "drop_id"):
    ge = tr_b.groupby(ec)["Z"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
    ge = ge[ge["n"] >= 10]
    if len(ge) >= 5:
        nt, kc = int(ge["n"].sum()), len(ge)
        msb = float(np.sum(ge["n"] * (ge["m"] - ge["m"].mean())**2) / (kc - 1)); msw = float(ge["ss"].sum() / (nt - kc))
        print(f"  BIMODAL_8 Z by {ec:8s} (n>=10): K={kc} F={msb/msw:.4f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})")
# Check `BIMODAL_8` `Z` by `prev_order_id` neighbor on `y`?! No, check `raw` `Z` vs `id % m` for m in 2..10!
for m_k in (2, 3, 4, 5, 7, 9):
    ct = pd.crosstab(tr_b["id"] % m_k, tr_b["Z"])
    _, pv, _, _ = stats.chi2_contingency(ct)
    if pv < 0.05:
        print(f"  Z chi2(id % {m_k}): p={pv:.2e}!")
print("  Z by exact `rider_v5_id` rates:", tr_b.groupby("rider_v5_id")["Z"].agg(["size", "mean"]).round(3).to_dict()["mean"])

# 3. WAIT A SECOND!! CHECK `BIMODAL_8` `rx_km, ry_km` AND `r11` *MEAN* OF `Z=1` vs `Z=0` BY `day_idx_int % 2..9` AND `is_rain`!
print("\n  Z by `day_idx_int % 2`:", tr_b.groupby(tr_b["day_idx_int"] % 2)["Z"].mean().round(3).to_dict())
print("  Z by `day_idx_int % 3`:", tr_b.groupby(tr_b["day_idx_int"] % 3)["Z"].mean().round(3).to_dict())
print("  Z by `cs_ord_in_day == 0..5`:", tr_b.groupby(tr_b["cs_ord_in_day"].clip(0, 6))["Z"].mean().round(3).to_dict())
# Check if `R122` `day_tot` (rain!) interacts with `R122` `sf`!
r122 = tr[tr["rider_v5_id"] == 122].copy()
r122["r"] = r[tr["rider_v5_id"] == 122]; r122["trav"] = trav[tr["rider_v5_id"] == 122]
r122_m = r122[r122["trav"] >= 6.0].copy()
r122_m["sf"] = ((r122_m["trav"] + r122_m["r"]) / r122_m["trav"] < 0.48).astype(int)
print("\n=== 3. R122 `sf` BY `cs_ord_in_day` & `chain_size` & `day_idx_int` ===")
print("  R122 sf by `ry_km` 3-bin:", r122_m.groupby(pd.cut(r122_m["ry_km"], [-20, -3.5, 2.0, 20]), observed=False)["sf"].agg(["size", "mean"]).round(3).to_dict())
print("  R122 sf by `chain_size`:", r122_m.groupby(r122_m["chain_size"].clip(1, 10))["sf"].mean().round(3).to_dict())
print("  R122 sf by `is_p2_merged`:", r122_m.groupby("is_p2_merged")["sf"].mean().round(3).to_dict())
print("  R122 `chain` mean `ry_km` -> `sf` rate:")
r122_m["ch_ry"] = r122_m["chain_id"].map(tr[tr["rider_v5_id"]==122].groupby("chain_id")["ry_km"].mean())
print(r122_m.groupby(pd.qcut(r122_m["ch_ry"], 6), observed=False).agg(n=("sf","size"), sf=("sf","mean"), m_r=("r","mean"), rmse=("r", lambda s: math.sqrt((s**2).mean()))).round(3).to_string())
