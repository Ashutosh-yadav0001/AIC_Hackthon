"""URGENT: How did R38(w9=0) get 1/59 slow while R39(w9=0) got 38/77 slow (p=1e-9)?! + Check non-eve 2D map!"""
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from ..config import ARTIFACTS_DIR, TARGET_COL

with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
    tr, te, _ = pickle.load(f)
with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
    oc11, _ = pickle.load(f)
y = tr[TARGET_COL].to_numpy(float)
p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
tr = tr.copy()
tr["r10"], tr["r11"] = y - p10, y - p11
tr["trav"] = np.asarray(oc11["travel"], float)
tr["rat"] = tr["r10"] / np.maximum(tr["trav"], 1.0)
tr["w9"] = (tr["day_idx_int"] // 7) % 9

# 1. Inspect R38/R39 at w9=0 directly!
g0 = tr[(tr["rider_v5_id"].isin([38, 39])) & (tr["w9"] == 0)].copy()
print("=== 1. R38(w9=0) vs R39(w9=0) ALL COLUMNS COMPARISON ===")
for c in ["hour_float", "dow", "day_idx_int", "dist_clean_km", "trav", "items_count", "order_value",
          "rx_km", "ry_km", "dx_km", "dy_km", "r_rad_km", "d_rad_km", "cs_dt_prev", "cs_dt_next",
          "cs_dh_pd", "cs_dh_next", "rs_dt_prev", "rs_dh_pd", "cs_ord_in_day", "rest_cnt", "drop_cnt",
          "city_vol_pm30m", "q_rest_pm30m", "rider_rating", "restaurant_rating", "r10", "r11", "rat"]:
    if c in g0.columns:
        a = g0.loc[g0["rider_v5_id"] == 38, c].dropna().to_numpy(float)
        b = g0.loc[g0["rider_v5_id"] == 39, c].dropna().to_numpy(float)
        if len(a) > 5 and len(b) > 5 and np.std(a) + np.std(b) > 0:
            t, pv = stats.ttest_ind(a, b, equal_var=False)
            if pv < 0.05 or c in ("r10", "r11", "rat", "hour_float", "cs_dh_pd", "cs_dt_prev"):
                print(f"  {c:20s}: R38={a.mean():+8.2f}  R39={b.mean():+8.2f}  t={t:+6.2f} (p={pv:.2e})")

# Print counts of R38 vs R39 by exact hour_int and day_idx_int!
print("\nR38 vs R39 w9=0 by hour_int:")
print(pd.crosstab(g0["hour_int"], g0["rider_v5_id"]).T.to_string())
print("\nR38 vs R39 w9=0 `rat` distribution (fast=rat<-0.2, mid, slow=rat>+0.5):")
g0["cls"] = np.where(g0["rat"] < -0.2, "FAST", np.where(g0["rat"] > 0.5, "SLOW", "MID"))
print(pd.crosstab(g0["rider_v5_id"], g0["cls"]).to_string())
print("\nWAIT: CHECK R38(w9=0) vs R39(w9=0) `r10` MEAN BY `cls` & `trav` & `hour_int`!")
print(g0.groupby(["rider_v5_id", "cls"])[["r10", "trav", "dist_clean_km", "hour_float", "d_rad_km"]].agg(["count", "mean"]).round(2).to_string())

# 2. Check ALL 138 riders for `rider_v5_id` `r11` on `dist < 2 km` vs `lp_rz` AND `2D spatial map`!
print("\n=== 2. WAIT: IS `lp_rz` ACTUALLY `NON-EVE 2D ZONE` OR `TRUE RIDER-ZONE` OR `DEADHEAD`?! ===")
full = pd.concat([tr[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id"]], te[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id"]]], ignore_index=True)
n_r = int(full["rider_v5_id"].max()) + 1
rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
rz_c, _ = pd.factorize(rz_all)
cnt_z = np.zeros((n_r, int(rz_c.max()) + 1))
np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
tr["lp_rz"] = np.clip(np.log(prz / pz[None, :]), -3, 3)[tr["rider_v5_id"].to_numpy(), rz_c[:len(tr)]]
tr["rz_c"] = rz_c[:len(tr)]

# Residualize `r11` by `rz_c` mean AND by `rider_v5_id` mean!
r_adj = tr["r11"] - tr.groupby("rz_c")["r11"].transform("mean") - tr.groupby("rider_v5_id")["r11"].transform("mean")
print(f"  After removing rz_c mean & rider mean: corr(lp_rz, r_adj) = {stats.pearsonr(tr['lp_rz'], r_adj)[0]:+.4f} (p={stats.pearsonr(tr['lp_rz'], r_adj)[1]:.2e})")
m_d2 = tr["dist_clean_km"] < 2.0
print(f"  On dist < 2 km: corr(lp_rz, r_adj) = {stats.pearsonr(tr.loc[m_d2,'lp_rz'], r_adj[m_d2])[0]:+.4f} (p={stats.pearsonr(tr.loc[m_d2,'lp_rz'], r_adj[m_d2])[1]:.2e})")
# Check ALSO `lp_rz` vs `dist_clean_km` and `cs_dh_pd` and `cs_dt_prev`!
for c in ["dist_clean_km", "trav", "cs_dh_pd", "cs_dt_prev", "cs_dh_next", "cs_dt_next", "r_rad_km", "hour_float"]:
    m = np.isfinite(tr[c].to_numpy()) & (tr[c].to_numpy() >= 0)
    print(f"  corr(lp_rz, {c:14s}) = {stats.pearsonr(tr.loc[m,'lp_rz'], tr.loc[m,c])[0]:+.4f}")

# Check `r11` vs `r_adj` for `dist_clean_km` bins!
print("\n=== 3. `r11` MEAN BY `dist_clean_km` AND `lp_rz` QUINTILE (CHECK SHORT-DIST + lp_rz!) ===")
print(tr.groupby([pd.qcut(tr["dist_clean_km"], 4), pd.qcut(tr["lp_rz"], 4)], observed=False)["r11"].mean().unstack().round(3).to_string())

# Check `r11` by `2D (rx, ry)` ANOVA in NON-EVE vs ALL!
for nm, m in [("NON-EVE", tr.hour_float < 16.5), ("EVE", tr.hour_float >= 17.0), ("ALL", np.ones(len(tr), bool))]:
    g2 = tr[m].groupby("rz_c")["r11"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
    g2 = g2[g2["n"] >= 30]
    nt, kc = int(g2["n"].sum()), len(g2)
    msb = float(np.sum(g2["n"] * (g2["m"] - g2["m"].mean())**2) / (kc - 1)); msw = float(g2["ss"].sum() / (nt - kc))
    print(f"  rz_c 2D ANOVA {nm:8s}: K={kc:3d} F={msb/msw:.3f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})")

# WAIT: CHECK `corr(y - p11, cs_dh_pd)` ON `dist < 2` vs `dist > 4` AND CHECK `lp_rz` vs `rx_home_dist`!
tr["r_hx"] = tr["rider_v5_id"].map(tr.groupby("rider_v5_id")["rx_km"].mean())
tr["r_hy"] = tr["rider_v5_id"].map(tr.groupby("rider_v5_id")["ry_km"].mean())
tr["d_home"] = np.hypot(tr["rx_km"] - tr["r_hx"], tr["ry_km"] - tr["r_hy"])
print(f"\n  corr(d_home, r11) = {stats.pearsonr(tr['d_home'], tr['r11'])[0]:+.4f} (p={stats.pearsonr(tr['d_home'], tr['r11'])[1]:.2e})")
print(f"  corr(d_home, r11 | dist<2) = {stats.pearsonr(tr.loc[m_d2,'d_home'], tr.loc[m_d2,'r11'])[0]:+.4f} (p={stats.pearsonr(tr.loc[m_d2,'d_home'], tr.loc[m_d2,'r11'])[1]:.2e})")
print(f"  corr(lp_rz, d_home) = {stats.pearsonr(tr['lp_rz'], tr['d_home'])[0]:+.4f}")
