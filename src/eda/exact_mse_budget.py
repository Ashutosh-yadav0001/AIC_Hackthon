"""Exact 100% MSE budget of final_v11_ensemble (22.384 MSE) + Clean Top-25 Errors + R122 3-rider check!"""
import math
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
p = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
r = y - p
tr = tr.copy()
tr["y"], tr["p"], tr["r"], tr["r2"] = y, p, r, r ** 2
tr["trav"] = np.asarray(oc11["travel"], float)
tr["prep"] = np.asarray(oc11["prep_rest"], float)
tr["day_tot"] = np.asarray(oc11["day_tot"], float)
tr["d_eff"] = np.asarray(oc11["d_eff"], float)
tr["detour"] = np.asarray(oc11["detour"], float)
tot_sse = float(tr["r2"].sum())
n_tot = len(tr)

b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
tr["grp"] = np.where(tr["rider_v5_id"].isin(b_rids), "1_BIMODAL_8",
            np.where(tr["rider_v5_id"] == 122, "2_P2_R122_BIG",
            np.where(tr["partner"] == "P3_ISO", "3_P3_ISO_PURE",
            np.where((tr["partner"] == "P2_DMY") & (tr["is_p2_merged"] == 1), "4_P2_MRG_OTH",
            np.where(tr["partner"] == "P2_DMY", "5_P2_UNM_OTH", "6_P1_CLEAN")))))
print(f"=== 1. EXACT 100% MSE BUDGET (Total RMSE={math.sqrt(tot_sse/n_tot):.5f}, MSE={tot_sse/n_tot:.4f}) ===")
g = tr.groupby("grp").agg(n=("r2", "size"), sse=("r2", "sum"), rmse=("r2", lambda s: math.sqrt(s.mean())),
                          rel_std=("r", lambda s: 0.0), skew=("r", lambda s: stats.skew(s)), kurt=("r", lambda s: stats.kurtosis(s)))
g["pct_rows"] = 100.0 * g["n"] / n_tot
g["pct_mse"] = 100.0 * g["sse"] / tot_sse
g["mse_contrib"] = g["sse"] / n_tot
print(g[["n", "pct_rows", "rmse", "mse_contrib", "pct_mse", "skew", "kurt"]].round(3).to_string())

# Also print top 15 individual riders by `mse_contrib`!
print("\n=== 2. TOP 15 INDIVIDUAL RIDERS BY GLOBAL MSE CONTRIBUTION ===")
gr = tr.groupby(["rider_v5_id", "partner", "vehicle", "is_p2_merged"]).agg(n=("r2", "size"), sse=("r2", "sum"), rmse=("r2", lambda s: math.sqrt(s.mean())), skew=("r", lambda s: stats.skew(s)))
gr["mse_c"] = gr["sse"] / n_tot
gr["pct"] = 100.0 * gr["sse"] / tot_sse
print(gr.sort_values("sse", ascending=False).head(15).round(3).to_string())

# Print top 15 P2_MRG_OTH riders (excluding R122 & bimodal)!
print("\n=== 3. ALL MERGED P2_DMY RIDERS (CHECK FOR UNMIXED 2-3 RIDERS LIKE R122!) ===")
pm = tr[(tr["partner"] == "P2_DMY") & (tr["is_p2_merged"] == 1)].groupby("rider_v5_id").agg(
    n=("r2", "size"), veh=("vehicle", "first"), age=("rider_age", "median"), rmse=("r2", lambda s: math.sqrt(s.mean())),
    skew=("r", lambda s: stats.skew(s)), kurt=("r", lambda s: stats.kurtosis(s)), sse=("r2", "sum"),
    mean_csz=("chain_size", "mean"), std_rx=("rx_km", "std"), std_ry=("ry_km", "std"),
)
pm["pct_mse"] = 100.0 * pm["sse"] / tot_sse
print(pm.sort_values("sse", ascending=False).round(2).to_string())

# Check CLEAN P1/P2/P3 top 25 BIGGEST `|r|` errors — ARE THERE UNDISCOVERED INCIDENTS / RAIN / BRIDGES / RESTAURANTS?!
print("\n=== 4. TOP 20 BIGGEST ERRORS ON *CLEAN* ROWS (excl BIMODAL_8 & R122!) ===")
cl = tr[~tr["grp"].isin(["1_BIMODAL_8", "2_P2_R122_BIG"])].copy()
cl["abs_r"] = cl["r"].abs()
cols = ["id", "partner", "rider_v5_id", "vehicle", "rest_id", "drop_id", "day_idx_int", "hour_float", "dist_clean_km", "y", "p", "r", "day_tot", "detour"]
print(cl.sort_values("abs_r", ascending=False).head(20)[cols].round(2).to_string())

# Check excess kurtosis / outliers on CLEAN rows!
print(f"\nCLEAN rows (n={len(cl)}): RMSE={math.sqrt(cl['r2'].mean()):.5f} | >15m={(cl['abs_r']>15).sum()} | >20m={(cl['abs_r']>20).sum()} | >25m={(cl['abs_r']>25).sum()}")
print("Top 10 day_idx_int by mean(|r|) on CLEAN rows:", cl.groupby("day_idx_int").agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean")).sort_values("rmse", ascending=False).head(8).round(2).to_string())
print("Top 10 rest_id (n>=20) by RMSE on CLEAN rows:", cl.groupby("rest_id").agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean"), skew=("r", lambda s: stats.skew(s))).query("n>=20").sort_values("rmse", ascending=False).head(8).round(2).to_string())
print("Top 10 drop_id (n>=20) by RMSE on CLEAN rows:", cl.groupby("drop_id").agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean"), skew=("r", lambda s: stats.skew(s))).query("n>=20").sort_values("rmse", ascending=False).head(8).round(2).to_string())
print("By clean hour_int RMSE:", cl.groupby("hour_int")["r2"].apply(lambda s: round(math.sqrt(s.mean()), 2)).to_dict())
print("By clean `day_tot > 0.2` (rain!) vs clear:", cl.groupby(cl["day_tot"] > 0.2).agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean"), skew=("r", lambda s: stats.skew(s))).round(3).to_string())
print("By clean `detour > 0.2` vs 0:", cl.groupby(cl["detour"] > 0.2).agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean")).round(3).to_string())
print("By clean `is_weekend`:", cl.groupby("is_weekend").agg(n=("r2", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), mean_r=("r", "mean")).round(3).to_string())
# WAIT: CHECK `y - p` BY `day_tot` (rain!) AND `detour` AND `prep`!
print("\nCLEAN `r` MEAN BY `day_tot` QUINTILE:", cl.groupby(pd.qcut(cl["day_tot"], 6), observed=False).agg(n=("r", "size"), rmse=("r2", lambda s: math.sqrt(s.mean())), m=("r", "mean")).round(3).to_dict()["rmse"])
print("CLEAN `r` STD / `p` BY `p` DECILE:", cl.groupby(pd.qcut(cl["p"], 6), observed=False).agg(p_m=("p", "mean"), rmse=("r2", lambda s: math.sqrt(s.mean())), rel=("r", lambda s: 0.0), m=("r", "mean"), skew=("r", lambda s: stats.skew(s))).round(3).to_string())
# CHECK IF `y` ON `CLEAN` ROWS HAS *A SPECIFIC* `1%` RANDOM INCIDENT / DELAY SPIKE (`r > +15m`)!!
print("\nCLEAN `r` tail symmetry: r > +12m:", (cl["r"] > 12).sum(), "vs r < -12m:", (cl["r"] < -12).sum(), "| r > +18m:", (cl["r"] > 18).sum(), "vs r < -18m:", (cl["r"] < -18).sum())
