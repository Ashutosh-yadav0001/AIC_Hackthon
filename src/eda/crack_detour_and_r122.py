"""URGENT 3-SECOND CHECK: (1) detour>0.2 (-58.9m, -52.4m, -35.2m, -30.9m!), (2) R122 3-rider unmixing, (3) day_idx=22/49/2!"""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats
from ..config import ARTIFACTS_DIR, TARGET_COL

with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
    tr, te, _ = pickle.load(f)
with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
    oc11, _ = pickle.load(f)
st = torch.load(ARTIFACTS_DIR / "state_f0_v11_physics.pt", map_location="cpu", weights_only=True)
y = tr[TARGET_COL].to_numpy(float)
p = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
r = y - p
tr = tr.copy()
tr["y"], tr["p"], tr["r"] = y, p, r
tr["detour"] = np.asarray(oc11["detour"], float)
tr["cross"] = np.asarray(oc11["cross"], float)
tr["d_eff"] = np.asarray(oc11["d_eff"], float)
tr["trav"] = np.asarray(oc11["travel"], float)
tr["sr"] = np.asarray(oc11["sr_river"], float)
tr["sd"] = np.asarray(oc11["sd_river"], float)
tr["day_tot"] = np.asarray(oc11["day_tot"], float)
tr["w9"] = (tr["day_idx_int"] // 7) % 9

# 1. INSPECT `detour > 0.2` WORST 25 CLEAN ERRORS (excl BIMODAL_8 & R122)!
b_rids = [20, 71, 34, 91, 33, 118, 39, 90, 122]
cl = tr[~tr["rider_v5_id"].isin(b_rids)].copy()
print("=== 1. TOP 20 `detour > 0.2` ERRORS (CHECK COORDINATES, RIVER SIDE sr/sd, BRIDGE y!) ===")
print("  Learned bridge y (km):", np.round(st["by"].numpy(), 2))
print("  Learned river knots (ky -> kx):", list(zip(np.linspace(-15, 15, 25).round(2), st["knot_x"].numpy().round(2))))
dc = cl[cl["detour"] > 0.2].copy()
print(dc.assign(ar=dc["r"].abs()).sort_values("ar", ascending=False).head(20)[
    ["id", "rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "sr", "sd", "dist_clean_km", "detour", "hour_float", "day_idx_int", "y", "p", "r"]
].round(2).to_string())

# Check `cross == 1` vs `cross == 0` mean `r` and `rmse` across `mid_y = (ry+dy)/2` AND `|sr|` AND `|sd|`!
print("\n=== 1b. CLEAN `r` BY `cross` AND `mid_y` (CHECK FOR MISSING 4TH BRIDGE OR WRONG RIVER CURVE!) ===")
cl["mid_y"] = 0.5 * (cl["ry_km"] + cl["dy_km"])
cl["min_s"] = np.minimum(cl["sr"].abs(), cl["sd"].abs())
for nm, m in [("cross==0, min_s>0.5", (cl["cross"] == 0) & (cl["min_s"] > 0.5)),
              ("cross==0, min_s<=0.5", (cl["cross"] == 0) & (cl["min_s"] <= 0.5)),
              ("cross==1, min_s<=0.5", (cl["cross"] == 1) & (cl["min_s"] <= 0.5)),
              ("cross==1, min_s>0.5", (cl["cross"] == 1) & (cl["min_s"] > 0.5))]:
    s = cl[m]
    print(f"  {nm:24s} n={len(s):5d}: mean_r={s['r'].mean():+.3f} rmse={math.sqrt((s['r']**2).mean()):.4f} | %>+12={(s['r']>12).mean():.4f} %<-12={(s['r']<-12).mean():.4f}")

print("\n  `cross == 1` by `mid_y` 2-km bins:")
c1 = cl[cl["cross"] == 1].copy()
c1["my_b"] = np.round(c1["mid_y"] / 2.0) * 2.0
print(c1.groupby("my_b").agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_big_neg=("r", lambda s: (s < -10).mean()), p_big_pos=("r", lambda s: (s > 10).mean())).round(3).to_string())

print("\n  `cross == 0` near river (`min_s < 1.0`) by `mid_y` 2-km bins:")
c0 = cl[(cl["cross"] == 0) & (cl["min_s"] < 1.0)].copy()
c0["my_b"] = np.round(c0["mid_y"] / 2.0) * 2.0
print(c0.groupby("my_b").agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_big_pos=("r", lambda s: (s > 10).mean())).round(3).to_string())

# 2. INSPECT `cross == 1` `r` BY `|y - 28|`, `detour`, `day_tot` (rain!), `hour`!
print("\n=== 1c. `cross == 1` RMSE BY `detour` QUINTILE (WHY 5.198 vs 3.632?!) ===")
print(c1.groupby(pd.qcut(c1["detour"], 6), observed=False).agg(n=("r", "size"), p_m=("p", "mean"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_neg15=("r", lambda s: (s<-15).mean()), p_pos15=("r", lambda s: (s>15).mean())).round(3).to_string())

# Check `cross == 0` with `p` matched to `cross == 1`!
print("  Matched `p in [50, 70]`: cross==0 rmse=", round(math.sqrt((cl.loc[(cl.cross==0)&(cl.p.between(50,70)), "r"]**2).mean()), 3),
      "vs cross==1 rmse=", round(math.sqrt((cl.loc[(cl.cross==1)&(cl.p.between(50,70)), "r"]**2).mean()), 3))

# 3. `R122` (`n=2,954`, `rmse=7.121`, `skew=-1.330`!!) — FIND THE HIDDEN FAST/SLOW RIDERS!
print("\n=== 2. R122 (`P2_DMY, scooter, age=NaN, vrat=4.5, n=2954, rmse=7.121, skew=-1.330`) ===")
r122 = tr[tr["rider_v5_id"] == 122].copy()
r122["rat"] = r122["r"] / np.maximum(r122["trav"], 3.0)
print("  By `ry_km` 2-km bin:")
print(r122.groupby(np.round(r122["ry_km"] / 2) * 2).agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_fast=("rat", lambda s: (s<-0.35).mean()), p_slow=("rat", lambda s: (s>0.35).mean())).round(3).to_string())
print("  By `rx_km` 2-km bin:")
print(r122.groupby(np.round(r122["rx_km"] / 2) * 2).agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_fast=("rat", lambda s: (s<-0.35).mean()), p_slow=("rat", lambda s: (s>0.35).mean())).round(3).to_string())
print("  By `hour_int` (grouping 2h bins):")
print(r122.groupby((r122["hour_int"] // 2) * 2).agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p_fast=("rat", lambda s: (s<-0.35).mean())).round(3).to_string())
# Check R122 chain-level autocorrelation of `r` and `rat`!!
gc = r122.groupby("chain_id").agg(n=("r", "size"), m_rat=("rat", "mean"), m_r=("r", "mean"), ss=("r", lambda s: np.sum((s - s.mean())**2)))
gc = gc[gc["n"] >= 3]
nt, kc = int(gc["n"].sum()), len(gc)
msb = float(np.sum(gc["n"] * (gc["m_r"] - gc["m_r"].mean())**2) / (kc - 1)); msw = float(gc["ss"].sum() / (nt - kc))
print(f"  R122 `chain_id` ANOVA (n>=3): K={kc} F={msb/msw:.4f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})!")
# Same-chain consecutive correlation inside R122!
rs = r122.sort_values(["chain_id", "ts_min"])
sm = rs["chain_id"].to_numpy()[1:] == rs["chain_id"].to_numpy()[:-1]
print(f"  R122 same-chain consecutive corr(rat_t, rat_t-1) = {stats.pearsonr(rs['rat'].to_numpy()[:-1][sm], rs['rat'].to_numpy()[1:][sm])[0]:+.4f} (p={stats.pearsonr(rs['rat'].to_numpy()[:-1][sm], rs['rat'].to_numpy()[1:][sm])[1]:.2e})!!")
print(f"  R122 same-chain consecutive corr(r_t, r_t-1)     = {stats.pearsonr(rs['r'].to_numpy()[:-1][sm], rs['r'].to_numpy()[1:][sm])[0]:+.4f} (p={stats.pearsonr(rs['r'].to_numpy()[:-1][sm], rs['r'].to_numpy()[1:][sm])[1]:.2e})!!")
# Check if `R122` has `y_prev` / `r_prev` signal across `all` 10 merged P2 groups!
print("\n=== 3. SAME-CHAIN CONSECUTIVE `corr(rat_t, rat_t-1)` ACROSS ALL 10 MERGED P2 GROUPS ===")
for rid in [122, 101, 105, 133, 113, 126, 114, 109, 129, 107]:
    gg = tr[tr["rider_v5_id"] == rid].copy()
    gg["rat"] = gg["r"] / np.maximum(gg["trav"], 3.0)
    gg = gg.sort_values(["chain_id", "ts_min"])
    sm = gg["chain_id"].to_numpy()[1:] == gg["chain_id"].to_numpy()[:-1]
    if sm.sum() > 50:
        c, pv = stats.pearsonr(gg["rat"].to_numpy()[:-1][sm], gg["rat"].to_numpy()[1:][sm])
        print(f"  R{rid:3d} (n={len(gg):4d}, chains={gg.chain_id.nunique():3d}, rmse={math.sqrt((gg.r**2).mean()):.3f}): same-chain corr(rat)={c:+.4f} (p={pv:.2e})")
