"""Inspect R38/R39 unsupervised split mechanism & 2D spatial r11 map vs lp_rz!"""
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from ..config import ARTIFACTS_DIR, TARGET_COL

with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
    tr, te, _ = pickle.load(f)
y = tr[TARGET_COL].to_numpy(float)
p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
tr = tr.copy()
tr["r10"] = y - p10
tr["r11"] = y - p11
tr["w9"] = (tr["day_idx_int"] // 7) % 9

print("=== 1. R38 vs R39 AT w9=0,8 (WHY DID UNSUPERVISED MARKOV SEPARATE -7.3 FROM +3.2?!) ===")
g = tr[(tr["rider_v5_id"].isin([38, 39])) & (tr["w9"].isin([0, 8]))]
print(g.groupby(["w9", "rider_v5_id"])[["rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "cs_dt_prev", "cs_dh_pd", "dist_clean_km", "r10", "r11"]].mean().round(2).to_string())
print("\nLook at `dist_clean_km` & `r11` on `R38 w9=0` vs `R39 w9=0`:")
g0 = g[g["w9"] == 0].sort_values(["rider_v5_id", "day_idx_int", "ts_min"])
for rid in [38, 39]:
    sr = g0[g0["rider_v5_id"] == rid]
    print(f"  R{rid} w9=0: r11 mean={sr['r11'].mean():+.2f} std={sr['r11'].std():.2f} | median={sr['r11'].median():+.2f} | %<-5={(sr['r11']<-5).mean():.2f} | %>+5={(sr['r11']>5).mean():.2f} | true_prob={sr['true_rider_prob'].median():.2f}")

# Check ALL rows of `(P1_YMD, moto, 22, 4.0)` at `w9=0`: what is `R38`/`R39` `r10` vs `rx_km, ry_km` AND `day`?
print("\nWait — check `rider_v5_id=38` vs `39` in `r11` using `trav_10` to check FAST vs SLOW:")
with open(ARTIFACTS_DIR / "comps_v10_physics.pkl", "rb") as f:
    oc10, _ = pickle.load(f)
g0["t10"] = np.asarray(oc10["travel"], float)[g0.index]
g0["rat"] = g0["r10"] / np.maximum(g0["t10"], 1.0)
for rid in [38, 39]:
    sr = g0[g0["rider_v5_id"] == rid]
    print(f"  R{rid} w9=0: rat<-0.2={(sr['rat']<-0.2).mean():.2f}, rat>+0.5={(sr['rat']>0.5).mean():.2f} | mean(r10|rat<-0.2)={sr.loc[sr['rat']<-0.2,'r10'].mean():+.1f}")
print("\nOH! Check `R38` vs `R39` on ALL `w9=0..8`:")
for w in range(9):
    s38 = tr[(tr.rider_v5_id==38)&(tr.w9==w)]
    s39 = tr[(tr.rider_v5_id==39)&(tr.w9==w)]
    print(f"  w9={w}: R38(n={len(s38):2d}, m={s38.r10.mean():+5.1f}, s={s38.r10.std():4.1f}, rx={s38.rx_km.mean():+4.1f}) | R39(n={len(s39):2d}, m={s39.r10.mean():+5.1f}, s={s39.r10.std():4.1f}, rx={s39.rx_km.mean():+4.1f})")

print("\n=== 2. 2D SPATIAL `r11` MAP (non-eve <16.5h vs eve 17..22.5h) ===")
for nm, m in [("NON-EVE", tr.hour_float < 16.5), ("EVE", (tr.hour_float >= 17) & (tr.hour_float <= 22.5))]:
    gg = tr[m].assign(gx=lambda d: np.round(d.rx_km / 2) * 2, gy=lambda d: np.round(d.ry_km / 2) * 2).groupby(["gx", "gy"])["r11"].agg(["size", "mean"])
    gg = gg[gg["size"] >= 200]
    print(nm, "K=", len(gg), "std(mean)=", round(float(gg["mean"].std()), 3),
          "top4=", gg.sort_values("mean", ascending=False).head(4).round(2)["mean"].to_dict(),
          "bot4=", gg.sort_values("mean").head(4).round(2)["mean"].to_dict())

print("\n=== 3. CHECK `lp_rz` ON `NON-EVE` vs `EVE`, `rx_km`/`ry_km` CONTROLLED, AND BY `rest_cnt` / `drop_cnt` ===")
full = pd.concat([tr[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int"]], te[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int"]]], ignore_index=True)
n_r = int(full["rider_v5_id"].max()) + 1
rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
rz_c, _ = pd.factorize(rz_all)
cnt_z = np.zeros((n_r, int(rz_c.max()) + 1))
np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
lp_rz = np.clip(np.log(prz / pz[None, :]), -3, 3)[tr["rider_v5_id"].to_numpy(), rz_c[:len(tr)]]
tr["lp_rz"] = lp_rz
for nm, m in [("ALL", np.ones(len(tr), bool)), ("NON-EVE", tr.hour_float < 16.5), ("EVE", tr.hour_float >= 17.0),
              ("dist<2", tr.dist_clean_km < 2), ("dist>4.5", tr.dist_clean_km > 4.5),
              ("CLEAN riders", ~tr.rider_v5_id.isin([20,71,34,91,33,118,39,90]))]:
    c, pv = stats.pearsonr(tr.loc[m, "lp_rz"], tr.loc[m, "r11"])
    c2, pv2 = stats.pearsonr(tr.loc[m, "lp_rz"] * tr.loc[m, "dist_clean_km"], tr.loc[m, "r11"])
    print(f"  {nm:14s}: corr(lp_rz, r11)={c:+.4f} (p={pv:.1e}) | corr(lp_rz*d, r11)={c2:+.4f} (p={pv2:.1e})")
# Check lp_rz per rider correlation sign count!
neg_c = pos_c = 0
for rid, gr in tr.groupby("rider_v5_id"):
    if len(gr) >= 100 and gr["lp_rz"].std() > 0.05:
        c = stats.pearsonr(gr["lp_rz"], gr["r11"])[0]
        if c > 0: pos_c += 1
        else: neg_c += 1
print(f"  Riders with corr(lp_rz, r11) > 0: {pos_c} vs < 0: {neg_c}!!")
print("  lp_rz decile mean(r11):", tr.groupby(pd.qcut(tr["lp_rz"], 10), observed=False)["r11"].mean().round(3).to_dict())
