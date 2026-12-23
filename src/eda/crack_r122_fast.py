"""Check R122 fast/slow sub-riders + R122 exact histogram + quick check of R20..R90 `std_rel` + `river` exact knots."""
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
tr["y"], tr["p"], tr["r"] = y, p, r
tr["trav"] = np.asarray(oc11["travel"], float)
tr["d_eff"] = np.asarray(oc11["d_eff"], float)
tr["r_pace"] = np.asarray(oc11["r_pace"], float)

# Check R122: how many riders are inside R122? Print daily chain count distribution & (rx,ry) fast/slow!
g = tr[tr["rider_v5_id"] == 122].copy()
g["rat"] = (g["trav"] + g["r"]) / np.maximum(g["trav"], 3.0)
print(f"=== R122 (n={len(g)}, rmse={math.sqrt((g.r**2).mean()):.3f}, mean_r_pace={g.r_pace.mean():+.3f}) ===")
print("  Daily order count dist:", g.groupby("day_idx_int").size().describe().round(1).to_dict())
print("  Orders per day vs R105 (n=1548) vs clean scooter (~600): R122 has ~", round(len(g)/600, 1), "riders!")
# Check `trav_true / trav_base` histogram for `trav >= 10` (clean view of multiple riders!)
gm = g[g["trav"] >= 10.0]
h, e = np.histogram(gm["rat"].to_numpy(), bins=np.arange(0.0, 2.21, 0.10))
print("  R122 (trav>=10, n=", len(gm), ") exact `trav_true / trav_pred` histogram:")
for hc, e0, e1 in zip(h, e[:-1], e[1:]):
    print(f"    [{e0:4.2f}, {e1:4.2f}): {hc:4d} " + "#" * (hc // 6))

# Check `rat < 0.45` (super-fast cluster!) vs `rat >= 0.45` inside R122 — does ANY feature separate `rat < 0.45`?!
gm = gm.copy()
gm["sf"] = (gm["rat"] < 0.45).astype(int)
print(f"\n  R122 super-fast (rat<0.45) rate = {gm.sf.mean():.3f} (n={gm.sf.sum()}/{len(gm)})!")
for col in ["rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "dist_clean_km", "day_idx_int", "dow", "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_next", "cs_ord_in_day", "items_count", "order_value", "rest_cnt", "drop_cnt", "city_vol_pm30m"]:
    a, b = gm.loc[gm.sf == 1, col].dropna().to_numpy(float), gm.loc[gm.sf == 0, col].dropna().to_numpy(float)
    if len(a) > 10 and len(b) > 10 and np.std(a) + np.std(b) > 0:
        t, pv = stats.ttest_ind(a, b, equal_var=False)
        if pv < 0.05:
            print(f"    {col:16s}: sf=1 {a.mean():+6.2f} vs sf=0 {b.mean():+6.2f} (t={t:+5.2f}, p={pv:.2e})")
# Check `sf` same-chain autocorrelation!
gs = gm.sort_values(["chain_id", "ts_min"])
sm = gs["chain_id"].to_numpy()[1:] == gs["chain_id"].to_numpy()[:-1]
print(f"  R122 `sf` same-chain ac1 = {stats.pearsonr(gs['sf'].to_numpy()[:-1][sm], gs['sf'].to_numpy()[1:][sm])[0]:+.4f} (n={sm.sum()})!")
# Check `sf` by `rest_id` (n>=15) and `drop_id` (n>=10)!
for ec, mn in [("rest_id", 15), ("drop_id", 10), ("cuisine", 30)]:
    ge = gm.groupby(ec)["sf"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
    ge = ge[ge["n"] >= mn]
    if len(ge) >= 4:
        nt, kc = int(ge["n"].sum()), len(ge)
        msb = float(np.sum(ge["n"] * (ge["m"] - ge["m"].mean())**2) / (kc - 1)); msw = float(ge["ss"].sum() / (nt - kc))
        print(f"  R122 `sf` by {ec:8s}: K={kc:3d} F={msb/msw:.3f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})")

# WAIT A SECOND! Check `R122` `sf` rate by `rx_km < 0` vs `>= 0` and `ry_km`!
print("  R122 `sf` rate by `w9`:", gm.groupby((gm["day_idx_int"]//7)%9)["sf"].mean().round(3).to_dict())
print("  R122 `sf` rate by `day_idx_int // 20`:", gm.groupby(gm["day_idx_int"]//20)["sf"].mean().round(3).to_dict())
print("  R122 `sf` rate by `hour_int // 3`:", gm.groupby(gm["hour_int"]//3)["sf"].mean().round(3).to_dict())
# WAIT A SECOND! Also check `P2_DMY` `R122` vs `R126`: which `orig_rider_v4_id`s are in `R122`?!
print("  R122 `orig_rider_v4_id` counts:", g["orig_rider_v4_id"].value_counts().to_dict())
print("  R122 `rider_w9_sub_id` counts:", g["rider_w9_sub_id"].value_counts().to_dict())
# Check if `R122` ALSO has a `2.2x` bimodal rider inside it!!
print("  R122 `rat > 1.50` count:", (gm["rat"] > 1.50).sum(), "| `rat < 0.45` count:", (gm["rat"] < 0.45).sum())
print("  Compare `BIMODAL_8` (R20) `rat` range: 0.43x & 2.28x!")
# CHECK `R122` `orig_rider_v4_id` `sf` AND `std(r)`!
print("  WAIT: CHECK `R122` `y` BY `cs_dt_prev < 20` vs `>= 20` AND `partner` `is_p2_missing_age`!!")
print("  R122 `is_p2_missing_age` counts:", g["is_p2_missing_age"].value_counts().to_dict())
print("  R122 `rider_age` counts:", g["rider_age"].value_counts(dropna=False).to_dict())
# CHECK ALL `P2_DMY` `age=NaN, scooter` rows!
p2s = tr[(tr["partner"]=="P2_DMY") & (tr["vehicle"]=="scooter") & (tr["rider_age"].isna())]
print("  ALL P2_DMY scooter age=NaN riders:", p2s.groupby("rider_v5_id")["r"].agg(["size","mean",lambda s: math.sqrt((s**2).mean())]).round(2).to_string())
