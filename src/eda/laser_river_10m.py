"""10-meter precision laser scan of Navapur's exact river boundary `x*(y)` + exact R122 2D map!

Uses ONLY `detour > 2.0 km` orders (where flipping `cross` shifts prediction by +10 to +60 min!)
to identify EVERY SINGLE misclassified river crossing (`|r| > 8m` near the river!) and check:
  1. Is `river_x(y)` a smooth analytic sine/Fourier curve (and our 25-knot piecewise-linear curve drifted 100-400m)?
  2. Are there sharp river bends / loops / extra branches / a 4th bridge / bridge-y drift?
  3. On `clean` rows, how MUCH MSE is sitting right on the `±0.5 km` river boundary?!
"""
import math
import pickle
import numpy as np
import pandas as pd
import torch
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
tr["sr"] = np.asarray(oc11["sr_river"], float)
tr["sd"] = np.asarray(oc11["sd_river"], float)
tr["trav"] = np.asarray(oc11["travel"], float)
ky = np.linspace(-15.0, 15.0, 25)
kx = st["knot_x"].numpy()
tr["x_riv_r"] = np.interp(tr["ry_km"].to_numpy(), ky, kx)
tr["x_riv_d"] = np.interp(tr["dy_km"].to_numpy(), ky, kx)

b_rids = [20, 71, 34, 91, 33, 118, 39, 90, 122]
cl = tr[~tr["rider_v5_id"].isin(b_rids)].copy()

# 1. Identify EVERY clean point (either restaurant OR drop) within 0.8 km of current river whose crossing error |r| > 8m!
print("=== 1. EXACT RIVER BOUNDARY MISCLASSIFICATIONS (|s| < 0.8 km AND |r| > 7m AND potential detour > 2 km!) ===")
by = st["by"].numpy()
bx = np.interp(by, ky, kx)
# Compute detour assuming crossing!
rx, ry, dx, dy = cl["rx_km"].to_numpy(), cl["ry_km"].to_numpy(), cl["dx_km"].to_numpy(), cl["dy_km"].to_numpy()
d_via = np.min(np.hypot(rx[:, None] - bx[None, :], ry[:, None] - by[None, :]) + np.hypot(dx[:, None] - bx[None, :], dy[:, None] - by[None, :]), axis=1)
cl["pot_det"] = np.maximum(0.0, d_via - cl["dist_clean_km"].to_numpy())
# Near point coordinate: whichever of (rx,ry) or (dx,dy) is closer to the river
near_r = cl["sr"].abs() <= cl["sd"].abs()
cl["nx"] = np.where(near_r, rx, dx)
cl["ny"] = np.where(near_r, ry, dy)
cl["ns"] = np.where(near_r, cl["sr"], cl["sd"])  # signed offset from current knot_x!
cl["is_flip"] = np.where(
    (cl["cross"] == 1) & (cl["r"] < -7.0) & (cl["detour"] > 1.5), -1,  # WRONGLY marked cross=1!
    np.where((cl["cross"] == 0) & (cl["r"] > 7.0) & (cl["pot_det"] > 1.5), +1, 0)  # WRONGLY marked cross=0!
)
flips = cl[(cl["is_flip"] != 0) & (cl["ns"].abs() < 1.2)].copy()
print(f"Total clean flipped-river suspects (|ns|<1.2km, |r|>7m, pot_det>1.5km): {len(flips)} (SSE={np.sum(flips['r']**2):.0f}, MSE_contrib={np.sum(flips['r']**2)/len(tr):.4f}!!)")
# Print ALL clean rows with |r| > 7m and pot_det > 1.5 km in 1-km y bands!
big = cl[(cl["ns"].abs() < 1.2) & (cl["pot_det"] > 1.5) & (cl["r"].abs() > 7.0)].copy()
print(f"  cross==1, r<-7m (n={(big['is_flip']==-1).sum()}) | cross==0, r>+7m (n={(big['is_flip']==1).sum()}) | consistent |r|>7m (n={(big['is_flip']==0).sum()})")
print("\nExact y-band river offset check (`dx_needed = nx - x_riv`, showing TRUE river lies to E(+) or W(-)):")
for y0 in np.arange(-15, 15, 1.0):
    sub = cl[(cl["ny"] >= y0) & (cl["ny"] < y0 + 1.0) & (cl["ns"].abs() < 0.8) & (cl["pot_det"] > 1.5)]
    if len(sub) < 10:
        continue
    # Points where we say cross=1 & r < -7 (means TRUE cross=0 -> near point is on SAME side as far point -> river moved PAST nx!)
    # If far point is West (s_far < 0), then true river must be EAST of nx (shift > ns)
    # If far point is East (s_far > 0), then true river must be WEST of nx (shift < ns)
    w_err = sub[(sub["is_flip"] == -1) & (np.where(near_r[sub.index], sub["sd"], sub["sr"]) < 0)]  # need river > nx (EAST)
    e_err = sub[(sub["is_flip"] == -1) & (np.where(near_r[sub.index], sub["sd"], sub["sr"]) > 0)]  # need river < nx (WEST)
    # Also cross=0 & r > +7 (TRUE cross=1 -> near point is on OPPOSITE side of far point!)
    fs = np.where(cl.loc[sub.index, "sr"].abs() <= cl.loc[sub.index, "sd"].abs(), sub["sd"], sub["sr"])
    # For cross=0, r>+7 & fs < 0 -> true river must be WEST of nx!
    e_err2 = sub[(sub["is_flip"] == 1) & (fs < 0)]
    w_err2 = sub[(sub["is_flip"] == 1) & (fs > 0)]
    n_east = len(w_err) + len(w_err2)
    n_west = len(e_err) + len(e_err2)
    cur_x = float(np.interp(y0 + 0.5, ky, kx))
    if n_east + n_west > 0 or sub["r"].std() > 4.8:
        print(f"  y=[{y0:+5.1f},{y0+1:+5.1f}) x_cur={cur_x:+5.2f} | n={len(sub):3d} rmse={math.sqrt((sub['r']**2).mean()):5.2f} | "
              f"NEED_EAST={n_east:2d} (ns_med={np.median(np.concatenate([w_err.ns, w_err2.ns])) if n_east else 0:+.2f}) | "
              f"NEED_WEST={n_west:2d} (ns_med={np.median(np.concatenate([e_err.ns, e_err2.ns])) if n_west else 0:+.2f})")

# 2. Check ALL clean rows with `|ns| < 0.8 km`, `pot_det > 1.5` for exact true `x_riv(y)` via grid scan inside every 0.5-km y band!
print("\n=== 2. FINE 0.5-km RIVER TRACE: DOES `x_riv(y)` DIFFER FROM 25-KNOT `kx` BY > 50-300m?! ===")
# Quick proxy: for each 1-km y band, shift river locally by dx in [-0.8..+0.8] and compute SSE on rows touching that band!
tot_saved = 0.0
for y0 in np.arange(-15.0, 15.0, 1.0):
    sub = cl[(cl["ny"] >= y0) & (cl["ny"] < y0 + 1.0) & (cl["ns"].abs() < 1.0) & (cl["pot_det"] > 1.0)]
    if len(sub) < 15:
        continue
    # Only approximate flip delta: switching cross=0->1 adds +det*4.5 (roughly p_det = pot_det*5)
    # Better: use actual observed residual sign!
    ns_s = sub["ns"].to_numpy()
    fs_s = np.where(sub["sr"].abs() <= sub["sd"].abs(), sub["sd"], sub["sr"]).to_numpy()
    c_cur = (ns_s * fs_s < 0).astype(float)
    r_s = sub["r"].to_numpy()
    # Rough extra travel min per crossing: approx `1.0 * (p_det_est)` = `4.8 * pot_det + 1.5`
    d_est = np.clip(5.2 * sub["pot_det"].to_numpy() + 1.5, 5.0, 45.0)
    best_dx, best_sse = 0.0, float(np.sum(r_s ** 2))
    base_sse = best_sse
    for dx0 in np.linspace(-0.8, 0.8, 33):
        c_new = ((ns_s - dx0) * fs_s < 0).astype(float)
        r_new = r_s - (c_new - c_cur) * d_est
        sse = float(np.sum(r_new ** 2))
        if sse < best_sse:
            best_sse, best_dx = sse, float(dx0)
    if base_sse - best_sse > 80.0:
        cur_x = float(np.interp(y0 + 0.5, ky, kx))
        tot_saved += (base_sse - best_sse)
        print(f"  y=[{y0:+5.1f},{y0+1:+5.1f}) x_cur={cur_x:+5.2f} -> x_new={cur_x+best_dx:+5.2f} (dx={best_dx:+.2f} km!) | n={len(sub):3d} dSSE={best_sse-base_sse:+.0f}")
print(f"Total approximate dSSE from local 1-km river shifts: {-tot_saved:+.0f} (MSE={-tot_saved/len(tr):+.4f})")

# 3. Also check R122 (`n=2,954`, `rmse=7.121`!) exact 2D (rx, ry) & (dx, dy) & `chain` clusters!
print("\n=== 3. R122 EXACT `y` & `r` BY `is_south_or_west` vs `rest_id`! ===")
r122 = tr[tr["rider_v5_id"] == 122].copy()
r122["rat"] = r122["r"] / np.maximum(r122["trav"], 3.0)
print("  R122 `r/trav` quantiles by `ry_km < -6` vs `[-6, 2]` vs `> 2`:")
for nm, m in [("ry<-6", r122.ry_km < -6), ("-6<=ry<=2", r122.ry_km.between(-6, 2)), ("ry>2", r122.ry_km > 2)]:
    s = r122[m]
    print(f"    {nm:12s} n={len(s):4d}: mean_r={s.r.mean():+.2f} rmse={math.sqrt((s.r**2).mean()):.2f} | rat q10/50/90={np.percentile(s.rat,[10,50,90]).round(2)}")
# Check R122 `r` vs `d_eff`!
print("  R122 `r` by `dist_clean_km` quartile:")
print(r122.groupby(pd.qcut(r122["dist_clean_km"], 5), observed=False).agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p10=("r", lambda s: np.percentile(s,10)), p50=("r", "median"), p90=("r", lambda s: np.percentile(s,90))).round(2).to_string())
# WAIT: CHECK `R122` `day_idx`, `d_eff`, `veh_log_pace` — IS `R122` A `BICYCLE` OR `MOTORCYCLE` RIDER DISGUISED AS `SCOOTER`, OR `TWO` `SCOOTER` RIDERS?!
print("  R122 `r` by `cross == 1` vs `0`:")
print(r122.groupby(r122["cross"] > 0.5).agg(n=("r", "size"), mean_r=("r", "mean"), rmse=("r", lambda s: math.sqrt((s**2).mean())), p10=("r", lambda s: np.percentile(s,10)), p90=("r", lambda s: np.percentile(s,90))).round(2).to_string())
