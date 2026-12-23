"""Exact 10-meter river curve discovery & exact MSE savings calculation + R122 2D check!"""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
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
by = st["by"].numpy()
bx = np.interp(by, ky, kx)

b_rids = [20, 71, 34, 91, 33, 118, 39, 90, 122]
cl = tr[~tr["rider_v5_id"].isin(b_rids)].copy()
rx, ry, dx, dy = cl["rx_km"].to_numpy(), cl["ry_km"].to_numpy(), cl["dx_km"].to_numpy(), cl["dy_km"].to_numpy()
d_via = np.min(np.hypot(rx[:, None] - bx[None, :], ry[:, None] - by[None, :]) + np.hypot(dx[:, None] - bx[None, :], dy[:, None] - by[None, :]), axis=1)
cl["pot_det"] = np.maximum(0.0, d_via - cl["dist_clean_km"].to_numpy())
near_r = (cl["sr"].abs() <= cl["sd"].abs()).to_numpy()
cl["nx"] = np.where(near_r, rx, dx)
cl["ny"] = np.where(near_r, ry, dy)
cl["ns"] = np.where(near_r, cl["sr"].to_numpy(), cl["sd"].to_numpy())
cl["fs"] = np.where(near_r, cl["sd"].to_numpy(), cl["sr"].to_numpy())

# 1. Print exact coordinates of our 629 flipped suspects & fit 0.5-km piecewise river!
print("=== 1. EXACT 0.5-km RIVER SHIFT SCAN (dx in [-1.0, +1.0] km) ===")
pts_y, pts_x = [], []
tot_saved = 0.0
for y0 in np.arange(-15.0, 15.0, 0.5):
    sub = cl[(cl["ny"] >= y0) & (cl["ny"] < y0 + 0.5) & (cl["ns"].abs() < 1.2) & (cl["pot_det"] > 0.8)]
    if len(sub) < 8:
        continue
    ns_s, fs_s = sub["ns"].to_numpy(), sub["fs"].to_numpy()
    c_cur = (ns_s * fs_s < 0).astype(float)
    r_s = sub["r"].to_numpy()
    # Better penalty estimate using ratio of travel/d_eff ≈ 5.5 + 1.5!
    d_est = np.clip(5.2 * sub["pot_det"].to_numpy() + 2.0, 4.0, 55.0)
    # Use sign & magnitude of r_s directly: flipping cross adds +d_est (if 0->1) or -d_est (if 1->0)
    base_sse = float(np.sum(r_s ** 2))
    best_dx, best_sse = 0.0, base_sse
    for dx0 in np.linspace(-1.0, 1.0, 81):
        c_new = ((ns_s - dx0) * fs_s < 0).astype(float)
        r_new = r_s - (c_new - c_cur) * d_est
        sse = float(np.sum(r_new ** 2))
        if sse < best_sse:
            best_sse, best_dx = sse, float(dx0)
    cur_x = float(np.interp(y0 + 0.25, ky, kx))
    if base_sse - best_sse > 100.0:
        tot_saved += (base_sse - best_sse)
        pts_y.append(y0 + 0.25); pts_x.append(cur_x + best_dx)
        print(f"  y={y0+0.25:+6.2f} | x_cur={cur_x:+6.3f} -> x_new={cur_x+best_dx:+6.3f} (dx={best_dx:+.3f} km!) | n={len(sub):3d} dSSE={best_sse-base_sse:+7.0f}")
    elif len(sub) >= 30:
        pts_y.append(y0 + 0.25); pts_x.append(cur_x)
print(f"TOTAL APPROX dSSE FROM 0.5-km RIVER SHIFTS: {-tot_saved:+.0f} (MSE = {-tot_saved/len(tr):+.4f} -> RMSE ~ {math.sqrt(22.384 - tot_saved/len(tr)):.5f}!!)")

# 2. Check the EXACT top 10 river boundary suspects (id=51077, 78310, 37162, 23482, 63457, etc.)!
print("\n=== 2. CHECK TOP 10 FLIPPED POINTS AGAINST `river_new` ===")
py_a, px_a = np.array(pts_y), np.array(pts_x)
for idx_id in [51077, 78310, 37162, 23482, 63457, 53152, 68185, 73675, 36641, 82367, 100120, 106460, 101442]:
    row = tr[tr["id"] == idx_id].iloc[0]
    xr_o = float(np.interp(row.ry_km, ky, kx)); xd_o = float(np.interp(row.dy_km, ky, kx))
    xr_n = float(np.interp(row.ry_km, py_a, px_a)); xd_n = float(np.interp(row.dy_km, py_a, px_a))
    co = (row.rx_km - xr_o) * (row.dx_km - xd_o) < 0
    cn = (row.rx_km - xr_n) * (row.dx_km - xd_n) < 0
    print(f"  id={idx_id:6d} ry={row.ry_km:+6.2f} rx={row.rx_km:+5.2f}(old={xr_o:+5.2f},new={xr_n:+5.2f}) | "
          f"dy={row.dy_km:+6.2f} dx={row.dx_km:+5.2f}(old={xd_o:+5.2f},new={xd_n:+5.2f}) | cross {int(co)}->{int(cn)} | det={row.detour:4.1f} r={row.r:+6.1f}")

# 3. Also check if `river` IS an exact 2-sine / 3-sine analytic curve using `pts_y, pts_x` (wait: check `x(y)` AND check `(rx_km, ry_km)` / `dlat/dlon` coords directly!)
print("\n=== 3. FIT `x(y) = a0 + a1*sin(w1*y + p1) + a2*sin(w2*y + p2)` TO DISCOVERED `river_x(y)` ===")
y_all, x_all = ky.copy(), kx.copy()
for yt, xt in zip(py_a, px_a):
    # replace closest if shifted!
    pass
# Fit on `pts_y, pts_x`
def res_1s(p):
    return p[0] + p[1] * np.sin(p[2] * py_a + p[3]) - px_a
r1 = least_squares(res_1s, [0.5, 1.8, 0.35, 0.0])
def res_2s(p):
    return p[0] + p[1] * np.sin(p[2] * py_a + p[3]) + p[4] * np.sin(p[5] * py_a + p[6]) - px_a
r2 = least_squares(res_2s, [0.5, 1.8, 0.35, 0.0, 0.6, 0.7, 0.0])
print(f"  1-sine RMS err = {np.sqrt(np.mean(r1.fun**2)):.3f} km | params={np.round(r1.x, 3)}")
print(f"  2-sine RMS err = {np.sqrt(np.mean(r2.fun**2)):.3f} km | params={np.round(r2.x, 3)}")
# Print exact curve values vs `kx` (check for sharp corners / `0.5-km` bends!)
print("  (y, x_25knot, x_new_0.5km, x_2sine):")
for yy, xn, xs in zip(py_a, px_a, r2.fun + px_a):
    print(f"    y={yy:+6.2f}: old={np.interp(yy,ky,kx):+6.2f}  new={xn:+6.2f}  diff={xn-np.interp(yy,ky,kx):+5.2f}  2sine={xs:+6.2f}")

# 4. CHECK R122 `ry_km` / `rx_km`!
print("\n=== 4. R122 `y, r` BY `(ry<-6)` vs `[-6,2]` vs `>2` & `dist` ===")
r122 = tr[tr["rider_v5_id"] == 122].copy()
r122["rat"] = r122["r"] / np.maximum(r122["trav"], 3.0)
for nm, m in [("ry<-6", r122.ry_km < -6), ("-6<=ry<=2", r122.ry_km.between(-6, 2)), ("ry>2", r122.ry_km > 2)]:
    s = r122[m]
    print(f"  {nm:10s} n={len(s):4d}: mean_r={s.r.mean():+.2f} rmse={math.sqrt((s.r**2).mean()):.2f} | q10/50/90(rat)={np.percentile(s.rat,[10,50,90]).round(2)}")
print("  R122 `cross==1` vs `0`:", r122.groupby(r122["cross"] > 0.5)["r"].agg(["size", "mean", lambda s: math.sqrt((s**2).mean())]).round(2).to_string())
