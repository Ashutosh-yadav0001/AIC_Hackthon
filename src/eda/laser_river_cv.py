"""Clean leak-free 5-fold CV test of: (1) Exact entity side flips (bug-fixed!), (2) Exact 60-knot & Fourier river!"""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL

with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
    tr, te, _ = pickle.load(f)
with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
    oc11, _ = pickle.load(f)
st = torch.load(ARTIFACTS_DIR / "state_f0_v11_physics.pt", map_location="cpu", weights_only=True)
y = tr[TARGET_COL].to_numpy(float)
p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
r11 = y - p11
folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
ky = np.linspace(-15.0, 15.0, 25)
kx = st["knot_x"].numpy()
by = st["by"].numpy()
bx = np.interp(by, ky, kx)

trav = np.asarray(oc11["travel"], float)
d_eff = np.maximum(np.asarray(oc11["d_eff"], float), 0.1)
pace = np.clip(trav / d_eff, 2.0, 25.0)
rx, ry, dx, dy = tr["rx_km"].to_numpy(), tr["ry_km"].to_numpy(), tr["dx_km"].to_numpy(), tr["dy_km"].to_numpy()
d_dir = tr["dist_clean_km"].to_numpy()
d_via = np.min(np.hypot(rx[:, None] - bx[None, :], ry[:, None] - by[None, :]) + np.hypot(dx[:, None] - bx[None, :], dy[:, None] - by[None, :]), axis=1)
pot_det = np.maximum(0.0, d_via - d_dir)
# Exact crossing delta in minutes (only when row flips 0 -> 1!)
cross_delta = pace * pot_det + 1.5
c_obs = (np.asarray(oc11["cross"], float) > 0.5).astype(float)
sr0 = np.asarray(oc11["sr_river"], float)
sd0 = np.asarray(oc11["sd_river"], float)
rid_rest = tr["rest_id"].to_numpy()
rid_drop = tr["drop_id"].to_numpy()
b_rids = np.array([20, 71, 34, 91, 33, 118, 39, 90])
clean_m = ~tr["rider_v5_id"].isin(b_rids).to_numpy()

# Test 1: Check `sr0` vs `sd0` using `c_obs` — ONLY flip individual `rest_id` or `drop_id` relative to `c_obs`!
print(f"Base v11_physics 5-fold RMSE = {math.sqrt(np.mean(r11**2)):.5f}")
oof_fl = r11.copy()
for thr in (25.0, 60.0, 120.0):
    oof_t = r11.copy()
    tot_r = tot_d = 0
    for f in range(N_FOLDS):
        mt, mv = (folds != f) & clean_m, folds == f
        # Candidate rest/drops with any row having |s| < 0.6 km!
        cand_r = np.unique(rid_rest[np.abs(sr0) < 0.6])
        cand_d = np.unique(rid_drop[np.abs(sd0) < 0.6])
        flip_r = set(); flip_d = set()
        for r_i in cand_r:
            mi = mt & (rid_rest == r_i) & (cross_delta > 1.5)
            if mi.sum() < 2: continue
            dc = (1.0 - 2.0 * c_obs[mi]) * cross_delta[mi]
            if np.sum((r11[mi] - dc) ** 2) < np.sum(r11[mi] ** 2) - thr:
                flip_r.add(int(r_i))
        for d_i in cand_d:
            mi = mt & (rid_drop == d_i) & (cross_delta > 1.5)
            if mi.sum() < 2: continue
            dc = (1.0 - 2.0 * c_obs[mi]) * cross_delta[mi]
            if np.sum((r11[mi] - dc) ** 2) < np.sum(r11[mi] ** 2) - thr:
                flip_d.add(int(d_i))
        tot_r += len(flip_r); tot_d += len(flip_d)
        # Apply XOR flip on val fold!
        fv_r = np.isin(rid_rest[mv], list(flip_r))
        fv_d = np.isin(rid_drop[mv], list(flip_d))
        fxor = (fv_r ^ fv_d).astype(float)
        oof_t[mv] = r11[mv] - fxor * (1.0 - 2.0 * c_obs[mv]) * cross_delta[mv]
    print(f"  [Entity XOR flip thr={thr:5.0f}] avg_r={tot_r/5:.1f} avg_d={tot_d/5:.1f} -> 5-fold OOF = {math.sqrt(np.mean(oof_t**2)):.5f} (delta={math.sqrt(np.mean(oof_t**2))-math.sqrt(np.mean(r11**2)):+.5f}!)")

# Test 2: Exact Fourier / Analytic river `x(y)` fitted strictly INSIDE each training fold using `cross_delta`!
# Fit 61-knot vs 2-sine vs 3-sine vs 4-sine vs 6-sine river!
def fit_river_curve(mode="fourier4", mt_m=None):
    # First check on full train (clean_m) vs f0!
    m = mt_m & clean_m & ((np.abs(sr0) < 1.5) | (np.abs(sd0) < 1.5)) & (cross_delta > 1.5)
    rxm, rym, dxm, dym, cdm, rm, c0m = rx[m], ry[m], dx[m], dy[m], cross_delta[m], r11[m], c_obs[m]
    # Also compute exact `raw` river curve error: `r_new = rm - (c_new - c0m) * cdm`
    # Smooth tanh crossing for gradient/Nelder-Mead/coord descent!
    def loss_fn(xr, xd, temp=0.04):
        cn = 0.5 * (1.0 - np.tanh((rxm - xr) / temp) * np.tanh((dxm - xd) / temp))
        return float(np.sum((rm - (cn - c0m) * cdm) ** 2))
    # For knot-based: exact 1D discrete coordinate descent on 61 knots (dy = 0.5 km!)
    if mode.startswith("knots"):
        nk = int(mode[5:])
        ky_n = np.linspace(-15.0, 15.0, nk)
        kx_n = np.interp(ky_n, ky, kx).copy()
        xr_c = np.interp(rym, ky_n, kx_n); xd_c = np.interp(dym, ky_n, kx_n)
        for _p in range(2):
            for k in range(nk):
                lo_y, hi_y = ky_n[max(0, k - 1)], ky_n[min(nk - 1, k + 1)]
                aff = ((rym >= lo_y) & (rym <= hi_y)) | ((dym >= lo_y) & (dym <= hi_y))
                if aff.sum() < 5: continue
                best_x, best_s = kx_n[k], float(np.sum((rm[aff] - (((rxm[aff] - xr_c[aff]) * (dxm[aff] - xd_c[aff]) < 0).astype(float) - c0m[aff]) * cdm[aff]) ** 2))
                cands = np.unique(np.concatenate([np.linspace(kx_n[k] - 0.9, kx_n[k] + 0.9, 37), [kx_n[k]]]))
                for x0 in cands:
                    old = kx_n[k]; kx_n[k] = x0
                    xrt = np.interp(rym[aff], ky_n, kx_n); xdt = np.interp(dym[aff], ky_n, kx_n)
                    cn = ((rxm[aff] - xrt) * (dxm[aff] - xdt) < 0).astype(float)
                    sse = float(np.sum((rm[aff] - (cn - c0m[aff]) * cdm[aff]) ** 2))
                    if sse < best_s - 30.0:
                        best_s, best_x = sse, float(x0)
                    kx_n[k] = old
                kx_n[k] = best_x
                xr_c[aff] = np.interp(rym[aff], ky_n, kx_n); xd_c[aff] = np.interp(dym[aff], ky_n, kx_n)
        return ky_n, kx_n
    return None

print("\n=== 2. EXACT 5-FOLD CV TEST OF 41-KNOT (0.75km) & 61-KNOT (0.5km) & 121-KNOT (0.25km) RIVER RE-SNAPPING ===")
for mode in ["knots25", "knots41", "knots61", "knots121"]:
    oof_k = r11.copy()
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        kyn, kxn = fit_river_curve(mode, mt)
        cn = ((rx[mv] - np.interp(ry[mv], kyn, kxn)) * (dx[mv] - np.interp(dy[mv], kyn, kxn)) < 0).astype(float)
        oof_k[mv] = r11[mv] - (cn - c_obs[mv]) * cross_delta[mv]
        if f == 0 and mode == "knots61":
            diffs = [(float(ky0), float(np.interp(ky0, ky, kx)), float(kx0)) for ky0, kx0 in zip(kyn, kxn) if abs(kx0 - np.interp(ky0, ky, kx)) > 0.08]
            print(f"  knots61 f0 shifted knots (>0.08km): {[(round(a,1), round(b,2), round(c,2)) for a,b,c in diffs]}")
    print(f"  {mode:10s}: 5-fold OOF = {math.sqrt(np.mean(oof_k**2)):.5f} (delta={math.sqrt(np.mean(oof_k**2))-math.sqrt(np.mean(r11**2)):+.5f}!!)")
    if mode == "knots61":
        for iid in [51077, 67907, 78310, 37162, 23482]:
            idx = int(np.where(tr["id"].to_numpy() == iid)[0][0])
            print(f"    id={iid}: r_old={r11[idx]:+6.2f} -> r_new={oof_k[idx]:+6.2f}")

# Test 3: Also check `clean_m` rows where `|r11| > 20` and `|sr0| < 1.5 or |sd0| < 1.5` — WHAT is `sr0, sd0`?!
print("\n=== 3. CHECK IF `DROP 2327` (`x=2.53, y=6.19`) HAS `2` SIDES OR `1` TRUE SIDE! ===")
d2327 = tr[tr["drop_id"] == 2327]
print(d2327[["id", "rx_km", "ry_km", "dx_km", "dy_km", "sr" if "sr" in d2327 else "dist_clean_km", "dist_clean_km", "y"]].assign(r11=r11[d2327.index], c0=c_obs[d2327.index], cd=cross_delta[d2327.index]).round(2).to_string())
