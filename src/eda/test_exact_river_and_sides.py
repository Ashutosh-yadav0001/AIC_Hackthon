"""EXACT 5-second test: (1) Analytic 2-sine / 3-sine / 60-knot river vs 25-knot, (2) EXACT entity-side (rest_id, drop_id) flips!"""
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

# 1. Exact `travel_per_km` & `toll` for counterfactual crossing delta!
# Wait: `v11_physics` stores `travel`, `d_eff`, `cross`, `detour`!
trav = np.asarray(oc11["travel"], float)
d_eff = np.maximum(np.asarray(oc11["d_eff"], float), 0.1)
pace = np.clip(trav / d_eff, 2.0, 25.0)
rx, ry, dx, dy = tr["rx_km"].to_numpy(), tr["ry_km"].to_numpy(), tr["dx_km"].to_numpy(), tr["dy_km"].to_numpy()
d_dir = tr["dist_clean_km"].to_numpy()
d_via = np.min(np.hypot(rx[:, None] - bx[None, :], ry[:, None] - by[None, :]) + np.hypot(dx[:, None] - bx[None, :], dy[:, None] - by[None, :]), axis=1)
pot_det = np.maximum(0.0, d_via - d_dir)
# Approximate exact crossing delta in minutes if row flips 0 -> 1!
cross_delta = pace * pot_det + 1.5  # approx toll!
# Exclude 8 bimodal riders when estimating river side/curve (so +30m spikes never fool us!)
b_rids = np.array([20, 71, 34, 91, 33, 118, 39, 90])
clean_m = ~tr["rider_v5_id"].isin(b_rids).to_numpy()

# 2. First compute current 25-knot crossing:
sr0 = rx - np.interp(ry, ky, kx)
sd0 = dx - np.interp(dy, ky, kx)
c0 = (sr0 * sd0 < 0).astype(float)
print(f"Base v11_physics 5-fold RMSE = {math.sqrt(np.mean(r11**2)):.5f} (SSE={np.sum(r11**2):.0f})")

# 3. CHECK TRUE ANALYTIC RIVER `x(y) = a0 + a1*sin(w1*y + p1) + a2*sin(w2*y + p2) + a3*sin(w3*y + p3)`
# Use ONLY rows where at least one endpoint has |s| < 1.5 km AND cross_delta > 2.5 min!
sub_m = clean_m & ((np.abs(sr0) < 1.5) | (np.abs(sd0) < 1.5)) & (cross_delta > 2.5)
print(f"River-sensitive clean rows: {sub_m.sum()} (base SSE={np.sum(r11[sub_m]**2):.0f})")
ry_s, rx_s, dy_s, dx_s = ry[sub_m], rx[sub_m], dy[sub_m], dx[sub_m]
c0_s, cd_s, r_s = c0[sub_m], cross_delta[sub_m], r11[sub_m]

# Also test `y_true = r_s + c0_s * cd_s` (observed residual if cross=0!) vs `cd_s`!
# Log-likelihood / exact MSE objective to infer binary `side(rest_id)` & `side(drop_id)` directly from data!
# FIRST: For every `rest_id` and `drop_id` within `|s0| < 1.2 km`, compute EXACT in-fold optimal side flip `{-1, +1}`!
print("\n=== 1. CHECK `rest_id` & `drop_id` EXACT IN-FOLD RIVER-BANK FLIPS (|s0| < 1.2 km!) ===")
rid_rest = tr["rest_id"].to_numpy()
rid_drop = tr["drop_id"].to_numpy()
# Current default sides (from 25-knot curve at centroid coords)
r_lat = tr.groupby("rest_id")["ry_km"].mean(); r_lon = tr.groupby("rest_id")["rx_km"].mean()
d_lat = tr.groupby("drop_id")["dy_km"].mean(); d_lon = tr.groupby("drop_id")["dx_km"].mean()
s_rest_def = np.sign(r_lon.to_numpy() - np.interp(r_lat.to_numpy(), ky, kx))
s_drop_def = np.sign(d_lon.to_numpy() - np.interp(d_lat.to_numpy(), ky, kx))
s_rest_dist = np.abs(r_lon.to_numpy() - np.interp(r_lat.to_numpy(), ky, kx))
s_drop_dist = np.abs(d_lon.to_numpy() - np.interp(d_lat.to_numpy(), ky, kx))
print(f"  Restaurants within 0.5km of river: {(s_rest_dist < 0.5).sum()} | Drops within 0.5km: {(s_drop_dist < 0.5).sum()}")

# Check in 5-fold CV which `rest_id` / `drop_id` ACTUALLY improve SSE when flipped (strictly decided on 4 train folds, evaluated on val fold!)
sr_side = s_rest_def.copy()
sd_side = s_drop_def.copy()
# Test 2 passes of alternating exact coordinate descent strictly in-fold!
r_new_oof = r11.copy()
n_rflips, n_dflips = [], []
for f in range(N_FOLDS):
    mt, mv = (folds != f) & clean_m, folds == f
    sr_f, sd_f = s_rest_def.copy(), s_drop_def.copy()
    # Check baseline SSE of training fold using centroid sides
    c_tr_cur = (sr_f[rid_rest[mt]] * sd_f[rid_drop[mt]] < 0).astype(float)
    r_tr_cur = r11[mt] - (c_tr_cur - c0[mt]) * cross_delta[mt]
    # Flip restaurants with s_rest_dist < 1.0 km if SSE drops by > 25!
    nf_r = nf_d = 0
    for _pass in range(2):
        for r_i in np.where(s_rest_dist < 1.0)[0]:
            m_i = (rid_rest[mt] == r_i) & (cross_delta[mt] > 1.5)
            if m_i.sum() < 2:
                continue
            c_old = (sr_f[r_i] * sd_f[rid_drop[mt][m_i]] < 0).astype(float)
            c_flp = (-sr_f[r_i] * sd_f[rid_drop[mt][m_i]] < 0).astype(float)
            # delta residual relative to v11's `c0`
            e_old = r11[mt][m_i] - (c_old - c0[mt][m_i]) * cross_delta[mt][m_i]
            e_flp = r11[mt][m_i] - (c_flp - c0[mt][m_i]) * cross_delta[mt][m_i]
            if np.sum(e_flp ** 2) < np.sum(e_old ** 2) - 40.0:
                sr_f[r_i] = -sr_f[r_i]
                nf_r += 1
        for d_i in np.where(s_drop_dist < 1.0)[0]:
            m_i = (rid_drop[mt] == d_i) & (cross_delta[mt] > 1.5)
            if m_i.sum() < 2:
                continue
            c_old = (sr_f[rid_rest[mt][m_i]] * sd_f[d_i] < 0).astype(float)
            c_flp = (sr_f[rid_rest[mt][m_i]] * (-sd_f[d_i]) < 0).astype(float)
            e_old = r11[mt][m_i] - (c_old - c0[mt][m_i]) * cross_delta[mt][m_i]
            e_flp = r11[mt][m_i] - (c_flp - c0[mt][m_i]) * cross_delta[mt][m_i]
            if np.sum(e_flp ** 2) < np.sum(e_old ** 2) - 40.0:
                sd_f[d_i] = -sd_f[d_i]
                nf_d += 1
    c_va_new = (sr_f[rid_rest[mv]] * sd_f[rid_drop[mv]] < 0).astype(float)
    r_new_oof[mv] = r11[mv] - (c_va_new - c0[mv]) * cross_delta[mv]
    n_rflips.append(nf_r); n_dflips.append(nf_d)
    if f == 0:
        print(f"  f0 flipped rest={np.where(sr_f != s_rest_def)[0].tolist()} | flipped drop count={(sd_f != s_drop_def).sum()}")
        # Print the TOP 12 flipped drops with their (x, y, s_cur, dSSE)!
        fl_d = np.where(sd_f != s_drop_def)[0]
        rows = []
        for d_i in fl_d:
            mi = (rid_drop[mt] == d_i)
            ec = np.sum(r11[mt][mi] ** 2)
            en = np.sum((r11[mt][mi] - ((sr_f[rid_rest[mt][mi]] * sd_f[d_i] < 0).astype(float) - c0[mt][mi]) * cross_delta[mt][mi]) ** 2)
            rows.append((d_i, float(d_lon.iloc[d_i]), float(d_lat.iloc[d_i]), float(s_drop_dist[d_i]), int(mi.sum()), float(en - ec)))
        rows.sort(key=lambda z: z[5])
        for rr in rows[:15]:
            print(f"    DROP {rr[0]:4d} (x={rr[1]:+5.2f}, y={rr[2]:+6.2f}, |s0|={rr[3]:.2f}km, n_tr={rr[4]:3d}): dSSE={rr[5]:+.0f}")

        # Print flipped restaurants!
        fl_r = np.where(sr_f != s_rest_def)[0]
        rrows = []
        for r_i in fl_r:
            mi = (rid_rest[mt] == r_i)
            ec = np.sum(r11[mt][mi] ** 2)
            en = np.sum((r11[mt][mi] - ((sr_f[r_i] * sd_f[rid_drop[mt][mi]] < 0).astype(float) - c0[mt][mi]) * cross_delta[mt][mi]) ** 2)
            rrows.append((r_i, float(r_lon.iloc[r_i]), float(r_lat.iloc[r_i]), float(s_rest_dist[r_i]), int(mi.sum()), float(en - ec)))
        rrows.sort(key=lambda z: z[5])
        for rr in rrows[:15]:
            print(f"    REST {rr[0]:4d} (x={rr[1]:+5.2f}, y={rr[2]:+6.2f}, |s0|={rr[3]:.2f}km, n_tr={rr[4]:3d}): dSSE={rr[5]:+.0f}")

print(f"\n5-FOLD OOF (STRICT IN-FOLD FLIPS!!):")
print(f"  Avg flipped rest={np.mean(n_rflips):.1f}, drop={np.mean(n_dflips):.1f}")
print(f"  v11_physics OOF = {math.sqrt(np.mean(r11**2)):.5f} -> +EXACT ENTITY SIDES = {math.sqrt(np.mean(r_new_oof**2)):.5f} (delta={math.sqrt(np.mean(r_new_oof**2))-math.sqrt(np.mean(r11**2)):+.5f}!!)")
# Print delta per partner!
for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]:
    mp = tr["partner"].to_numpy() == pt
    print(f"    {pt}: {math.sqrt(np.mean(r11[mp]**2)):.5f} -> {math.sqrt(np.mean(r_new_oof[mp]**2)):.5f}")
# Print `id=51077, 67907, 78310, 37162, 23482` new errors!
print("  Check top monsters:")
for iid in [51077, 67907, 78310, 37162, 23482]:
    idx = int(np.where(tr["id"].to_numpy() == iid)[0][0])
    print(f"    id={iid}: r_old={r11[idx]:+6.2f} -> r_new={r_new_oof[idx]:+6.2f} (cross_delta={cross_delta[idx]:.1f})")
