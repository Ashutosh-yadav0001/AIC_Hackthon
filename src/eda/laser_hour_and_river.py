"""5-second laser check:
1. Exact minute transitions of `hour_float` (esp. 08:30, 10:30, 11:30, 14:30, 17:30, 19:00, 21:30) BY PARTNER (P1, P2, P3)!
2. Exact 1D river coordinate x_true(y) from y=-15 to +15 km (using train fold!=0 ONLY!) — unlocks northern & southern tips!
"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v7 import NavapurPhysicsV7, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v3.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)
    b_te = _make_tensors(
        te,
        te["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy(),
        te["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy(),
        te["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy(),
    )
    b_full = {k: torch.cat([b_all[k], b_te[k]], dim=0) for k in b_all}
    prev_idx_full = np.concatenate([tr["rs_prev_idx"].to_numpy(np.int32), te["rs_prev_idx"].to_numpy(np.int32)])

    m = NavapurPhysicsV7(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), int(b_all["disp_mat"].shape[1]), river="spline", use_rider_xy=False, use_dispatch=True)
    m.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v7_spline_disp.pt", weights_only=True))
    m.eval()
    with torch.no_grad():
        pf = m.forward(b_full, soft_cross=False, prev_pred=None).numpy()
        pp = torch.tensor(np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32))
        o = m.forward_components(b_all, soft_cross=False, prev_pred=pp[:len(tr)])
        p_raw = o["pred"].numpy()
        # Also evaluate with cross=0 vs cross=1 forced? Even simpler: compute `res` & `travel_no_cross`!

    df = tr.copy()
    df["res"] = y - p_raw
    df["cross"] = o["cross"].numpy()
    df["p7"] = p_raw

    # 1. Exact minute scan on ALL train rows (folds != 0) for transition hours!
    df_tr = df.loc[m_tr].copy()
    print("=== 1. HALF-HOUR RESIDUAL BY PARTNER (ON TRAIN FOLD != 0, UNCOVERING EXACT CLOCK EDGES!) ===")
    df_tr["hh"] = (df_tr["hour_float"] * 2).astype(int) / 2.0
    piv = df_tr.pivot_table(index="hh", columns="partner", values="res", aggfunc="mean")
    piv["ALL"] = df_tr.groupby("hh")["res"].mean()
    piv["n"] = df_tr.groupby("hh")["res"].size()
    print(piv[piv["n"] >= 80].round(2).to_string())

    print("\n  EXACT 5-MINUTE SCAN AROUND 14:30 (14:00 -> 15:00) ON P1_YMD & P2_DMY & P3_ISO:")
    s14 = df_tr[(df_tr["hour_float"] >= 14.0) & (df_tr["hour_float"] < 15.0)].copy()
    s14["m5"] = (((s14["hour_float"] - 14.0) * 60.0) // 5).astype(int) * 5
    p14 = s14.pivot_table(index="m5", columns="partner", values="res", aggfunc="mean")
    p14["ALL"] = s14.groupby("m5")["res"].mean()
    p14["n"] = s14.groupby("m5")["res"].size()
    print(p14.round(2).to_string())

    # Also check ALL 24 hours: difference between [:30) and [30:60) inside each hour!
    print("\n  JUMP |mean[30:60) - mean[0:30)| FOR EVERY HOUR 0..23 (BIG JUMP = MID-HOUR TRANSITION!):")
    for h in range(24):
        a = df_tr[(df_tr["hour_int"] == h) & (df_tr["hour_float"] < h + 0.5)]["res"]
        b = df_tr[(df_tr["hour_int"] == h) & (df_tr["hour_float"] >= h + 0.5)]["res"]
        if len(a) >= 50 and len(b) >= 50:
            diff = b.mean() - a.mean()
            flag = " <<<< CLIFF!!" if abs(diff) > 0.6 else ""
            print(f"    h={h:2d}: [00-30)={a.mean():+.2f} (n={len(a):4d}) vs [30-60)={b.mean():+.2f} (n={len(b):4d}) | diff={diff:+.2f}{flag}")

    # 2. EXACT 1D RIVER SCAN ON NORTHERN & SOUTHERN TIPS (y in [9, 15] and [-15, -9])!
    #    For every order whose ry_km and dy_km are BOTH inside [y_lo, y_hi], find x_cut minimizing MSE of (|res| if cross==0 vs 1)!
    print("\n=== 2. EXACT 1D RIVER SCAN BY `y_km` (1.5 km bands, using exact bank-flipping residual test on train!) ===")
    # Also compute implied extra detour time when flipping cross!
    bx = m._river_x(m.by).detach().numpy()
    by = m.by.detach().numpy()
    rx = df_tr["rx_km"].to_numpy()
    ry = df_tr["ry_km"].to_numpy()
    dx = df_tr["dx_km"].to_numpy()
    dy = df_tr["dy_km"].to_numpy()
    d_dir = df_tr["dist_clean_km"].to_numpy()
    d_via = np.min(np.hypot(rx[:, None] - bx[None, :], ry[:, None] - by[None, :]) + np.hypot(dx[:, None] - bx[None, :], dy[:, None] - by[None, :]), axis=1)
    det = np.maximum(0.0, d_via - d_dir)
    pace = np.exp(m.veh_log_pace.detach().numpy()[veh_idx[m_tr]] + o["day_tot"].numpy()[m_tr] + o["h_log"].numpy()[m_tr])
    extra_cross_min = det * pace  # minutes gained by crossing!
    c_cur = df_tr["cross"].to_numpy()
    y_nocross = p_raw[m_tr] - c_cur * extra_cross_min
    y_cross = y_nocross + extra_cross_min
    err_nc = (y[m_tr] - y_nocross) ** 2
    err_c = (y[m_tr] - y_cross) ** 2
    delta_gain = err_nc - err_c  # >0 means TRUE CROSSING, <0 means SAME BANK!
    mid_y = 0.5 * (ry + dy)

    kx_old = m.knot_x.detach().numpy()
    ky_old = m.ky.numpy()
    x_opt_list = []
    for yc in np.arange(-13.5, 15.1, 1.5):
        band = (np.abs(ry - yc) < 2.2) & (np.abs(dy - yc) < 2.2) & (extra_cross_min > 8.0)
        if band.sum() < 15:
            continue
        xs = np.linspace(-3.0, 4.0, 141)
        scores = []
        for x0 in xs:
            cc = ((rx[band] - x0) * (dx[band] - x0) < 0.0).astype(np.float64)
            scores.append(np.mean((1 - cc) * err_nc[band] + cc * err_c[band]))
        bi = int(np.argmin(scores))
        x_cur = float(np.interp(yc, ky_old, kx_old))
        s_cur_idx = int(np.argmin(np.abs(xs - x_cur)))
        gain_mse = scores[s_cur_idx] - scores[bi]
        flag = " <<<< RIVER FIX!!" if gain_mse > 5.0 else ""
        print(f"  y={yc:+5.1f}km (lat={16.52+yc/111.1:.3f}, n={band.sum():4d}): x_old={x_cur:+.2f} -> x_TRUE={xs[bi]:+.2f} (lon={75.04+xs[bi]/106.5:.4f}) | mse_drop={gain_mse:6.1f}{flag}")
        x_opt_list.append((yc, xs[bi]))


if __name__ == "__main__":
    main()
