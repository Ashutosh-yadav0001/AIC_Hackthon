"""TEST NUCLEAR HYPOTHESIS: Does `delivery_minutes` depend on rider deadhead distance (prev_drop -> curr_pick) or rider overlap/busy time?!"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v6 import NavapurPhysicsV6, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    n_tr = len(tr)

    # Compute v6 Fold 0 val residuals (cleanest physics residuals!)
    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        pred_tr = m6.forward_components(b6, soft_cross=False)["pred"].numpy()
    res_tr = np.full(n_tr, np.nan)
    res_tr[folds == 0] = y[folds == 0] - pred_tr[folds == 0]

    # Build full (train+test!) rider timeline so prev_order is exact (zero test target used!)
    tr_c = tr.copy()
    tr_c["res_f0"] = res_tr
    tr_c["is_tr"] = 1
    te_c = te.copy()
    te_c["res_f0"] = np.nan
    te_c["is_tr"] = 0
    full = pd.concat([tr_c, te_c], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0
    full = full.sort_values(["true_rider_id", "ts_min"]).reset_index(drop=True)

    # Identify PURE single riders (no collisions!): ALL 13 P3_ISO + P1 single-rider (veh, age) groups!
    grp_k = full.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    is_pure_p13 = full.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & full["partner"].isin(["P1_YMD", "P3_ISO"])
    full["is_pure"] = is_pure_p13

    g = full.groupby(["true_rider_id", "day_idx_int"])
    full["prev_ts"] = g["ts_min"].shift(1)
    full["dt_prev"] = full["ts_min"] - full["prev_ts"]
    full["next_ts"] = g["ts_min"].shift(-1)
    full["dt_next"] = full["next_ts"] - full["ts_min"]
    full["prev_dx"] = g["dx_km"].shift(1)
    full["prev_dy"] = g["dy_km"].shift(1)
    full["prev_rx"] = g["rx_km"].shift(1)
    full["prev_ry"] = g["ry_km"].shift(1)
    full["next_rx"] = g["rx_km"].shift(-1)
    full["next_ry"] = g["ry_km"].shift(-1)
    full["prev_res"] = g["res_f0"].shift(1)
    full["next_res"] = g["res_f0"].shift(-1)
    full["prev_dist"] = g["dist_clean_km"].shift(1)
    full["order_in_day"] = g.cumcount()
    full["deadhead_pd_km"] = np.hypot(full["rx_km"] - full["prev_dx"], full["ry_km"] - full["prev_dy"])
    full["deadhead_pp_km"] = np.hypot(full["rx_km"] - full["prev_rx"], full["ry_km"] - full["prev_ry"])
    full["next_dh_km"] = np.hypot(full["next_rx"] - full["dx_km"], full["next_ry"] - full["dy_km"])

    # Also compute previous order travel+prep estimate (approx 30-40 min) and check overlap!
    # Check ONLY Fold 0 val rows of PURE riders (zero collision noise, zero train overfit!)
    sub = full[full["res_f0"].notna() & full["is_pure"]].copy()
    print(f"PURE Fold-0 val rows (P1 single-rider + P3): n={len(sub)}, RMSE={np.sqrt(np.mean(sub['res_f0']**2)):.4f}")

    # 1. Deadhead distance corr with v6 residual!!
    print("\n=== 1. DEADHEAD & SEQUENCING CORRELATIONS WITH v6 FOLD-0 RESIDUAL (PURE RIDERS!) ===")
    for col in ["dt_prev", "dt_next", "deadhead_pd_km", "deadhead_pp_km", "next_dh_km", "order_in_day", "prev_dist", "prev_res", "next_res"]:
        s = sub[col]
        ok = s.notna()
        print(f"  {col:16s} (n={ok.sum():4d}): corr={sub.loc[ok, 'res_f0'].corr(s[ok]):+.4f}")

    # 2. Check binned `dt_prev` (min) — especially 0-10, 10-20, 20-35, 35-60, 60-120, >120, first_of_day!
    print("\n=== 2. v6 RESIDUAL BY `dt_prev` (MINUTES SINCE SAME RIDER'S PREVIOUS ORDER!) ===")
    bins = [-0.1, 10, 20, 30, 45, 60, 90, 180, 2000]
    dt_b = pd.cut(sub["dt_prev"].fillna(1500), bins=bins)
    print(sub.groupby(dt_b, observed=False)["res_f0"].agg(["size", "mean", "std"]).round(3).to_string())

    # 3. Check binned `dt_next` (reverse causality check!)
    print("\n=== 3. v6 RESIDUAL BY `dt_next` (REVERSE-CAUSAL CONTROL!) ===")
    dt_nb = pd.cut(sub["dt_next"].fillna(1500), bins=bins)
    print(sub.groupby(dt_nb, observed=False)["res_f0"].agg(["size", "mean", "std"]).round(3).to_string())

    # 4. Check binned `deadhead_pd_km` (prev_drop -> curr_pick)!!
    print("\n=== 4. v6 RESIDUAL BY `deadhead_pd_km` (prev_drop -> curr_pick!) ===")
    db = pd.cut(sub["deadhead_pd_km"], bins=[0, 1, 2, 3, 5, 8, 25])
    print(sub.groupby(db, observed=False)["res_f0"].agg(["size", "mean", "std"]).round(3).to_string())

    # 5. Check `order_in_day` (fatigue? warm-up? first order of day!)
    print("\n=== 5. v6 RESIDUAL BY `order_in_day` ===")
    ob = pd.cut(sub["order_in_day"], bins=[-0.5, 0.5, 1.5, 2.5, 4.5, 7.5, 12.5, 100])
    print(sub.groupby(ob, observed=False)["res_f0"].agg(["size", "mean", "std"]).round(3).to_string())

    # 6. Check lag-1 `prev_res` ONLY when `dt_prev < 45` vs `dt_prev >= 180` (same-day rider mood/shift/fast mode!!)
    print("\n=== 6. SAME-RIDER RESIDUAL AUTOCORRELATION BY `dt_prev` (AND `prev_order_on_train`!) ===")
    for lo, hi in [(0, 20), (20, 45), (45, 90), (90, 240), (240, 1500)]:
        m = (sub["dt_prev"] >= lo) & (sub["dt_prev"] < hi) & sub["prev_res"].notna()
        if m.sum() >= 10:
            print(f"  dt_prev in [{lo:3d}, {hi:4d}): n={m.sum():3d}, corr(res, prev_res)={sub.loc[m, 'res_f0'].corr(sub.loc[m, 'prev_res']):+.4f}")

    # 7. Check `dt_prev < 60` x `deadhead_pd_km` x `vehicle`!
    print("\n=== 7. CHECK `deadhead_pd_km` CORR INSIDE `dt_prev < 60` AND `dt_prev < 30` ===")
    for cap in [20, 40, 60, 120]:
        m = (sub["dt_prev"] < cap) & sub["deadhead_pd_km"].notna()
        if m.sum() >= 20:
            print(f"  dt_prev < {cap:3d}m (n={m.sum():4d}): corr(res, deadhead_pd)={sub.loc[m, 'res_f0'].corr(sub.loc[m, 'deadhead_pd_km']):+.4f}, corr(res, prev_res)={sub.loc[m, 'res_f0'].corr(sub.loc[m, 'prev_res']):+.4f}")

    # 8. Also check `rider_day` mean residual (using ALL train rows + test? No, strictly check on Fold-0 val PURE riders with >=2 val orders on same day!)
    g_d = sub.groupby(["true_rider_id", "day_idx_int"])["res_f0"].agg(["size", "var", "mean"])
    # Compare between-day variance of daily mean vs expected iid sigma^2/n!
    v_iid = float(sub["res_f0"].var())
    g2 = g_d[g_d["size"] >= 3]
    print(f"\n=== 8. PURE RIDER DAILY-MOOD / SHIFT-SPEED TEST (n_rider_days>=3: {len(g2)}) ===")
    print(f"  Order variance={v_iid:.2f}; for size>=3, observed Var(daily_mean)={g2['mean'].var():.2f} vs expected iid={float((v_iid/g2['size']).mean()):.2f}")


if __name__ == "__main__":
    main()
