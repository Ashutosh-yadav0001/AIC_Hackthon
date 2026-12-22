"""NUCLEAR TEST: Does `dt_next = t_{i+1} - t_i` (same rider!) reveal `delivery_minutes_i` AND unmask the 0.28x bimodal mode?!!"""
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v6 import NavapurPhysicsV6, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        pred = m6.forward_components(b6, soft_cross=False)["pred"].numpy()

    tr_c = tr.copy()
    tr_c["p6"] = pred
    tr_c["res"] = y - pred
    tr_c["is_f0"] = (folds == 0).astype(int)
    tr_c["is_tr"] = 1
    te_c = te.copy()
    te_c["p6"] = np.nan
    te_c["res"] = np.nan
    te_c["is_f0"] = 0
    te_c["is_tr"] = 0
    full = pd.concat([tr_c, te_c], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0

    # Sort full timeline by true_rider_id + ts_min (100% unsupervised timestamps!)
    full = full.sort_values(["true_rider_id", "ts_min"]).reset_index(drop=True)
    g = full.groupby(["true_rider_id", "day_idx_int"])
    full["dt_prev"] = full["ts_min"] - g["ts_min"].shift(1)
    full["dt_next"] = g["ts_min"].shift(-1) - full["ts_min"]
    full["next_rx"] = g["rx_km"].shift(-1)
    full["next_ry"] = g["ry_km"].shift(-1)
    full["prev_dx"] = g["dx_km"].shift(1)
    full["prev_dy"] = g["dy_km"].shift(1)
    full["dh_prev"] = np.hypot(full["rx_km"] - full["prev_dx"], full["ry_km"] - full["prev_dy"])
    full["dh_next"] = np.hypot(full["next_rx"] - full["dx_km"], full["next_ry"] - full["dy_km"])
    full["next_y"] = g[TARGET_COL].shift(-1)
    full["prev_y"] = g[TARGET_COL].shift(1)
    full["order_in_day"] = g.cumcount()
    full["n_in_day"] = g["ts_min"].transform("size")
    full["next_is_last"] = (full["dt_next"].isna()).astype(int)

    # 1. PURE RIDERS (check exact relation between `delivery_minutes_i` and `dt_next`!!)
    grp_k = full.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    full["is_pure"] = full.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & full["partner"].isin(["P1_YMD", "P3_ISO"])

    print("=== 1. PURE RIDERS (ALL TRAIN): `delivery_minutes` vs `dt_next`!! ===")
    p_all = full[(full["is_tr"] == 1) & full["is_pure"] & full["dt_next"].notna()].copy()
    p_all["gap_after_deliv"] = p_all["dt_next"] - p_all[TARGET_COL]
    print(f"  n={len(p_all)}, corr(y, dt_next)={p_all[TARGET_COL].corr(p_all['dt_next']):+.4f}, corr(res, dt_next)={p_all['res'].corr(p_all['dt_next']):+.4f}")
    print(f"  P(dt_next < y) = {(p_all['dt_next'] < p_all[TARGET_COL]).mean():.4f} | P(dt_next < y - 10) = {(p_all['dt_next'] < p_all[TARGET_COL] - 10).mean():.4f}")
    print("  quantiles of (dt_next - y):", p_all["gap_after_deliv"].quantile([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]).round(1).to_dict())
    print("  Compare quantiles of (dt_prev - prev_y):", (p_all["dt_prev"] - p_all["prev_y"]).dropna().quantile([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]).round(1).to_dict())
    print("  P(dt_next < 0.9 * y) by hour_int:", p_all.groupby("hour_int").apply(lambda s: round(float((s["dt_next"] < 0.9 * s[TARGET_COL]).mean()), 3), include_groups=False).to_dict())

    # Print `dt_next` vs `y` on ALL TRAIN pure riders in `dt_next` bins!
    bins = [0, 15, 25, 35, 45, 55, 70, 90, 120, 200, 1500]
    p_all["dt_nb"] = pd.cut(p_all["dt_next"], bins=bins)
    print("\n  ALL TRAIN PURE RIDERS by `dt_next`:")
    print(p_all.groupby("dt_nb", observed=False).agg(
        n=("id", "size"),
        y_mean=(TARGET_COL, "mean"),
        y_max=(TARGET_COL, "max"),
        y_q90=(TARGET_COL, lambda s: s.quantile(0.9)),
        res_mean=("res", "mean"),
        res_std=("res", "std"),
        pct_ov=("gap_after_deliv", lambda s: (s < 0).mean()),
    ).round(3).to_string())

    # 2. NUCLEAR TEST: CHECK THE BIMODAL FAST-MODE RIDERS (`20, 33, 39, 89, 90, 113, 72, 21`)!!
    print("\n=== 2. NUCLEAR TEST ON BIMODAL RIDERS (20, 33, 39, 89, 90, 113, 72): `dt_next` vs FAST/NORMAL MODE!! ===")
    bim = full[(full["is_tr"] == 1) & full["true_rider_id"].isin([20, 33, 39, 89, 90, 113, 72])].copy()
    # Define bimodal normal vs fast: in v6, `pred` is the weighted mean, so normal is res > +8 (or y/p > 1.2) and fast is res < -2!
    # Better: compute exact `y` vs `dt_next` AUC for `res > 10` (normal/slow mode)!!
    bim_ok = bim[bim["dt_next"].notna()].copy()
    bim_ok["is_slow"] = (bim_ok["res"] > 10.0).astype(int)
    print(f"  Pooled bimodal riders (n={len(bim_ok)}, is_slow={bim_ok['is_slow'].mean():.3f}):")
    print(f"    AUC(dt_next -> is_slow) = {roc_auc_score(bim_ok['is_slow'], bim_ok['dt_next']):.4f}")
    print(f"    AUC(dt_next - p6 -> is_slow) = {roc_auc_score(bim_ok['is_slow'], bim_ok['dt_next'] - bim_ok['p6']):.4f}")
    print(f"    AUC(dh_next -> is_slow) = {roc_auc_score(bim_ok['is_slow'], bim_ok['dh_next'].fillna(0)):.4f}")
    print(f"    AUC(dt_prev -> is_slow) = {roc_auc_score(bim_ok['is_slow'], bim_ok['dt_prev'].fillna(500)):.4f}")
    print(f"    AUC(order_in_day -> is_slow) = {roc_auc_score(bim_ok['is_slow'], bim_ok['order_in_day']):.4f}")

    # Exact per-rider breakdown for rider 20 (EV, pure, rmse=15.4!) and rider 89 (bicycle, pure, rmse=11.5!)
    for rid in [20, 89, 90, 33, 39]:
        sub = bim_ok[bim_ok["true_rider_id"] == rid]
        if len(sub) < 50:
            continue
        auc_n = roc_auc_score(sub["is_slow"], sub["dt_next"]) if sub["is_slow"].nunique() == 2 else np.nan
        print(f"\n  RIDER {rid} (n={len(sub)}, veh={sub['vehicle'].iloc[0]}, slow_rate={sub['is_slow'].mean():.3f}, AUC(dt_next)={auc_n:.4f}):")
        sb = pd.cut(sub["dt_next"], bins=[0, 25, 45, 65, 90, 140, 1500])
        print(sub.groupby(sb, observed=False).agg(
            n=("id", "size"),
            slow_rate=("is_slow", "mean"),
            y_mean=(TARGET_COL, "mean"),
            res_mean=("res", "mean"),
            res_std=("res", "std"),
            p_ov=("dt_next", lambda s: (s < sub.loc[s.index, TARGET_COL]).mean()),
        ).round(3).to_string())

    # 3. ALSO CHECK `dt_next` ON `is_slow=0` vs `is_slow=1` FOR `rid=20`! (Print 15 rows sorted by `dt_next`!)
    s20 = full[(full["is_tr"] == 1) & (full["true_rider_id"] == 20) & full["dt_next"].notna()].copy()
    print("\n  RIDER 20 (EV, pure!) rows sorted by `y` (top 12 slowest vs 12 fastest when dt_next < 90):")
    print("   Slowest (y>80):")
    print(s20[s20[TARGET_COL] > 80][["day_idx_int","hour_float","dist_clean_km",TARGET_COL,"p6","res","dt_prev","dt_next","dh_prev","dh_next"]].head(10).round(2).to_string())
    print("   Fastest (y<25):")
    print(s20[s20[TARGET_COL] < 25][["day_idx_int","hour_float","dist_clean_km",TARGET_COL,"p6","res","dt_prev","dt_next","dh_prev","dh_next"]].head(10).round(2).to_string())

    # 4. CHECK `rider_busy`: if `dt_prev < prev_y` (rider STILL delivering prev order!), does `delivery_minutes` ADD `(prev_y - dt_prev)`?!
    print("\n=== 4. RIDER OVERLAP / WAIT-TIME TEST: `y` vs `prev_y - dt_prev` (PURE RIDERS!) ===")
    ov = full[(full["is_tr"] == 1) & full["is_pure"] & full["prev_y"].notna()].copy()
    ov["prev_rem"] = ov["prev_y"] - ov["dt_prev"]
    ob = pd.cut(ov["prev_rem"], bins=[-1500, -60, -20, 0, 10, 20, 40, 200])
    print(ov.groupby(ob, observed=False).agg(n=("id", "size"), res_mean=("res", "mean"), res_std=("res", "std"), dh_m=("dh_prev", "mean")).round(3).to_string())

    # 5. CHECK `gap_after_deliv` = `dt_next - y` across ALL PURE RIDERS (including `dt_next < 60`!)
    #    Check exact correlation between `y` and `dt_next` controlling for `p6`!! (i.e. `res` vs `dt_next - p6`!)
    print("\n=== 5. PARTIAL CHECK: DOES `dt_next` PREDICT `res` EVEN AT FIXED `p6` AND FIXED `hour_int`? ===")
    p_f0 = full[(full["is_f0"] == 1) & full["is_pure"] & full["dt_next"].notna()].copy()
    print(f"  Pure Fold-0 val (n={len(p_f0)}): corr(res, dt_next)={p_f0['res'].corr(p_f0['dt_next']):+.4f}, corr(res, dt_next - p6)={p_f0['res'].corr(p_f0['dt_next'] - p_f0['p6']):+.4f}")
    # Compare across hour 12-14, 18-21, and non-peak!
    for lbl, m in [
        ("lunch 12-14", p_f0["hour_int"].between(12, 14)),
        ("dinner 18-21", p_f0["hour_int"].between(18, 21)),
        ("off-peak", ~p_f0["hour_int"].isin([12,13,14,18,19,20,21])),
    ]:
        s = p_f0[m]
        print(f"    {lbl:12s} (n={len(s):4d}): corr(res, dt_next)={s['res'].corr(s['dt_next']):+.4f}, corr(res, dt_prev)={s['res'].corr(s['dt_prev'].fillna(200)):+.4f}, corr(res, y_next)={s['res'].corr(s['next_y'].fillna(s['res'].mean())):+.4f}")


if __name__ == "__main__":
    main()
