"""Decode the EXACT live rider-pool dispatch simulator using PURE single riders (P1_moto35, P1_scoo28, P3_rid5, RIDER 20)!"""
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
    y = tr[TARGET_COL].to_numpy(np.float64)

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        o6 = m6.forward_components(b6, soft_cross=False)
        pred = o6["pred"].numpy()
        travel = o6["travel"].numpy()
        prep = o6["prep_rest"].numpy()

    tr_c = tr.copy()
    tr_c["p6"] = pred
    tr_c["trv"] = travel
    tr_c["prep"] = prep
    tr_c["res"] = y - pred
    tr_c["is_tr"] = 1
    te_c = te.copy()
    for c in ["p6", "trv", "prep", "res"]:
        te_c[c] = np.nan
    te_c["is_tr"] = 0
    full = pd.concat([tr_c, te_c], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0
    full = full.sort_values(["true_rider_id", "ts_min"]).reset_index(drop=True)
    g = full.groupby(["true_rider_id", "day_idx_int"])
    full["dt_prev"] = full["ts_min"] - g["ts_min"].shift(1)
    full["dt_next"] = g["ts_min"].shift(-1) - full["ts_min"]
    full["prev_y"] = g[TARGET_COL].shift(1)
    full["next_y"] = g[TARGET_COL].shift(-1)
    full["prev_rx"] = g["rx_km"].shift(1)
    full["prev_ry"] = g["ry_km"].shift(1)
    full["prev_dx"] = g["dx_km"].shift(1)
    full["prev_dy"] = g["dy_km"].shift(1)
    full["next_rx"] = g["rx_km"].shift(-1)
    full["next_ry"] = g["ry_km"].shift(-1)
    full["prev_rest"] = g["rest_id"].shift(1)
    full["prev_drop"] = g["drop_id"].shift(1)
    full["dh_pd"] = np.hypot(full["rx_km"] - full["prev_dx"], full["ry_km"] - full["prev_dy"])
    full["dh_pp"] = np.hypot(full["rx_km"] - full["prev_rx"], full["ry_km"] - full["prev_ry"])
    full["dh_pd_next"] = np.hypot(full["next_rx"] - full["dx_km"], full["next_ry"] - full["dy_km"])
    full["prev_res"] = g["res"].shift(1)
    full["next_res"] = g["res"].shift(-1)
    full["prev_p6"] = g["p6"].shift(1)
    full["next_p6"] = g["p6"].shift(-1)
    full["ord_in_day"] = g.cumcount()

    # 1. Print 10 consecutive orders on a busy day for pure P1 motorcycle|35 rider!
    grp_k = full.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    full["is_pure"] = full.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & full["partner"].isin(["P1_YMD", "P3_ISO"])

    p1_m35 = full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 35)]
    rid_m35 = int(p1_m35["true_rider_id"].iloc[0])
    print(f"=== 1. FULL SINGLE-DAY TIMELINE: P1 moto|35 (rid={rid_m35}, busiest day!) ===")
    busiest = p1_m35["day_idx_int"].value_counts().index[0]
    day_df = p1_m35[p1_m35["day_idx_int"] == busiest][["hour_float", "dt_prev", "dt_next", "dh_pd", "dh_pp", "dist_clean_km", "rest_id", "drop_id", TARGET_COL, "p6", "res"]]
    print(f"  day_idx={busiest}, n={len(day_df)}:")
    print(day_df.round(2).to_string())

    # 2. Check STACKED/OVERLAPPING orders (`dt_next < 15m`) on PURE riders!
    print("\n=== 2. CHECK `dt_next < 15m` ON PURE RIDERS (SAME REST? SAME DROP? `res` vs `dt_next`!) ===")
    stk = full[(full["is_tr"] == 1) & full["is_pure"] & (full["dt_next"] < 15)].copy()
    print(f"  n={len(stk)}, same_rest={(stk['rest_id'] == stk['rest_id'].shift(-1)).mean():.3f} (check shift!), med dh_pd_next={stk['dh_pd_next'].median():.2f} km")
    # Compute exact same_rest using groupby
    full["next_rest"] = g["rest_id"].shift(-1)
    full["next_drop"] = g["drop_id"].shift(-1)
    stk = full[(full["is_tr"] == 1) & full["is_pure"] & (full["dt_next"] < 15)].copy()
    print(f"  EXACT same_rest={(stk['rest_id']==stk['next_rest']).mean():.3f}, same_drop={(stk['drop_id']==stk['next_drop']).mean():.3f}")
    print(f"  By dt_next < 5m: n={(stk['dt_next']<5).sum()}, res_mean={stk[stk['dt_next']<5]['res'].mean():.3f} | 5-15m: n={(stk['dt_next']>=5).sum()}, res_mean={stk[stk['dt_next']>=5]['res'].mean():.3f}")
    # Print corr(y, next_y) and corr(res, next_res) when dt_next < 15m vs 15..45m!
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 80), (80, 200)]:
        m = (full["is_tr"] == 1) & full["is_pure"] & (full["dt_next"] >= lo) & (full["dt_next"] < hi) & full["next_res"].notna()
        sub = full[m]
        print(f"  dt_next [{lo:2d},{hi:3d}): n={len(sub):4d}, res_m={sub['res'].mean():+.2f}, next_res_m={sub['next_res'].mean():+.2f}, corr(res,next_res)={sub['res'].corr(sub['next_res']):+.3f}, same_drop={(sub['drop_id']==sub['next_drop']).mean():.3f}, med_dh_pd={sub['dh_pd_next'].median():.2f}")

    # 3. CHECK **RIDER 20** & **ALL PURE RIDERS**: `res` vs `dt_prev` AND `ord_in_day == 0` **AND** `res` vs `dt_next - trv`!!
    print("\n=== 3. DISPATCH TIMING LAW: CHECK `(dt_prev - prev_y)` AND `dt_prev` WHEN `ord_in_day > 0`! ===")
    pf = full[(full["is_tr"] == 1) & full["is_pure"] & (full["ord_in_day"] > 0)].copy()
    pf["prev_gap"] = pf["dt_prev"] - pf["prev_y"]
    # Regression of res on [is_first, dt_prev<15, prev_gap, dh_pd, dt_next, log(dt_prev), log(dt_next)]!
    p_all = full[(full["is_tr"] == 1) & full["is_pure"]].copy()
    print("  res mean by `ord_in_day == 0` vs `>0` (pure, ALL TRAIN):")
    print(p_all.groupby(p_all["ord_in_day"] == 0).agg(n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"), y_m=(TARGET_COL, "mean"), p_m=("p6", "mean")).round(3).to_string())

    # Check if `ord_in_day == 0` effect is ALSO true for `hour_int` fixed (e.g. 12:00, 19:00)!
    print("  `ord_in_day == 0` effect at fixed hour blocks:")
    for lbl, hm in [("morning 7-11", p_all["hour_int"].between(7, 11)), ("lunch 12-14", p_all["hour_int"].between(12, 14)), ("aft 15-17", p_all["hour_int"].between(15, 17)), ("dinner 18-22", p_all["hour_int"].between(18, 22))]:
        s = p_all[hm]
        m0 = s[s["ord_in_day"] == 0]["res"]
        m1 = s[s["ord_in_day"] > 0]["res"]
        print(f"    {lbl:13s}: first(n={len(m0):4d})={m0.mean():+.3f} vs later(n={len(m1):4d})={m1.mean():+.3f} (diff={m0.mean()-m1.mean():+.3f})")

    # 4. CHECK EXACTLY: FOR `ord_in_day > 0`, IS `res` LINEAR IN `prev_y - dt_prev` OR `dh_pd` OR `log(dt_prev)`?!
    #    Check BOTH `res` AND `res - prev_res`!
    pf["is_ov_prev"] = (pf["dt_prev"] < pf["prev_y"]).astype(int)
    print("\n  When `prev_y` is known (n=" + str(pf["prev_y"].notna().sum()) + "): `res` by `dt_prev` (controlling for `prev_y`? Check `res` vs `dt_prev` vs `prev_y`!):")
    pb = pd.cut(pf["dt_prev"], bins=[0, 10, 20, 30, 45, 60, 90, 150, 300, 1500])
    print(pf.groupby(pb, observed=False).agg(n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"), dh_pd_m=("dh_pd", "mean"), prev_y_m=("prev_y", "mean"), dt_prev_m=("dt_prev", "mean")).round(2).to_string())

    # 5. CHECK `dh_pd` (prev_drop -> curr_pick) INSIDE `ord_in_day > 0` AT `dt_prev < 30`, `30-90`, `>90`!
    print("\n  Check `res` vs `dh_pd` inside fixed `dt_prev` bands:")
    for lo, hi in [(0, 30), (30, 60), (60, 120), (120, 1500)]:
        s = pf[(pf["dt_prev"] >= lo) & (pf["dt_prev"] < hi) & pf["dh_pd"].notna()]
        db = pd.cut(s["dh_pd"], bins=[0, 2, 4, 7, 25])
        print(f"    dt_prev [{lo:3d},{hi:4d}) (n={len(s):4d}, corr={s['res'].corr(s['dh_pd']):+.3f}):", s.groupby(db, observed=False)["res"].mean().round(2).to_dict())

    # 6. CHECK **EXACT** `dt_next` EFFECT ON **ALL** `RIDER 20` ORDERS (`slow_mode` = `y/p6` or `res`) CONTROLLING FOR `p6`!!
    r20 = full[(full["is_tr"] == 1) & (full["true_rider_id"] == 20)].copy()
    r20["is_first"] = (r20["ord_in_day"] == 0).astype(int)
    print("\n=== 4. RIDER 20 (PURE EV BIMODAL!) `res` BY `dt_prev`, `dt_next`, `ord_in_day`, `dh_pd`, `dh_pd_next` ===")
    print("  by ord_in_day==0:", r20.groupby("is_first")["res"].agg(["size", "mean", "std"]).round(2).to_dict("index"))
    r20_ok = r20[r20["dt_next"].notna() & r20["dt_prev"].notna()].copy()
    print(f"  RIDER 20 corrs (n={len(r20_ok)}): dt_prev={r20_ok['res'].corr(r20_ok['dt_prev']):+.3f}, dt_next={r20_ok['res'].corr(r20_ok['dt_next']):+.3f}, dh_pd={r20_ok['res'].corr(r20_ok['dh_pd']):+.3f}, dh_next={r20_ok['res'].corr(r20_ok['dh_pd_next']):+.3f}, prev_y={r20_ok['res'].corr(r20_ok['prev_y'].fillna(0)):+.3f}, next_y={r20_ok['res'].corr(r20_ok['next_y'].fillna(0)):+.3f}")
    # Check `prev_order_done` = `prev_ts + prev_y` vs `curr_ts`!
    r20_p = r20[r20["prev_y"].notna()].copy()
    print(f"  RIDER 20 `dt_prev - prev_y` quantiles:", (r20_p["dt_prev"] - r20_p["prev_y"]).quantile([0.05, 0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict())
    print(f"  RIDER 20 `res` by `(dt_next - p6)`!!:")
    b_gap = pd.cut(r20["dt_next"] - r20["p6"], bins=[-200, -10, 0, 10, 25, 50, 100, 1500])
    print(r20.groupby(b_gap, observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())


if __name__ == "__main__":
    main()
