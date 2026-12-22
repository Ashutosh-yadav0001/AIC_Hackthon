"""Pinpoint the exact cold-start / idle-gap / dispatch-busy / deadhead / dt_next mechanism on PURE non-bimodal riders vs bimodal riders!"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, TARGET_COL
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
        trv = o6["travel"].numpy()
        day_m = np.exp(o6["day_tot"].numpy())

    tr_c = tr.copy()
    tr_c["p6"] = pred
    tr_c["trv"] = trv
    tr_c["day_mult"] = day_m
    tr_c["res"] = y - pred
    tr_c["is_tr"] = 1
    te_c = te.copy()
    for c in ["p6", "trv", "day_mult", "res"]:
        te_c[c] = np.nan
    te_c["is_tr"] = 0
    full = pd.concat([tr_c, te_c], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0
    full = full.sort_values(["true_rider_id", "ts_min"]).reset_index(drop=True)

    # Full multi-day gaps (across midnight too!)
    ga = full.groupby("true_rider_id")
    full["dt_prev_any"] = full["ts_min"] - ga["ts_min"].shift(1)
    full["dt_next_any"] = ga["ts_min"].shift(-1) - full["ts_min"]
    full["prev_dx_any"] = ga["dx_km"].shift(1)
    full["prev_dy_any"] = ga["dy_km"].shift(1)
    full["dh_pd_any"] = np.hypot(full["rx_km"] - full["prev_dx_any"], full["ry_km"] - full["prev_dy_any"])
    full["dh_pp_any"] = np.hypot(full["rx_km"] - ga["rx_km"].shift(1), full["ry_km"] - ga["ry_km"].shift(1))
    full["ord_in_day"] = full.groupby(["true_rider_id", "day_idx_int"]).cumcount()
    full["is_first_day"] = (full["ord_in_day"] == 0).astype(int)
    # Distance to city center & rider avg
    full["prev_y_any"] = ga[TARGET_COL].shift(1)
    full["prev_p6_any"] = ga["p6"].shift(1)

    # Isolate pure single riders (P1+P3) AND split into NORMAL (rider rmse < 6.0) vs BIMODAL (rider rmse >= 7.0)!
    grp_k = full.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    full["is_pure"] = full.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & full["partner"].isin(["P1_YMD", "P3_ISO"])
    r_rmse = full[full["is_tr"] == 1].groupby("true_rider_id")["res"].apply(lambda s: float(np.sqrt(np.mean(s**2))))
    full["r_rmse"] = full["true_rider_id"].map(r_rmse)

    norm = full[(full["is_tr"] == 1) & full["is_pure"] & (full["r_rmse"] < 6.0)].copy()
    print(f"PURE NORMAL RIDERS (rmse<6.0): n={len(norm)}, n_riders={norm['true_rider_id'].nunique()}, overall_rmse={np.sqrt(np.mean(norm['res']**2)):.4f}")

    # 1. Exact `dt_prev_any` curve on PURE NORMAL RIDERS (including >1440m = across midnight!)
    print("\n=== 1. PURE NORMAL RIDERS: `res` BY `dt_prev_any` (MIN, ACROSS MIDNIGHT!) ===")
    bins = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600, 1000, 2000, 10000]
    norm["pb"] = pd.cut(norm["dt_prev_any"], bins=bins)
    print(norm.groupby("pb", observed=False).agg(
        n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"),
        p_first=("is_first_day", "mean"), dh_pd=("dh_pd_any", "mean"),
        day_m=("day_mult", "mean"), hr_m=("hour_float", "mean"),
    ).round(3).to_string())

    # 2. Separate `is_first_day` vs `dt_prev_any`!! (At dt_prev_any in 300..600m: same day vs next day!)
    print("\n=== 2. IS IT `is_first_day` (CALENDAR DAY) OR `dt_prev_any > 180m` (IDLE GAP)? ===")
    for lo, hi in [(180, 360), (360, 600), (600, 1000), (1000, 2000)]:
        s = norm[(norm["dt_prev_any"] >= lo) & (norm["dt_prev_any"] < hi)]
        print(f"  dt_prev [{lo:4d},{hi:4d}):", s.groupby("is_first_day")["res"].agg(["size", "mean"]).round(3).to_dict("index"))

    # 3. Check `is_first_day == 1` vs `== 0` by VEHICLE, PARTNER, RAIN (day_mult > 1.2), and DIST_KM!!
    print("\n=== 3. `is_first_day == 1` EFFECT BY VEHICLE, PARTNER, RAIN, DIST_KM (PURE NORMAL!) ===")
    for col, cuts in [
        ("vehicle", norm["vehicle"]),
        ("partner", norm["partner"]),
        ("is_rain", (norm["day_mult"] > 1.25).astype(int)),
        ("dist_bin", pd.cut(norm["dist_clean_km"], [0, 1.5, 3.0, 5.0, 15.0])),
        ("hour_blk", pd.cut(norm["hour_int"], [-1, 10, 14, 17, 23])),
    ]:
        g_t = norm.groupby([cuts, "is_first_day"], observed=False)["res"].agg(["size", "mean"]).unstack()
        g_t["diff"] = g_t[("mean", 1)] - g_t[("mean", 0)]
        print(f"  by {col}:")
        print(g_t.round(3).to_string())

    # 4. CHECK `res` BY `dh_pd_any` WHEN `dt_prev_any < 150` vs `>= 150` vs `is_first_day == 1`!!
    print("\n=== 4. `res` BY `dh_pd_any` (AND `res` OF FIRST ORDER OF DAY BY `r_rad_km`, `dist_clean_km`, `dh_pd_any`!) ===")
    s0 = norm[norm["is_first_day"] == 1]
    print("  is_first_day==1 corrs:", {c: round(float(s0["res"].corr(s0[c])), 4) for c in ["dist_clean_km", "dh_pd_any", "r_rad_km", "day_mult", "hour_float", "trv", "dt_prev_any"]})
    # Check pure `dt_prev < 150`:
    s1 = norm[(norm["is_first_day"] == 0) & (norm["dt_prev_any"] >= 150)]
    print(f"  same-day dt_prev>=150 (n={len(s1)}): mean={s1['res'].mean():+.3f}, corrs:", {c: round(float(s1["res"].corr(s1[c])), 4) for c in ["dist_clean_km", "dh_pd_any", "day_mult", "dt_prev_any", "trv"]})

    # 5. CHECK `dt_next_any` ON PURE NORMAL RIDERS (controlled for hour_int & dist_clean_km!)
    print("\n=== 5. PURE NORMAL RIDERS: `res` BY `dt_next_any` AND `dt_next_any - p6` ===")
    nb = pd.cut(norm["dt_next_any"], bins=[0, 10, 20, 30, 45, 60, 90, 150, 300, 10000])
    print(norm.groupby(nb, observed=False).agg(n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"), y_m=(TARGET_COL, "mean"), p_m=("p6", "mean")).round(3).to_string())

    # 6. CHECK `dt_prev_any < 45` WHEN `ord_in_day > 0` FOR `dt_prev` (IS IT LITERALLY `rider_is_cold` OR `rider_busy_wait`?!)
    print("\n=== 6. PURE NORMAL: `res` BY `dt_prev_any - prev_y_any` (WHEN `prev_y_any` EXISTS & `dt_prev < 120`!) ===")
    s_ov = norm[(norm["dt_prev_any"] < 120) & norm["prev_y_any"].notna()].copy()
    s_ov["rem"] = s_ov["prev_y_any"] - s_ov["dt_prev_any"]
    rb = pd.cut(s_ov["rem"], bins=[-120, -40, -20, -10, 0, 10, 20, 30, 50, 150])
    print(s_ov.groupby(rb, observed=False).agg(n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"), dt_m=("dt_prev_any", "mean")).round(3).to_string())
    # Exact linear check of `res` vs `is_first_day`, `dh_pd`, `dt_prev`!
    print("\n  FIRST ORDER OF DAY (is_first_day=1) vs LATER BY `norm['dist_clean_km']` & `res_ratio = res / p6` — IS IT ADDITIVE OR MULTIPLICATIVE?!")
    for lbl, col in [("res_add", norm["res"]), ("res_div_trv", norm["res"] / (norm["trv"] + 1.0))]:
        print(f"    {lbl:12s}: first={col[norm['is_first_day']==1].mean():+.4f} vs later={col[norm['is_first_day']==0].mean():+.4f}")

    # 7. Check `dt_prev_any` histogram for `is_first_day==1` AND `res` on **`is_first_day == 1` vs `is_first_day == 0` for `P2_DMY` and `P1_YMD` collided**!
    print("\n=== 7. CHECK `ord_in_day == 0` FOR `res` vs `PREVIOUS-DAY` `day_idx`, `r_pos`, `vehicle`! ===")
    # Wait: check `res` for `ord_in_day == 0, 1, 2, 3, 4, 5+` on PURE NORMAL riders (including `dt_prev_any < 180` vs `>= 180`)!
    print(norm.groupby(norm["ord_in_day"].clip(0, 6)).agg(n=("id", "size"), res_m=("res", "mean"), res_s=("res", "std"), dt_m=("dt_prev_any", "median"), dh_m=("dh_pd_any", "median")).round(2).to_string())

    # 8. WAIT A SECOND! CHECK `prev_dh_pd` ON `ord_in_day == 0`!! (Is `dh_pd_any` on day d -> d+1 random 8 km? Check `res` vs `dist(rest, median_rest)`!)
    print("\n=== 8. `res` FOR `ord_in_day == 0` vs `ord_in_day > 0` AT `dh_pd_any` BINS ===")
    norm["dhb"] = pd.cut(norm["dh_pd_any"], bins=[0, 1.5, 3, 5, 8, 12, 25])
    print("  ord==0:", norm[norm["ord_in_day"] == 0].groupby("dhb", observed=False)["res"].agg(["size", "mean"]).round(2).to_dict("index"))
    print("  ord>=1:", norm[norm["ord_in_day"] >= 1].groupby("dhb", observed=False)["res"].agg(["size", "mean"]).round(2).to_dict("index"))


if __name__ == "__main__":
    main()
