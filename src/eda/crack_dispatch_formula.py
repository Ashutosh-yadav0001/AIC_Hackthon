"""Reverse-engineer the EXACT mathematical formula of `dt_prev`, `dh_pd`, `prev_busy`, `dt_next` on pure normal riders!"""
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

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
        prep = o6["prep_rest"].numpy()
        dm = np.exp(o6["day_tot"].numpy())
        hl = np.exp(o6["h_log"].numpy())

    tr_c = tr.copy()
    tr_c["p6"], tr_c["trv"], tr_c["prep"], tr_c["day_m"], tr_c["h_m"] = pred, trv, prep, dm, hl
    tr_c["res"] = y - pred
    tr_c["is_tr"] = 1
    te_c = te.copy()
    for c in ["p6", "trv", "prep", "day_m", "h_m", "res"]:
        te_c[c] = np.nan
    te_c["is_tr"] = 0
    full = pd.concat([tr_c, te_c], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0
    full = full.sort_values(["true_rider_id", "ts_min"]).reset_index(drop=True)

    ga = full.groupby("true_rider_id")
    full["dt_prev"] = full["ts_min"] - ga["ts_min"].shift(1)
    full["dt_next"] = ga["ts_min"].shift(-1) - full["ts_min"]
    full["dh_pd"] = np.hypot(full["rx_km"] - ga["dx_km"].shift(1), full["ry_km"] - ga["dy_km"].shift(1))
    full["dh_next"] = np.hypot(ga["rx_km"].shift(-1) - full["dx_km"], ga["ry_km"].shift(-1) - full["dy_km"])
    full["prev_y"] = ga[TARGET_COL].shift(1)
    full["prev_p6"] = ga["p6"].shift(1)
    full["prev_rest_same"] = (full["rest_id"] == ga["rest_id"].shift(1)).astype(float)
    full["ord_in_day"] = full.groupby(["true_rider_id", "day_idx_int"]).cumcount()
    full["is_first"] = (full["ord_in_day"] == 0).astype(float)
    full["log_dt_prev"] = np.log1p(full["dt_prev"].clip(0, 10000))
    full["log_dt_next"] = np.log1p(full["dt_next"].clip(0, 10000))
    # Distance from city center? Or rider's median restaurant?
    full["prev_busy_rem_y"] = np.maximum(0.0, full["prev_y"] - full["dt_prev"])
    full["prev_busy_rem10"] = np.maximum(0.0, full["prev_y"] - 10.0 - full["dt_prev"])
    full["prev_busy_rem_prep"] = np.maximum(0.0, full["prev_y"] - full["prep"] - full["dt_prev"])
    # Check rider's total order count in a trailing window [t-60m, t), [t-120m, t), [t-180m, t), [t-360m, t)!!
    # (OH!! WHAT IF IT'S A *RIDER FATIGUE / WARMTH / ROLLING ORDER COUNT* IN [t-W, t)?!)
    ts_all = full["ts_min"].to_numpy()
    rid_all = full["true_rider_id"].to_numpy()
    r_cnt_60 = np.zeros(len(full), dtype=np.float32)
    r_cnt_120 = np.zeros(len(full), dtype=np.float32)
    r_cnt_240 = np.zeros(len(full), dtype=np.float32)
    r_cnt_480 = np.zeros(len(full), dtype=np.float32)
    r_cnt_prev_d = np.zeros(len(full), dtype=np.float32)
    r_sum_rem = np.zeros(len(full), dtype=np.float32)
    r_exp_30 = np.zeros(len(full), dtype=np.float32)
    r_exp_180 = np.zeros(len(full), dtype=np.float32)
    for _, idx in full.groupby("true_rider_id").groups.items():
        ia = np.sort(np.asarray(idx))
        ts = ts_all[ia]
        n = len(ts)
        j60 = j120 = j240 = j480 = j1440 = 0
        e30 = e180 = 0.0
        for i in range(n):
            ti = ts[i]
            if i > 0:
                dt = ti - ts[i - 1]
                e30 = (e30 + 1.0) * np.exp(-dt / 30.0)
                e180 = (e180 + 1.0) * np.exp(-dt / 180.0)
            while ts[j60] < ti - 60:
                j60 += 1
            while ts[j120] < ti - 120:
                j120 += 1
            while ts[j240] < ti - 240:
                j240 += 1
            while ts[j480] < ti - 480:
                j480 += 1
            while ts[j1440] < ti - 1440:
                j1440 += 1
            r_cnt_60[ia[i]] = i - j60
            r_cnt_120[ia[i]] = i - j120
            r_cnt_240[ia[i]] = i - j240
            r_cnt_480[ia[i]] = i - j480
            r_cnt_prev_d[ia[i]] = i - j1440
            r_exp_30[ia[i]] = e30
            r_exp_180[ia[i]] = e180
    full["r_cnt_60"] = r_cnt_60
    full["r_cnt_120"] = r_cnt_120
    full["r_cnt_240"] = r_cnt_240
    full["r_cnt_480"] = r_cnt_480
    full["r_cnt_prev_d"] = r_cnt_prev_d
    full["r_exp_30"] = r_exp_30
    full["r_exp_180"] = r_exp_180

    # Also test: distance to rider's *previous drop* weighted by recency? Wait: check `dt_prev > 180` AND `dh_pd`!
    grp_k = full.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    full["is_pure"] = full.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & full["partner"].isin(["P1_YMD", "P3_ISO"])
    r_rmse = full[full["is_tr"] == 1].groupby("true_rider_id")["res"].apply(lambda s: float(np.sqrt(np.mean(s**2))))
    full["r_rmse"] = full["true_rider_id"].map(r_rmse)

    norm = full[(full["is_tr"] == 1) & full["is_pure"] & (full["r_rmse"] < 6.0) & full["dt_prev"].notna() & full["dt_next"].notna()].copy()
    print(f"Pure normal (n={len(norm)}), base RMSE = {np.sqrt(np.mean(norm['res']**2)):.4f}")

    # 1. Univariate correlations!
    print("\n=== 1. UNIVARIATE CORRS WITH `res` (PURE NORMAL RIDERS!) ===")
    feats = [
        "log_dt_prev", "log_dt_next", "dh_pd", "dh_next", "is_first", "ord_in_day",
        "r_cnt_60", "r_cnt_120", "r_cnt_240", "r_cnt_480", "r_cnt_prev_d", "r_exp_30", "r_exp_180",
        "prev_busy_rem_y", "prev_busy_rem10", "prev_busy_rem_prep", "prev_rest_same",
    ]
    for f in feats:
        ok = norm[f].notna()
        print(f"  {f:20s}: corr={norm.loc[ok, 'res'].corr(norm.loc[ok, f]):+.4f}")

    # 2. Check **2D** table: `dt_prev` band × `dh_pd` band!! (Kills confounding!)
    print("\n=== 2. 2D TABLE: `res` BY `dt_prev` × `dh_pd` (IS `dt_prev` CONFOUNDED WITH `dh_pd` OR SEPARATE?!) ===")
    norm["pb"] = pd.cut(norm["dt_prev"], [0, 15, 60, 180, 600, 10000])
    norm["db"] = pd.cut(norm["dh_pd"], [0, 2, 4, 7, 25])
    piv_m = norm.pivot_table(index="pb", columns="db", values="res", aggfunc="mean", observed=False)
    piv_n = norm.pivot_table(index="pb", columns="db", values="res", aggfunc="size", observed=False)
    print("Mean res:")
    print(piv_m.round(2).to_string())
    print("Counts:")
    print(piv_n.to_string())

    # 3. Check **2D** table: `r_cnt_240` (orders in last 4h!) vs `res`!
    print("\n=== 3. `res` BY `r_cnt_240` (0, 1, 2, 3, 4, 5+) AND `log_dt_prev`!! ===")
    print(norm.groupby(norm["r_cnt_240"].clip(0, 6))["res"].agg(["size", "mean", "std"]).round(3).to_string())

    # 4. Fit multivariate Ridge on `res` with ALL features (5-fold check inside pure normal!)
    print("\n=== 4. MULTIVARIATE REGRESSION COEFFICIENTS (standardized + raw!) ===")
    reg_cols = [
        "log_dt_prev", "dh_pd", "is_first", "r_cnt_120", "r_cnt_480", "r_exp_30",
        "prev_busy_rem_prep", "log_dt_next", "dh_next",
    ]
    sub = norm.dropna(subset=reg_cols).copy()
    sub["busy_gt0"] = (sub["prev_busy_rem_prep"] > 0).astype(float)
    sub["dh_x_long"] = sub["dh_pd"] * (sub["dt_prev"] > 120).astype(float)
    sub["dh_x_short"] = sub["dh_pd"] * (sub["dt_prev"] <= 120).astype(float)
    sub["idle_x_h"] = (sub["log_dt_prev"] - 4.0) * sub["h_m"]
    sub["idle_x_dm"] = (sub["log_dt_prev"] - 4.0) * sub["day_m"]
    use_c = reg_cols + ["busy_gt0", "dh_x_long", "dh_x_short", "idle_x_h", "idle_x_dm"]
    X = sub[use_c].to_numpy(np.float64)
    yv = sub["res"].to_numpy(np.float64)
    # 50/50 split check
    Xtr, ytr, Xva, yva = X[::2], yv[::2], X[1::2], yv[1::2]
    m_z = Xtr.mean(0)
    s_z = Xtr.std(0) + 1e-8
    rg = Ridge(alpha=10.0).fit((Xtr - m_z) / s_z, ytr)
    pva = rg.predict((Xva - m_z) / s_z)
    print(f"  Pure normal holdout RMSE: before={np.sqrt(np.mean(yva**2)):.4f} -> after={np.sqrt(np.mean((yva-pva)**2)):.4f} (delta={np.sqrt(np.mean((yva-pva)**2)) - np.sqrt(np.mean(yva**2)):+.4f})")
    for c, w in zip(use_c, rg.coef_):
        print(f"    {c:20s}: std_coef = {w:+.4f}")

    # 5. Check **WAIT**: `idle_penalty` = `dh_pd` when `r_prev` -> `r_curr`!! Wait: what is the slope of `res` vs `dh_pd` at `dt_prev > 600` (`min/km`)?!
    print("\n=== 5. EXACT `min/km` SLOPE OF `res` ON `dh_pd` AT `dt_prev > 180` BY VEHICLE!! ===")
    for v, gv in norm[norm["dt_prev"] > 180].groupby("vehicle"):
        sl, ic = np.polyfit(gv["dh_pd"], gv["res"], 1)
        print(f"  {v:10s} (n={len(gv):4d}): res = {ic:+.2f} + {sl:+.3f} * dh_pd_km (corr={gv['res'].corr(gv['dh_pd']):+.3f})")

    # 6. Check **`res` vs `dt_prev` AT FIXED `dh_pd < 2.0 km`!!** (Kills `dh_pd` confounding completely!)
    print("\n=== 6. `res` vs `dt_prev` WHEN `dh_pd < 2.0 km` vs `dh_pd >= 6.0 km` ===")
    for lbl, mm in [("dh_pd < 2km", norm["dh_pd"] < 2.0), ("dh_pd 2-5km", norm["dh_pd"].between(2, 5)), ("dh_pd >= 6km", norm["dh_pd"] >= 6.0)]:
        s = norm[mm]
        b = pd.cut(s["dt_prev"], [0, 15, 60, 180, 600, 10000])
        print(f"  {lbl:12s} (n={len(s):4d}):", s.groupby(b, observed=False)["res"].mean().round(2).to_dict())

    # 7. ALSO CHECK: **IS IT `dist_from_PREV_DROP` WITH `dt_prev` DECAY — I.E. `dt_prev` CONTROLS `rider_fatigue`? NO — CHECK `res` BY `r_prev_y - dt_prev` AT `dt_prev < 60`!**
    print("\n=== 7. EXACT `prev_busy` FIT ON `dt_prev < 80` (slope of `res` on `max(0, prev_y - dt_prev - k)`)!! ===")
    sc = norm[(norm["dt_prev"] < 80) & norm["prev_y"].notna()].copy()
    for k in [0, 5, 10, 15, 20]:
        x = np.maximum(0.0, sc["prev_y"].to_numpy() - sc["dt_prev"].to_numpy() - k)
        if np.std(x) > 0:
            print(f"  k={k:2d}: corr={np.corrcoef(x, sc['res'].to_numpy())[0,1]:+.4f}, slope={np.polyfit(x, sc['res'].to_numpy(), 1)[0]:+.4f} min/min")
    # Also check using `prev_p6` (NO test label needed!):
    for k in [0, 5, 10, 15, 20]:
        x = np.maximum(0.0, sc["prev_p6"].to_numpy() - sc["dt_prev"].to_numpy() - k)
        if np.std(x) > 0:
            print(f"  k={k:2d} (prev_p6!): corr={np.corrcoef(x, sc['res'].to_numpy())[0,1]:+.4f}, slope={np.polyfit(x, sc['res'].to_numpy(), 1)[0]:+.4f} min/min")

    # 8. CHECK `res` vs `r_cnt_prev_d` AND `dt_prev > 180` FOR `is_rider_wait`:
    #    CHECK `res` BY `rider_idle_hours` × `hour_int` (does morning `+1.05` vs dinner `+3.29` come from `dt_prev` OR `hour_int`?!)
    print("\n=== 8. `log_dt_prev` EFFECT AT FIXED `hour_blk`!! ===")
    for lbl, hm in [("morn 7-11", norm["hour_int"].between(7,11)), ("lunch 12-14", norm["hour_int"].between(12,14)), ("aft 15-17", norm["hour_int"].between(15,17)), ("din 18-22", norm["hour_int"].between(18,22))]:
        s = norm[hm]
        b = pd.cut(s["dt_prev"], [0, 15, 60, 180, 600, 10000])
        print(f"  {lbl:11s}:", s.groupby(b, observed=False)["res"].mean().round(2).to_dict())


if __name__ == "__main__":
    main()
