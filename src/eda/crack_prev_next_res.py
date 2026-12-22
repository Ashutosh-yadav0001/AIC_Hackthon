"""TEST THE 2 FINAL NUCLEAR BOMBS:
1. `prev_res` & `next_res` on PURE `P3_ISO` (`dt=45..90` had `corr=+0.0900`!!), `P1_YMD`, and `P2_DMY`!
   Check strict 5-fold CV (using ONLY train-fold neighbors, exact fair-play analog of test!)
   AND check `SAME rest`, `SAME phys_rest`, `SAME rider`!
   (WAIT: could `corr(r_t, r_t-1) = +0.09` at `dt=45..90` on PURE P3_ISO be **hourly weather** OR **rider state** OR **batched/overlap**? Test `r_t` vs `y_t-1 - pred_t-1` AND vs `t+1` AND vs `city_other_riders_in_same_hour`!)
2. Exact test of how much **9 bimodal riders (`RMSE=14` = 16x variance!)** and **heteroscedasticity (`sd ~ 0.093*y`)** exist across all 3 partners!
3. Check `R125 + R126 + R127` exact `m_res` and `f60` by `w9`!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    ens = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    trv = oof_c["travel"].astype(np.float64)

    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["res_e"] = y - ens; df["res_v8"] = y - v8
    df["trv"] = trv; df["f"] = folds; df["wk"] = df["day_idx_int"] // 7; df["w9"] = df["wk"] % 9
    df["lr"] = np.where(trv > 6.0, (y - (v8 - trv)) / np.maximum(trv, 1.0), np.nan)

    # 1. PURE P3_ISO `corr(r_t, r_t-1)` DIAGNOSTIC: IS IT RIDER STATE OR CITY/WEATHER?!
    print("=== 1. PURE P3_ISO `corr(r_t, r_t-1) = +0.09` AT dt=45..90: WHAT CAUSES IT? ===")
    p3 = df[df["partner"] == "P3_ISO"].sort_values(["true_rider_id", "ts_min"]).copy()
    for lag in [1, 2, 3, 4]:
        sm = (p3["true_rider_id"].to_numpy()[lag:] == p3["true_rider_id"].to_numpy()[:-lag]) & (p3["day_idx_int"].to_numpy()[lag:] == p3["day_idx_int"].to_numpy()[:-lag])
        dt = p3["ts_min"].to_numpy()[lag:] - p3["ts_min"].to_numpy()[:-lag]
        r1, r0 = p3["res_e"].to_numpy()[lag:], p3["res_e"].to_numpy()[:-lag]
        print(f"  P3 same-day lag-{lag}: n={sm.sum():4d} | corr(r_t, r_t-{lag})={np.corrcoef(r1[sm], r0[sm])[0,1]:+.4f} | med_dt={np.median(dt[sm]):.0f}m")
    # ALSO check P3 across `dt` INCLUDING `res_prev` vs `trv_t` and `res_prev > 0`!
    sm = (p3["true_rider_id"].to_numpy()[1:] == p3["true_rider_id"].to_numpy()[:-1]) & (p3["day_idx_int"].to_numpy()[1:] == p3["day_idx_int"].to_numpy()[:-1])
    dt = p3["ts_min"].to_numpy()[1:] - p3["ts_min"].to_numpy()[:-1]
    r1, r0 = p3["res_e"].to_numpy()[1:], p3["res_e"].to_numpy()[:-1]
    y0, p0 = p3["y"].to_numpy()[:-1], p3["ens"].to_numpy()[:-1]
    # Check if r1 correlates with `prev_lateness = max(0, y0 - dt)` (i.e. rider arrived late for current order!)
    # vs `r0` (persistent rider speed/fatigue state!)
    late_true = np.maximum(0.0, y0 - dt)
    late_pred = np.maximum(0.0, p0 - dt)
    late_shock = late_true - late_pred
    print(f"  P3 lag-1 corr(r_t, r_t-1)       = {np.corrcoef(r1[sm], r0[sm])[0,1]:+.4f}")
    print(f"  P3 lag-1 corr(r_t, late_shock)  = {np.corrcoef(r1[sm], late_shock[sm])[0,1]:+.4f}  (max(0,y0-dt) - max(0,p0-dt))")
    print(f"  P3 lag-1 corr(r_t, (y0 - dt))   = {np.corrcoef(r1[sm], (y0 - dt)[sm])[0,1]:+.4f}")
    print(f"  P3 lag-1 corr(r_t, r0_scaled)   = {np.corrcoef(r1[sm], (r0 / np.maximum(p0, 10))[sm])[0,1]:+.4f}")
    # Split by `r0` when `dt < 90` vs `dt >= 90` vs `y0 > dt`!
    for lbl, m in [
        ("y0 > dt + 10 (OVERLAP!)", sm & (y0 > dt + 10)),
        ("y0 in [dt-10, dt+10]", sm & (y0 >= dt - 10) & (y0 <= dt + 10)),
        ("y0 < dt - 10 (NO overlap)", sm & (y0 < dt - 10) & (dt < 120)),
        ("dt >= 120 (long idle)", sm & (dt >= 120)),
        ("same_day, y0 < dt & r0/r1 SAME", sm & (y0 < dt - 10) & (dt < 90)),
    ]:
        if m.sum() > 50:
            print(f"    {lbl:32s}: n={m.sum():4d} | corr(r_t, r_t-1)={np.corrcoef(r1[m], r0[m])[0,1]:+.4f} | mean(r_t)={r1[m].mean():+.3f} | corr(r_t, late_shock)={np.corrcoef(r1[m], late_shock[m])[0,1]:+.4f}")

    # ALSO check ALL non-bimodal P1_YMD + P2_DMY!
    print("\n=== 2. ALL NON-BIMODAL RIDERS: `corr(r_t, r_t-1)` & `corr(r_t, late_shock)` BY `dt` & `overlap` ===")
    non_bi = ~df["true_rider_id"].isin([20, 90, 91, 39, 33, 122, 34, 71, 92, 126])
    nb = df[non_bi].sort_values(["chain_id", "ts_min"]).copy()
    sm = (nb["chain_id"].to_numpy()[1:] == nb["chain_id"].to_numpy()[:-1])
    dt = nb["ts_min"].to_numpy()[1:] - nb["ts_min"].to_numpy()[:-1]
    r1, r0 = nb["res_e"].to_numpy()[1:], nb["res_e"].to_numpy()[:-1]
    y0, p0 = nb["y"].to_numpy()[:-1], nb["ens"].to_numpy()[:-1]
    late_shock = np.maximum(0.0, y0 - dt) - np.maximum(0.0, p0 - dt)
    print(f"  NON-BI same-chain: n={sm.sum():5d} | corr(r_t, r_t-1)={np.corrcoef(r1[sm], r0[sm])[0,1]:+.4f} | corr(r_t, late_shock)={np.corrcoef(r1[sm], late_shock[sm])[0,1]:+.4f}")
    for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 150), (150, 300), (300, 1440)]:
        m = sm & (dt >= lo) & (dt < hi)
        if m.sum() > 100:
            print(f"    dt [{lo:3d}, {hi:4d}): n={m.sum():5d} | corr(r_t, r_t-1)={np.corrcoef(r1[m], r0[m])[0,1]:+.4f} | corr(r_t, late_shock)={np.corrcoef(r1[m], late_shock[m])[0,1]:+.4f} | rmse={np.sqrt(np.mean(r1[m]**2)):.3f}")

    # 3. Check `corr(r_t, r_t-1)` by `day_idx`: IS IT **ONE SPECIFIC `day_idx`** OR **EVERY `day_idx`** (e.g. RAIN vs CLEAR)?
    print("\n=== 3. NON-BI SAME-CHAIN `corr(r_t, r_t-1)` ON CLEAR vs RAIN vs `P1/P2/P3` ===")
    ir = (nb["city_day_vol_ratio"].to_numpy()[1:] > 1.2)
    for lbl, m in [
        ("CLEAR (vol<=1.2)", sm & (~ir) & (dt < 120)),
        ("RAIN  (vol> 1.2)", sm & ir & (dt < 120)),
        ("P1_YMD", sm & (nb["partner"].to_numpy()[1:] == "P1_YMD") & (dt < 120)),
        ("P2_DMY unm", sm & (nb["partner"].to_numpy()[1:] == "P2_DMY") & (nb["is_p2_merged"].to_numpy()[1:] == 0) & (dt < 120)),
        ("P2_DMY mrg", sm & (nb["is_p2_merged"].to_numpy()[1:] == 1) & (dt < 120)),
        ("P3_ISO", sm & (nb["partner"].to_numpy()[1:] == "P3_ISO") & (dt < 120)),
        ("SAME RIDER, DIFF DAY (lag=1d)", None),
    ]:
        if m is not None:
            print(f"    {lbl:28s}: n={m.sum():5d} | corr(r_t, r_t-1)={np.corrcoef(r1[m], r0[m])[0,1]:+.4f} | corr(r_t, late_shock)={np.corrcoef(r1[m], late_shock[m])[0,1]:+.4f}")

    # 4. CHECK **RESTAURANT `R_prev`** AND **CITY `weather`** (`other_riders` in same `day × hour`!)!
    # Wait: compute `city_dh_loo_res = mean(res_e of ALL OTHER orders in same day_idx & hour_int)`!
    g_dh = df.groupby(["day_idx_int", "hour_int"])["res_e"].transform(lambda s: (s.sum() - s) / np.maximum(len(s) - 1, 1))
    print(f"\n  LOO city day×hour mean res corr(r_t, other_city_same_hr) = {np.corrcoef(df['res_e'], g_dh)[0,1]:+.4f}")
    g_d = df.groupby("day_idx_int")["res_e"].transform(lambda s: (s.sum() - s) / np.maximum(len(s) - 1, 1))
    print(f"  LOO city day mean res corr(r_t, other_city_same_day)     = {np.corrcoef(df['res_e'], g_d)[0,1]:+.4f}")
    # Check `R_rider × day` LOO!
    g_rd = df[non_bi].groupby(["true_rider_id", "day_idx_int"])["res_e"].transform(lambda s: (s.sum() - s) / np.maximum(len(s) - 1, 1))
    print(f"  LOO NON-BI rider×day mean res corr(r_t, other_same_r_d)  = {np.corrcoef(df.loc[non_bi,'res_e'], g_rd)[0,1]:+.4f}")

    # 5. CHECK `R125, R126, R127` BY `w9`!
    print("\n=== 4. `R125, R126, R127` (`scooter | age=NaN`) BY `wk % 9` ===")
    for rid in [125, 126, 127]:
        s = df[df["true_rider_id"] == rid]
        g = s.groupby("w9").agg(n=("y", "size"), m_res=("res_e", "mean"), m_lr=("lr", "mean"), f60=("lr", lambda x: (x < 0.6).mean()), rmse=("res_e", lambda x: np.sqrt(np.mean(x**2))))
        print(f"  R{rid} (n={len(s)}):\n" + g.round(3).to_string())

    # 6. STRICT 5-FOLD CV TEST: `prev_res` + `next_res` + `same_rider_same_day_LOO_res` ON `res_e` (train fold -> val fold!)
    print("\n=== 5. STRICT 5-FOLD CV: `train-fold` NEIGHBOR `r_prev` / `r_next` / `r_day_other` (PURE `chain_id`!) ===")
    base_rmse = np.sqrt(np.mean(df["res_e"] ** 2))
    print(f"  Base ens OOF RMSE = {base_rmse:.5f}")
    # Sort globally by chain_id, ts_min!
    so = df.sort_values(["chain_id", "ts_min"]).reset_index(drop=True)
    cid = so["chain_id"].to_numpy()
    ts = so["ts_min"].to_numpy()
    rr = so["res_e"].to_numpy()
    ff = so["f"].to_numpy()
    # Check using exact neighboring row (strictly ONLY if neighbor is in train fold!)
    oof_nb = np.zeros(len(so))
    for k in range(5):
        is_tr = ff != k
        # Prev neighbor in train
        p_ok = np.zeros(len(so), bool); p_ok[1:] = (cid[1:] == cid[:-1]) & is_tr[:-1] & ((ts[1:] - ts[:-1]) < 150)
        n_ok = np.zeros(len(so), bool); n_ok[:-1] = (cid[:-1] == cid[1:]) & is_tr[1:] & ((ts[1:] - ts[:-1]) < 150)
        num = np.zeros(len(so)); cnt = np.zeros(len(so))
        num[1:] += np.where(p_ok[1:], rr[:-1], 0.0); cnt[1:] += p_ok[1:]
        num[:-1] += np.where(n_ok[:-1], rr[1:], 0.0); cnt[:-1] += n_ok[:-1]
        mv = ff == k
        # Linear ridge coeff ~0.04
        oof_nb[mv] = np.where(cnt[mv] > 0, num[mv] / cnt[mv], 0.0)
    for w in [0.02, 0.04, 0.06, 0.08, 0.12]:
        rm = np.sqrt(np.mean((rr - w * oof_nb) ** 2))
        print(f"    chain prev/next (<150m) w={w:.2f}: OOF={rm:.5f} (delta={rm-base_rmse:+.5f}!)")

    # Test on `P3_ISO` + `P1_YMD` + `P2_DMY` separately!
    for lbl, mm in [("P3_ISO", so["partner"] == "P3_ISO"), ("P1_YMD", so["partner"] == "P1_YMD"), ("P2_DMY unm", (so["partner"] == "P2_DMY") & (so["is_p2_merged"] == 0)), ("P2_DMY mrg", so["is_p2_merged"] == 1)]:
        m_a = mm.to_numpy()
        bm = np.sqrt(np.mean(rr[m_a] ** 2))
        best_r = min(np.sqrt(np.mean((rr[m_a] - w * oof_nb[m_a]) ** 2)) for w in [0.0, 0.02, 0.04, 0.06, 0.08, 0.12])
        print(f"    [{lbl:10s}] base={bm:.5f} -> best={best_r:.5f} (delta={best_r-bm:+.5f})")


if __name__ == "__main__":
    main()
