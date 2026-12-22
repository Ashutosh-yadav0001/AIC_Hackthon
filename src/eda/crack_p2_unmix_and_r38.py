"""1. Quantify EXACT recoverable RMSE from `K`-rider mixture / chain-level EM inside ALL 10 merged P2_DMY groups (incl R126 = 8.2% of ALL MSE!).
2. Inspect R38 (P1 moto, skew=-2.54), R21 (P1 ev, rmse=6.79), R104 (P2 moto, skew=+0.94), R1 (P3 bike, rmse=5.95).
3. Check if `delta_x_km, delta_y_km` / direction / east-west bank / L1-vs-L2 / GPS jitter explain the -0.059 gain L2 got over v8!
4. Check `P2_DMY` unmerged groups (`P2_DMY|coll`, 25.55% of ALL MSE) for HIDDEN unmerged colliding riders!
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
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    v8_raw = np.load(ARTIFACTS_DIR / "oof_v8_physics_raw.npy") if (ARTIFACTS_DIR / "oof_v8_physics_raw.npy").exists() else v8
    ens = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y; df["v8"] = v8; df["ens"] = ens; df["res"] = y - v8; df["res_e"] = y - ens; df["trv"] = trv
    df["lr"] = np.where(trv > 6.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["f"] = folds

    # 1. CHECK STRICT IN-FOLD `chain_id` EB ON `res` AND `lr` ACROSS ALL 10 MERGED P2 GROUPS (SEPARATELY PER GROUP!)
    print("=== 1. STRICT 5-FOLD CV: PER-GROUP OPTIMAL `chain_id` EB + `lam` ON ALL 10 P2m GROUPS ===")
    p2_groups = sorted(df.loc[df["is_p2_merged"] == 1, "true_rider_id"].unique())
    tot_d_sse = 0.0
    tot_d_sse_lr = 0.0
    for gid in p2_groups:
        sg = df[df["true_rider_id"] == gid].copy()
        base_sse = np.sum(sg["res_e"] ** 2)
        base_rmse = np.sqrt(base_sse / len(sg))
        # Check within-chain vs between-chain residual variance (ANOVA)!
        gc = sg.groupby("chain_id")["res_e"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean()) ** 2))
        gc_b = gc[gc["n"] >= 3]
        # True within-chain sigma^2
        s2_w = gc["ss"].sum() / max((gc["n"] - 1).sum(), 1)
        # Observed between-chain variance for chains of size n
        if len(gc_b) > 10:
            s2_b_obs = gc_b["m"].var()
            noise_part = s2_w / gc_b["n"].mean()
            s2_b_true = max(s2_b_obs - noise_part, 0.0)
            lam_opt = s2_w / max(s2_b_true, 1e-3)
        else:
            s2_b_true, lam_opt = 0.0, 999.0
        # Evaluate strict 5-fold OOF chain EB on `res_e` using lam in [1,2,3,5,8,15,100]
        best_l, best_sse = 999, base_sse
        for lam in [1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 100.0]:
            oo = np.zeros(len(sg))
            cid = sg["chain_id"].to_numpy()
            rr = sg["res_e"].to_numpy()
            ff = sg["f"].to_numpy()
            for k in range(5):
                mt, mv = ff != k, ff == k
                tmp = pd.DataFrame({"c": cid[mt], "r": rr[mt]}).groupby("c")["r"].agg(["sum", "count"])
                s_map = tmp["sum"] / (tmp["count"] + lam)
                oo[mv] = pd.Series(cid[mv]).map(s_map).fillna(0.0).to_numpy()
            sse_l = np.sum((rr - oo) ** 2)
            if sse_l < best_sse:
                best_sse, best_l = sse_l, lam
        # Also test multiplicative `lr` chain EB: pred_delta = (m_lr - 1) * trv!
        best_ll, best_sse_lr = 999, base_sse
        for lam in [1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 100.0]:
            oo = np.zeros(len(sg))
            cid = sg["chain_id"].to_numpy()
            rr = sg["res_e"].to_numpy()
            tv = sg["trv"].to_numpy()
            ff = sg["f"].to_numpy()
            for k in range(5):
                mt, mv = ff != k, ff == k
                # Weighted ridge estimate of delta_speed_k: sum(trv * r) / (sum(trv^2) + lam * mean(trv^2))
                w_sc = lam * np.mean(tv[mt] ** 2)
                tmp = pd.DataFrame({"c": cid[mt], "num": tv[mt] * rr[mt], "den": tv[mt] ** 2}).groupby("c").sum()
                d_map = tmp["num"] / (tmp["den"] + w_sc)
                oo[mv] = pd.Series(cid[mv]).map(d_map).fillna(0.0).to_numpy() * tv[mv]
            sse_l = np.sum((rr - oo) ** 2)
            if sse_l < best_sse_lr:
                best_sse_lr, best_ll = sse_l, lam
        d_sse = base_sse - best_sse
        d_sse_lr = base_sse - best_sse_lr
        tot_d_sse += d_sse; tot_d_sse_lr += d_sse_lr
        print(f"  G{gid:3d} ({sg['vehicle'].iloc[0]:10s}, n={len(sg):4d}): base={base_rmse:.3f} | s2_w={s2_w:5.2f} s2_b={s2_b_true:5.2f} lam*={lam_opt:5.2f} | add_EB(l={best_l:3.0f}): dSSE={d_sse:7.0f} | mult_lr_EB(l={best_ll:3.0f}): dSSE={d_sse_lr:7.0f}")
    print(f"  TOTAL P2m dSSE (additive)={tot_d_sse:,.0f} | (mult_lr)={tot_d_sse_lr:,.0f}  (global RMSE delta ~ {-tot_d_sse_lr / (2*4.9424*len(df)):.5f})")

    # 2. CHECK R38 (P1 moto, skew=-2.54), R21 (P1 ev), R104 (P2 moto), R1 (P3 bike)!
    print("\n=== 2. INSPECT R38, R21, R104, R1 — WHY ARE THEIR RMSE 5.95-7.26?! ===")
    for rid in [38, 21, 104, 1, 87, 88, 0, 6]:
        s = df[df["true_rider_id"] == rid].copy()
        # Check residual vs day_idx (changepoint?), hour, rx, ry, dist, trv, rain!
        c_day = np.corrcoef(s["res_e"], s["day_idx_int"])[0, 1]
        c_trv = np.corrcoef(s["res_e"], s["trv"])[0, 1]
        c_hr = np.corrcoef(s["res_e"], s["hour_float"])[0, 1]
        # Check monthly/quartile means!
        q_d = s.groupby(pd.qcut(s["day_idx_int"], 4, duplicates="drop"), observed=False)["res_e"].mean().round(2).to_dict()
        # Check `corr(res_e, trv)` -> wrong rider speed? Or wrong `veh_rain`? Or wrong `drop_ss`?
        # Check `s[s.res_e < -15]` count & share!
        # Check same-day chain corr!
        s_ord = s.sort_values(["chain_id", "ts_min"])
        sm = (s_ord["chain_id"].to_numpy()[1:] == s_ord["chain_id"].to_numpy()[:-1])
        ac = np.corrcoef(s_ord["res_e"].to_numpy()[1:][sm], s_ord["res_e"].to_numpy()[:-1][sm])[0, 1] if sm.sum() > 20 else 0
        print(f"  R{rid:3d} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]:10s}|n={len(s):3d}): rmse={np.sqrt(np.mean(s['res_e']**2)):.3f} skew={s['res_e'].skew():+.2f} | <-15:{(s['res_e']<-15).sum():2d} >+15:{(s['res_e']>15).sum():2d} | ac={ac:+.3f} | c_day={c_day:+.3f} c_trv={c_trv:+.3f} c_hr={c_hr:+.3f}")
        print(f"    day quartiles: {q_d}")
        if rid == 38:
            print("    R38 worst 10 negative misses:")
            print(s.sort_values("res_e").head(10)[["day_idx_int", "hour_float", "dist_clean_km", "rx_km", "ry_km", "dx_km", "dy_km", "trv", "y", "v8", "res_e", "lr"]].round(2).to_string())

    # 3. CHECK `P2_DMY` UNMERGED RIDERS (`P2_DMY|coll`, n=17,983) FOR `true_rider_id` WITH HIGH `s2_b` / `ac` / `skew`!
    print("\n=== 3. CHECK P2_DMY UNMERGED (`is_p2_merged==0`) FOR SECRET MIXED RIDERS (HIGH `ac` OR `s2_w`) ===")
    p2u = df[(df["partner"] == "P2_DMY") & (df["is_p2_merged"] == 0)]
    g_u = p2u.groupby("true_rider_id").agg(n=("res_e", "size"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))), skew=("res_e", lambda s: s.skew()), veh=("vehicle", "first"), age=("rider_age", "first"), rat=("rider_rating", "first"))
    # Compute chain ac per unmerged rider
    acs = {}
    for rid, sg in p2u.groupby("true_rider_id"):
        so = sg.sort_values("ts_min")
        sm = so["day_idx_int"].to_numpy()[1:] == so["day_idx_int"].to_numpy()[:-1]
        acs[rid] = np.corrcoef(so["res_e"].to_numpy()[1:][sm], so["res_e"].to_numpy()[:-1][sm])[0, 1] if sm.sum() > 25 else np.nan
    g_u["ac"] = g_u.index.map(acs)
    print(g_u.sort_values("rmse", ascending=False).head(15).round(3).to_string())

    # 4. CHECK GLOBAL `res_e` (ENSEMBLE) AND `res` (v8) BY `delta_x, delta_y, bearing, bank, bridge`!
    print("\n=== 4. CHECK `v8` RESIDUAL (`y - v8`) BY BEARING, DISTANCE, BANK, AND RIDER x RAIN ===")
    df["ang_bin"] = pd.cut(np.degrees(np.arctan2(df["delta_y_km"], df["delta_x_km"])), np.linspace(-180, 180, 9))
    print("  By trip bearing angle (deg):\n", df.groupby("ang_bin", observed=False).agg(n=("res", "size"), v8_m=("res", "mean"), ens_m=("res_e", "mean"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2)))).round(3).to_string())
    df["bank_trip"] = np.where(df["rx_km"] < 0, "W", "E") + "->" + np.where(df["dx_km"] < 0, "W", "E")
    print("\n  By coarse bank trip:\n", df.groupby("bank_trip").agg(n=("res", "size"), v8_m=("res", "mean"), ens_m=("res_e", "mean"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2)))).round(3).to_string())
    print("\n  By city_day_vol_ratio (rain proxy!) x vehicle (v8_m / ens_m):")
    df["rain_b"] = pd.cut(df["city_day_vol_ratio"], [0, 1.05, 1.20, 2.0])
    print(df.groupby(["rain_b", "vehicle"], observed=False).agg(n=("res", "size"), v8_m=("res", "mean"), ens_m=("res_e", "mean"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2)))).round(3).to_string())

    # 5. CHECK `R126`: EXACT `home_lat/lon` OF ALL `n>=3` `chain_id`s WITH `m_res < -6` vs `m_res > +1`!
    # CHECK `R126` `rest_id` & `order_time` & `chain_id`!!
    print("\n=== 5. CHECK IF `R126` FAST RIDER (`0.16x`) HAS DISTINCT `rider_rating` WEEK/PHASE OR `chain` HOME! ===")
    s126 = df[df["true_rider_id"] == 126].copy()
    s126["chain_m"] = s126.groupby("chain_id")["res_e"].transform(lambda s: (s.sum() - s) / max(len(s) - 1, 1))
    s126["chain_n_oth"] = s126.groupby("chain_id")["res_e"].transform("size") - 1
    m_ok = s126["chain_n_oth"] >= 2
    print(f"  R126 LOO chain_m (n_oth>=2, k={m_ok.sum()}): corr(res_e, chain_m) = {np.corrcoef(s126.loc[m_ok,'res_e'], s126.loc[m_ok,'chain_m'])[0,1]:+.4f}!")
    # Check by `cs_dt_prev` (when `prev` order in chain is ALSO in train!):
    s126s = s126.sort_values(["chain_id", "ts_min"])
    same_c = s126s["chain_id"].to_numpy()[1:] == s126s["chain_id"].to_numpy()[:-1]
    dt_c = s126s["ts_min"].to_numpy()[1:] - s126s["ts_min"].to_numpy()[:-1]
    dh_c = np.hypot(s126s["rx_km"].to_numpy()[1:] - s126s["dx_km"].to_numpy()[:-1], s126s["ry_km"].to_numpy()[1:] - s126s["dy_km"].to_numpy()[:-1])
    r1, r0 = s126s["res_e"].to_numpy()[1:], s126s["res_e"].to_numpy()[:-1]
    for lbl, mm in [
        ("dh < 1.5 km", same_c & (dh_c < 1.5)),
        ("dh 1.5-3.0", same_c & (dh_c >= 1.5) & (dh_c < 3.0)),
        ("dh 3.0-6.0", same_c & (dh_c >= 3.0) & (dh_c < 6.0)),
        ("dh >= 6.0", same_c & (dh_c >= 6.0)),
        ("dh<2 & dt<60", same_c & (dh_c < 2.0) & (dt_c < 60)),
    ]:
        if mm.sum() > 20:
            print(f"    R126 pair {lbl:14s}: n={mm.sum():4d} | corr(r_t, r_t-1) = {np.corrcoef(r1[mm], r0[mm])[0,1]:+.4f}")


if __name__ == "__main__":
    main()
