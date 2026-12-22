"""CHECK THE MASSIVE `ac = +0.11..+0.28` RIDER TIME-DRIFT / CHANGEPOINT / 9-WEEK CYCLE BOMB!

1. Across ALL 142 riders: compare rider x week variance vs i.i.d. noise!
2. Print weekly residual profiles of R0, R1, R21, R38, R87, R88, R89, R103, R104, R93!
3. Check if rider residual correlates with `wk_phase9`, `sin(2pi*day/63)`, step changepoints, OR continuous AR(1) / RW across days!
4. Check `R93` (P2_DMY ev, skew=-1.477!) — is R93 mixed with a 0.25x rider too?
5. Check RAW `v8_physics` (before chain EB!) on `P2m` 10 groups with `dh`-weighted chain EB!
6. Measure EXACT strict 5-fold CV RMSE gain of per-rider smooth temporal curve `f_r(day_idx)`!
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
    v8_raw = np.load(ARTIFACTS_DIR / "oof_v8_physics_raw.npy")
    ens = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y; df["v8"] = v8; df["v8_raw"] = v8_raw; df["ens"] = ens
    df["res_e"] = y - ens; df["res_raw"] = y - v8_raw; df["trv"] = trv
    df["lr"] = np.where(trv > 6.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["wk"] = df["day_idx_int"] // 7
    df["f"] = folds

    # 1. GLOBAL RIDER x WEEK & RIDER x DAY VARIANCE RATIO (on ens residuals!)
    print("=== 1. GLOBAL RIDER x WEEK & RIDER x 2-WEEK VARIANCE RATIO (ac test!) ===")
    non_bi = ~df["true_rider_id"].isin([20, 90, 91, 39, 33, 122, 34, 71, 92, 126])
    for lbl, sub in [("ALL 142 riders", df), ("Exclude 10 bimodal/R126", df[non_bi]), ("P3_ISO PURE ONLY", df[df["partner"] == "P3_ISO"]), ("P1_YMD non-bi", df[(df["partner"] == "P1_YMD") & non_bi]), ("P2_DMY unm non-bi", df[(df["partner"] == "P2_DMY") & (df["is_p2_merged"] == 0) & non_bi]), ("P2_DMY merged", df[df["is_p2_merged"] == 1])]:
        gw = sub.groupby(["true_rider_id", "wk"])["res_e"].agg(n="size", m="mean")
        gb = gw[gw["n"] >= 5]
        iid = sub["res_e"].std() / np.sqrt(gb["n"].median())
        # Lag-1 week autocorr within rider!
        gw_r = gw[gw["n"] >= 3].reset_index().sort_values(["true_rider_id", "wk"])
        sm = (gw_r["true_rider_id"].to_numpy()[1:] == gw_r["true_rider_id"].to_numpy()[:-1]) & (gw_r["wk"].to_numpy()[1:] - gw_r["wk"].to_numpy()[:-1] == 1)
        ac_wk = np.corrcoef(gw_r["m"].to_numpy()[1:][sm], gw_r["m"].to_numpy()[:-1][sm])[0, 1]
        sm2 = (gw_r["true_rider_id"].to_numpy()[1:] == gw_r["true_rider_id"].to_numpy()[:-1]) & (gw_r["wk"].to_numpy()[1:] - gw_r["wk"].to_numpy()[:-1] == 2)
        ac_2wk = np.corrcoef(gw_r["m"].to_numpy()[1:][sm2], gw_r["m"].to_numpy()[:-1][sm2])[0, 1]
        sm4 = (gw_r["true_rider_id"].to_numpy()[1:] == gw_r["true_rider_id"].to_numpy()[:-1]) & (gw_r["wk"].to_numpy()[1:] - gw_r["wk"].to_numpy()[:-1] == 4)
        ac_4wk = np.corrcoef(gw_r["m"].to_numpy()[1:][sm4], gw_r["m"].to_numpy()[:-1][sm4])[0, 1]
        print(f"  {lbl:25s}: wk_std={gb['m'].std():.3f} vs iid={iid:.3f} ({gb['m'].std()/iid:.2f}x) | wk lag1={ac_wk:+.3f} lag2={ac_2wk:+.3f} lag4={ac_4wk:+.3f}")

    # 2. WEEKLY PROFILES OF KEY RIDERS!
    print("\n=== 2. WEEKLY MEAN RESIDUALS OF KEY RIDERS (IS IT A STEP, SINE, OR RANDOM WALK?) ===")
    for rid in [0, 1, 21, 38, 87, 88, 89, 93, 103, 104, 126]:
        s = df[df["true_rider_id"] == rid]
        gw = s.groupby("wk")["res_e"].agg(n="size", m="mean")
        vals = " ".join(f"{int(w):2d}:{r['m']:+4.1f}({int(r['n'])})" for w, r in gw.iterrows() if r["n"] >= 3)
        # Also check day_idx correlation with `res_e` and `abs(res_e)` and `rider_rating`!
        c_rat = np.corrcoef(s["res_e"], s["rider_rating"])[0, 1] if s["rider_rating"].std() > 1e-6 else 0.0
        print(f"  R{rid:3d} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]:10s}|n={len(s):4d}|c_rat={c_rat:+.3f}):")
        print(f"    {vals}")

    # 3. GLOBAL CHECK: DOES `res_e` CORRELATE WITH `day_idx` WITHIN `true_rider_id` (EXPONENTIAL KERNEL SMOOTHING)?
    print("\n=== 3. STRICT 5-FOLD CV: PER-RIDER TEMPORAL KERNEL / CHANGECURVE `exp(-|d_i - d_j|/tau)`! ===")
    rid_arr = df["true_rider_id"].to_numpy()
    day_arr = df["day_idx_int"].to_numpy(np.float64)
    rr_arr = df["res_e"].to_numpy(np.float64)
    tv_arr = df["trv"].to_numpy(np.float64)
    base_rmse = np.sqrt(np.mean(rr_arr ** 2))
    print(f"  Base ens OOF RMSE = {base_rmse:.5f}")
    # Also test BOTH additive kernel AND multiplicative (speed) kernel!
    for tau, lam in [(2.0, 20.0), (5.0, 15.0), (7.0, 10.0), (10.0, 10.0), (14.0, 8.0), (14.0, 15.0), (21.0, 10.0), (30.0, 10.0)]:
        oo = np.zeros(len(df))
        for k in range(5):
            mt, mv = folds != k, folds == k
            for rid in np.unique(rid_arr[mv]):
                it = np.where(mt & (rid_arr == rid))[0]
                iv = np.where(mv & (rid_arr == rid))[0]
                if len(it) == 0:
                    continue
                dmat = np.abs(day_arr[iv, None] - day_arr[None, it])
                W = np.exp(-dmat / tau)
                num = W @ rr_arr[it]
                den = W.sum(axis=1) + lam
                oo[iv] = num / den
        rm = np.sqrt(np.mean((rr_arr - oo) ** 2))
        print(f"    Additive kernel (tau={tau:4.1f}d, lam={lam:4.1f}): OOF={rm:.5f} (delta={rm-base_rmse:+.5f}!!)")

    # Multiplicative (speed drift!) kernel!
    for tau, lam in [(7.0, 10.0), (14.0, 10.0), (21.0, 10.0)]:
        oo = np.zeros(len(df))
        for k in range(5):
            mt, mv = folds != k, folds == k
            for rid in np.unique(rid_arr[mv]):
                it = np.where(mt & (rid_arr == rid))[0]
                iv = np.where(mv & (rid_arr == rid))[0]
                if len(it) == 0:
                    continue
                dmat = np.abs(day_arr[iv, None] - day_arr[None, it])
                W = np.exp(-dmat / tau)
                num = W @ (rr_arr[it] * tv_arr[it])
                den = W @ (tv_arr[it] ** 2) + lam * np.mean(tv_arr[it] ** 2)
                oo[iv] = (num / den) * tv_arr[iv]
        rm = np.sqrt(np.mean((rr_arr - oo) ** 2))
        print(f"    Mult-spd kernel (tau={tau:4.1f}d, lam={lam:4.1f}): OOF={rm:.5f} (delta={rm-base_rmse:+.5f}!!)")

    # 4. ALSO CHECK `R0, R1, R21, R38, R87, R88, R89, R103, R104` FOR `rider_id` **COLLISION** OR **EXACT STEP CHANGEPOINT**!
    print("\n=== 4. EXACT RIDER CHANGEPOINT SCAN (BEST 1-STEP SPLIT ON day_idx!) ===")
    sig_riders = []
    for rid in np.unique(rid_arr):
        m = rid_arr == rid
        if m.sum() < 100:
            continue
        dd, rr = day_arr[m], rr_arr[m]
        tot = np.sum(rr ** 2)
        best_gain, best_d, best_m1, best_m2 = 0.0, -1, 0.0, 0.0
        for d_cut in range(15, 106, 3):
            a = dd < d_cut
            if a.sum() < 30 or (~a).sum() < 30:
                continue
            m1, m2 = rr[a].mean(), rr[~a].mean()
            gain = a.sum() * m1 * m1 + (~a).sum() * m2 * m2
            if gain > best_gain:
                best_gain, best_d, best_m1, best_m2 = gain, d_cut, m1, m2
        s2 = np.var(rr)
        f_stat = best_gain / max(s2, 1e-6)
        if f_stat > 20:
            sig_riders.append((int(rid), df.loc[m, "partner"].iloc[0], df.loc[m, "vehicle"].iloc[0], int(m.sum()), best_d, best_m1, best_m2, f_stat, best_gain))
    sig_riders.sort(key=lambda x: -x[8])
    print(f"  Riders with step-changepoint chi2 > 20: {len(sig_riders)} / 142 (total gain SSE = {sum(x[8] for x in sig_riders):,.0f})")
    for x in sig_riders[:20]:
        print(f"    R{x[0]:3d} ({x[1]}|{x[2]:10s}|n={x[3]:4d}): cut day={x[4]:3d} | {x[5]:+5.2f} -> {x[6]:+5.2f} min | chi2={x[7]:6.1f} | dSSE={x[8]:6.0f}")

    # 5. CHECK `R126` & ALL 10 P2m GROUPS ON `v8_raw` (BEFORE chain EB)!
    print("\n=== 5. CHECK `P2m` 10 GROUPS ON `v8_raw` (BEFORE `lam=8` CHAIN EB!) ===")
    p2m = df[df["is_p2_merged"] == 1]
    base_raw = np.sqrt(np.mean(p2m["res_raw"] ** 2))
    print(f"  P2m raw RMSE = {base_raw:.5f} (n={len(p2m)})")
    for lam in [1.0, 2.0, 4.0, 8.0, 14.0]:
        oo = np.zeros(len(p2m))
        cid = p2m["chain_id"].to_numpy(); rr = p2m["res_raw"].to_numpy(); ff = p2m["f"].to_numpy()
        for k in range(5):
            mt, mv = ff != k, ff == k
            tmp = pd.DataFrame({"c": cid[mt], "r": rr[mt]}).groupby("c")["r"].agg(["sum", "count"])
            s_map = tmp["sum"] / (tmp["count"] + lam)
            oo[mv] = pd.Series(cid[mv]).map(s_map).fillna(0.0).to_numpy()
        print(f"    Uniform chain EB (lam={lam:4.1f}): P2m RMSE = {np.sqrt(np.mean((rr - oo)**2)):.5f}")


if __name__ == "__main__":
    main()
