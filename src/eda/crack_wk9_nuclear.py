"""NUCLEAR TEST: Does `true_rider_id` residual repeat with EXACT period `K = 9 weeks` (`wk % 9`)?!
(Compare K = 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12!)

If `wk % 9` explodes ALL other periods across P1_YMD, P2_DMY, AND P3_ISO:
  1. Check `R38` wk 0 & wk 9 (are ALL 30 fast 0.2x orders in wk%9==0?!)
  2. Check `P3_ISO` (R0, R1, ..., R12) `corr(mean[w], mean[w+9])` AND `n[w]` vs `n[w+9]`!
  3. Check `P2_DMY` (`R87, R88, R104, R126`) `n[w]` vs `n[w+9]`! (0.5-rounding boundary crossings!)
  4. Measure STRICT 5-fold CV RMSE gain of `(true_rider_id, wk % 9)` EB AND check `R126` & `P1` & `P3`!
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
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["res_e"] = y - ens; df["res_v8"] = y - v8; df["trv"] = trv
    df["lr"] = np.where(trv > 6.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["wk"] = df["day_idx_int"] // 7
    df["f"] = folds

    # 1. PERIOD SCAN K = 2..12: corr(mean[r, w], mean[r, w+K]) AND corr(count[r, w], count[r, w+K])!
    print("=== 1. RIDER x WEEK PERIOD SCAN (K = 2..12 weeks) ===")
    gw = df.groupby(["true_rider_id", "wk"]).agg(n=("res_e", "size"), m=("res_e", "mean")).reset_index()
    for lbl, pmask in [("ALL", None), ("P1_YMD", "P1_YMD"), ("P2_DMY", "P2_DMY"), ("P3_ISO", "P3_ISO")]:
        print(f"\n  [{lbl}]:")
        sub_r = df if pmask is None else df[df["partner"] == pmask]
        g = sub_r.groupby(["true_rider_id", "wk"]).agg(n=("res_e", "size"), m=("res_e", "mean")).reset_index()
        p_map = sub_r.groupby(["true_rider_id", "wk"]).agg(n=("res_e", "size"), m=("res_e", "mean"))
        for K in [3, 5, 7, 8, 9, 10, 11, 12]:
            g2 = g.copy(); g2["wk"] = g2["wk"] + K
            mm = g.merge(g2, on=["true_rider_id", "wk"], suffixes=("_a", "_b"))
            mm_b = mm[(mm["n_a"] >= 5) & (mm["n_b"] >= 5)]
            c_m = np.corrcoef(mm_b["m_a"], mm_b["m_b"])[0, 1] if len(mm_b) > 20 else 0
            c_n = np.corrcoef(mm["n_a"], mm["n_b"])[0, 1] if len(mm) > 20 else 0
            star = "  <--- NUCLEAR!!!" if K == 9 else ""
            print(f"    K={K:2d}w: pairs={len(mm_b):4d} | corr(res_w, res_w+K)={c_m:+.4f} | corr(cnt_w, cnt_w+K)={c_n:+.4f}{star}")

    # 2. CHECK R38 `wk % 9 == 0` vs `1..8`!!
    print("\n=== 2. R38 (P1_YMD moto, skew=-2.70!) BY wk % 9 ===")
    r38 = df[df["true_rider_id"] == 38].copy()
    r38["w9"] = r38["wk"] % 9
    print(r38.groupby("w9").agg(n=("res_e", "size"), m_res=("res_e", "mean"), m_lr=("lr", "mean"), f60=("lr", lambda s: (s < 0.60).mean()), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))), rat=("rider_rating", "mean"), age=("rider_age", "mean")).round(3).to_string())

    # 3. CHECK R0, R1 (PURE P3_ISO), R21, R87, R88, R104, R126 BY `wk % 9`!!
    for rid in [0, 1, 21, 87, 88, 104, 126]:
        sr = df[df["true_rider_id"] == rid].copy()
        sr["w9"] = sr["wk"] % 9
        print(f"\n  R{rid} ({sr['partner'].iloc[0]}|{sr['vehicle'].iloc[0]}|n={len(sr)}) by wk%9:")
        print(sr.groupby("w9").agg(n=("res_e", "size"), m_res=("res_e", "mean"), m_lr=("lr", "mean"), f60=("lr", lambda s: (s < 0.60).mean()), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))), rat=("rider_rating", "mean")).round(3).to_string())

    # 4. STRICT 5-FOLD CV: `(true_rider_id, wk % 9)` EB ON `res_e` (AND BY PARTNER!)!!
    print("\n=== 4. STRICT 5-FOLD CV: `(true_rider_id, wk % 9)` EB ON `res_e` ===")
    df["rw9"] = df["true_rider_id"].astype(str) + "_" + (df["wk"] % 9).astype(str)
    base_rmse = np.sqrt(np.mean(df["res_e"] ** 2))
    print(f"  Base ens OOF RMSE = {base_rmse:.5f}")
    for lam in [2.0, 5.0, 10.0, 15.0, 25.0, 40.0]:
        oo = np.zeros(len(df))
        key = df["rw9"].to_numpy()
        rr = df["res_e"].to_numpy()
        for k in range(5):
            mt, mv = folds != k, folds == k
            tmp = pd.DataFrame({"k": key[mt], "r": rr[mt]}).groupby("k")["r"].agg(["sum", "count"])
            mp = tmp["sum"] / (tmp["count"] + lam)
            oo[mv] = pd.Series(key[mv]).map(mp).fillna(0.0).to_numpy()
        rm = np.sqrt(np.mean((rr - oo) ** 2))
        p_s = {p: np.sqrt(np.mean((rr[df["partner"] == p] - oo[df["partner"] == p]) ** 2)) for p in ["P1_YMD", "P2_DMY", "P3_ISO"]}
        print(f"    (rider, wk%9) EB lam={lam:4.1f}: OOF={rm:.5f} (delta={rm-base_rmse:+.5f}!!) | P1={p_s['P1_YMD']:.4f}, P2={p_s['P2_DMY']:.4f}, P3={p_s['P3_ISO']:.4f}")

    # 5. ALSO CHECK EXACT `day_idx % 63` (day-level?) & `wk % 9` VARIANCE OF `res_e` ACROSS ALL 142 RIDERS!
    print("\n=== 5. TOP 20 `(true_rider_id, wk%9)` MOST EXTREME MEAN RESIDUALS (|m| > 2, n >= 20) ===")
    g9 = df.groupby(["true_rider_id", df["wk"] % 9]).agg(
        n=("res_e", "size"), m=("res_e", "mean"), sd=("res_e", "std"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))),
        partner=("partner", "first"), veh=("vehicle", "first"),
    )
    g9b = g9[(g9["n"] >= 20) & (g9["m"].abs() > 1.8)].sort_values("m")
    print(f"  Count of extreme (rider, wk%9) bins (|m|>1.8, n>=20): {len(g9b)}")
    print(g9b.head(15).round(3).to_string())
    print("  Positive tail:\n", g9b.tail(10).round(3).to_string())

    # 6. CHECK `(true_rider_id, wk % 9)` FOR `speed` (`lr`!), NOT JUST `res_e`!!
    print("\n=== 6. CHECK `lr` (TRAVEL RATIO) FOR `(true_rider_id, wk % 9)`!! ===")
    for lam in [2.0, 5.0, 10.0, 20.0]:
        oo = np.zeros(len(df))
        key = df["rw9"].to_numpy()
        rr = df["res_e"].to_numpy()
        tv = df["trv"].to_numpy()
        for k in range(5):
            mt, mv = folds != k, folds == k
            w_sc = lam * np.mean(tv[mt] ** 2)
            tmp = pd.DataFrame({"k": key[mt], "num": tv[mt] * rr[mt], "den": tv[mt] ** 2}).groupby("k").sum()
            mp = tmp["num"] / (tmp["den"] + w_sc)
            oo[mv] = pd.Series(key[mv]).map(mp).fillna(0.0).to_numpy() * tv[mv]
        rm = np.sqrt(np.mean((rr - oo) ** 2))
        print(f"    (rider, wk%9) MULT-SPEED EB lam={lam:4.1f}: OOF={rm:.5f} (delta={rm-base_rmse:+.5f}!!)")


if __name__ == "__main__":
    main()
