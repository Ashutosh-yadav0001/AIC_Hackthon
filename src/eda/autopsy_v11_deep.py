"""Deep follow-up autopsy on the 4 smoking guns from autopsy_v11_goldmines.py!"""
import math
import pickle
import numpy as np
import pandas as pd
from scipy import stats

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
    p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
    cb11 = np.load(ARTIFACTS_DIR / "oof_l2_catboost_v11.npy")
    lg9 = np.load(ARTIFACTS_DIR / "oof_l2_lgbm_v9.npy")
    ens11 = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
    r11 = y - p11
    re = y - ens11

    # --- A. FINISH SECTIONS 5-7 FROM PREVIOUS SCRIPT (plus int32 fix!) ---
    print("=== A. UNSUPERVISED DISPATCH PREFERENCES & REMAINING FEATURE CORRS WITH `re` ===")
    full = pd.concat([
        tr[["rider_v5_id", "hour_int", "dow", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "drop_id", "day_idx_int", "vehicle"]],
        te[["rider_v5_id", "hour_int", "dow", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "drop_id", "day_idx_int", "vehicle"]],
    ], ignore_index=True)
    rid = tr["rider_v5_id"].to_numpy()
    n_r = int(full["rider_v5_id"].max()) + 1
    full["rz"] = (np.round(full["rx_km"] / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"] / 2.0).astype(int) + 5)
    full["dz"] = (np.round(full["dx_km"] / 2.0).astype(int) + 5) * 10 + (np.round(full["dy_km"] / 2.0).astype(int) + 5)
    dist_tr = np.maximum(tr["dist_clean_km"].to_numpy(), 0.5)
    for col, pn in [("hour_int", 8.0), ("dow", 8.0), ("rz", 8.0), ("dz", 8.0), ("rest_id", 4.0), ("drop_id", 4.0)]:
        codes, _ = pd.factorize(full[col])
        nc = int(codes.max()) + 1
        cnt = np.zeros((n_r, nc), dtype=np.float64)
        np.add.at(cnt, (full["rider_v5_id"].to_numpy(), codes), 1.0)
        p_c = np.maximum(cnt.sum(0) / cnt.sum(), 1e-6)
        p_rc = (cnt + pn * p_c[None, :]) / (cnt.sum(1, keepdims=True) + pn)
        lp = np.clip(np.log(p_rc / p_c[None, :]), -3.0, 3.0)[rid, codes[:len(tr)]]
        c1, pv1 = stats.pearsonr(lp, re)
        c2, pv2 = stats.pearsonr(lp * dist_tr, re)
        print(f"  lp({col:8s}): corr(lp, re)={c1:+.4f} (p={pv1:.2e}) | corr(lp*dist, re)={c2:+.4f} (p={pv2:.2e})")

    for cname in ["order_value", "items_count", "dist_clean_km", "hour_float", "rider_age", "rider_rating", "restaurant_rating", "day_idx_int", "id"]:
        if cname in tr.columns:
            v = tr[cname].to_numpy(np.float64)
            m = np.isfinite(v)
            c, pv = stats.pearsonr(v[m], re[m])
            print(f"  feat {cname:18s}: corr={c:+.4f} (p={pv:.2e})")

    veh = pd.Categorical(tr["vehicle"]).codes.astype(np.int32)
    rx_b = np.round(tr["rx_km"].to_numpy() / 2.0).astype(np.int32)
    ry_b = np.round(tr["ry_km"].to_numpy() / 2.0).astype(np.int32)
    dt_prev_b = np.digitize(tr["cs_dt_prev"].to_numpy(), [0, 15, 25, 35, 45, 60, 90, 150, 300, 1000]).astype(np.int32)
    part = tr["partner"].map({"P1_YMD": 0, "P2_DMY": 1, "P3_ISO": 2}).to_numpy(np.int32)
    rest = tr["rest_id"].to_numpy(np.int32)
    drop = tr["drop_id"].to_numpy(np.int32)

    def check_g(name, key, min_n=10):
        g = pd.DataFrame({"k": key, "r": re}).groupby("k")["r"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
        g = g[g["n"] >= min_n]
        n_tot, k_cnt = int(g["n"].sum()), len(g)
        msb = float(np.sum(g["n"] * (g["m"] - g["m"].mean()) ** 2) / (k_cnt - 1))
        msw = float(g["ss"].sum() / (n_tot - k_cnt))
        f_stat = msb / msw
        pv = float(1.0 - stats.f.cdf(f_stat, k_cnt - 1, n_tot - k_cnt))
        ev = max(0.0, (msb - msw) * (k_cnt - 1) / n_tot)
        print(f"  {name:28s}: K={k_cnt:5d} F={f_stat:.4f} (p={pv:.2e}) est_extra_MSE={ev:.4f}")

    check_g("vehicle * r_zone(2km)", veh * 200 + (rx_b + 5) * 10 + (ry_b + 5), 30)
    check_g("rider_v5 * dt_prev_b", rid.astype(np.int32) * 12 + dt_prev_b, 10)
    check_g("part * dt_prev_b", part * 12 + dt_prev_b, 50)
    check_g("rest_id * rider_v5", rest * 200 + rid.astype(np.int32), 5)
    check_g("drop_id * rider_v5", drop * 200 + rid.astype(np.int32), 5)

    # --- B. SMOKING GUN #1: WHY DID R20, R71, R34, R91, R33, R118, R39, R25, R84 OVERFIT IN v11?! ---
    print("\n=== B. BIMODAL / SMALL-n RIDER OVERFITTING & v11 vs v10 RESIDUAL AUTOPSY ===")
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc11, _ = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v10_physics.pkl", "rb") as f:
        oc10, _ = pickle.load(f)
    # Inspect delta(r_pace_11 - r_pace_10) variance & corr with `y - p11` and `y - p10`!
    d_pace = np.asarray(oc11["r_pace"], np.float64) - np.asarray(oc10["r_pace"], np.float64)
    d_bias = np.asarray(oc11["r_bias"], np.float64) - np.asarray(oc10["r_bias"], np.float64)
    d_pred = p11 - p10
    df_r = pd.DataFrame({
        "rid": rid, "part": tr["partner"].to_numpy(), "y": y, "p10": p10, "p11": p11, "re": re,
        "r11": r11, "r10": y - p10, "dp": d_pred, "d_pace": d_pace, "d_bias": d_bias,
        "cb11": cb11, "lg9": lg9, "hf": tr["hour_float"].to_numpy(), "dist": dist_tr,
        "dmse_11_10": (y - p11) ** 2 - (y - p10) ** 2,
    })
    gr = df_r.groupby("rid").agg(
        n=("y", "size"), part=("part", "first"), std_r=("r10", "std"),
        rmse10=("r10", lambda s: math.sqrt(np.mean(s**2))),
        rmse11=("r11", lambda s: math.sqrt(np.mean(s**2))),
        std_dp=("dp", "std"),
        sum_dmse=("dmse_11_10", "sum"),
        slope_r10_dp=("dp", lambda s: 0.0),
    )
    gr["delta"] = gr["rmse11"] - gr["rmse10"]
    print(f"Riders hurt by v11 vs v10: {(gr.delta > 0).sum()} / {len(gr)} | total sum_dmse(hurt only)={gr.loc[gr.delta > 0, 'sum_dmse'].sum():+.1f}")
    print("Top 12 riders HURT by v11 vs v10 (+delta means v11 WORSE!):")
    print(gr.sort_values("sum_dmse", ascending=False).head(12)[["n", "part", "std_r", "std_dp", "rmse10", "rmse11", "delta", "sum_dmse"]].round(3).to_string())
    # Check slope of y - p10 on (p11 - p10) separately for bimodal (std>7) vs clean (std<=6) vs tiny (n<100)!
    df_r["r_std"] = df_r["rid"].map(gr["std_r"])
    df_r["r_n"] = df_r["rid"].map(gr["n"])
    for lbl, m in [
        ("CLEAN (std<=6, n>=100)", (df_r.r_std <= 6.0) & (df_r.r_n >= 100)),
        ("MED (6<std<=8, n>=100)", (df_r.r_std > 6.0) & (df_r.r_std <= 8.0) & (df_r.r_n >= 100)),
        ("BIMODAL (std>8)", df_r.r_std > 8.0),
        ("TINY (n<100)", df_r.r_n < 100),
        ("ALL", np.ones(len(df_r), dtype=bool)),
    ]:
        x = df_r.loc[m, "dp"].to_numpy()
        yv = df_r.loc[m, "r10"].to_numpy()
        slope = float(np.dot(x, yv) / max(np.dot(x, x), 1e-6))
        print(f"  {lbl:24s} n={m.sum():5d}: optimal scale on (p11-p10) = {slope:.3f} | std(dp)={x.std():.3f} | v10={math.sqrt(np.mean(yv**2)):.4f} v11={math.sqrt(np.mean((yv-x)**2)):.4f} scaled={math.sqrt(np.mean((yv-slope*x)**2)):.4f}")

    # Check if bimodal riders R20/R71/R34/R91/R33/R118/R39 are predictable from ANY feature (hour, rest, drop, day, dt_prev, items, veh)!
    print("\n--- Bimodal rider residual variance explanation test (R20, R71, R34, R91, R33, R118, R39) ---")
    b_rids = [20, 71, 34, 91, 33, 118, 39]
    bm = tr["rider_v5_id"].isin(b_rids).to_numpy()
    sub = tr.loc[bm].copy()
    sub["r"] = re[bm]
    sub["w9"] = (sub["day_idx_int"] // 7) % 9
    sub["is_hi"] = (sub["r"] > 8.0).astype(int)
    print(f"Bimodal subset n={len(sub)}, hi(>8m) rate={sub.is_hi.mean():.3f}, overall r std={sub.r.std():.3f}, fraction of ALL MSE={np.sum(sub.r**2)/np.sum(re**2):.3f}!!")
    for col in ["hour_float", "dist_clean_km", "items_count", "order_value", "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_next", "day_idx_int", "dow", "rider_rating", "restaurant_rating", "drop_cnt", "rx_km", "ry_km", "dx_km", "dy_km", "city_vol_pm30m", "city_day_vol_ratio"]:
        if col in sub.columns:
            v = sub[col].to_numpy(np.float64)
            ok = np.isfinite(v)
            c, pv = stats.pearsonr(v[ok], sub["is_hi"].to_numpy()[ok])
            if abs(c) > 0.03:
                print(f"  corr({col:18s}, is_hi) = {c:+.4f} (p={pv:.2e})")
    # Check ANOVA on bimodal subset: rider x w9, rider x rest, rider x drop, rider x hour, rider x day, rider x chain_id!
    for label, key in [
        ("rid * w9", sub["rider_v5_id"] * 9 + sub["w9"]),
        ("rid * day", sub["rider_v5_id"] * 130 + sub["day_idx_int"]),
        ("rid * dow", sub["rider_v5_id"] * 7 + sub["dow"]),
        ("rid * hour", sub["rider_v5_id"] * 24 + sub["hour_int"]),
        ("rid * is_cod", sub["rider_v5_id"] * 2 + (sub["payment"] == "cod").astype(int)),
        ("rid * rest_id", sub["rider_v5_id"] * 1000 + sub["rest_id"]),
        ("rid * drop_id", sub["rider_v5_id"] * 3000 + sub["drop_id"]),
        ("rid * chain_id", sub["rider_v5_id"] * 5000 + sub["chain_id"]),
    ]:
        g = pd.DataFrame({"k": key.to_numpy(), "r": sub["r"].to_numpy()}).groupby("k")["r"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
        g = g[g["n"] >= 5]
        if len(g) >= 5:
            nt, kc = int(g["n"].sum()), len(g)
            msb = float(np.sum(g["n"] * (g["m"] - g["m"].mean()) ** 2) / (kc - 1))
            msw = float(g["ss"].sum() / (nt - kc))
            print(f"  Bimodal {label:16s}: K={kc:4d} F={msb/msw:.4f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.2e})")

    # --- C. SMOKING GUN #3: `rider_v5 * w9` (p=3.27e-04!) ---
    print("\n=== C. TOP RIDERS DRIVING `rider_v5 * w9` (F=1.1515, p=3.27e-04!) ===")
    df_w9 = pd.DataFrame({"rid": rid, "part": tr["partner"].to_numpy(), "w9": (tr["day_idx_int"].to_numpy() // 7) % 9, "wk": tr["day_idx_int"].to_numpy() // 7, "r": re})
    rows = []
    for r_i, g in df_w9.groupby("rid"):
        gw = g.groupby("w9")["r"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
        gw = gw[gw["n"] >= 8]
        if len(gw) >= 4:
            nt, kc = int(gw["n"].sum()), len(gw)
            msb = float(np.sum(gw["n"] * (gw["m"] - gw["m"].mean()) ** 2) / (kc - 1))
            msw = float(gw["ss"].sum() / (nt - kc))
            pv = float(1.0 - stats.f.cdf(msb / msw, kc - 1, nt - kc))
            if pv < 0.02:
                rows.append((r_i, g["part"].iloc[0], len(g), round(msb / msw, 3), pv, [round(float(gw.loc[w, "m"]), 1) if w in gw.index else None for w in range(9)]))
    rows.sort(key=lambda x: x[4])
    for row in rows[:15]:
        print(f"  R{row[0]:3d} ({row[1]}, n={row[2]:4d}): F={row[3]:.3f} p={row[4]:.2e} | w9_means={row[5]}")

    # --- D. SMOKING GUN #3B: `rid dt < 15m` NEGATIVE CORR (-0.0754, p=1.9e-5!) BY PARTNER ---
    print("\n=== D. SAME-RIDER dt < 20m CORRELATION BY PARTNER ===")
    df_s = pd.DataFrame({
        "rid": rid, "part": tr["partner"].to_numpy(), "ts": tr["ts_min"].to_numpy(),
        "re": re, "r11": r11, "cs_dt_prev": tr["cs_dt_prev"].to_numpy(), "d": dist_tr,
        "dx": tr["dx_km"].to_numpy(), "dy": tr["dy_km"].to_numpy(),
        "rx": tr["rx_km"].to_numpy(), "ry": tr["ry_km"].to_numpy(),
    }).sort_values(["rid", "ts"]).reset_index(drop=True)
    same = df_s["rid"].to_numpy()[1:] == df_s["rid"].to_numpy()[:-1]
    dt_d = np.diff(df_s["ts"].to_numpy())[same]
    x1, x2 = df_s["re"].to_numpy()[:-1][same], df_s["re"].to_numpy()[1:][same]
    pt = df_s["part"].to_numpy()[1:][same]
    for pname in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 80)]:
            m = (pt == pname) & (dt_d >= lo) & (dt_d < hi)
            if m.sum() >= 30:
                c, pv = stats.pearsonr(x1[m], x2[m])
                print(f"  {pname} [{lo:2d},{hi:2d})m: n={m.sum():4d} corr={c:+.4f} p={pv:.2e} | mean(r1)={x1[m].mean():+.2f} mean(r2)={x2[m].mean():+.2f}")

    # --- E. SMOKING GUN #3C: LOCALIZED CITY-WIDE SPATIO-TEMPORAL MICRO-STORMS / JAMS! ---
    print("\n=== E. LOCALIZED SPATIO-TEMPORAL CORRELATION (different rider & different rest!) ===")
    sg = tr[["ts_min", "rx_km", "ry_km", "dx_km", "dy_km", "rider_v5_id", "rest_id", "day_idx_int"]].copy()
    sg["re"] = re
    sg = sg.sort_values("ts_min").reset_index(drop=True)
    ts_a = sg["ts_min"].to_numpy()
    rx_a, ry_a = sg["rx_km"].to_numpy(), sg["ry_km"].to_numpy()
    rid_a, rest_a, re_a = sg["rider_v5_id"].to_numpy(), sg["rest_id"].to_numpy(), sg["re"].to_numpy()
    # Pair i with i+1, i+2, i+3, i+5, i+10!
    ps_dt, ps_dg, ps_p1, ps_p2 = [], [], [], []
    for shift in (1, 2, 3, 4, 6, 10, 15, 25):
        m = (rid_a[shift:] != rid_a[:-shift]) & (rest_a[shift:] != rest_a[:-shift])
        dt_s = ts_a[shift:][m] - ts_a[:-shift][m]
        ok = dt_s <= 30.0
        dg = np.hypot(rx_a[shift:][m][ok] - rx_a[:-shift][m][ok], ry_a[shift:][m][ok] - ry_a[:-shift][m][ok])
        ps_dt.append(dt_s[ok]); ps_dg.append(dg)
        ps_p1.append(re_a[:-shift][m][ok]); ps_p2.append(re_a[shift:][m][ok])
    dt_all = np.concatenate(ps_dt); dg_all = np.concatenate(ps_dg)
    p1_all = np.concatenate(ps_p1); p2_all = np.concatenate(ps_p2)
    for dlo, dhi in [(0.0, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 10.0)]:
        for tlo, thi in [(0, 3), (3, 10), (10, 30)]:
            m = (dg_all >= dlo) & (dg_all < dhi) & (dt_all >= tlo) & (dt_all < thi)
            if m.sum() >= 200:
                c, pv = stats.pearsonr(p1_all[m], p2_all[m])
                if abs(c) > 0.015 or (dlo < 1.5 and tlo < 10):
                    print(f"  d=[{dlo:.1f},{dhi:.1f})km dt=[{tlo:2d},{thi:2d})m: n={m.sum():6d} corr={c:+.4f} p={pv:.2e}")

    # --- F. CHECK `re` vs `comps_v11` ---
    print("\n=== F. `re` CORRELATION WITH v11 COMPONENTS ===")
    for k, v in oc11.items():
        va = np.asarray(v, np.float64)
        if np.std(va) > 1e-6:
            c, pv = stats.pearsonr(va, re)
            if abs(c) > 0.008:
                print(f"  comp {k:14s}: corr={c:+.4f} (p={pv:.2e})")


if __name__ == "__main__":
    main()
