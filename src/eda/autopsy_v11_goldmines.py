"""Surgical Grandmaster residual autopsy on v11_physics (4.77832) & final_v11_ensemble (4.73120).

Hunts strictly for REAL, high-sigma, unexploited physical/statistical signal in:
  1. Where `l2_lgbm_v9` beats `l2_catboost_v11` (diagnoses why v9+v10 got 31% ensemble weight!)
  2. Partner / rider / rest / drop / day / hour excess MSE & top-1% error anatomy
  3. Same-rider, same-rest, same-drop, and city/local temporal autocorrelation (weather/batching/mood!)
  4. Unsupervised dispatch preferences: lp_1h, lp_dow, lp_zone, lp_rest, lp_rain, rider_h_exact
  5. Higher-order feature interactions: order_value, items, bridge x hour/rain, zone x day, minute_of_hour,
     date x hour residual correlation across partners (P1 vs P2 vs P3!), rest x day, rider x day!
  6. Bimodal / heteroscedastic noise check & residual skewness/kurtosis per rider/partner!
"""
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
    p9 = np.load(ARTIFACTS_DIR / "oof_v9_physics.npy")
    cb11 = np.load(ARTIFACTS_DIR / "oof_l2_catboost_v11.npy")
    lg9 = np.load(ARTIFACTS_DIR / "oof_l2_lgbm_v9.npy")
    ens11 = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
    r11 = y - p11
    re = y - ens11
    print(f"OOF RMSE: v9={np.sqrt(np.mean((y-p9)**2)):.5f} | v10={np.sqrt(np.mean((y-p10)**2)):.5f} | "
          f"v11={np.sqrt(np.mean(r11**2)):.5f} | cb11={np.sqrt(np.mean((y-cb11)**2)):.5f} | "
          f"ens11={np.sqrt(np.mean(re**2)):.5f}")

    # 1. WHY DID l2_lgbm_v9 GET 14% WEIGHT (AND v9+v10 31%)?!
    print("\n=== 1. WHERE DOES l2_lgbm_v9 BEAT l2_catboost_v11? (MSE_cb11 - MSE_lg9, + means v9 WINS!) ===")
    d_mse = (y - cb11) ** 2 - (y - lg9) ** 2
    df_d = pd.DataFrame({
        "rid": tr["rider_v5_id"].to_numpy(),
        "part": tr["partner"].to_numpy(),
        "p2m": tr["is_p2_merged"].to_numpy(),
        "p1c": tr["is_p1_slot_coll"].to_numpy(),
        "d_mse": d_mse,
        "abs_diff": np.abs(cb11 - lg9),
        "r11": r11,
        "re": re,
        "e_cb11": (y - cb11) ** 2,
        "e_lg9": (y - lg9) ** 2,
    })
    print("By partner:")
    for pt, g in df_d.groupby("part"):
        print(f"  {pt:6s} n={len(g):5d} cb11={math.sqrt(g.e_cb11.mean()):.5f} lg9={math.sqrt(g.e_lg9.mean()):.5f} delta={math.sqrt(g.e_lg9.mean())-math.sqrt(g.e_cb11.mean()):+.5f}")
    gr = df_d.groupby("rid").agg(n=("d_mse", "size"), sum_dmse=("d_mse", "sum"), rmse_cb11=("e_cb11", lambda s: math.sqrt(s.mean())), rmse_lg9=("e_lg9", lambda s: math.sqrt(s.mean())), part=("part", "first"), p2m=("p2m", "mean"), std_r=("re", "std"))
    gr["delta"] = gr["rmse_lg9"] - gr["rmse_cb11"]
    print(f"Riders where lg9 beats cb11: {(gr.sum_dmse > 0).sum()} / {len(gr)} | total sum_dmse={gr.sum_dmse.sum():.1f}")
    print("Top 12 riders where lg9 beats cb11 (total MSE saved by lg9):")
    print(gr.sort_values("sum_dmse", ascending=False).head(12)[["n", "part", "p2m", "std_r", "rmse_cb11", "rmse_lg9", "delta", "sum_dmse"]].round(3).to_string())
    print("Top 8 riders where cb11 beats lg9:")
    print(gr.sort_values("sum_dmse", ascending=True).head(8)[["n", "part", "p2m", "std_r", "rmse_cb11", "rmse_lg9", "delta", "sum_dmse"]].round(3).to_string())

    # Also check by rider order count bin!
    gr["n_bin"] = pd.cut(gr["n"], [0, 100, 250, 500, 900, 5000])
    print("\nBy rider order count bin:")
    gb = gr.groupby("n_bin", observed=False).agg(n_r=("n", "size"), n_ord=("n", "sum"), mean_sum_dmse=("sum_dmse", "mean"), tot_dmse=("sum_dmse", "sum"), mean_delta=("delta", "mean"))
    print(gb.round(3).to_string())

    # 2. TEMPORAL AUTOCORRELATION: SAME-DAY CROSS-PARTNER, DATE x HOUR, DATE x ZONE, AR(1) WEATHER!
    print("\n=== 2. CROSS-PARTNER & WITHIN-DAY TEMPORAL WEATHER / SURGE SIGNAL IN `re` ===")
    dt_h = tr["day_idx_int"].to_numpy() * 24 + tr["hour_int"].to_numpy()
    dt_hh = tr["day_idx_int"].to_numpy() * 48 + tr["half_hour_int"].to_numpy()
    df_t = pd.DataFrame({
        "day": tr["day_idx_int"].to_numpy(),
        "dh": dt_h,
        "dhh": dt_hh,
        "ts": tr["ts_min"].to_numpy(),
        "part": tr["partner"].to_numpy(),
        "re": re,
        "r11": r11,
        "rx": tr["rx_km"].to_numpy(),
        "ry": tr["ry_km"].to_numpy(),
        "dx": tr["dx_km"].to_numpy(),
        "dy": tr["dy_km"].to_numpy(),
        "rid": tr["rider_v5_id"].to_numpy(),
        "rest": tr["rest_id"].to_numpy(),
        "drop": tr["drop_id"].to_numpy(),
        "cross": ((tr["rx_km"].to_numpy() > 0) != (tr["dx_km"].to_numpy() > 0)).astype(int),
        "dist": tr["dist_clean_km"].to_numpy(),
    })
    # ANOVA / excess variance tests (expected F ~ 1.0 under pure iid noise!)
    for col in ["day", "dh", "dhh"]:
        g = df_t.groupby(col)["re"].agg(n="size", m="mean", s2=lambda s: np.var(s))
        g = g[g["n"] >= 8]
        v_obs = float(np.var(g["m"]))
        v_exp = float(np.mean(np.var(re) / g["n"]))
        print(f"  Group {col:4s} (K={len(g):4d}, n>=8): var(mean)={v_obs:.4f} vs expected_iid={v_exp:.4f} | RATIO={v_obs/v_exp:.3f}x!")

    # Cross-partner correlation of date x hour means!
    piv_dh = df_t.pivot_table(index="dh", columns="part", values="re", aggfunc="mean")
    cnt_dh = df_t.pivot_table(index="dh", columns="part", values="re", aggfunc="size").fillna(0)
    for a, b in [("P1_YMD", "P2_DMY"), ("P1_YMD", "P3_ISO"), ("P2_DMY", "P3_ISO")]:
        m = (cnt_dh[a] >= 3) & (cnt_dh[b] >= 3)
        c, pv = stats.pearsonr(piv_dh.loc[m, a], piv_dh.loc[m, b])
        print(f"  Cross-partner date*hour corr({a}, {b}) [n_bkts={m.sum()}]: r={c:+.4f}, p={pv:.2e}")

    # Cross-partner correlation of daily means!
    piv_d = df_t.pivot_table(index="day", columns="part", values="re", aggfunc="mean")
    for a, b in [("P1_YMD", "P2_DMY"), ("P1_YMD", "P3_ISO"), ("P2_DMY", "P3_ISO")]:
        c, pv = stats.pearsonr(piv_d[a], piv_d[b])
        print(f"  Cross-partner DAY corr({a}, {b}): r={c:+.4f}, p={pv:.2e}")

    # Check if date x half-hour residual differs across river side / city quadrant!
    df_t["q_zone"] = ((df_t["rx"] > 0).astype(int) * 2 + (df_t["ry"] > 0).astype(int))
    piv_dz = df_t.pivot_table(index="dh", columns="q_zone", values="re", aggfunc="mean")
    cnt_dz = df_t.pivot_table(index="dh", columns="q_zone", values="re", aggfunc="size").fillna(0)
    m_z = (cnt_dz[0] >= 3) & (cnt_dz[3] >= 3)
    print(f"  Same-date*hour corr(quad0, quad3) [n={m_z.sum()}]: r={stats.pearsonr(piv_dz.loc[m_z, 0], piv_dz.loc[m_z, 3])[0]:+.4f}")

    # 3. SAME-RIDER, SAME-RESTAURANT, SAME-DROP CONSECUTIVE RESIDUAL AUTOCORRELATION (by dt bucket!)
    print("\n=== 3. CONSECUTIVE-ORDER RESIDUAL AUTOCORRELATION IN `re` ===")
    for entity_col, bins in [
        ("rid", [0, 15, 30, 60, 120, 360, 1440, 10080, 1e9]),
        ("rest", [0, 5, 10, 20, 40, 90, 240, 1440, 1e9]),
        ("drop", [0, 15, 30, 60, 180, 1440, 1e9]),
    ]:
        s = df_t.sort_values([entity_col, "ts"]).reset_index(drop=True)
        same = s[entity_col].to_numpy()[1:] == s[entity_col].to_numpy()[:-1]
        dt_d = s["ts"].to_numpy()[1:] - s["ts"].to_numpy()[:-1]
        x1, x2 = s["re"].to_numpy()[:-1][same], s["re"].to_numpy()[1:][same]
        dt_d = dt_d[same]
        print(f"  Entity={entity_col}:")
        for lo, hi in zip(bins[:-1], bins[1:]):
            mb = (dt_d >= lo) & (dt_d < hi)
            if mb.sum() >= 50:
                c, pv = stats.pearsonr(x1[mb], x2[mb])
                cov = float(np.mean(x1[mb] * x2[mb]))
                print(f"    dt in [{lo:5.0f}, {hi:7.0f})m: n={mb.sum():5d} corr={c:+.4f} p={pv:.2e} cov={cov:+.3f}")

    # Global nearest-in-time residual correlation (city-wide shock / weather wave / minute surge!)
    sg = df_t.sort_values("ts").reset_index(drop=True)
    dtg = np.diff(sg["ts"].to_numpy())
    x1g, x2g = sg["re"].to_numpy()[:-1], sg["re"].to_numpy()[1:]
    dgeo = np.hypot(sg["rx"].to_numpy()[1:] - sg["rx"].to_numpy()[:-1], sg["ry"].to_numpy()[1:] - sg["ry"].to_numpy()[:-1])
    print("  City-wide consecutive orders (different rider/rest):")
    diff_rr = (sg["rid"].to_numpy()[1:] != sg["rid"].to_numpy()[:-1]) & (sg["rest"].to_numpy()[1:] != sg["rest"].to_numpy()[:-1])
    for name, mb in [
        ("dt<=2m & d<1.5km", diff_rr & (dtg <= 2.0) & (dgeo < 1.5)),
        ("dt<=2m & d>=3km", diff_rr & (dtg <= 2.0) & (dgeo >= 3.0)),
        ("dt<=5m & all", diff_rr & (dtg <= 5.0)),
        ("dt<=15m & same_part", diff_rr & (dtg <= 15.0) & (sg["part"].to_numpy()[1:] == sg["part"].to_numpy()[:-1])),
        ("dt<=15m & diff_part", diff_rr & (dtg <= 15.0) & (sg["part"].to_numpy()[1:] != sg["part"].to_numpy()[:-1])),
    ]:
        if mb.sum() >= 50:
            c, pv = stats.pearsonr(x1g[mb], x2g[mb])
            print(f"    {name:22s}: n={mb.sum():5d} corr={c:+.4f} p={pv:.2e}")

    # 4. CHECK ENTITY x ENTITY / ENTITY x TIME / NON-HARMONIC RIDER-HOUR RESIDUALS!
    print("\n=== 4. ANOVA F-RATIO EXCESS VARIANCE SCAN ON `re` (expected ~1.0 under iid noise!) ===")
    # Note: divide var(mean) by var(re)/n using unbiased within-group check via random perm vs real!
    def check_group(name, key, min_n=10):
        g = pd.DataFrame({"k": key, "r": re}).groupby("k")["r"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
        g = g[g["n"] >= min_n]
        if len(g) < 5:
            return
        n_tot = g["n"].sum()
        k_cnt = len(g)
        msb = float(np.sum(g["n"] * (g["m"] - g["m"].mean()) ** 2) / (k_cnt - 1))
        msw = float(g["ss"].sum() / (n_tot - k_cnt))
        f_stat = msb / msw
        pv = float(1.0 - stats.f.cdf(f_stat, k_cnt - 1, n_tot - k_cnt))
        extra_var = max(0.0, (msb - msw) * (k_cnt - 1) / n_tot)
        print(f"  {name:28s}: K={k_cnt:5d} F={f_stat:.4f} (p={pv:.2e}) est_extra_MSE={extra_var:.4f} (sqrt={math.sqrt(extra_var):.3f}m)")

    rid = tr["rider_v5_id"].to_numpy()
    rsub = tr["rider_w9_sub_id"].to_numpy()
    rest = tr["rest_id"].to_numpy()
    drop = tr["drop_id"].to_numpy()
    day = tr["day_idx_int"].to_numpy()
    wk = day // 7
    w9 = wk % 9
    hr = tr["hour_int"].to_numpy()
    hh = tr["half_hour_int"].to_numpy()
    dow = tr["dow"].to_numpy()
    part = tr["partner"].map({"P1_YMD": 0, "P2_DMY": 1, "P3_ISO": 2}).to_numpy()
    cui = pd.Categorical(tr["cuisine"]).codes
    veh = pd.Categorical(tr["vehicle"]).codes
    rx_b = np.round(tr["rx_km"].to_numpy() / 2.0).astype(int)
    ry_b = np.round(tr["ry_km"].to_numpy() / 2.0).astype(int)
    dx_b = np.round(tr["dx_km"].to_numpy() / 2.0).astype(int)
    dy_b = np.round(tr["dy_km"].to_numpy() / 2.0).astype(int)
    min5 = (np.floor(tr["ts_min"].to_numpy() % 60.0 / 5.0)).astype(int)
    min1 = (np.floor(tr["ts_min"].to_numpy() % 60.0)).astype(int)
    dt_prev_b = np.digitize(tr["cs_dt_prev"].to_numpy(), [0, 15, 25, 35, 45, 60, 90, 150, 300, 1000])
    cross = ((tr["rx_km"].to_numpy() > 0) != (tr["dx_km"].to_numpy() > 0)).astype(int)

    check_group("rider_v5_id", rid, 20)
    check_group("rider_v5 * hour_int", rid * 24 + hr, 10)
    check_group("rider_v5 * is_wknd", rid * 2 + (dow >= 5).astype(int), 20)
    check_group("rider_v5 * dow", rid * 7 + dow, 10)
    check_group("rider_v5 * w9", rid * 9 + w9, 10)
    check_group("rider_v5 * wk", rid * 20 + wk, 10)
    check_group("rider_v5 * day", rid * 130 + day, 5)
    check_group("rider_v5 * r_zone(2km)", rid * 200 + (rx_b + 5) * 10 + (ry_b + 5), 10)
    check_group("rider_v5 * d_zone(2km)", rid * 200 + (dx_b + 5) * 10 + (dy_b + 5), 10)
    check_group("rider_v5 * cross_river", rid * 2 + cross, 15)
    check_group("rider_v5 * cuisine", rid * 10 + cui, 10)
    check_group("rider_sub * hour_int", rsub * 24 + hr, 10)
    check_group("rest_id", rest, 15)
    check_group("rest_id * hour_int", rest * 24 + hr, 10)
    check_group("rest_id * is_wknd", rest * 2 + (dow >= 5).astype(int), 15)
    check_group("rest_id * dow", rest * 7 + dow, 10)
    check_group("rest_id * wk", rest * 20 + wk, 10)
    check_group("rest_id * day", rest * 130 + day, 5)
    check_group("drop_id", drop, 15)
    check_group("drop_id * hour_int", drop * 24 + hr, 10)
    check_group("drop_id * is_wknd", drop * 2 + (dow >= 5).astype(int), 15)
    check_group("drop_id * part", drop * 3 + part, 15)
    check_group("day * r_zone(2km)", day * 200 + (rx_b + 5) * 10 + (ry_b + 5), 10)
    check_group("day * cross_river", day * 2 + cross, 20)
    check_group("day * cuisine", day * 10 + cui, 20)
    check_group("day * vehicle", day * 5 + veh, 20)
    check_group("day * hh_int", day * 48 + hh, 8)
    check_group("day * hour_int", day * 24 + hr, 10)
    check_group("cuisine * hour_int", cui * 24 + hr, 20)
    check_group("cuisine * is_wknd", cui * 2 + (dow >= 5).astype(int), 50)
    check_group("partner * min5", part * 12 + min5, 50)
    check_group("min1 (0..59)", min1, 50)
    check_group("partner * hh_int", part * 48 + hh, 30)
    check_group("partner * day", part * 130 + day, 30)
    check_group("partner * cross_river", part * 2 + cross, 50)
    check_group("vehicle * r_zone(2km)", veh * 200 + (rx_b + 5) * 10 + (ry_b + 5), 30)
    check_group("rider_v5 * dt_prev_b", rid * 12 + dt_prev_b, 10)
    check_group("part * dt_prev_b", part * 12 + dt_prev_b, 50)
    check_group("rest_id * rider_v5", rest * 200 + rid, 5)
    check_group("drop_id * rider_v5", drop * 200 + rid, 5)
    check_group("r_zone(1km) * d_zone(1km)", ((np.round(tr["rx_km"].to_numpy()).astype(int)+10)*20+(np.round(tr["ry_km"].to_numpy()).astype(int)+10))*400 + ((np.round(tr["dx_km"].to_numpy()).astype(int)+10)*20+(np.round(tr["dy_km"].to_numpy()).astype(int)+10)), 15)

    # 5. UNSUPERVISED DISPATCH PREFERENCES vs `re` & `re / dist`!
    print("\n=== 5. UNSUPERVISED DISPATCH-PREFERENCE & FEATURE CORRELATIONS WITH `re` ===")
    full = pd.concat([tr[["rider_v5_id", "hour_int", "dow", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "drop_id", "day_idx_int", "vehicle"]],
                      te[["rider_v5_id", "hour_int", "dow", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "drop_id", "day_idx_int", "vehicle"]]], ignore_index=True)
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

    # Check scalar features + non-linear tails
    for cname in ["order_value", "items_count", "dist_clean_km", "hour_float", "rider_age", "rider_rating", "restaurant_rating", "day_idx_int", "id"]:
        if cname in tr.columns:
            v = tr[cname].to_numpy(np.float64)
            m = np.isfinite(v)
            c, pv = stats.pearsonr(v[m], re[m])
            print(f"  feat {cname:18s}: corr={c:+.4f} (p={pv:.2e})")

    # Also check variance / skewness / kurtosis by partner & rider!
    print("\n=== 6. RESIDUAL DISTRIBUTION & HETEROSCEDASTICITY ===")
    for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        m = tr["partner"].to_numpy() == pt
        rr = re[m]
        print(f"  {pt:6s}: mean={rr.mean():+.3f} std={rr.std():.3f} skew={stats.skew(rr):+.3f} kurt={stats.kurtosis(rr):+.3f} p01={np.percentile(rr,1):.1f} p99={np.percentile(rr,99):.1f}")

    # Check linear calibration of `re` vs each major v11 component!
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc, _ = pickle.load(f)
    print("\n=== 7. CORRELATION OF `re` WITH v11_physics INTERNAL COMPONENTS ===")
    for k, v in oc.items():
        v = np.asarray(v, np.float64)
        if np.std(v) > 1e-6:
            c, pv = stats.pearsonr(v, re)
            if abs(c) > 0.008:
                print(f"  comp {k:14s}: corr={c:+.4f} (p={pv:.2e})")


if __name__ == "__main__":
    main()
