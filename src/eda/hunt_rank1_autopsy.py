"""Brutal Rank-1 Forensic Autopsy on final 4.9424 ensemble residuals!

Goal: locate the exact missing ~1.7-2.5 min^2 of MSE separating
our #2 Public LB (4.86159 / CV 4.9424) from #1 (4.69013)!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    res = y - p
    df = tr.copy()
    df["p"] = p
    df["v8"] = v8
    df["res"] = res
    df["res_v8"] = y - v8
    df["sq"] = res ** 2
    df["abs_res"] = np.abs(res)
    tot_mse = df["sq"].sum()
    print(f"FINAL OOF RMSE = {np.sqrt(df['sq'].mean()):.5f} | Total SSE = {tot_mse:,.1f} | Mean MSE = {df['sq'].mean():.4f}")
    print(f"Residual quantiles: {np.round(np.quantile(res, [0.001,0.01,0.05,0.25,0.5,0.75,0.95,0.99,0.999]), 2)}")
    print(f"Skew = {pd.Series(res).skew():.3f} | Excess kurtosis = {pd.Series(res).kurt():.3f}")

    # 1. Partner x Pure/Merged x Vehicle breakdown
    print("\n=== 1. MSE SHARE BY PARTNER x MERGED x VEHICLE ===")
    df["grp"] = df["partner"].astype(str) + "|" + np.where(df["is_p2_merged"] == 1, "P2m", np.where(df["is_pure_rider"] == 1, "pure", "coll"))
    g1 = df.groupby("grp").agg(n=("sq", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())), mse_share=("sq", lambda s: 100 * s.sum() / tot_mse), bias=("res", "mean"), std=("res", "std"))
    print(g1.round(3).to_string())
    gv = df.groupby(["partner", "vehicle"]).agg(n=("sq", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())), mse_share=("sq", lambda s: 100 * s.sum() / tot_mse), bias=("res", "mean"))
    print("\n" + gv.round(3).to_string())

    # 2. Temporal Citywide Anomalies (day, day x hour, day x 30m, dow, week)
    print("\n=== 2. CITYWIDE TEMPORAL ANOMALIES ===")
    df["week"] = df["day_idx_int"] // 7
    gd = df.groupby("day_idx_int").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean())), vol=("id", "size"))
    iid_d = df["res"].std() / np.sqrt(gd["n"].median())
    print(f"  Day mean std = {gd['m'].std():.3f} vs iid={iid_d:.3f} ({gd['m'].std()/iid_d:.2f}x)")
    print("  Top 10 worst |day_mean|:\n", gd.reindex(gd["m"].abs().sort_values(ascending=False).index).head(10).round(3).to_string())
    print("  Top 10 worst day RMSE:\n", gd.sort_values("rmse", ascending=False).head(10).round(3).to_string())

    gdh = df.groupby(["day_idx_int", "hour_int"]).agg(n=("res", "size"), m=("res", "mean"), sd=("res", "std"))
    gdh_b = gdh[gdh["n"] >= 20]
    iid_dh = df["res"].std() / np.sqrt(gdh_b["n"].median())
    print(f"\n  Day x Hour (n>=20, k={len(gdh_b)}, med_n={gdh_b['n'].median():.0f}): mean_std={gdh_b['m'].std():.3f} vs iid={iid_dh:.3f} ({gdh_b['m'].std()/iid_dh:.2f}x)")
    print("  Top 12 worst |day x hour mean|:\n", gdh_b.reindex(gdh_b["m"].abs().sort_values(ascending=False).index).head(12).round(3).to_string())

    g_hh = df.groupby(["day_idx_int", "half_hour_int"]).agg(n=("res", "size"), m=("res", "mean"))
    gb_hh = g_hh[g_hh["n"] >= 10]
    iid_hh = df["res"].std() / np.sqrt(gb_hh["n"].median())
    print(f"\n  Day x 30min (n>=10, k={len(gb_hh)}, med_n={gb_hh['n'].median():.0f}): mean_std={gb_hh['m'].std():.3f} vs iid={iid_hh:.3f} ({gb_hh['m'].std()/iid_hh:.2f}x)")
    print("  Top 10 worst |day x 30min mean|:\n", gb_hh.reindex(gb_hh["m"].abs().sort_values(ascending=False).index).head(10).round(3).to_string())

    print("\n  Mean residual by half_hour_int (abs > 0.25):")
    ghh = df.groupby("half_hour_int").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean())))
    print(ghh[ghh["m"].abs() > 0.20].round(3).to_string())

    print("\n  Mean residual by week:")
    print(df.groupby("week").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())
    print("\n  Mean residual by dow:")
    print(df.groupby("dow").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())

    # 3. Rider, Restaurant, Drop variance & AUTOCORRELATION!
    print("\n=== 3. ENTITY VARIANCE & AUTOCORRELATION ===")
    gr = df.groupby("true_rider_id").agg(
        n=("res", "size"), m=("res", "mean"), sd=("res", "std"), rmse=("sq", lambda s: np.sqrt(s.mean())),
        share=("sq", lambda s: 100 * s.sum() / tot_mse), skew=("res", lambda s: s.skew()),
        partner=("partner", "first"), veh=("vehicle", "first"), pure=("is_pure_rider", "first"), p2m=("is_p2_merged", "first"),
    )
    print(f"  True rider mean_std={gr['m'].std():.3f}, RMSE min/med/max = {gr['rmse'].min():.2f}/{gr['rmse'].median():.2f}/{gr['rmse'].max():.2f}")
    print("  Top 20 riders by MSE share:\n", gr.sort_values("share", ascending=False).head(20).round(3).to_string())

    # Rider x Day variance ratio!
    grd = df.groupby(["true_rider_id", "day_idx_int"]).agg(n=("res", "size"), m=("res", "mean"))
    grd_b = grd[grd["n"] >= 4]
    iid_rd = df["res"].std() / np.sqrt(grd_b["n"].median())
    print(f"\n  TrueRider x Day (n>=4, k={len(grd_b)}, med_n={grd_b['n'].median():.0f}): mean_std={(grd_rd := grd_b['m'].std()):.3f} vs iid={iid_rd:.3f} ({grd_rd/iid_rd:.2f}x)")

    # Consecutive residual corr inside true_rider_id (chain) and inside rest_id and drop_id!
    print("\n  Chain / Entity lag-1 residual correlation (both Train-adjacent orders):")
    df_s = df.sort_values(["chain_id", "ts_min"])
    same_ch = df_s["chain_id"].to_numpy()[1:] == df_s["chain_id"].to_numpy()[:-1]
    dt_ch = df_s["ts_min"].to_numpy()[1:] - df_s["ts_min"].to_numpy()[:-1]
    r_cur, r_prv = df_s["res"].to_numpy()[1:], df_s["res"].to_numpy()[:-1]
    pure_ch = (df_s["is_pure_rider"].to_numpy()[1:] == 1) & (df_s["is_pure_rider"].to_numpy()[:-1] == 1)
    same_rst = df_s["rest_id"].to_numpy()[1:] == df_s["rest_id"].to_numpy()[:-1]
    for lbl, m in [
        ("same chain, ALL", same_ch),
        ("same chain, dt<20m", same_ch & (dt_ch < 20)),
        ("same chain, dt 20-60m", same_ch & (dt_ch >= 20) & (dt_ch < 60)),
        ("same chain, dt 60-240m", same_ch & (dt_ch >= 60) & (dt_ch < 240)),
        ("same chain, dt>240m", same_ch & (dt_ch >= 240)),
        ("same chain, PURE dt<30m", same_ch & pure_ch & (dt_ch < 30)),
        ("same chain, PURE dt 30-120m", same_ch & pure_ch & (dt_ch >= 30) & (dt_ch < 120)),
        ("same chain, PURE same_rest", same_ch & pure_ch & same_rst & (dt_ch < 45)),
    ]:
        if m.sum() > 20:
            print(f"    {lbl:30s}: n={m.sum():6d} | corr(r_t, r_t-1) = {np.corrcoef(r_cur[m], r_prv[m])[0,1]:+.4f} | mean(r_t)={r_cur[m].mean():+.3f} | rmse={np.sqrt(np.mean(r_cur[m]**2)):.3f}")

    # Same restaurant consecutive orders
    df_r = df.sort_values(["rest_id", "ts_min"])
    sr_m = df_r["rest_id"].to_numpy()[1:] == df_r["rest_id"].to_numpy()[:-1]
    dtr = df_r["ts_min"].to_numpy()[1:] - df_r["ts_min"].to_numpy()[:-1]
    rr1, rr0 = df_r["res"].to_numpy()[1:], df_r["res"].to_numpy()[:-1]
    for lo, hi in [(0, 5), (5, 15), (15, 45), (45, 180), (180, 1440), (1440, 10000)]:
        m = sr_m & (dtr >= lo) & (dtr < hi)
        if m.sum() > 20:
            print(f"    same rest dt [{lo:4d},{hi:5d}): n={m.sum():6d} | corr={np.corrcoef(rr1[m], rr0[m])[0,1]:+.4f} | mean_r={rr1[m].mean():+.3f}")

    # Same phys_rest_id consecutive orders
    df_pr = df.sort_values(["phys_rest_id", "ts_min"])
    spr_m = (df_pr["phys_rest_id"].to_numpy()[1:] == df_pr["phys_rest_id"].to_numpy()[:-1]) & (df_pr["rest_id"].to_numpy()[1:] != df_pr["rest_id"].to_numpy()[:-1])
    dtpr = df_pr["ts_min"].to_numpy()[1:] - df_pr["ts_min"].to_numpy()[:-1]
    rpr1, rpr0 = df_pr["res"].to_numpy()[1:], df_pr["res"].to_numpy()[:-1]
    for lo, hi in [(0, 15), (15, 60), (60, 1440)]:
        m = spr_m & (dtpr >= lo) & (dtpr < hi)
        if m.sum() > 20:
            print(f"    same phys_rest DIFF partner dt [{lo:2d},{hi:4d}): n={m.sum():5d} | corr={np.corrcoef(rpr1[m], rpr0[m])[0,1]:+.4f}")

    # Same drop_id consecutive orders
    df_d = df.sort_values(["drop_id", "ts_min"])
    sd_m = df_d["drop_id"].to_numpy()[1:] == df_d["drop_id"].to_numpy()[:-1]
    dtd = df_d["ts_min"].to_numpy()[1:] - df_d["ts_min"].to_numpy()[:-1]
    rd1, rd0 = df_d["res"].to_numpy()[1:], df_d["res"].to_numpy()[:-1]
    for lo, hi in [(0, 30), (30, 180), (180, 1440), (1440, 20000)]:
        m = sd_m & (dtd >= lo) & (dtd < hi)
        if m.sum() > 20:
            print(f"    same drop dt [{lo:4d},{hi:5d}): n={m.sum():6d} | corr={np.corrcoef(rd1[m], rd0[m])[0,1]:+.4f}")

    # True rider across consecutive DAYS!
    gr_d = df.groupby(["true_rider_id", "day_idx_int"])["res"].mean().reset_index().sort_values(["true_rider_id", "day_idx_int"])
    same_rd = (gr_d["true_rider_id"].to_numpy()[1:] == gr_d["true_rider_id"].to_numpy()[:-1]) & (gr_d["day_idx_int"].to_numpy()[1:] - gr_d["day_idx_int"].to_numpy()[:-1] == 1)
    if same_rd.sum() > 50:
        print(f"    true_rider NEXT DAY mean corr: n={same_rd.sum()} | corr={np.corrcoef(gr_d['res'].to_numpy()[1:][same_rd], gr_d['res'].to_numpy()[:-1][same_rd])[0,1]:+.4f}")

    # 4. Rest x Day & Rest x Hour variance!
    grest = df.groupby("rest_id").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean())))
    grest_b = grest[grest["n"] >= 30]
    iid_rest = df["res"].std() / np.sqrt(grest_b["n"].median())
    print(f"\n  Rest (n>=30, k={len(grest_b)}): mean_std={grest_b['m'].std():.3f} vs iid={iid_rest:.3f} ({grest_b['m'].std()/iid_rest:.2f}x)")
    grstd = df.groupby(["rest_id", "day_idx_int"]).agg(n=("res", "size"), m=("res", "mean"))
    grstd_b = grstd[grstd["n"] >= 4]
    iid_rstd = df["res"].std() / np.sqrt(grstd_b["n"].median())
    print(f"  Rest x Day (n>=4, k={len(grstd_b)}): mean_std={grstd_b['m'].std():.3f} vs iid={iid_rstd:.3f} ({grstd_b['m'].std()/iid_rstd:.2f}x)")

    # 5. OVERLAP = cs_dt_prev - prev_pred!! (TRUE RIDER BUSY/STACKED TIME!)
    print("\n=== 4. TRUE OVERLAP (dt_prev - prev_order_pred) & BATCHING ===")
    pv_idx = df["cs_prev_idx"].to_numpy()
    # Map cs_prev_idx (which is index in combined tr+te?) Check range!
    print(f"  cs_prev_idx min/max: {pv_idx.min()} / {pv_idx.max()} (len tr={len(tr)}, len tr+te={len(tr)+len(te)})")
    # Also compute exact same-rider previous order within tr+te using true_rider_id!
    # Check dt_prev vs true_idle using ONLY train-known cs_prev_idx inside tr if aligned, or simple within-df sort:
    df_p = df[df["is_pure_rider"] == 1].sort_values(["true_rider_id", "ts_min"]).copy()
    same_p = df_p["true_rider_id"].to_numpy()[1:] == df_p["true_rider_id"].to_numpy()[:-1]
    same_day_p = df_p["day_idx_int"].to_numpy()[1:] == df_p["day_idx_int"].to_numpy()[:-1]
    dt_pp = df_p["ts_min"].to_numpy()[1:] - df_p["ts_min"].to_numpy()[:-1]
    prev_y_p = df_p["delivery_minutes"].to_numpy()[:-1]
    prev_p_p = df_p["p"].to_numpy()[:-1]
    cur_res_p = df_p["res"].to_numpy()[1:]
    idle_est = dt_pp - prev_p_p
    idle_true = dt_pp - prev_y_p
    mp = same_p & same_day_p
    s_df = pd.DataFrame({
        "idle_est": idle_est[mp], "idle_true": idle_true[mp],
        "dt": dt_pp[mp], "prev_y": prev_y_p[mp], "prev_p": prev_p_p[mp],
        "cur_res": cur_res_p[mp], "cur_sq": cur_res_p[mp] ** 2,
    })
    bins_id = [-100, -40, -20, -10, 0, 10, 25, 60, 150, 1000]
    print("  Pure riders, SAME DAY, idle_est = dt_prev - prev_pred:")
    print(s_df.groupby(pd.cut(s_df["idle_est"], bins_id), observed=False).agg(n=("cur_res", "size"), m=("cur_res", "mean"), rmse=("cur_sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())
    print("\n  Pure riders, SAME DAY, idle_true = dt_prev - prev_actual_y:")
    print(s_df.groupby(pd.cut(s_df["idle_true"], bins_id), observed=False).agg(n=("cur_res", "size"), m=("cur_res", "mean"), rmse=("cur_sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())

    # 6. Check NUMERIC FEATURE CORRELATIONS WITH res, abs_res, AND sq!
    print("\n=== 5. TOP CORRELATIONS WITH res, |res|, AND res^2 ===")
    df["val_per_item"] = df["order_value"] / np.maximum(1, df["items_count"])
    df["id_num"] = pd.to_numeric(df["id"].astype(str).str.replace(r"\D+", "", regex=True), errors="coerce").fillna(-1)
    df["r_jit_km"] = np.hypot((df["restaurant_lat"] - df["r_lat_c"]) * 111.0, (df["restaurant_lon"] - df["r_lon_c"]) * 106.4)
    df["d_jit_km"] = np.hypot((df["drop_lat"] - df["d_lat_c"]) * 111.0, (df["drop_lon"] - df["d_lon_c"]) * 106.4)
    df["ts_sec"] = df["dt_ist"].dt.second if hasattr(df["dt_ist"], "dt") else 0
    df["ts_min_mod5"] = df["dt_ist"].dt.minute % 5 if hasattr(df["dt_ist"], "dt") else 0
    df["l1_dist"] = np.abs(df["delta_x_km"]) + np.abs(df["delta_y_km"])
    df["l1_minus_l2"] = df["l1_dist"] - df["dist_clean_km"]
    df["row_idx"] = np.arange(len(df))
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ("delivery_minutes", "p", "v8", "res", "res_v8", "sq", "abs_res")]
    rows = []
    for c in num_cols:
        s = df[c].to_numpy(np.float64)
        ok = np.isfinite(s)
        if ok.sum() > 100 and np.std(s[ok]) > 1e-12:
            rows.append((c, np.corrcoef(s[ok], res[ok])[0, 1], np.corrcoef(s[ok], np.abs(res[ok]))[0, 1], np.corrcoef(s[ok], res[ok] ** 2)[0, 1]))
    cdf = pd.DataFrame(rows, columns=["col", "c_res", "c_abs", "c_sq"])
    print("  Top 15 |corr(col, res)|:\n", cdf.reindex(cdf["c_res"].abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False))
    print("\n  Top 15 |corr(col, |res|)|:\n", cdf.reindex(cdf["c_abs"].abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False))

    # 7. Top 20 WORST individual rows & categorical slices
    print("\n=== 6. CATEGORICAL BIAS / RMSE (cuisine, payment) ===")
    print(df.groupby("cuisine").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())
    print("\n" + df.groupby("payment").agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean()))).round(3).to_string())
    print("\n=== 7. TOP 15 WORST SPATIAL CELLS (rx,ry) AND (dx,dy) ===")
    for lbl, lx, ly in [("PICKUP", "rx_km", "ry_km"), ("DROP", "dx_km", "dy_km")]:
        tmp = pd.DataFrame({"gx": (df[lx] / 1.5).round() * 1.5, "gy": (df[ly] / 1.5).round() * 1.5, "res": df["res"], "sq": df["sq"]})
        gs = tmp.groupby(["gx", "gy"]).agg(n=("res", "size"), m=("res", "mean"), rmse=("sq", lambda s: np.sqrt(s.mean())))
        gs = gs[gs["n"] >= 40]
        print(f"  {lbl} (n>=40) top 10 |mean_res|:\n", gs.reindex(gs["m"].abs().sort_values(ascending=False).index).head(10).round(3).to_string())

    # 8. Biggest 15 individual misses!
    print("\n=== 8. TOP 15 BIGGEST INDIVIDUAL MISSES ===")
    cols_show = ["partner", "vehicle", "cuisine", "day_idx_int", "hour_float", "dist_clean_km", "items_count", "true_rider_id", "is_pure_rider", "is_p2_merged", "cs_dt_prev", "cs_dt_next", "delivery_minutes", "p", "res"]
    print(df.reindex(df["abs_res"].sort_values(ascending=False).index).head(15)[cols_show].round(2).to_string())

    # 9. CHECK PURE CITYWIDE VOLUME-SPIKE & NEXT-ORDER TIMESTAMP GAPS (ORDER ID SEQUENCING!)
    print("\n=== 9. CHECK ORDER ID SEQUENCING & LOCAL RES CORR ===")
    df_id = df.sort_values("id_num")
    ri = df_id["res"].to_numpy()
    print(f"  Sort by numeric id: lag-1 corr(res) = {np.corrcoef(ri[1:], ri[:-1])[0,1]:+.4f} | lag-2 = {np.corrcoef(ri[2:], ri[:-2])[0,1]:+.4f}")
    df_t = df.sort_values("ts_min")
    rt = df_t["res"].to_numpy()
    dtt = df_t["ts_min"].to_numpy()[1:] - df_t["ts_min"].to_numpy()[:-1]
    print(f"  Sort by ts_min (global city): lag-1 corr(res) = {np.corrcoef(rt[1:], rt[:-1])[0,1]:+.4f} | dt<1m: {np.corrcoef(rt[1:][dtt<1], rt[:-1][dtt<1])[0,1]:+.4f} (n={(dtt<1).sum()})")

    # 10. CHECK HOW MUCH MSE IS IN |res|>10, |res|>15, |res|>20!
    print("\n=== 10. ERROR TAIL CONCENTRATION ===")
    for thr in (5, 8, 10, 12, 15, 20, 25):
        m = np.abs(res) > thr
        print(f"  |res| > {thr:2d}: {m.sum():5d} rows ({m.mean()*100:5.2f}%) -> {df.loc[m, 'sq'].sum()/tot_mse*100:5.2f}% of total MSE")


if __name__ == "__main__":
    main()
