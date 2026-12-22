"""Inspect the 5 nuclear residual bombs uncovered by autopsy_v3.py."""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p = np.load(ARTIFACTS_DIR / "oof_v3_fourier.npy")
    tr = tr.copy()
    tr["res"] = y - p
    tr["pred"] = p
    tr["ratio"] = y / np.clip(p, 1.0, None)

    print("=== 1. ITEMS COUNT RESIDUAL ===")
    print(tr.groupby("items_count")["res"].agg(["count", "mean", "std"]).round(3).to_string())

    print("\n=== 2. P3_ISO rq_prev_15m >= 2 CHECK ===")
    for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        print(f"  {pt} rq_prev_15m:", tr[tr["partner"] == pt].groupby(tr["rq_prev_15m"].clip(0, 6).astype(int))["res"].agg(["count", "mean"]).round(2).to_dict())
    p3q = tr[(tr["partner"] == "P3_ISO") & (tr["rq_prev_15m"] >= 2)]
    print(p3q[["id", "rest_id", "cuisine", "date_str", "hour_int", "rq_prev_15m", "pq_prev_15m", "items_count", "delivery_minutes", "pred", "res"]].sort_values("res", ascending=False).head(10).round(2).to_string())

    print("\n=== 3. HIGH-slr RIDERS ANATOMY (40, 15, 16, 50, 111, 148)!! ===")
    for rid in [40, 15, 16, 50, 111, 148]:
        s = tr[tr["rider_id"] == rid].copy()
        print(f"\n-- rider {rid} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]}|age={s['rider_age'].iloc[0]}|rat={s['rider_rating'].iloc[0]}, n={len(s)}, mean_y={s[TARGET_COL].mean():.1f}, std_res={s['res'].std():.2f}) --")
        print("  y/pred hist [0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 3.0]:",
              np.histogram(s["ratio"], bins=[0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 3.0, 10.0])[0].tolist())
        # Check correlations of `res` and `ratio` with EVERY possible variable!
        corrs = {}
        for c in ["hour_float", "day_idx_int", "dow", "dist_clean_km", "city_day_vol_ratio", "items_count", "order_value", "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "pred", "pq_prev_15m", "drop_cnt"]:
            corrs[c] = round(float(s["res"].corr(s[c])), 3)
        print("  corr(res, x):", {k: v for k, v in sorted(corrs.items(), key=lambda kv: -abs(kv[1]))[:8]})
        # Check if rider 40 has TWO distinct clusters by DATE, HOUR, or RESTAURANT, or PURE BIMODAL!
        s["is_fast"] = (s["res"] < -5).astype(int)
        s["is_slow"] = (s["res"] > 5).astype(int)
        print("  SLOW(>5) vs FAST(<-5) counts:", int(s["is_slow"].sum()), "vs", int(s["is_fast"].sum()), "| rest mean_y diff?:",
              "FAST_mean_pred=", round(float(s[s["is_fast"]==1]["pred"].mean()), 1), "SLOW_mean_pred=", round(float(s[s["is_slow"]==1]["pred"].mean()), 1),
              "FAST_mean_y=", round(float(s[s["is_fast"]==1][TARGET_COL].mean()), 1), "SLOW_mean_y=", round(float(s[s["is_slow"]==1][TARGET_COL].mean()), 1))
        # Check lag-1 autocorr in time!
        s_t = s.sort_values("dt_ist")
        s_t["prev_res"] = s_t["res"].shift(1)
        s_t["dt_gap_h"] = s_t["dt_ist"].diff().dt.total_seconds() / 3600.0
        same_d = s_t[s_t["dt_gap_h"] < 6.0]
        print(f"  autocorr(res, prev_res | gap<6h, n={len(same_d)}): {same_d['res'].corr(same_d['prev_res']):+.3f}")
        print(f"  by hour mean_res (count>=10):")
        hg = s.groupby("hour_int")["res"].agg(["count", "mean"])
        print("   ", hg[hg["count"] >= 10]["mean"].round(1).to_dict())
        # Check by month
        print("  by month mean_res:", s.groupby(s["date_str"].str[:7])["res"].mean().round(1).to_dict())
        # Check by cuisine
        print("  by cuisine mean_res:", s.groupby("cuisine")["res"].mean().round(1).to_dict())
        # Print 8 sample rows of rider 40 if rid==40
        if rid == 40:
            print("  Sample 6 FAST rows:")
            print(s.sort_values("res").head(6)[["id","date_str","hour_int","dist_clean_km","cuisine","delivery_minutes","pred","res"]].round(2).to_string())
            print("  Sample 6 SLOW rows:")
            print(s.sort_values("res", ascending=False).head(6)[["id","date_str","hour_int","dist_clean_km","cuisine","delivery_minutes","pred","res"]].round(2).to_string())

    print("\n=== 4. CHECK REST_ID 323, 3, 477 (EDGE OF MAP!) ===")
    for rid in [323, 3, 477]:
        sub = tr[tr["rest_id"] == rid]
        print(f"\n-- rest {rid} (n={len(sub)}, {sub['r_lat_c'].iloc[0]:.4f}, {sub['r_lon_c'].iloc[0]:.4f}, {sub['cuisine'].iloc[0]}) --")
        print(sub.reindex(sub["res"].abs().sort_values(ascending=False).index).head(6)[["id","d_lat_c","d_lon_c","dist_clean_km","vehicle","date_str","hour_int","delivery_minutes","pred","res"]].round(3).to_string())

    print("\n=== 5. CHECK SHORT (<1km) vs LONG (>5km) CLEAR-DAY RESIDUAL BY HOUR (PREP x HOUR!!) ===")
    rain_d = {"2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19","2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27","2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15"}
    fest_d = {"2026-10-20","2026-12-25","2026-10-25","2026-12-31","2026-11-22","2026-11-07"}
    cl = tr[~tr["date_str"].isin(rain_d | fest_d)]
    print("  CLEAR <1.0km :", cl[cl["dist_clean_km"] < 1.0].groupby("hour_int")["res"].mean().round(2).to_dict())
    print("  CLEAR >5.0km :", cl[cl["dist_clean_km"] > 5.0].groupby("hour_int")["res"].mean().round(2).to_dict())

    print("\n=== 6. CHECK HIGH-std(res) DROP CLUSTERS (drop_id × evening = 1.52x!) ===")
    de = tr.groupby(["drop_id", "is_evening"])["res"].agg(n="size", m="mean").reset_index()
    piv = de[de["n"] >= 15].pivot(index="drop_id", columns="is_evening", values="m").dropna()
    piv["diff"] = piv[1] - piv[0]
    piv["lat"] = tr.groupby("drop_id")["d_lat_c"].first()
    piv["lon"] = tr.groupby("drop_id")["d_lon_c"].first()
    print(f"  drop_id (n>=15 both AM/EVE): k={len(piv)}, std(diff)={piv['diff'].std():.3f}")
    print("  Top 6 largest |EVE - AM| drop clusters:")
    print(piv.reindex(piv["diff"].abs().sort_values(ascending=False).index).head(6).round(3).to_string())


if __name__ == "__main__":
    main()
