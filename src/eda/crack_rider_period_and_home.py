"""Find exact rider rating period on P3_ISO (13 pure riders) + check rider spatial home-zone law & P1/P2 collisions."""
import math
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    full["wk"] = full["day_idx_int"] // 7

    # 1. Exact period scan on P3_ISO 13 pure riders (using weekly ratings wk=0..17)
    p3 = full[full["partner"] == "P3_ISO"].copy()
    print("=== 1. EXACT RATING PERIOD SCAN ON P3_ISO (13 pure riders, wk=0..17) ===")
    periods = np.linspace(5.0, 14.0, 91)  # in weeks!
    p_sse = []
    for P in periods:
        sse = 0.0
        for rid, g in p3.groupby("true_rider_id"):
            wk_r = g.groupby("wk")["rider_rating"].first()
            w = wk_r.index.to_numpy(np.float64)
            y = wk_r.to_numpy(np.float64)
            X = np.column_stack([np.ones(len(w)), np.sin(2 * math.pi * w / P), np.cos(2 * math.pi * w / P)])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse += float(np.sum((y - X @ beta) ** 2))
        p_sse.append(sse)
    best_i = int(np.argmin(p_sse))
    for i in np.argsort(p_sse)[:8]:
        print(f"  P = {periods[i]:5.2f} weeks ({periods[i]*7:5.1f} days): total SSE = {p_sse[i]:.6f}")

    P_best = periods[best_i]
    print(f"\n  Per-rider fit at P={P_best:.2f} wks:")
    for rid, g in p3.groupby("true_rider_id"):
        wk_r = g.groupby("wk")["rider_rating"].first()
        w = wk_r.index.to_numpy(np.float64)
        y = wk_r.to_numpy(np.float64)
        X = np.column_stack([np.ones(len(w)), np.sin(2 * math.pi * w / P_best), np.cos(2 * math.pi * w / P_best)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        amp = math.hypot(beta[1], beta[2])
        phi = math.atan2(beta[2], beta[1])
        print(f"    rid={rid:2d} ({g['vehicle'].iloc[0][:4]}|{int(g['rider_age'].iloc[0])}): r0={beta[0]:.3f}, A={amp:.4f}, phi={phi:+.3f}, rmse={np.sqrt(np.mean(res**2)):.5f}, max|res|={np.max(np.abs(res)):.4f}")

    # 2. Check P3_ISO rider spatial law: distance to rider mean, nearest neighbor, restaurant concentration, bank bias!
    print("\n=== 2. P3_ISO RIDER HOME-ZONE & BANK PREFERENCE ===")
    # Check drop vs pickup variance, correlation(rx, dx), correlation(ry, dy)
    for rid, g in p3.groupby("true_rider_id"):
        pass
    s_stats = []
    for rid, g in p3.groupby("true_rider_id"):
        # Check if rider orders from a Gaussian / uniform disk around (rx_m, ry_m) vs river bank!
        s_stats.append({
            "rid": rid, "n": len(g),
            "rx_m": g["rx_km"].mean(), "ry_m": g["ry_km"].mean(),
            "dx_m": g["dx_km"].mean(), "dy_m": g["dy_km"].mean(),
            "d_dist_m": g["dist_clean_km"].mean(),
            "corr_rxdx": g["rx_km"].corr(g["dx_km"]),
            "top_rest_pct": g["rest_id"].value_counts().head(5).sum() / len(g),
            "n_rest": g["rest_id"].nunique(),
            "p_cross": ((g["rx_km"] - 0.6) * (g["dx_km"] - 0.6) < 0).mean(),
        })
    print(pd.DataFrame(s_stats).round(3).to_string(index=False))

    # 3. Check P1_YMD `motorcycle|25` (why k_est=5 when wk_nu_max=4!) and `motorcycle|19`!
    print("\n=== 3. P1_YMD RATING TABLE BY WEEK (wk=0..17) FOR motorcycle|25 & motorcycle|19 ===")
    p1 = full[full["partner"] == "P1_YMD"].copy()
    for (v, a) in [("motorcycle", 25), ("motorcycle", 19), ("scooter", 24), ("motorcycle", 27)]:
        g = p1[(p1["vehicle"] == v) & (p1["rider_age"] == a)]
        tbl = {int(w): sorted(gw["rider_rating"].round(1).unique().tolist()) for w, gw in g.groupby("wk")}
        print(f"  P1 {v}|{a} (n={len(g)}, k_v2={g['true_rider_id'].nunique()}):")
        for w in range(0, 18):
            if w in tbl:
                vc = g[g["wk"] == w]["rider_rating"].round(1).value_counts().sort_index().to_dict()
                print(f"    wk {w:2d} (mod9={w%9}): {vc}")

    # 4. Check P3_ISO exact day-shift (does rating follow day_idx // 7 strictly, OR calendar week?)
    print("\n=== 4. P3_ISO: DOES rating(day) FIT CONTINUOUS sin(day) OR STEP sin(week)? ===")
    r_all = []
    for rid, g in p3.groupby("true_rider_id"):
        # Compute within-week std of rider_rating
        wstd = g.groupby("wk")["rider_rating"].nunique().max()
        # Compare vs Monday-aligned week!
        dt = pd.to_datetime(g["date_str"])
        mstd = g.groupby((dt - pd.to_timedelta(dt.dt.dayofweek, unit="D")))["rider_rating"].nunique().max()
        r_all.append((rid, wstd, mstd))
    print("  (rid, max_nu_day_idx//7, max_nu_calendar_wk):", r_all)

    # 5. Check P2_DMY `age=NaN` rating table by week + spatial spread!
    print("\n=== 5. P2_DMY `age=NaN` BY (vehicle, rating) + `ev|22`, `moto|19`, `scooter|27` ===")
    p2 = full[full["partner"] == "P2_DMY"].copy()
    p2na = p2[p2["rider_age"].isna()]
    print(p2na.groupby(["vehicle", "rider_rating"]).agg(
        n=("id", "size"),
        rx_m=("rx_km", "mean"), rx_s=("rx_km", "std"),
        ry_m=("ry_km", "mean"), ry_s=("ry_km", "std"),
    ).round(2).to_string())

    # Check if P2_DMY `age=NaN` (moto, 3.5) is a single pure rider!
    print("\n  Check P2_DMY `ev|22` ratings by week:")
    g = p2[(p2["vehicle"] == "ev") & (p2["rider_age"] == 22)]
    for w in range(0, 18):
        if (g["wk"] == w).any():
            vc = g[g["wk"] == w]["rider_rating"].value_counts().sort_index().to_dict()
            print(f"    wk {w:2d}: {vc}")


if __name__ == "__main__":
    main()
