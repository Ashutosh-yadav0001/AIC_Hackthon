"""Check why single riders have betw_wk_std(rx)=1.48 km >> 0.52 km iid! Dispatch simulation? Drift? Or 2 hidden riders?"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0

    # 1. Check consecutive-order jump distance vs random order distance on P3_ISO pure riders & P1 single riders!
    print("=== 1. CONSECUTIVE-ORDER SPATIAL AUTOCORRELATION (is rider dispatched near prev drop or fixed home?) ===")
    cases = [
        ("P3_rid5", full[full["true_rider_id"] == 5]),
        ("P3_rid7", full[full["true_rider_id"] == 7]),
        ("P3_rid11", full[full["true_rider_id"] == 11]),
        ("P1_moto35", full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 35)]),
        ("P1_scoo28", full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "scooter") & (full["rider_age"] == 28)]),
        ("P1_bicy28", full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "bicycle") & (full["rider_age"] == 28)]),
        ("P1_m25_41", full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 25) & (full["rider_rating"] <= 4.15)]),
    ]
    rng = np.random.default_rng(42)
    for lbl, g0 in cases:
        g = g0.sort_values("ts_min").reset_index(drop=True)
        dt = g["ts_min"].diff()
        d_pd = np.hypot(g["rx_km"] - g["dx_km"].shift(1), g["ry_km"] - g["dy_km"].shift(1))
        d_pp = np.hypot(g["rx_km"] - g["rx_km"].shift(1), g["ry_km"] - g["ry_km"].shift(1))
        # Shuffled baseline
        perm = rng.permutation(len(g))
        d_rand_pd = np.hypot(g["rx_km"].to_numpy() - g["dx_km"].to_numpy()[perm], g["ry_km"].to_numpy() - g["dy_km"].to_numpy()[perm])
        m1 = (dt >= 0) & (dt < 60)
        m2 = (dt >= 60) & (dt < 360)
        m3 = dt >= 720
        # Also test day-of-week & hour correlation with rx, ry
        # And test lag-1 corr of rx, ry inside dt < 60!
        c_pp_60 = g["rx_km"][m1].corr(g["rx_km"].shift(1)[m1])
        c_py_60 = g["ry_km"][m1].corr(g["ry_km"].shift(1)[m1])
        c_pp_all = g["rx_km"].autocorr(1)
        c_py_all = g["ry_km"].autocorr(1)
        c_pp_3 = g["rx_km"].autocorr(3)
        c_py_3 = g["ry_km"].autocorr(3)
        print(f"  {lbl:10s} (n={len(g):4d}): jmp(pd) dt<60={d_pd[m1].median():.2f} dt60-360={d_pd[m2].median():.2f} dt>12h={d_pd[m3].median():.2f} rand={np.median(d_rand_pd):.2f} | ac_rx(1,3)=({c_pp_all:+.2f},{c_pp_3:+.2f}) ac_ry(1,3)=({c_py_all:+.2f},{c_py_3:+.2f}) | dt<60 ac=({c_pp_60:+.2f},{c_py_60:+.2f})")

    # 2. Check exact distribution of (rx, ry) of `P1_moto35` and `P1_m25_41`: bimodality or circular?
    #    Check dt_min < 15 min: can the SAME rider take two orders < 15 min apart?
    print("\n=== 2. CONSECUTIVE ORDER GAP dt_min DISTRIBUTION (can rider be double-booked?) ===")
    for lbl, g0 in cases[:5]:
        g = g0.sort_values("ts_min").reset_index(drop=True)
        dt = g["ts_min"].diff().dropna()
        print(f"  {lbl:10s}: min={dt.min():.1f}m, q01={dt.quantile(0.01):.1f}m, q05={dt.quantile(0.05):.1f}m, q10={dt.quantile(0.10):.1f}m, <10m={(dt<10).sum()}, <20m={(dt<20).sum()}")

    # 3. Check `P1_moto35` daily/weekly (rx, ry) autocorrelation AND print first 15 days mean!
    print("\n=== 3. `P1_moto35` FIRST 20 DAYS (n, rx, ry) vs `P3_rid5` ===")
    for lbl, g0 in [("P1_moto35", cases[3][1]), ("P3_rid5", cases[0][1])]:
        d_m = g0.groupby("day_idx_int").agg(n=("id", "size"), rx=("rx_km", "mean"), ry=("ry_km", "mean"))
        print(f"  {lbl}: rx_d_std={d_m['rx'].std():.2f}, ac(1,2,3)={[round(float(d_m['rx'].autocorr(l)), 2) for l in [1,2,3]]}, first 12 days:", [(int(d), round(float(r['rx']),1), round(float(r['ry']),1), int(r['n'])) for d, r in d_m.head(12).iterrows()])

    # 4. Also check whether `dt < 60` orders are closer to prev `rx, ry` OR prev `dx, dy`!
    g = cases[3][1].sort_values("ts_min").reset_index(drop=True)
    dt = g["ts_min"].diff()
    m = (dt >= 0) & (dt < 45)
    d_pd = np.hypot(g["rx_km"] - g["dx_km"].shift(1), g["ry_km"] - g["dy_km"].shift(1))[m]
    d_pp = np.hypot(g["rx_km"] - g["rx_km"].shift(1), g["ry_km"] - g["ry_km"].shift(1))[m]
    print(f"\n  `P1_moto35` dt<45m (n={m.sum()}): med dist(prev_drop -> next_pick)={d_pd.median():.2f} km vs dist(prev_pick -> next_pick)={d_pp.median():.2f} km")
    # Check corr(rx_t, rx_{t-1}) vs corr(rx_t, dx_{t-1})
    print(f"  `P1_moto35` dt<45m: corr(rx_t, rx_prev)={g['rx_km'][m].corr(g['rx_km'].shift(1)[m]):+.3f} vs corr(rx_t, dx_prev)={g['rx_km'][m].corr(g['dx_km'].shift(1)[m]):+.3f}")
    # Check if order t+1's pickup is near order t's drop ONLY when dt >= delivery_time (not busy)!!
    g_p3 = cases[0][1].sort_values("ts_min").reset_index(drop=True)
    dt3 = g_p3["ts_min"].diff()
    d_pd3 = np.hypot(g_p3["rx_km"] - g_p3["dx_km"].shift(1), g_p3["ry_km"] - g_p3["dy_km"].shift(1))
    print(f"  `P3_rid5`: dt<15m (n={(dt3<15).sum()}) med d_pd={d_pd3[dt3<15].median():.2f} | 15-45m (n={((dt3>=15)&(dt3<45)).sum()}) med={d_pd3[(dt3>=15)&(dt3<45)].median():.2f} | 45-120m med={d_pd3[(dt3>=45)&(dt3<120)].median():.2f} | >12h med={d_pd3[dt3>720].median():.2f}")


if __name__ == "__main__":
    main()
