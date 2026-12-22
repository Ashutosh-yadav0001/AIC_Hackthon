"""LASER-SCAN the exact 2 bombs just spotted in crack_hypotheses_abc:
1. R20 / 8 bimodal riders: exact slow_rate by 10-min / 30-min clock bin!
2. R126 & R38: WHY do BOTH FAST clusters sit at EXACTLY (rx=-0.17, ry=-2.09)?!
   Also check ALL riders in the ENTIRE dataset for lr < 0.45 and lr > 1.65!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y; df["v8"] = v8; df["res"] = y - v8; df["trv"] = trv
    df["lr"] = np.where(trv > 8.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["is_slow"] = np.where(df["lr"].notna(), (df["lr"] > 1.25).astype(float), np.nan)

    # 1. POOLED 8 BIMODAL RIDERS by half_hour_int AND 15-min bin!
    b_rids = [20, 90, 91, 39, 33, 122, 34, 71]
    sub = df[df["true_rider_id"].isin(b_rids) & df["is_slow"].notna()].copy()
    print("=== 1. POOLED 8 BIMODAL RIDERS: SLOW RATE BY HALF-HOUR (IST) ===")
    ghh = sub.groupby("half_hour_int").agg(n=("is_slow", "size"), sr=("is_slow", "mean"), m_lr=("lr", "mean"), m_res=("res", "mean"), rmse=("res", lambda s: np.sqrt(np.mean(s**2))))
    for hh, r in ghh.iterrows():
        h_str = f"{int(hh)//2:02d}:{(int(hh)%2)*30:02d}"
        bar = "#" * int(r["sr"] * 50)
        print(f"  {h_str} (n={int(r['n']):3d}): slow={r['sr']*100:5.1f}% | lr={r['m_lr']:.2f} | res={r['m_res']:+5.2f} | {bar}")

    # Check R20 ONLY by hour!
    print("\n=== 1b. R20 ONLY: SLOW RATE BY HOUR ===")
    r20 = df[(df["true_rider_id"] == 20) & df["is_slow"].notna()]
    print(r20.groupby("hour_int")["is_slow"].agg(n="size", sr="mean").round(3).to_string())

    # 2. CHECK R126 & R38 FAST (<0.65) vs NORM SPATIAL & TIME!
    print("\n=== 2. R126 & R38: WHY IS FAST AT (rx=-0.17, ry=-2.09)? ===")
    for rid in [126, 38, 21, 105, 109, 137]:
        s = df[(df["true_rider_id"] == rid) & df["lr"].notna()].copy()
        s["fast"] = (s["lr"] < 0.60).astype(int)
        print(f"\n  R{rid} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]}|n={len(s)}): fast(<0.60)={s['fast'].sum()} ({s['fast'].mean()*100:.1f}%)")
        if s["fast"].sum() >= 10:
            # Fine restaurant_id / drop_id concentration of fast orders!
            gf = s.groupby("rest_id")["fast"].agg(n="size", f="mean")
            print(f"    Top 5 rest_id (n>=10) by fast rate:\n", gf[gf["n"] >= 10].sort_values("f", ascending=False).head(5).round(3).to_string())
            # Also check fast rate by ry_km bins!
            print("    fast rate by ry_km:", s.groupby(pd.cut(s["ry_km"], [-16, -6, -3, 0, 3, 6, 16]), observed=False)["fast"].agg(n="size", f="mean").round(3).to_dict()["f"])
            # Also check fast rate by hour_int!
            print("    fast rate by hour:", s.groupby("hour_int")["fast"].agg(n="size", f="mean").round(2).to_dict()["f"])
            # Check fast rate by rider_rating (if P2 merged, all same? or varies by week!)
            print("    fast rate by rx_km:", s.groupby(pd.cut(s["rx_km"], [-16, -6, -3, 0, 3, 6, 16]), observed=False)["fast"].agg(n="size", f="mean").round(3).to_dict()["f"])

    # 3. GLOBAL CHECK ACROSS ALL 77,382 ROWS: WHICH RIDERS ARE FAST (<0.60), NORMAL, OR BIMODAL?
    print("\n=== 3. ALL RIDERS WITH RMSE > 5.0 OR |skew| > 0.8 OR fast_rate > 0.08 ===")
    gr = df[df["lr"].notna()].groupby("true_rider_id").agg(
        n=("res", "size"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        skew=("res", lambda s: s.skew()),
        f60=("lr", lambda s: (s < 0.60).mean()),
        s145=("lr", lambda s: (s > 1.45).mean()),
        m_lr=("lr", "mean"),
        sd_lr=("lr", "std"),
        partner=("partner", "first"),
        veh=("vehicle", "first"),
        p2m=("is_p2_merged", "first"),
        rx_m=("rx_km", "mean"),
        ry_m=("ry_km", "mean"),
    )
    print(gr[(gr["rmse"] > 5.0) | (gr["skew"].abs() > 0.8) | (gr["f60"] > 0.08)].sort_values("rmse", ascending=False).round(3).to_string())

    # 4. CHECK GLOBAL lr < 0.50 (OUTSIDE THE 8 BIMODAL RIDERS!) BY (rx, ry), (dx, dy), AND half_hour_int!
    print("\n=== 4. GLOBAL lr < 0.50 OUTSIDE 8 BIMODAL RIDERS (IS THERE A SECRET EXPRESS ZONE / SHIFT?) ===")
    oth = df[~df["true_rider_id"].isin(b_rids) & df["lr"].notna()].copy()
    oth["efast"] = (oth["lr"] < 0.45).astype(int)
    print(f"  Global other riders: n={len(oth)}, lr<0.45: {oth['efast'].sum()} ({oth['efast'].mean()*100:.2f}%)")
    print("  By rx_km bins:", oth.groupby(pd.cut(oth["rx_km"], [-16, -6, -3, 0, 3, 6, 16]), observed=False)["efast"].mean().round(4).to_dict())
    print("  By ry_km bins:", oth.groupby(pd.cut(oth["ry_km"], [-16, -6, -3, 0, 3, 6, 16]), observed=False)["efast"].mean().round(4).to_dict())
    print("  Top 8 rest_id (n>=20) by efast:", oth.groupby("rest_id")["efast"].agg(n="size", f="mean").query("n>=20").sort_values("f", ascending=False).head(8).round(3).to_string())
    # CHECK R126 FAST ORDERS — DO THEY SHARE A COMMON (ry, rx) CLUSTER OR SPECIFIC `dt_ist` OR `rider_rating`?
    print("\n=== 5. R126 FAST vs NORM: SPATIAL GRID (2km x 2km) OF PICKUP ===")
    s126 = df[(df["true_rider_id"] == 126) & df["lr"].notna()].copy()
    s126["fast"] = (s126["lr"] < 0.60).astype(int)
    s126["gx"] = (s126["rx_km"] / 2.0).round() * 2.0
    s126["gy"] = (s126["ry_km"] / 2.0).round() * 2.0
    g126 = s126.groupby(["gx", "gy"])["fast"].agg(n="size", f="mean").query("n>=15").sort_values("f", ascending=False)
    print(g126.head(15).round(3).to_string())

    # 6. FOR THE 8 BIMODAL RIDERS, CHECK EXACT lr BY `half_hour_int` AND `dist_clean_km`!
    print("\n=== 6. CHECK 8 BIMODAL RIDERS: DOES RIDER SWITCH MODE WITH RUSH (08:30-10:30, 18:30-21:00) OR `rest_id` OR `rider_rating`?! ===")
    sub["in_am"] = sub["hour_float"].between(8.5, 11.0).astype(int)
    sub["in_pm"] = sub["hour_float"].between(18.5, 21.0).astype(int)
    sub["in_rush"] = ((sub["in_am"] == 1) | (sub["in_pm"] == 1)).astype(int)
    print("  in_rush=0:", sub[sub["in_rush"] == 0]["is_slow"].mean().round(4), "n=", (sub["in_rush"] == 0).sum())
    print("  in_rush=1:", sub[sub["in_rush"] == 1]["is_slow"].mean().round(4), "n=", (sub["in_rush"] == 1).sum())
    print("  in_am=1:  ", sub[sub["in_am"] == 1]["is_slow"].mean().round(4), "n=", (sub["in_am"] == 1).sum())
    print("  in_pm=1:  ", sub[sub["in_pm"] == 1]["is_slow"].mean().round(4), "n=", (sub["in_pm"] == 1).sum())
    # CHECK EXACT DIFFERENCE `y - (non_trv + m_f * trv)` vs `y - (non_trv + m_s * trv)` by `is_slow`!
    # CHECK IF `y_slow - y_fast` IS PROPORTIONAL TO `dist_km`, `trv`, `rain`, `rest_prep`, OR **CONSTANT**!!
    print("\n  IS SLOW vs FAST PROPORTIONAL TO `trv` OR `dist` OR `prep` OR `CONSTANT`?!")
    for col in ["trv", "dist_clean_km"]:
        q = pd.qcut(sub[col], 5)
        gf = sub[sub["is_slow"] == 0].groupby(q, observed=False).agg(nf=("y", "size"), f_res=("res", "mean"), f_lr=("lr", "mean"), x=(col, "mean"))
        gs = sub[sub["is_slow"] == 1].groupby(q, observed=False).agg(ns=("y", "size"), s_res=("res", "mean"), s_lr=("lr", "mean"))
        out = gf.join(gs)
        out["gap_min"] = out["s_res"] - out["f_res"]
        out["lr_ratio"] = out["s_lr"] / out["f_lr"]
        print(f"  by {col}:\n", out.round(2).to_string())


if __name__ == "__main__":
    main()
