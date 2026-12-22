"""Check if riders' spatial pickup zone (rx, ry) orbits/changes by week (wk 0..17) on P3_ISO and P1_YMD!"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    full["wk"] = full["day_idx_int"] // 7

    print("=== 1. P3_ISO (13 pure riders): ANOVA F-stat & (wk vs wk+9) corr of rx_km, ry_km, rider_rating ===")
    p3 = full[full["partner"] == "P3_ISO"]
    for rid in range(6):
        g = p3[p3["true_rider_id"] == rid]
        wk_m = g.groupby("wk")[["rx_km", "ry_km", "rider_rating", "hour_float"]].mean()
        # Check wk vs wk+9 correlation
        common = [w for w in range(9) if w in wk_m.index and (w + 9) in wk_m.index]
        cx = np.corrcoef(wk_m.loc[common, "rx_km"], wk_m.loc[[w + 9 for w in common], "rx_km"])[0, 1]
        cy = np.corrcoef(wk_m.loc[common, "ry_km"], wk_m.loc[[w + 9 for w in common], "ry_km"])[0, 1]
        crx = wk_m["rx_km"].corr(wk_m["rider_rating"])
        cry = wk_m["ry_km"].corr(wk_m["rider_rating"])
        # Within-week std vs between-week std of rx, ry
        b_rx = wk_m["rx_km"].std()
        b_ry = wk_m["ry_km"].std()
        print(f"  P3 rid={rid:2d} (n={len(g):4d}): betw_std=(rx:{b_rx:.2f}, ry:{b_ry:.2f}) | wk~wk+9=(rx:{cx:+.2f}, ry:{cy:+.2f}) | corr_rat=(rx:{crx:+.2f}, ry:{cry:+.2f})")

    print("\n  P3 rid=5 & rid=7 weekly (rx, ry, rating) wk=0..17:")
    for rid in [5, 7]:
        g = p3[p3["true_rider_id"] == rid]
        wk_m = g.groupby("wk").agg(n=("id", "size"), rx=("rx_km", "mean"), ry=("ry_km", "mean"), rat=("rider_rating", "first"))
        print(f"  --- rid={rid} ---")
        print(wk_m.round(2).to_string())

    print("\n=== 2. P1_YMD `motorcycle|35` (1 pure rider, n=1107) weekly (rx, ry, rating) ===")
    p1 = full[full["partner"] == "P1_YMD"]
    for (v, a) in [("motorcycle", 35), ("scooter", 28), ("bicycle", 28)]:
        g = p1[(p1["vehicle"] == v) & (p1["rider_age"] == a)]
        wk_m = g.groupby("wk").agg(n=("id", "size"), rx=("rx_km", "mean"), ry=("ry_km", "mean"), rat=("rider_rating", "first"))
        common = [w for w in range(9) if w in wk_m.index and (w + 9) in wk_m.index]
        cx = np.corrcoef(wk_m.loc[common, "rx"], wk_m.loc[[w + 9 for w in common], "rx"])[0, 1]
        cy = np.corrcoef(wk_m.loc[common, "ry"], wk_m.loc[[w + 9 for w in common], "ry"])[0, 1]
        crx = wk_m["rx"].corr(wk_m["rat"])
        cry = wk_m["ry"].corr(wk_m["rat"])
        print(f"  P1 {v}|{a} (n={len(g)}): betw_std=(rx:{wk_m['rx'].std():.2f}, ry:{wk_m['ry'].std():.2f}) | wk~wk+9=(rx:{cx:+.2f}, ry:{cy:+.2f}) | corr_rat=(rx:{crx:+.2f}, ry:{cry:+.2f})")

    # 3. Check ALL P3 & P1 single riders: does (rx, ry) correlate with day_idx_int (orbit)?
    print("\n=== 3. P1_YMD `motorcycle|25` `4.0/4.1` rider weekly rx, ry (wk=0..17) ===")
    g25 = p1[(p1["vehicle"] == "motorcycle") & (p1["rider_age"] == 25) & (p1["rider_rating"] <= 4.15)]
    print(g25.groupby("wk").agg(n=("id", "size"), rx=("rx_km", "mean"), ry=("ry_km", "mean"), rat=("rider_rating", "first")).round(2).to_string())

    # 4. Also check `P1 motorcycle|25` `4.0/4.1` vs `4.3/4.4` **within-week** rx, ry std!
    print("\n  Check P1 `motorcycle|25` within-week vs across-week (rx, ry) ANOVA F-stat:")
    for lbl, sub in [
        ("4.0/4.1", p1[(p1["vehicle"] == "motorcycle") & (p1["rider_age"] == 25) & (p1["rider_rating"] <= 4.15)]),
        ("4.3/4.4", p1[(p1["vehicle"] == "motorcycle") & (p1["rider_age"] == 25) & (p1["rider_rating"].between(4.25, 4.45))]),
        ("P3_rid5", p3[p3["true_rider_id"] == 5]),
    ]:
        # Compute day-level rx, ry correlation with day+1 vs day+7 vs day+63!
        d_m = sub.groupby("day_idx_int")[["rx_km", "ry_km"]].mean().reindex(range(120))
        print(f"  {lbl}: autocorr rx lag(1,6,7,8,63)={[round(float(d_m['rx_km'].autocorr(l)), 3) for l in [1,6,7,8,63]]} | ry lag(1,6,7,8,63)={[round(float(d_m['ry_km'].autocorr(l)), 3) for l in [1,6,7,8,63]]}")


if __name__ == "__main__":
    main()
