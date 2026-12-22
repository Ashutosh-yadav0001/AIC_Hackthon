"""Check exact week-to-week rating repeatability (wk vs wk+9) across P3_ISO and P1_YMD, plus P2_DMY exact counts."""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    full["wk"] = full["day_idx_int"] // 7

    print("=== 1. P3_ISO EXACT (wk) vs (wk+9) DIFFERENCES ===")
    p3 = full[full["partner"] == "P3_ISO"]
    diffs = []
    for rid, g in p3.groupby("true_rider_id"):
        wr = g.groupby("wk")["rider_rating"].first()
        for w in range(9):
            if w in wr.index and (w + 9) in wr.index:
                d = abs(wr[w + 9] - wr[w])
                if d > 1e-6:
                    diffs.append((rid, w, wr[w], wr[w + 9], round(d, 4)))
    print(f"  Total mismatches across 13 riders × 9 wk pairs: {len(diffs)}")
    print("  Sample:", diffs[:20])

    print("\n=== 2. P1_YMD EXACT (wk) vs (wk+9) RATING SET DIFFERENCES ===")
    p1 = full[full["partner"] == "P1_YMD"]
    n_tot = 0
    n_diff = 0
    for (v, a), g in p1.groupby(["vehicle", "rider_age"]):
        wr = g.groupby("wk")["rider_rating"].apply(lambda s: tuple(sorted(s.round(1).unique().tolist())))
        for w in range(9):
            if w in wr.index and (w + 9) in wr.index:
                n_tot += 1
                if wr[w] != wr[w + 9]:
                    n_diff += 1
                    print(f"  DIFF {v}|{int(a)} wk {w} vs {w+9}: {wr[w]} vs {wr[w+9]}")
    print(f"  Total (group, wk%9) pairs: {n_tot}, exact mismatches: {n_diff}")

    print("\n=== 3. P1_YMD `motorcycle|25` wk 5 vs wk 14 counts & coords ===")
    g25 = p1[(p1["vehicle"] == "motorcycle") & (p1["rider_age"] == 25)]
    for w in [4, 5, 6, 13, 14, 15]:
        gw = g25[g25["wk"] == w]
        print(f"  wk {w:2d}:", gw.groupby(gw["rider_rating"].round(1)).agg(n=("id", "size"), rx=("rx_km", "mean"), ry=("ry_km", "mean")).round(2).to_dict("index"))

    # 4. Also check exact phase distribution of `P3_ISO` (is P really 9.0000 OR e.g. 60 days = 8.57 wks?)
    print("\n=== 4. P3_ISO `rid=0` ALL 18 WEEKLY RATINGS (wk 0..17) ===")
    for rid in [0, 5, 7, 11]:
        g = p3[p3["true_rider_id"] == rid]
        wr = g.groupby("wk")["rider_rating"].first().to_dict()
        print(f"  rid={rid:2d}:", [(int(k), float(v)) for k, v in sorted(wr.items())])


if __name__ == "__main__":
    main()
