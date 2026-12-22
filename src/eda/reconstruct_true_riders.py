"""Test exact weekly rider_rating cycle & check if P1/P2/P3 SHARE the exact same physical rider fleet!"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr, te], ignore_index=True)

    print("=== 1. CHECK CROSS-PARTNER `(vehicle, age)` MATCHING (SAME RIDER?! CHECK `r_lat, r_lon, rating(week)`!) ===")
    # Check P3_ISO (moto, 18) vs P1_YMD (moto, 18) vs P2_DMY (moto, 18)!
    for veh, age in [("motorcycle", 18), ("motorcycle", 19), ("motorcycle", 22), ("ev", 21), ("bicycle", 26), ("scooter", 20)]:
        print(f"\n-- ({veh}, age={age}) --")
        for p in ["P1_YMD", "P2_DMY", "P3_ISO"]:
            s = full[(full["partner"] == p) & (full["vehicle"] == veh) & (full["rider_age"] == age)]
            if len(s) == 0:
                continue
            wk = s["day_idx_int"] // 7
            g = s.groupby(wk)["rider_rating"].agg(["size", "nunique", "mean", "std"])
            print(f"  {p} (n={len(s):4d}): r_lat={s['r_lat_c'].mean():.3f}±{s['r_lat_c'].std():.3f}, r_lon={s['r_lon_c'].mean():.3f}±{s['r_lon_c'].std():.3f} | "
                  f"rat=[{s['rider_rating'].min():.2f},{s['rider_rating'].max():.2f}] | wk_nunique_med={g['nunique'].median():.1f} | "
                  f"wk0..5 mean={[round(float(g.loc[w,'mean']),2) if w in g.index else None for w in range(6)]}")

    print("\n=== 2. COUNT UNIQUE `(partner, vehicle, age)` & CHECK HOW MANY `true riders` EXIST IN EACH! ===")
    for p in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        s = full[(full["partner"] == p) & (full["rider_age"].notna())]
        g = s.groupby(["vehicle", "rider_age"]).agg(
            n=("id", "size"),
            n_rat=("rider_rating", "nunique"),
            rat_span=("rider_rating", lambda x: x.max() - x.min()),
            wk_nu=("day_idx_int", lambda x: s.loc[x.index].groupby(x // 7)["rider_rating"].nunique().median()),
        )
        print(f"\n{p}: {len(g)} (veh, age) groups | total rows={len(s)} | wk_nunique median={g['wk_nu'].median():.1f}, max={g['wk_nu'].max():.1f}")
        print(g.sort_values("n", ascending=False).head(12).round(2).to_string())

    print("\n=== 3. CHECK `P1_YMD` `(moto, 19)` WEEKLY `rider_rating` LIST (SPOT EXACT 2 RIDERS!) ===")
    s = full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 19)].copy()
    s["wk"] = s["day_idx_int"] // 7
    print(s.groupby(["wk", "rider_rating"]).agg(n=("id", "size"), r_lon=("r_lon_c", "mean"), r_lat=("r_lat_c", "mean")).round(3).to_string())

    print("\n=== 4. CHECK `P1_YMD` `(moto, 27)` WEEKLY `rider_rating` LIST ===")
    s2 = full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 27)].copy()
    s2["wk"] = s2["day_idx_int"] // 7
    print(s2.groupby(["wk", "rider_rating"]).agg(n=("id", "size"), r_lon=("r_lon_c", "mean"), r_lat=("r_lat_c", "mean")).round(3).head(30).to_string())


if __name__ == "__main__":
    main()
