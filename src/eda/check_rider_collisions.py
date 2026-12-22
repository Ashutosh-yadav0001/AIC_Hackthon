"""Check top spatially/temporally correlated riders (227, 161, 261, 118, 253, 208, 76, 40, 50) + P1/P2/P3 collision structure."""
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

    print("=== 1. TOP COLLIDED / ZONE-SPECIFIC RIDERS (5-fold v3_fourier OOF!) ===")
    for rid in [227, 161, 261, 118, 253, 208, 76, 40, 50]:
        s = tr[tr["rider_id"] == rid]
        print(f"\n-- rider {rid} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]}|age={s['rider_age'].iloc[0]}|rat={s['rider_rating'].iloc[0]}, n={len(s)}, rmse={np.sqrt(np.mean(s['res']**2)):.2f}) --")
        cs = {c: float(s["res"].corr(s[c])) for c in ["r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "day_idx_int"]}
        print("  corrs:", {k: round(v, 3) for k, v in cs.items()})
        bc = max(cs, key=lambda k: abs(cs[k]))
        g = s.groupby(pd.qcut(s[bc], 4, duplicates="drop"), observed=True)["res"].agg(["size", "mean", "std"])
        print(f"  by {bc}:")
        print("   ", g.round(2).to_string().replace("\n", "\n    "))

    # 2. CHECK HOW `rider_rating` DIFFERS ACROSS TIME INSIDE SAME (partner, vehicle, age)!!
    # Specifically for P1_YMD (moto, 19), P1_YMD (moto, 27), P3_ISO (moto, 18), P3_ISO (ev, 21)!
    print("\n=== 2. TRUE RIDER CLUSTERS INSIDE (partner, vehicle, age) — (mean_lat, mean_lon, day_min..day_max, rating range!) ===")
    for p_name, v_name, age_val in [
        ("P1_YMD", "motorcycle", 19.0),
        ("P1_YMD", "motorcycle", 22.0),
        ("P1_YMD", "motorcycle", 27.0),
        ("P1_YMD", "scooter", 24.0),
        ("P3_ISO", "motorcycle", 18.0),
        ("P3_ISO", "ev", 21.0),
        ("P3_ISO", "bicycle", 26.0),
    ]:
        s = tr[(tr["partner"] == p_name) & (tr["vehicle"] == v_name) & (tr["rider_age"] == age_val)]
        print(f"\n  ({p_name}, {v_name}, age={age_val}) total n={len(s)}, unique_rat={s['rider_rating'].nunique()}:")
        g = s.groupby("rider_rating").agg(
            n=("id", "size"),
            r_lat=("r_lat_c", "mean"), r_lon=("r_lon_c", "mean"),
            d_min=("day_idx_int", "min"), d_med=("day_idx_int", "median"), d_max=("day_idx_int", "max"),
            res_m=("res", "mean"), res_s=("res", "std"),
        )
        print("   ", g.round(3).to_string().replace("\n", "\n    "))

    # 3. QUICK CHECK: FOR `rider_id = 161` (P2_DMY, moto, age=NaN), HOW MANY RIDERS ARE COLLIDED INSIDE IT?
    print("\n=== 3. P2_DMY COLLISIONS: `rider 161` (moto, NaN, 4.0) & `rider 183` (scooter, NaN, 4.5) ===")
    for rid in [161, 183]:
        s = tr[tr["rider_id"] == rid]
        print(f"  rider {rid} (n={len(s)}): r_lat_c vs res={s['res'].corr(s['r_lat_c']):+.3f}, r_lon_c={s['res'].corr(s['r_lon_c']):+.3f}, res std={s['res'].std():.2f}")
        # Compare with non-missing-age P2_DMY siblings of same (vehicle, rating)!
        v_n, r_n = s["vehicle"].iloc[0], s["rider_rating"].iloc[0]
        sib = tr[(tr["partner"] == "P2_DMY") & (tr["vehicle"] == v_n) & (tr["rider_rating"] == r_n) & (tr["rider_age"].notna())]
        print(f"  Non-missing P2_DMY ({v_n}, rat={r_n}) siblings (k={sib['rider_id'].nunique()}):")
        print("   ", sib.groupby(["rider_id", "rider_age"]).agg(n=("id","size"), r_lat=("r_lat_c","mean"), r_lon=("r_lon_c","mean"), std_lat=("r_lat_c","std"), std_lon=("r_lon_c","std"), my=(TARGET_COL,"mean")).round(4).to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    main()
