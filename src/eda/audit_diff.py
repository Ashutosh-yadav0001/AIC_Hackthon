"""Compare v1_physics vs v0_lgbm residuals to pinpoint EVERY remaining hidden mechanism."""
import pickle
import numpy as np
import pandas as pd
from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p0 = np.load(ARTIFACTS_DIR / "oof_v0_lgbm.npy")
    p1 = np.load(ARTIFACTS_DIR / "oof_v1_physics.npy")
    folds = np.load(ARTIFACTS_DIR / "folds_5_seed42.npy")

    tr["r0"] = y - p0
    tr["r1"] = y - p1
    tr["p0"] = p0
    tr["p1"] = p1
    tr["gain_v0"] = (y - p1) ** 2 - (y - p0) ** 2  # + means v0 beats v1

    print("=== SIMPLE 50/50 BLEND (v0 + v1)!! ===")
    for w in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
        pb = w * p0 + (1 - w) * p1
        print(f"  w_v0={w:.2f}: RMSE={np.sqrt(np.mean((y - pb)**2)):.4f}")

    print("\n=== FOLD COMPARISON (v0 vs v1) ===")
    for f in range(5):
        m = folds == f
        s0 = np.sqrt(np.mean(tr.loc[m, "r0"] ** 2))
        s1 = np.sqrt(np.mean(tr.loc[m, "r1"] ** 2))
        print(f"  Fold {f}: v0={s0:.4f}, v1={s1:.4f}, diff(v1-v0)={s1-s0:+.4f}")

    cols = [
        "id", "partner", "date_str", "hour_int", "vehicle", "cuisine",
        "dist_clean_km", "items_count", "rest_id", "drop_id", "rider_id",
        "pq_prev_15m", "delivery_minutes", "p0", "p1", "r1"
    ]
    print("\n=== TOP 12 WORST ROWS FOR v1 (WHERE v1 FAILS HARD) ===")
    print(tr.reindex(tr["r1"].abs().sort_values(ascending=False).index).head(12)[cols].round(2).to_string())

    print("\n=== TOP 12 RESTAURANTS WITH HIGHEST std(r1) (n>=30) ===")
    rs = tr.groupby("rest_id").agg(
        n=("id", "size"),
        partner=("partner", "first"),
        cui=("cuisine", "first"),
        lat=("r_lat_c", "first"),
        lon=("r_lon_c", "first"),
        my=("delivery_minutes", "mean"),
        mr1=("r1", "mean"),
        sr1=("r1", "std"),
        sr0=("r0", "std"),
        m_q=("pq_prev_15m", "mean"),
    ).query("n>=30").sort_values("sr1", ascending=False)
    print(rs.head(12).round(2).to_string())

    print("\n=== TOP 12 ROWS WHERE v0 CRUSHES v1 (gain_v0 largest) ===")
    print(tr.sort_values("gain_v0", ascending=False).head(12)[cols].round(2).to_string())

    print("\n=== MEAN RMSE BY FEATURE GROUP (v0 vs v1) ===")
    for c in ["partner", "vehicle", "cuisine", "is_p2_missing_age", "payment"]:
        out = tr.groupby(c)[["r0", "r1"]].agg(lambda s: np.sqrt(np.mean(s ** 2))).round(3)
        print(f"-- {c} --\n{out.to_string()}")

    print("\n=== CHECK r1 vs r0 BY HOUR ===")
    print(tr.groupby("hour_int")[["r0", "r1"]].apply(lambda g: np.sqrt((g ** 2).mean())).round(3).T.to_string())

    print("\n=== CHECK r1 vs r0 BY QUEUE pq_prev_15m ===")
    print(tr.groupby(tr["pq_prev_15m"].clip(0, 5).astype(int))[["r0", "r1"]].agg(lambda s: np.sqrt(np.mean(s ** 2))).round(3).to_string())

    print("\n=== CHECK r1 vs r0 BY drop_cnt QUINTILE ===")
    print(tr.groupby(pd.qcut(tr["drop_cnt"], 5, duplicates="drop"), observed=True)[["r0", "r1"]].apply(lambda g: np.sqrt((g ** 2).mean())).round(3).to_string())

    print("\n=== CHECK r1 vs r0 BY DAY (TOP 10 WORST FOR v1) ===")
    d_rmse = tr.groupby("date_str").agg(n=("id", "size"), v0=("r0", lambda s: np.sqrt(np.mean(s**2))), v1=("r1", lambda s: np.sqrt(np.mean(s**2))), mr1=("r1", "mean"))
    d_rmse["diff"] = d_rmse["v1"] - d_rmse["v0"]
    print(d_rmse.sort_values("diff", ascending=False).head(10).round(3).to_string())

    print("\n=== INSPECT TOP 3 HIGHEST-std(r1) RESTAURANTS!! ===")
    for top_rid in rs.index[:3]:
        sub = tr[tr["rest_id"] == top_rid]
        print(f"\nRestaurant {top_rid} (n={len(sub)}, {sub['partner'].iloc[0]}, {sub['cuisine'].iloc[0]}, lat={sub['r_lat_c'].iloc[0]:.4f}, lon={sub['r_lon_c'].iloc[0]:.4f}, std_r1={sub['r1'].std():.2f}, std_r0={sub['r0'].std():.2f}):")
        print("  y quantiles:", sub["delivery_minutes"].quantile([0, 0.25, 0.5, 0.75, 0.95, 1.0]).round(1).to_dict())
        for c in ["dist_clean_km", "hour_float", "city_day_vol_ratio", "pq_prev_15m", "items_count", "rider_rating", "rider_age", "drop_cnt"]:
            if sub[c].notna().sum() > 5:
                print(f"  corr(r1, {c:18s}) = {sub['r1'].corr(sub[c]):+.3f} | corr(r0, {c:18s}) = {sub['r0'].corr(sub[c]):+.3f}")
        print("  by hour (count, mean_y, mean_r1, mean_r0):")
        print(sub.groupby("hour_int").agg(n=("id","size"), my=("delivery_minutes","mean"), mr1=("r1","mean"), mr0=("r0","mean")).round(1).T.to_string())


if __name__ == "__main__":
    main()
