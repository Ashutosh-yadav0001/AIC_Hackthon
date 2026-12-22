"""Inspect 4 hot leads from audit_v6_f0:
1. Northern & southern river tips (lat > 16.605 rmse=8.945, lat < 16.445)!
2. Exact items_count curve (b_items_hi=-0.698!).
3. Why P2_DMY riders 107, 101, 137 spiked in v6 (merged vs true_rider!).
4. Why rider_rating (-0.032), city_day_vol_ratio (+0.0295), city_dh_vol_ratio (+0.0286) still correlate with v6 residual!
"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v6 import NavapurPhysicsV6, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_va = folds == 0

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        o6 = m6.forward_components(b6, soft_cross=False)
        p6 = o6["pred"].numpy()
        cross = o6["cross"].numpy()
        detour = o6["detour"].numpy()
        sr = o6["sr_river"].numpy()
        sd = o6["sd_river"].numpy()

    df = tr.loc[m_va].copy()
    df["p6"] = p6[m_va]
    df["res"] = y[m_va] - df["p6"]
    df["cross"] = cross[m_va]
    df["detour"] = detour[m_va]
    df["sr"] = sr[m_va]
    df["sd"] = sd[m_va]

    # 1. Exact north/south river anomalies (|res| > 15 AND min/max lat > 16.60 or < 16.445)
    print("=== 1. NORTHERN TIP (r_lat_c > 16.60 or d_lat_c > 16.60) BIG RESIDUALS (|res|>15) ===")
    nt = df[(df["r_lat_c"] > 16.60) | (df["d_lat_c"] > 16.60)]
    print(f"  n={len(nt)}, rmse={np.sqrt(np.mean(nt['res']**2)):.3f}, n_|res|>15={(nt['res'].abs()>15).sum()}")
    print(nt[nt["res"].abs() > 15].sort_values("res", ascending=False)[
        ["id","r_lat_c","r_lon_c","d_lat_c","d_lon_c","rest_id","dist_clean_km","cross","sr","sd","vehicle","true_rider_id","delivery_minutes","p6","res"]
    ].head(20).round(3).to_string())

    # Check exact north restaurants' river bank via all train rows!
    tr_full = tr.copy()
    tr_full["res"] = y - p6
    tr_full["cross"] = cross
    print("\n  Check ALL orders touching north rest_ids (r_lat_c > 16.615) with |res|>20:")
    nr = tr_full[tr_full["r_lat_c"] > 16.615].groupby("rest_id").agg(
        n=("id", "size"), lat=("r_lat_c", "first"), lon=("r_lon_c", "first"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        n_pos20=("res", lambda s: (s > 20).sum()), n_neg20=("res", lambda s: (s < -20).sum()),
    )
    print(nr.sort_values("lat", ascending=False).head(15).round(3).to_string())

    print("\n  Check ALL orders touching south rest_ids (r_lat_c < 16.435):")
    sr_df = tr_full[tr_full["r_lat_c"] < 16.435].groupby("rest_id").agg(
        n=("id", "size"), lat=("r_lat_c", "first"), lon=("r_lon_c", "first"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        n_pos20=("res", lambda s: (s > 20).sum()), n_neg20=("res", lambda s: (s < -20).sum()),
    )
    print(sr_df.sort_values("lat").head(12).round(3).to_string())

    # 2. Exact items_count curve (add back b_items * (items-2) + b_items_hi * relu(items-6))
    bi = float(m6.b_items.detach())
    bh = float(m6.b_items_hi.detach())
    df["items_eff"] = df["res"] + bi * (df["items_count"] - 2.0) + bh * np.maximum(0.0, df["items_count"] - 6.0)
    print(f"\n=== 2. EXACT items_count EFFECT (bi={bi:.3f}, bh={bh:.3f}) ===")
    print(df.groupby("items_count")["items_eff"].agg(["size", "mean", "std"]).round(3).to_string())
    # Also check items_count x partner & items_count x prep_hour_mult!
    print("  items_count slope residual by partner:", {p: round(float(gp["res"].corr(gp["items_count"])), 4) for p, gp in df.groupby("partner")})

    # 3. Inspect P2_DMY rider 107, 101, 137 (naive rider_id vs rating vs res)!
    print("\n=== 3. P2_DMY RIDERS 107, 101, 117, 137 BREAKDOWN (on full train val f0) ===")
    for rid in [107, 101, 117, 137]:
        sub = df[df["true_rider_id"] == rid]
        print(f"  true_rider_id={rid} (n_va={len(sub)}, veh={sub['vehicle'].iloc[0]}, age={sub['rider_age'].iloc[0]}):")
        print(sub.groupby(["rider_id", "rider_rating"])["res"].agg(["size", "mean", "std"]).round(3).to_string())

    # 4. Check `rider_rating`, `city_day_vol_ratio`, `city_dh_vol_ratio` corrs!
    print("\n=== 4. RESIDUAL vs `rider_rating` (within-true_rider_id!) AND `city_dh_vol_ratio` ===")
    df["r_within_rat"] = df["rider_rating"] - df.groupby("true_rider_id")["rider_rating"].transform("mean")
    print(f"  corr(res, rider_rating) = {df['res'].corr(df['rider_rating']):+.4f} | within-true_rider = {df['res'].corr(df['r_within_rat']):+.4f}")
    # By partner:
    for p, gp in df.groupby("partner"):
        print(f"    {p}: corr(res, r_rat)={gp['res'].corr(gp['rider_rating']):+.4f}, within={gp['res'].corr(gp['r_within_rat']):+.4f}, corr(res, vol_d)={gp['res'].corr(gp['city_day_vol_ratio']):+.4f}, corr(res, vol_dh)={gp['res'].corr(gp['city_dh_vol_ratio']):+.4f}")
    # Check `city_day_vol_ratio` binned!
    vb = pd.qcut(df["city_dh_vol_ratio"], 8)
    print("  res by city_dh_vol_ratio octiles:")
    print(df.groupby(vb, observed=False)["res"].agg(["size", "mean", "std"]).round(3).to_string())
    # Check `rest_rating` binned!
    df["rr_within"] = df["restaurant_rating"] - df.groupby("rest_id")["restaurant_rating"].transform("mean")
    print(f"  corr(res, rest_rat)={df['res'].corr(df['restaurant_rating']):+.4f}, within_rest={df['res'].corr(df['rr_within']):+.4f}")


if __name__ == "__main__":
    main()
