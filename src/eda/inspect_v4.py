"""Inspect exact v4_nord rider/rest eve shifts and sparse top drop_bias clusters."""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    st = torch.load(ARTIFACTS_DIR / "state_f0_v4_nord.pt", weights_only=True)
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)

    rain_d = {"2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19","2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27","2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15"}
    fest_d = {"2026-10-20","2026-12-25","2026-10-25","2026-12-31","2026-11-22","2026-11-07"}
    cl = tr[~tr["date_str"].isin(rain_d | fest_d)].copy()
    cl["eve"] = cl["hour_int"].isin([18, 19, 20, 21]).astype(int)
    cl["ypk"] = (cl[TARGET_COL] - 18.0) / cl["dist_clean_km"].clip(0.5)

    print("=== CLEAR: RIDER DAY (0-17,22-23) vs EVE (18-21) ===")
    for rid in [15, 16, 110, 40, 263, 213, 74, 79, 17, 18]:
        s = cl[cl["rider_id"] == rid]
        g = s.groupby("eve").agg(n=("id", "size"), my=(TARGET_COL, "mean"), md=("dist_clean_km", "mean"), ypk=("ypk", "median"))
        print(f"  rider {rid:3d} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]:10s}): {g.round(2).to_dict('index')}")

    print("\n=== CLEAR: RIDER 15 & 110 HOURLY MEAN Y (Check exact hour jump!) ===")
    for rid in [15, 16, 110, 74]:
        s = cl[cl["rider_id"] == rid]
        print(f"  rider {rid:3d}: {s.groupby('hour_int')[TARGET_COL].mean().round(1).to_dict()}")

    print("\n=== CLEAR: REST DAY vs EVE ===")
    for rid in [251, 720, 605, 695, 382, 487]:
        s = cl[cl["rest_id"] == rid]
        g = s.groupby("eve").agg(n=("id", "size"), my=(TARGET_COL, "mean"), md=("dist_clean_km", "mean"))
        print(f"  rest {rid:3d} ({s['cuisine'].iloc[0]:12s}): {g.round(2).to_dict('index')}")

    print("\n=== CHECK `rider_eve_pace` BY `vehicle` & `base_pace`!! ===")
    rg = tr.groupby("rider_id").agg(n=("id", "size"), p=("partner", "first"), v=("vehicle", "first"), age=("rider_age", "first"), rat=("rider_rating", "first"))
    rg["base_p"] = st["rider_log_pace"].numpy()
    rg["eve_p"] = st["rider_eve_pace"].numpy()
    print(rg.groupby("v")[["base_p", "eve_p"]].agg(["mean", "std"]).round(3).to_string())
    print("  corr(base_p, eve_p) =", round(float(rg["base_p"].corr(rg["eve_p"])), 3))

    print("\n=== CHECK SPARSE TOP 20 `drop_bias` CLUSTERS (v4_nord) ===")
    db = st["drop_bias"].numpy()
    print("  drop_bias histogram [-3..+10]:", np.histogram(db, bins=[-3, -1, -0.5, 0.5, 1, 2, 3, 5, 10])[0].tolist())
    top_d = np.argsort(-np.abs(db))[:20]
    for did in top_d:
        sd = tr[tr["drop_id"] == did]
        if len(sd):
            print(f"  drop {did:4d}: bias={db[did]:+5.2f}, n={len(sd):4d}, lat={sd['d_lat_c'].iloc[0]:.4f}, lon={sd['d_lon_c'].iloc[0]:.4f}, my={sd[TARGET_COL].mean():.1f}")
        else:
            print(f"  drop {did:4d}: bias={db[did]:+5.2f}, n=0 (test only)")

    print("\n=== CHECK `drop_bias` HISTOGRAM FOR `n >= 20` DROPS ONLY ===")
    d_cnt = tr.groupby("drop_id").size()
    big_ids = d_cnt[d_cnt >= 20].index.to_numpy()
    print(f"  k={len(big_ids)} drops with n>=20: mean={db[big_ids].mean():+.3f}, std={db[big_ids].std():.3f}, p10={np.percentile(db[big_ids],10):+.2f}, p50={np.percentile(db[big_ids],50):+.2f}, p90={np.percentile(db[big_ids],90):+.2f}, >2={(db[big_ids]>2).sum()}, <-2={(db[big_ids]<-2).sum()}")


if __name__ == "__main__":
    main()
