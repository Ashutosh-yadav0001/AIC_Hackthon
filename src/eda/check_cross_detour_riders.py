"""CHECK THE 7.97 RMSE vs 5.11 RMSE ON CROSS=1 (DETOUR > 2 km)!!
Why are 8/8 worst errors on detour=5..8 km AND why do riders 15,16,40,41,110,148 have slr=0.35?!
"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v5 import CUI_LIST, PART_LIST, VEH_LIST, NavapurPhysicsV5, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)

    st = torch.load(ARTIFACTS_DIR / "state_f0_v5_mse_noss.pt", weights_only=True)
    m = NavapurPhysicsV5(meta["n_rest"], meta["n_drop"], meta["n_rider"], meta["n_days"], 12, use_spike_slab=False, use_hetero_var=False)
    m.load_state_dict(st); m.eval()
    with torch.no_grad():
        out = m.forward_components(b_all, soft_cross=False)
        pred = out["pred"].numpy()
        cross = out["cross"].numpy()
        detour = out["detour"].numpy()
        travel = out["travel"].numpy()
        r_pace = m.rider_log_pace.numpy()

    tr = tr.copy()
    tr["pred"] = pred; tr["res"] = y - pred; tr["cross"] = cross; tr["detour"] = detour
    tr["travel"] = travel; tr["r_pace"] = r_pace[tr["rider_id"].to_numpy()]
    tr["pred_nodet"] = pred - travel * (detour / np.maximum(0.01, tr["dist_clean_km"] + detour))
    tr["excess_det"] = y - tr["pred_nodet"]

    print("=== 1. CROSS=1 BY RIDER_LOG_PACE QUANTILE (DOES RIDER_PACE APPLY TO DETOUR?!) ===")
    cr = tr[tr["detour"] > 2.0].copy()
    print(f"Total rows with detour>2km: {len(cr)}, mean_res={cr['res'].mean():+.2f}, rmse={np.sqrt(np.mean(cr['res']**2)):.2f}")
    cr["rp_bin"] = pd.qcut(cr["r_pace"], 6)
    print(cr.groupby("rp_bin", observed=True).agg(
        n=("id", "size"),
        mean_rp=("r_pace", "mean"),
        mean_det=("detour", "mean"),
        mean_res=("res", "mean"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        std_res=("res", "std"),
        mean_exc=("excess_det", "mean"),
    ).round(3).to_string())

    print("\n=== 2. COMPARE `res` DISTRIBUTION ON `detour>3 km` vs `cross==0` ===")
    nc = tr[tr["cross"] < 0.5]
    c3 = tr[tr["detour"] > 3.0]
    print("  cross==0  res quantiles:", nc["res"].quantile([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).round(1).to_dict())
    print("  detour>3  res quantiles:", c3["res"].quantile([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).round(1).to_dict())

    print("\n=== 3. INSPECT `rider_id = 16, 40, 41, 148, 150, 183` ON `cross==0` vs `detour>2`!! ===")
    for rid in [16, 40, 41, 148, 150, 183, 74, 17]:
        sr = tr[tr["rider_id"] == rid]
        c0 = sr[sr["cross"] < 0.5]
        c1 = sr[sr["detour"] > 2.0]
        print(f"  rider {rid:3d} (rp={r_pace[rid]:+.2f}): "
              f"CROSS=0 n={len(c0):3d} mres={c0['res'].mean():+5.2f} rmse={np.sqrt(np.mean(c0['res']**2)):4.2f} | "
              f"DET>2 n={len(c1):3d} mres={c1['res'].mean():+5.2f} rmse={np.sqrt(np.mean(c1['res']**2)):5.2f} "
              f"y_exc_med={c1['excess_det'].median():+5.1f} (min={c1['excess_det'].min():+5.1f}, max={c1['excess_det'].max():+5.1f})")

    print("\n=== 4. CHECK `id = 51077, 2078, 39440, 12916, 38999, 63516, 56546` EXACT COORDS!! ===")
    ids = [51077, 2078, 39440, 12916, 38999, 63516, 56546]
    cols = ["id", "rider_id", "partner", "vehicle", "rider_age", "rider_rating", "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "dist_clean_km", "detour", "delivery_minutes", "pred", "res"]
    print(tr[tr["id"].isin(ids)][cols].round(4).to_string())

    print("\n=== 5. TEST RATIO `excess_det / pred_detour` ON `detour > 3 km` (BY `partner`, `vehicle`, `rider_id`!) ===")
    c3 = tr[tr["detour"] > 3.0].copy()
    c3["p_det"] = c3["travel"] * (c3["detour"] / np.maximum(0.01, c3["dist_clean_km"] + c3["detour"]))
    c3["det_ratio"] = c3["excess_det"] / np.maximum(1.0, c3["p_det"])
    print("  det_ratio HISTOGRAM [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]:",
          np.histogram(c3["det_ratio"], bins=[-1, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 10])[0].tolist())
    print("  det_ratio < 0.3 fraction by vehicle:", c3.groupby("vehicle")["det_ratio"].apply(lambda s: (s < 0.3).mean()).round(3).to_dict())
    print("  det_ratio > 1.5 fraction by vehicle:", c3.groupby("vehicle")["det_ratio"].apply(lambda s: (s > 1.5).mean()).round(3).to_dict())
    print("  det_ratio < 0.3 fraction by rider_id (n>=15): top 10!")
    rg = c3.groupby("rider_id").agg(n=("id", "size"), rp=("r_pace", "first"), med=("det_ratio", "median"), p10=("det_ratio", lambda s: s.quantile(0.1)), p90=("det_ratio", lambda s: s.quantile(0.9)), low_f=("det_ratio", lambda s: (s < 0.3).mean()), hi_f=("det_ratio", lambda s: (s > 1.5).mean())).query("n>=15")
    print(rg.sort_values("med").head(10).round(2).to_string())
    print("  Top 10 HIGHEST med det_ratio riders (n>=15):")
    print(rg.sort_values("med", ascending=False).head(10).round(2).to_string())


if __name__ == "__main__":
    main()
