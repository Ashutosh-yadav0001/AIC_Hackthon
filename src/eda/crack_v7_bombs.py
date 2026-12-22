"""10-second exact forensic decode of the -0.1984 gain inside LightGBM Spy on v7 (5.3105 -> 5.1121)!"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v7 import NavapurPhysicsV7, _make_tensors, exact_ss_em_free_mu0


def main():
    with open(ARTIFACTS_DIR / "entities_v3.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)
    b_te = _make_tensors(
        te,
        te["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy(),
        te["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy(),
        te["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy(),
    )
    b_full = {k: torch.cat([b_all[k], b_te[k]], dim=0) for k in b_all}
    prev_idx_full = np.concatenate([tr["rs_prev_idx"].to_numpy(np.int32), te["rs_prev_idx"].to_numpy(np.int32)])

    m = NavapurPhysicsV7(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), int(b_all["disp_mat"].shape[1]), river="spline", use_rider_xy=False, use_dispatch=True)
    m.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v7_spline_disp.pt", weights_only=True))
    m.eval()
    with torch.no_grad():
        pf = m.forward(b_full, soft_cross=False, prev_pred=None).numpy()
        pp = torch.tensor(np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32))
        o = m.forward_components(b_all, soft_cross=False, prev_pred=pp[:len(tr)])
        p_raw = o["pred"].numpy()
        db_np = m.drop_bias.numpy()
        p_nd = p_raw - db_np[tr["drop_id"].to_numpy()]

    sig_eps2 = float(np.var(y[m_tr] - p_raw[m_tr]))
    ss_va, w1_va, par = exact_ss_em_free_mu0(
        y[m_tr] - p_nd[m_tr], tr.loc[m_tr, "drop_id"].to_numpy(), tr.loc[m_va, "drop_id"].to_numpy(), meta["n_drop"], sig_eps2
    )
    va = tr.loc[m_va].copy()
    va["p7"] = p_nd[m_va] + ss_va
    va["res"] = y[m_va] - va["p7"]
    va["travel"] = o["travel"].numpy()[m_va]
    va["prep"] = o["prep_rest"].numpy()[m_va]
    va["day_tot"] = o["day_tot"].numpy()[m_va]
    va["detour"] = o["detour"].numpy()[m_va]
    va["cross"] = o["cross"].numpy()[m_va]
    va["drop_w1"] = w1_va
    va["drop_ss"] = ss_va
    va["drop_b"] = db_np[va["drop_id"].to_numpy()]
    va["next_gap"] = va["rs_dt_next"] - va["p7"]

    # 1. `hour_float` (#1 GAIN = 457k!!) in 15-minute / 30-minute resolution!
    print("=== 1. `hour_float` HALF-HOUR RESIDUAL PROFILE (LOOK FOR EXACT TRANSITION MINUTES!) ===")
    va["hh"] = (va["hour_float"] * 2).astype(int) / 2.0
    hp = va.groupby("hh")["res"].agg(["size", "mean", "std"])
    print(hp[hp["size"] >= 30].round(3).to_string())
    # Also check minute-of-hour inside transition hours 11, 12, 14, 15, 17, 18, 19, 21, 22!
    print("\n  15-min bins around 11-12, 14-15, 17-19, 21-22:")
    for h in [11, 12, 14, 17, 18, 19, 21, 22]:
        sh = va[va["hour_int"] == h].copy()
        sh["q"] = ((sh["hour_float"] - h) * 4).astype(int).clip(0, 3)
        print(f"    h={h:2d}:", sh.groupby("q")["res"].mean().round(2).to_dict(), "n=", sh.groupby("q").size().to_dict())

    # 2. `drop_w1` (#7 GAIN = 316k!!) — check drop_bias vs rain, evening, vehicle, partner, p7, AND check drop_ss accuracy!
    print("\n=== 2. `drop_w1 > 0.5` INTERACTIONS & `drop_ss` vs `drop_b` CHECK ===")
    print("  by (drop_gated, is_rain):", va.groupby([va["drop_w1"] > 0.5, va["day_tot"] > 0.22])["res"].agg(["size", "mean", "std"]).round(3).to_string())
    print("  by (drop_gated, is_evening):", va.groupby([va["drop_w1"] > 0.5, va["is_evening"]])["res"].agg(["size", "mean", "std"]).round(3).to_string())
    print("  by (drop_gated, partner):", va.groupby([va["drop_w1"] > 0.5, va["partner"]])["res"].agg(["size", "mean"]).round(3).to_string())
    print("  by (drop_gated, vehicle):", va.groupby([va["drop_w1"] > 0.5, va["vehicle"]])["res"].agg(["size", "mean"]).round(3).to_string())
    print("  by drop_w1 bins:", va.groupby(pd.cut(va["drop_w1"], [-0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 1.01]), observed=False)["res"].agg(["size", "mean", "std"]).round(3).to_string())
    # Compare raw drop_id mean on train vs drop_ss!
    va["d_diff"] = va["drop_ss"] - va["drop_b"]
    print("  res by (drop_ss - drop_b) bins:", va.groupby(pd.qcut(va["d_diff"], 6, duplicates="drop"), observed=False)["res"].agg(["size", "mean"]).round(3).to_string())

    # 3. `prep`, `travel`, `p7`, `detour`, `dist_clean_km` nonlinear residuals!
    print("\n=== 3. `p7`, `prep`, `travel`, `detour` RESIDUAL BY OCTILE ===")
    for col in ["p7", "prep", "travel", "dist_clean_km", "detour"]:
        s = va[col] if col != "detour" else va.loc[va["cross"] > 0.5, col]
        r = va.loc[s.index, "res"]
        b = pd.qcut(s, 8, duplicates="drop")
        print(f"  {col}:", r.groupby(b, observed=False).mean().round(2).to_dict())

    # 4. `ry_km` / `lat > 16.60` EXACT laser scan on ALL train rows!
    print("\n=== 4. EXACT NORTHERN TIP (lat > 16.605) RESTAURANTS (ALL TRAIN!) ===")
    tr_f = tr.copy()
    tr_f["res"] = y - p_raw
    tr_f["cross"] = o["cross"].numpy()
    nt = tr_f[tr_f["r_lat_c"] > 16.605].groupby("rest_id").agg(
        n=("id","size"), lat=("r_lat_c","first"), lon=("r_lon_c","first"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        n_p20=("res", lambda s: (s > 20).sum()), n_n20=("res", lambda s: (s < -20).sum()),
    )
    print(nt.sort_values("lat", ascending=False).head(15).round(3).to_string())
    # Print ALL |res|>15 for rest_id=323 and 744 (drop coords!)
    for rid in [323, 744, 186]:
        sub = tr_f[(tr_f["rest_id"] == rid) & (tr_f["res"].abs() > 15)]
        print(f"  rest {rid} (lat={tr_f.loc[tr_f['rest_id']==rid,'r_lat_c'].iloc[0]:.3f}, lon={tr_f.loc[tr_f['rest_id']==rid,'r_lon_c'].iloc[0]:.3f}) big errs (n={len(sub)}):")
        print(sub[["d_lat_c","d_lon_c","cross","dist_clean_km","vehicle","delivery_minutes","res"]].head(8).round(3).to_string())

    # 5. `rider_age` & `next_gap` check across `P1`, `P2`, `P3`!
    print("\n=== 5. `rider_age` & `next_gap` & `hour_int` × `day_tot` (rain!) ===")
    va["rain_b"] = (va["day_tot"] > 0.22).astype(int)
    print("  by (partner, hour_blk):", va.groupby(["partner", pd.cut(va["hour_int"], [-1, 10, 14, 17, 23])], observed=False)["res"].mean().round(2).unstack().to_string())
    print("  by (vehicle, cross):", va.groupby(["vehicle", va["cross"] > 0.5])["res"].mean().round(2).unstack().to_string())
    print("  by (is_rain, hour_blk):", va.groupby(["rain_b", pd.cut(va["hour_int"], [-1, 10, 14, 17, 23])], observed=False)["res"].mean().round(2).unstack().to_string())
    print("  by (rider_age bin):", va.groupby(pd.cut(va["rider_age"], [17, 20, 23, 26, 30, 40]), observed=False)["res"].agg(["size", "mean", "std"]).round(3).to_string())

    # 6. CHECK **EXACT** `detour` × `cross` AT `hour_int` (does evening congestion affect detour/bridges differently?!)
    print("\n  cross==1 res by hour_blk:", va[va["cross"] > 0.5].groupby(pd.cut(va["hour_int"], [-1, 11, 14, 17, 21, 23]), observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())
    print("  cross==1 res by rain:", va[va["cross"] > 0.5].groupby("rain_b")["res"].agg(["size", "mean", "std"]).round(2).to_string())
    print("  `travel` res by (rain_b, cross):", va.groupby(["rain_b", va["cross"] > 0.5])["res"].agg(["size", "mean", "std"]).round(2).to_string())
    # Check `y_pred_ratio = y / p7` variance or floor at `y=6..15`!
    print("\n  p7 < 20 check (floor bias?):", va[va["p7"] < 20].groupby(pd.cut(va["p7"], [0, 12, 15, 17, 20]), observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())


if __name__ == "__main__":
    main()
