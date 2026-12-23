"""Inspect exact physics of (1) bimodal 20%-slow riders, (2) v11 lp_1h & overfit norms, (3) R38/R39, (4) P2m dt=0."""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc11, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
    p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
    ens11 = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
    tr = tr.copy()
    tr["r10"], tr["r11"], tr["re"] = y - p10, y - p11, y - ens11
    tr["d_eff"] = np.maximum(np.asarray(oc11["d_eff"], np.float64), 0.3)
    tr["travel"] = np.asarray(oc11["travel"], np.float64)
    tr["prep_rest"] = np.asarray(oc11["prep_rest"], np.float64)
    tr["w9"] = (tr["day_idx_int"] // 7) % 9

    # 1. BIMODAL `R20..R90`: histogram of `r10 / travel` (EXACT MULTIPLICATIVE SPEED RATIO!)
    print("=== 1. BIMODAL RIDERS: `r10 / travel` (MULTIPLICATIVE TRAVEL FACTOR) & AUTOCORRELATION ===")
    b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
    for rid in b_rids:
        g = tr[tr["rider_v5_id"] == rid].sort_values("ts_min").copy()
        # Residual ratio relative to travel time!
        m_t = g["travel"] >= 8.0
        rat = (g.loc[m_t, "r10"] / g.loc[m_t, "travel"]).to_numpy()
        hi = rat > 0.30
        # Compare fit R^2 of `y-p10 ~ Z * d_eff` vs `Z * travel` vs `Z * const`!
        g["rat"] = g["r10"] / np.maximum(g["travel"], 1.0)
        hi_all = (g["rat"] > 0.30).to_numpy()
        # Exact streak/autocorrelation test on `hi_all`!
        ac1 = float(np.corrcoef(hi_all[:-1], hi_all[1:])[0, 1])
        same_day = np.diff(g["day_idx_int"].to_numpy()) == 0
        ac_sd = float(np.corrcoef(hi_all[:-1][same_day], hi_all[1:][same_day])[0, 1]) if same_day.sum() > 20 else 0.0
        # Compare corr(r10, travel) vs corr(r10, d_eff) on hi rows!
        if hi.sum() > 20:
            rm_tr = np.mean(rat[hi])
            rs_tr = np.std(rat[hi])
            lo_m = np.mean(rat[~hi])
            lo_s = np.std(rat[~hi])
            # Fit linear regression on hi rows: r10 ~ travel vs d_eff
            c_tr = stats.pearsonr(g.loc[m_t, "travel"].to_numpy()[hi], g.loc[m_t, "r10"].to_numpy()[hi])[0]
            c_de = stats.pearsonr(g.loc[m_t, "d_eff"].to_numpy()[hi], g.loc[m_t, "r10"].to_numpy()[hi])[0]
            print(f"  R{rid:3d} ({g['partner'].iloc[0]}, {g['vehicle'].iloc[0]:10s}, n={len(g):3d}): hi%={hi.mean():.2f} | "
                  f"LO r/trav={lo_m:+.3f}±{lo_s:.3f} | HI r/trav={rm_tr:+.3f}±{rs_tr:.3f} | "
                  f"hi_corr(trav)={c_tr:+.3f} vs (d_eff)={c_de:+.3f} | ac1={ac1:+.3f} ac_sameday={ac_sd:+.3f}")

    # Check ALL 138 riders for `std(r10 / travel)` to see if ANY other riders are bimodal!
    print("\n=== 1b. TOP 18 RIDERS BY `std(r10 / travel)` (travel >= 8) ===")
    mt = tr["travel"] >= 8.0
    gs = tr.loc[mt].assign(rat=lambda d: d["r10"] / d["travel"]).groupby("rider_v5_id").agg(
        n=("rat", "size"), part=("partner", "first"), veh=("vehicle", "first"),
        std_r=("r10", "std"), std_rat=("rat", "std"), skew_rat=("rat", lambda s: stats.skew(s)),
        p10=("rat", lambda s: np.percentile(s, 10)), p50=("rat", "median"), p90=("rat", lambda s: np.percentile(s, 90)),
    )
    print(gs.sort_values("std_rat", ascending=False).head(18).round(3).to_string())

    # Test predictors of `Z = (r10/travel > 0.30)` across ALL 8 bimodal riders!
    print("\n=== 1c. PREDICTOR SCAN FOR `Z = (r10/travel > 0.30)` ACROSS ALL 8 BIMODAL RIDERS ===")
    bs = tr[tr["rider_v5_id"].isin(b_rids) & (tr["travel"] >= 8.0)].copy()
    bs["Z"] = (bs["r10"] / bs["travel"] > 0.30).astype(np.float64)
    print(f"  Total bimodal orders (travel>=8): {len(bs)}, Z mean = {bs['Z'].mean():.4f}")
    # Check Z vs distance, travel, prep_rest, hour, dow, items, value, rain, bridge, queue, dt_prev, dt_next, dh_prev, dh_next, coords!
    for col in ["d_eff", "travel", "prep_rest", "items_count", "order_value", "hour_float", "dow", "is_weekend",
                "day_idx_int", "city_day_vol_ratio", "city_dh_vol_ratio", "city_vol_pm30m", "rx_km", "ry_km", "dx_km", "dy_km",
                "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_next", "cs_ord_in_day", "rest_cnt", "drop_cnt",
                "restaurant_rating", "rider_rating", "rider_age", "q_rest_pm15m", "q_rest_pm30m"]:
        if col in bs.columns:
            v = bs[col].to_numpy(np.float64)
            ok = np.isfinite(v)
            c, pv = stats.pearsonr(v[ok], bs["Z"].to_numpy()[ok])
            if pv < 0.05:
                print(f"  corr({col:20s}, Z) = {c:+.4f} (p={pv:.2e})")
    # Also check Z by cuisine, payment, crosses_river!
    bs["is_cod"] = (bs["payment"] == "cod").astype(int)
    bs["cross"] = ((bs["rx_km"] > 0) != (bs["dx_km"] > 0)).astype(int)
    for col in ["cuisine", "is_cod", "cross", "partner", "is_evening"]:
        print(f"  Z by {col}:", bs.groupby(col)["Z"].agg(["size", "mean"]).round(3).to_dict()["mean"])

    # Check if Z correlates with `travel_ratio` histogram (bimodal vs trimodal vs continuous!)
    print("\n  Histogram of `r10 / travel` on R20, R71, R39, R90 (travel>=10):")
    b2 = tr[tr["rider_v5_id"].isin([20, 71, 39, 90]) & (tr["travel"] >= 10.0)]
    rr2 = (b2["r10"] / b2["travel"]).to_numpy()
    hist, edges = np.histogram(rr2, bins=np.arange(-0.8, 2.01, 0.15))
    for h_c, e0, e1 in zip(hist, edges[:-1], edges[1:]):
        print(f"    [{e0:+5.2f}, {e1:+5.2f}): {h_c:4d} " + "#" * (h_c // 8))

    # 2. INSPECT `state_f0_v11_physics.pt` PARAMS & `lp_1h` IN `v11_physics` vs `ens11`!
    print("\n=== 2. INSPECT `state_f0_v11_physics.pt` & `lp_1h` IN `v11` vs `ens11` ===")
    st = torch.load(ARTIFACTS_DIR / "state_f0_v11_physics.pt", map_location="cpu", weights_only=True)
    print(f"  beta_lp_pace = {float(st['beta_lp_pace']):+.5f} | beta_lp_bias = {float(st['beta_lp_bias']):+.5f}")
    tp_norm = st["rider_tod_pace"].norm(dim=1).numpy()
    tb_norm = st["rider_tod_bias"].norm(dim=1).numpy()
    for r in [20, 91, 71, 34, 118, 33, 39, 90, 25, 84, 5, 6, 21, 65, 13]:
        print(f"  R{r:3d}: ||rider_tod_pace||={tp_norm[r]:.4f}  ||rider_tod_bias||={tb_norm[r]:.4f}  r_pace={float(st['rider_log_pace'][r]):+.4f}")

    # Direct `lp_1h` correlation with `y - v11_physics` (not just ens11!)
    full = pd.concat([tr[["rider_v5_id", "hour_int"]], te[["rider_v5_id", "hour_int"]]], ignore_index=True)
    n_r = int(full["rider_v5_id"].max()) + 1
    c_rh = np.zeros((n_r, 24))
    np.add.at(c_rh, (full["rider_v5_id"].to_numpy(), full["hour_int"].to_numpy()), 1.0)
    pc = np.maximum(c_rh.sum(0) / c_rh.sum(), 1e-4)
    pr = (c_rh + 8.0 * pc[None, :]) / (c_rh.sum(1, keepdims=True) + 8.0)
    lp1 = np.clip(np.log(pr / pc[None, :]), -2.5, 2.5)[tr["rider_v5_id"].to_numpy(), tr["hour_int"].to_numpy()]
    de_t = tr["d_eff"].to_numpy()
    for lbl, rr in [("r10 (v10)", tr["r10"].to_numpy()), ("r11 (v11)", tr["r11"].to_numpy()), ("re (ens11)", tr["re"].to_numpy())]:
        print(f"  corr(lp_1h * d_eff, {lbl:10s}) = {stats.pearsonr(lp1 * de_t, rr)[0]:+.4f} (p={stats.pearsonr(lp1 * de_t, rr)[1]:.2e})")
        # Also per-rider mean(lp_1h) vs travel? No, check lp_1h * travel!
        print(f"  corr(lp_1h * trav , {lbl:10s}) = {stats.pearsonr(lp1 * tr['travel'].to_numpy(), rr)[0]:+.4f} (p={stats.pearsonr(lp1 * tr['travel'].to_numpy(), rr)[1]:.2e})")

    # 3. `P1_YMD` `(moto, age=22)` ALL RIDERS AT `w9=0..8`!
    print("\n=== 3. P1_YMD (motorcycle, age=22) ALL RIDERS ===")
    m22 = (tr["partner"] == "P1_YMD") & (tr["vehicle"] == "motorcycle") & (tr["rider_age"] == 22)
    print(tr.loc[m22].groupby(["rider_v5_id", "w9", "rider_rating"]).agg(n=("r10", "size"), m_r10=("r10", "mean"), std=("r10", "std")).round(1).to_string())

    # 4. CHECK 10 EXAMPLES OF `P2 merged dt=0m`!
    print("\n=== 4. P2 MERGED dt=0m SAMPLE PAIRS ===")
    p2 = tr[(tr["partner"] == "P2_DMY") & (tr["is_p2_merged"] == 1)].sort_values(["rider_v5_id", "ts_min"]).reset_index(drop=True)
    sm = (p2["rider_v5_id"].to_numpy()[1:] == p2["rider_v5_id"].to_numpy()[:-1]) & (np.diff(p2["ts_min"].to_numpy()) == 0)
    idxs = np.where(sm)[0][:10]
    for i in idxs:
        a, b = p2.iloc[i], p2.iloc[i + 1]
        print(f"  R{int(a.rider_v5_id):3d} t={a.ts_min:.0f} | r1={a.re:+.1f} r2={b.re:+.1f} | d1={a.d_eff:.1f} d2={b.d_eff:.1f} | "
              f"cs_dt1={a.cs_dt_prev:.0f} cs_dt2={b.cs_dt_prev:.0f} | ch1={int(a.chain_id)} ch2={int(b.chain_id)} | r_ord=({int(a.cs_ord_in_day)},{int(b.cs_ord_in_day)})")


if __name__ == "__main__":
    main()
