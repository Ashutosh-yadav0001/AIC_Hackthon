"""10-second Fold-0 residual autopsy on v5_mse_noss (5.6121) + closed-form Spike-and-Slab drop test!"""
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v5 import CUI_LIST, PART_LIST, VEH_LIST, NavapurPhysicsV5, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)

    st = torch.load(ARTIFACTS_DIR / "state_f0_v5_mse_noss.pt", weights_only=True)
    m = NavapurPhysicsV5(meta["n_rest"], meta["n_drop"], meta["n_rider"], meta["n_days"], 12, use_spike_slab=False, use_hetero_var=False)
    m.load_state_dict(st)
    m.eval()

    with torch.no_grad():
        out = m.forward_components(b_all, soft_cross=False)
        pred = out["pred"].numpy()
        drop_b_all = m.drop_bias.numpy()
        pred_nodrop = pred - drop_b_all[tr["drop_id"].to_numpy()]

    m_tr, m_va = folds != 0, folds == 0
    r_tr = y[m_tr] - pred[m_tr]
    r_va = y[m_va] - pred[m_va]
    print(f"v5_mse_noss Fold 0: tr={np.sqrt(np.mean(r_tr**2)):.4f}, va={np.sqrt(np.mean(r_va**2)):.4f}")

    # Test EXACT closed-form Spike-and-Slab EM posterior on `y - pred_nodrop`!!
    r_nd_tr = y[m_tr] - pred_nodrop[m_tr]
    d_tr = tr.loc[m_tr, "drop_id"].to_numpy()
    d_va = tr.loc[m_va, "drop_id"].to_numpy()
    df_d = pd.DataFrame({"d": d_tr, "r": r_nd_tr})
    g = df_d.groupby("d")["r"].agg(n="size", s="sum", m="mean")
    # Also compute exact noise variance per order (~30) -> EM on 2-component Gaussian mixture for true delta_d!
    # Wait: use exact marginal likelihood of cluster mean m_d | delta_d ~ N(delta_d, sigma_eps^2 / n_d)!
    # Delta_d ~ (1-pi)*N(0, s0^2) + pi*N(mu1, s1^2)
    # Better: also check 3-component! (0, +8, and maybe +4 or -?)
    sig_eps2 = float(np.var(r_tr))
    pi, mu1, s0_2, s1_2 = 0.15, 8.0, 0.2**2, 1.5**2
    n_arr = g["n"].to_numpy(np.float64)
    m_arr = g["m"].to_numpy(np.float64)
    for _ in range(30):
        v0 = sig_eps2 / n_arr + s0_2
        v1 = sig_eps2 / n_arr + s1_2
        lp0 = np.log(1 - pi) - 0.5 * (m_arr**2 / v0 + np.log(v0))
        lp1 = np.log(pi) - 0.5 * ((m_arr - mu1)**2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
        # Posterior mean & var of delta_d under component 1
        post_v1 = 1.0 / (n_arr / sig_eps2 + 1.0 / s1_2)
        post_m1 = post_v1 * (n_arr * m_arr / sig_eps2 + mu1 / s1_2)
        post_v0 = 1.0 / (n_arr / sig_eps2 + 1.0 / s0_2)
        post_m0 = post_v0 * (n_arr * m_arr / sig_eps2)
        # M-step
        pi = float(np.clip(w1.mean(), 0.01, 0.99))
        mu1 = float(np.sum(w1 * post_m1) / np.sum(w1))
        s1_2 = float(np.clip(np.sum(w1 * ((post_m1 - mu1)**2 + post_v1)) / np.sum(w1), 0.1, 25.0))
        s0_2 = float(np.clip(np.sum((1 - w1) * (post_m0**2 + post_v0)) / np.sum(1 - w1), 0.01, 4.0))
    eb_delta = w1 * post_m1 + (1 - w1) * post_m0
    lut = np.zeros(meta["n_drop"], dtype=np.float64)
    lut[g.index.to_numpy()] = eb_delta
    p_va_eb = pred_nodrop[m_va] + lut[d_va]
    # Note: unseen drops get prior mean pi*mu1
    unseen_va = ~np.isin(d_va, g.index.to_numpy())
    p_va_eb[unseen_va] += pi * mu1
    print(f"EXACT Spike-and-Slab EM: pi={pi:.3f}, mu1={mu1:.2f}, sig0={np.sqrt(s0_2):.2f}, sig1={np.sqrt(s1_2):.2f}")
    print(f"  Fold 0 RMSE: L2_drop={np.sqrt(np.mean(r_va**2)):.4f} -> Exact_SS_EM={np.sqrt(np.mean((y[m_va]-p_va_eb)**2)):.4f}")
    print(f"  Unseen va drops: {unseen_va.sum()}, posterior mean of big drops (>4): {(eb_delta>4).sum()}")
    print(f"  Histogram of EB delta on train drops: {np.histogram(eb_delta, bins=[-1,0.2,1,3,5,7,9,12])[0].tolist()}")

    # Also test 1D drop_mean histogram for drops with n>=15 (verify if truly 2 modes or 3!)
    big_m = m_arr[n_arr >= 15]
    print(f"  Histogram of raw cluster mean (n>=15, k={len(big_m)}): {np.histogram(big_m, bins=[-4,-2,-1,0,1,2,3,4,5,6,7,8,9,10,12,15])[0].tolist()}")

    # Residual check on `y_va - p_va_eb`!
    res = y[m_va] - p_va_eb
    va_df = tr.loc[m_va].copy()
    va_df["res"] = res
    va_df["pred"] = p_va_eb
    va_df["detour"] = out["detour"].numpy()[m_va]
    va_df["cross"] = out["cross"].numpy()[m_va]
    print(f"\n=== FOLD 0 RESIDUAL AUDIT AFTER EXACT SS-EM ({np.sqrt(np.mean(res**2)):.4f}) ===")
    print("  Partner RMSE:", {k: round(float(np.sqrt(np.mean(g**2))), 4) for k, g in va_df.groupby("partner")["res"]})
    print("  Vehicle RMSE:", {k: round(float(np.sqrt(np.mean(g**2))), 4) for k, g in va_df.groupby("vehicle")["res"]})
    print("  Cross=0 vs 1 RMSE:", {int(k): round(float(np.sqrt(np.mean(g**2))), 4) for k, g in va_df.groupby(va_df["cross"] > 0.5)["res"]})
    print("  Top 8 worst errors:")
    print(va_df.reindex(va_df["res"].abs().sort_values(ascending=False).index).head(8)[["id","partner","date_str","hour_int","vehicle","cuisine","dist_clean_km","detour","rest_id","drop_id","rider_id","delivery_minutes","pred","res"]].round(2).to_string())

    # Check if drop_bias == gated complex ALSO multiplies with rain/evening/vehicle!
    w1_lut = np.zeros(meta["n_drop"], dtype=np.float64)
    w1_lut[g.index.to_numpy()] = w1
    tr_w1 = w1_lut[tr["drop_id"].to_numpy()]
    va_df["is_gated"] = (tr_w1[m_va] > 0.8).astype(int)
    rain_d = {"2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19","2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27","2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15"}
    va_df["rain"] = va_df["date_str"].isin(rain_d).astype(int)
    print("\n  Gated drop mean res by (rain, is_evening, payment):")
    print("   by rain:", va_df.groupby(["is_gated", "rain"])["res"].agg(["size", "mean", "std"]).round(2).to_dict())
    print("   by evening:", va_df.groupby(["is_gated", "is_evening"])["res"].agg(["size", "mean"]).round(2).to_dict())
    print("   by payment:", va_df.groupby(["is_gated", "payment"])["res"].agg(["size", "mean"]).round(2).to_dict())
    # Check drop_id × partner!
    print("   by partner (is_gated=1):", va_df[va_df["is_gated"] == 1].groupby("partner")["res"].agg(["size", "mean"]).round(2).to_dict())

    # Check if `res` still has ANY correlation with ANY feature!
    chk = ["dist_clean_km", "items_count", "order_value", "restaurant_rating", "rider_rating", "rider_age",
           "hour_float", "dow", "day_idx_int", "city_day_vol_ratio", "city_dh_vol_ratio", "pq_prev_15m",
           "pq_next_15m", "rq_prev_15m", "r_rad_km", "d_rad_km", "detour", "drop_cnt", "rest_cnt", "rider_cnt"]
    cs = {c: round(float(va_df["res"].corr(va_df[c])), 4) for c in chk if va_df[c].notna().sum() > 0}
    print("  Top residual corrs:", {k: v for k, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:10]})


if __name__ == "__main__":
    main()
