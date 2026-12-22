"""Unmask the 17 high-variance riders (slr > 0.22, RMSE=9-12 vs normal rider 74 RMSE=3.72!)."""
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import ARTIFACTS_DIR, FIGURES_DIR, TARGET_COL
from ..structural_v5 import CUI_LIST, PART_LIST, VEH_LIST, NavapurPhysicsV5, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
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
        travel = out["travel"].numpy()
        r_pace_arr = m.rider_log_pace.numpy()
        r_bias_arr = m.rider_bias.numpy()

    tr = tr.copy()
    tr["pred"] = pred
    tr["res"] = y - pred
    tr["travel"] = travel
    # Remove rider pace/bias to compute exact implied log-pace per order!
    r_p_row = r_pace_arr[tr["rider_id"].to_numpy()]
    r_b_row = r_bias_arr[tr["rider_id"].to_numpy()]
    prep_other = pred - travel - r_b_row
    travel_base = travel * np.exp(-r_p_row)
    tr["imp_pace"] = np.log(np.clip((y - prep_other) / np.maximum(2.0, travel_base), 0.05, 10.0))
    tr["imp_add"] = (y - prep_other) - travel_base
    tr["travel_base"] = travel_base
    tr["prep_other"] = prep_other

    # Rank ALL 300 riders by RMSE!
    rg = tr.groupby(["rider_id", "partner", "vehicle", "rider_age", "rider_rating"], dropna=False).agg(
        n=("id", "size"),
        rp=("rider_id", lambda s: r_pace_arr[s.iloc[0]]),
        rb=("rider_id", lambda s: r_bias_arr[s.iloc[0]]),
        my=(TARGET_COL, "mean"),
        rmse=("res", lambda s: np.sqrt(np.mean(s**2))),
        imp_std=("imp_pace", "std"),
        imp_med=("imp_pace", "median"),
    ).query("n>=40").sort_values("rmse", ascending=False)
    print("=== TOP 25 WORST RMSE RIDERS (n>=40) ===")
    print(rg.head(25).round(3).to_string())
    print("\n=== ALL RIDERS WITH rmse > 6.5: TOTAL ROWS & MSE SHARE!! ===")
    bad_rids = set(rg[rg["rmse"] > 6.5].index.get_level_values(0))
    m_bad = tr["rider_id"].isin(bad_rids)
    tot_sse = float(np.sum(tr["res"]**2))
    bad_sse = float(np.sum(tr.loc[m_bad, "res"]**2))
    print(f"  {len(bad_rids)} riders ({m_bad.sum()}/{len(tr)} = {m_bad.mean():.1%} rows) cause {bad_sse/tot_sse:.1%} of TOTAL MSE!!")
    print(f"  RMSE on bad riders: {np.sqrt(bad_sse/m_bad.sum()):.3f} | RMSE on remaining {(~m_bad).sum()} rows: {np.sqrt((tot_sse-bad_sse)/(~m_bad).sum()):.3f}")

    # PLOT histogram of `imp_pace` AND `imp_add` for top 6 worst riders vs rider 74!
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    show_rids = [15, 16, 40, 41, 110, 148, 50, 74]
    for ax, rid in zip(axes.flat, show_rids):
        sr = tr[(tr["rider_id"] == rid) & (tr["travel_base"] > 5.0)]
        ax.hist(sr["imp_pace"], bins=30, range=(-2.0, 1.5), color="#d62728" if rid != 74 else "#1f77b4", edgecolor="white")
        ax.axvline(r_pace_arr[rid], color="black", ls="--", lw=1.2)
        ax.set_title(f"rider {rid} ({sr['partner'].iloc[0]}|{sr['vehicle'].iloc[0]}|{sr['rider_age'].iloc[0]}|{sr['rider_rating'].iloc[0]})\nn={len(sr)}, rmse={np.sqrt(np.mean(sr['res']**2)):.2f}, rp={r_pace_arr[rid]:+.2f}")
        ax.set_xlabel("log((y - prep) / travel_base)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_unmask_17_riders_bimodal.png", dpi=150)
    plt.close(fig)

    # Check EXACT correlation between `imp_pace` and `imp_add` vs EVERY POSSIBLE feature for rider 16, 40, 148, 50!
    print("\n=== WHAT SPLITS FAST MODE (imp_pace < -0.5) vs SLOW MODE (imp_pace > -0.2)?! ===")
    for rid in [16, 40, 41, 148, 50, 183]:
        sr = tr[(tr["rider_id"] == rid) & (tr["travel_base"] > 6.0)].copy()
        sr["slow_mode"] = (sr["imp_pace"] > -0.25).astype(int)
        # Check means of EVERY feature across slow_mode=0 vs 1!
        print(f"\n-- rider {rid} ({sr['partner'].iloc[0]}|{sr['vehicle'].iloc[0]}|age={sr['rider_age'].iloc[0]}|rat={sr['rider_rating'].iloc[0]}, fast={(sr['slow_mode']==0).sum()}, slow={(sr['slow_mode']==1).sum()}) --")
        # Check time sequence! (autocorrelation of slow_mode binary sequence!)
        sr_t = sr.sort_values("dt_ist")
        ac1 = sr_t["slow_mode"].autocorr(lag=1)
        ac_day = sr_t.groupby("date_str")["slow_mode"].mean()
        ac_day = ac_day[sr_t.groupby("date_str").size() >= 3]
        print(f"  lag-1 binary autocorr={ac1:+.3f} | daily slow_frac std={ac_day.std():.3f} (iid≈{np.sqrt(sr['slow_mode'].mean()*(1-sr['slow_mode'].mean())/4):.3f})")
        # Check correlation with EVERY feature
        fcols = ["hour_float", "day_idx_int", "dow", "is_weekend", "dist_clean_km", "items_count", "order_value",
                 "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos",
                 "travel_base", "prep_other", "city_day_vol_ratio", "city_dh_vol_ratio", "pq_prev_15m", "restaurant_rating", "drop_cnt"]
        cs = {c: round(float(sr["slow_mode"].corr(sr[c])), 3) for c in fcols if sr[c].std() > 1e-6}
        print("  top corrs w/ slow_mode:", {k: v for k, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:8]})
        print("  slow_mode by payment:", sr.groupby("payment")["slow_mode"].mean().round(2).to_dict())
        print("  slow_mode by cuisine:", sr.groupby("cuisine")["slow_mode"].mean().round(2).to_dict())
        # Check slow_mode by `cross` (using pred vs direct)!
        sr["cross"] = out["cross"].numpy()[sr.index]
        print("  slow_mode by cross:", sr.groupby(sr["cross"] > 0.5)["slow_mode"].mean().round(2).to_dict())
        # Check slow_mode by exact rest_id top 4
        if rid == 16:
            print("  rider 16 chronological slow_frac by week:")
            sr_t["wk"] = sr_t["day_idx_int"] // 7
            print("   ", sr_t.groupby("wk")["slow_mode"].agg(["size", "mean"]).round(2).to_dict()["mean"])


if __name__ == "__main__":
    main()
