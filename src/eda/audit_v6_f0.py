"""Fast Fold-0 autopsy of v6_true_rider (5.5627) vs v5_mse_noss (5.6121): diagnose P2_DMY, rider_xy, river tails, and remaining signals!"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v5 import NavapurPhysicsV5, _make_tensors as _mt5
from ..structural_v6 import NavapurPhysicsV6, _make_tensors as _mt6


def exact_ss_em(r_nd_tr, d_tr, d_va, n_drop, sig_eps2):
    df_d = pd.DataFrame({"d": d_tr, "r": r_nd_tr})
    g = df_d.groupby("d")["r"].agg(n="size", m="mean")
    n_arr = g["n"].to_numpy(np.float64)
    m_arr = g["m"].to_numpy(np.float64)
    pi, mu1, s0_2, s1_2 = 0.15, 8.0, 0.2**2, 1.5**2
    for _ in range(40):
        v0 = sig_eps2 / n_arr + s0_2
        v1 = sig_eps2 / n_arr + s1_2
        lp0 = np.log(1 - pi) - 0.5 * (m_arr**2 / v0 + np.log(v0))
        lp1 = np.log(pi) - 0.5 * ((m_arr - mu1)**2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
        post_v1 = 1.0 / (n_arr / sig_eps2 + 1.0 / s1_2)
        post_m1 = post_v1 * (n_arr * m_arr / sig_eps2 + mu1 / s1_2)
        post_v0 = 1.0 / (n_arr / sig_eps2 + 1.0 / s0_2)
        post_m0 = post_v0 * (n_arr * m_arr / sig_eps2)
        pi = float(np.clip(w1.mean(), 0.01, 0.99))
        mu1 = float(np.sum(w1 * post_m1) / np.sum(w1))
        s1_2 = float(np.clip(np.sum(w1 * ((post_m1 - mu1)**2 + post_v1)) / np.sum(w1), 0.1, 25.0))
        s0_2 = float(np.clip(np.sum((1 - w1) * (post_m0**2 + post_v0)) / np.sum(1 - w1), 0.005, 4.0))
    eb_delta = w1 * post_m1 + (1 - w1) * post_m0
    lut = np.full(n_drop, pi * mu1, dtype=np.float64)
    lut[g.index.to_numpy()] = eb_delta
    return lut[d_va], (pi, mu1, np.sqrt(s0_2), np.sqrt(s1_2)), eb_delta, g.index.to_numpy(), w1


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()

    b5 = _mt5(tr, veh_idx, cui_idx, part_idx)
    m5 = NavapurPhysicsV5(meta["n_rest"], meta["n_drop"], meta["n_rider"], meta["n_days"], len(QUEUE_COLS), use_spike_slab=False, use_hetero_var=False)
    m5.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v5_mse_noss.pt", weights_only=True))
    m5.eval()

    b6 = _mt6(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()

    with torch.no_grad():
        o5 = m5.forward_components(b5, soft_cross=False)
        p5 = o5["pred"].numpy()
        o6 = m6.forward_components(b6, soft_cross=False)
        p6 = o6["pred"].numpy()
        p6_nd = p6 - m6.drop_bias.numpy()[tr["drop_id"].to_numpy()]

    print(f"v5 Fold 0: {np.sqrt(np.mean((y[m_va]-p5[m_va])**2)):.4f} | P1={np.sqrt(np.mean((y[m_va&(tr['partner']=='P1_YMD')]-p5[m_va&(tr['partner']=='P1_YMD')])**2)):.4f} P2={np.sqrt(np.mean((y[m_va&(tr['partner']=='P2_DMY')]-p5[m_va&(tr['partner']=='P2_DMY')])**2)):.4f} P3={np.sqrt(np.mean((y[m_va&(tr['partner']=='P3_ISO')]-p5[m_va&(tr['partner']=='P3_ISO')])**2)):.4f}")
    print(f"v6 Fold 0: {np.sqrt(np.mean((y[m_va]-p6[m_va])**2)):.4f} | P1={np.sqrt(np.mean((y[m_va&(tr['partner']=='P1_YMD')]-p6[m_va&(tr['partner']=='P1_YMD')])**2)):.4f} P2={np.sqrt(np.mean((y[m_va&(tr['partner']=='P2_DMY')]-p6[m_va&(tr['partner']=='P2_DMY')])**2)):.4f} P3={np.sqrt(np.mean((y[m_va&(tr['partner']=='P3_ISO')]-p6[m_va&(tr['partner']=='P3_ISO')])**2)):.4f}")

    # 1. Closed-form Spike-and-Slab EM on v6 drop residuals!
    sig_eps2 = float(np.var(y[m_tr] - p6[m_tr]))
    d_va_ss, params, eb_delta, d_idx, w1 = exact_ss_em(
        y[m_tr] - p6_nd[m_tr], tr.loc[m_tr, "drop_id"].to_numpy(), tr.loc[m_va, "drop_id"].to_numpy(), meta["n_drop"], sig_eps2
    )
    p6_ss = p6_nd[m_va] + d_va_ss
    print(f"v6 + Exact SS-EM: {np.sqrt(np.mean((y[m_va]-p6_ss)**2)):.4f} | pi={params[0]:.3f}, mu1={params[1]:.2f}, sig0={params[2]:.3f}, sig1={params[3]:.2f}")

    # 2. Check v6 vs v5 BY true_rider_id on Fold 0 val! Find where P2 regressed!
    va = tr.loc[m_va].copy()
    va["r5"] = y[m_va] - p5[m_va]
    va["r6"] = y[m_va] - p6_ss
    va["p6"] = p6_ss
    va["se_diff"] = va["r6"]**2 - va["r5"]**2  # >0 means v6 WORSE!
    va["detour"] = o6["detour"].numpy()[m_va]
    va["cross"] = o6["cross"].numpy()[m_va]
    va["xy_w_mag"] = np.hypot(*m6.rider_xy_w.detach().numpy()[va["true_rider_id"].to_numpy()].T)
    va["xy_p_mag"] = np.hypot(*m6.rider_xy_p.detach().numpy()[va["true_rider_id"].to_numpy()].T)

    # Check partner x age_na breakdown!
    print("\n=== 1. v6 vs v5 MSE DIFF BY (partner, is_p2_missing_age) ===")
    print(va.groupby(["partner", "is_p2_missing_age"]).agg(
        n=("id", "size"),
        rmse5=("r5", lambda s: np.sqrt(np.mean(s**2))),
        rmse6=("r6", lambda s: np.sqrt(np.mean(s**2))),
        mean_diff_mse=("se_diff", "mean"),
    ).round(4).to_string())

    # Top 15 riders where v6 got WORSE (sum se_diff!)
    print("\n=== 2. TOP 15 true_rider_id WHERE v6 GOT WORSE THAN v5 (sum se_diff) ===")
    tr_map = tr.groupby("true_rider_id").agg(
        partner=("partner", "first"), veh=("vehicle", "first"), age=("rider_age", "first"),
        n_naive=("rider_id", "nunique"), r_min=("rider_rating", "min"), r_max=("rider_rating", "max"),
    )
    rs = va.groupby("true_rider_id").agg(
        n_va=("id", "size"),
        rmse5=("r5", lambda s: np.sqrt(np.mean(s**2))),
        rmse6=("r6", lambda s: np.sqrt(np.mean(s**2))),
        sum_d=("se_diff", "sum"),
        xy_w=("xy_w_mag", "first"), xy_p=("xy_p_mag", "first"),
    ).join(tr_map)
    print(rs.sort_values("sum_d", ascending=False).head(15).round(3).to_string())

    print("\n=== 3. TOP 12 WORST true_rider_id IN v6 (by MSE contribution = n_va * rmse6^2!) ===")
    rs["mse_pct"] = 100.0 * rs["n_va"] * (rs["rmse6"] ** 2) / float(np.sum(va["r6"] ** 2))
    print(rs.sort_values("mse_pct", ascending=False).head(15).round(3).to_string())

    print("\n=== 4. TOP 12 BIGGEST rider_xy MAGNITUDES IN v6 ===")
    xyw = m6.rider_xy_w.detach().numpy()
    xyp = m6.rider_xy_p.detach().numpy()
    xdf = tr_map.copy()
    xdf["wx"], xdf["wy"] = xyw[:, 0], xyw[:, 1]
    xdf["px"], xdf["py"] = xyp[:, 0], xyp[:, 1]
    xdf["mag"] = np.hypot(xyw[:, 0], xyw[:, 1]) + 5 * np.hypot(xyp[:, 0], xyp[:, 1])
    xdf["n_tr"] = tr.loc[m_tr].groupby("true_rider_id").size().reindex(xdf.index).fillna(0).astype(int)
    print(xdf.sort_values("mag", ascending=False).head(12).round(3).to_string())

    # 5. Check extreme river tails & worst 12 errors!
    print("\n=== 5. RIVER LATITUDE BAND RMSE & TOP 12 WORST ERRORS ===")
    va["ry_band"] = pd.cut(va["r_lat_c"], bins=[16.3, 16.445, 16.525, 16.605, 16.75])
    print(va.groupby("ry_band", observed=False).agg(n=("id", "size"), rmse6=("r6", lambda s: np.sqrt(np.mean(s**2))), mean_r=("r6", "mean"), max_abs=("r6", lambda s: np.max(np.abs(s)))).round(3).to_string())
    print("\n  Top 12 worst single-row errors in v6 Fold 0:")
    print(va.reindex(va["r6"].abs().sort_values(ascending=False).index).head(12)[["id","partner","date_str","hour_int","vehicle","dist_clean_km","detour","r_lat_c","r_lon_c","d_lat_c","d_lon_c","true_rider_id","delivery_minutes","p6","r6"]].round(3).to_string())

    # 6. Check global residuals & learned river/physics params!
    print("\n=== 6. LEARNED v6 KEY PARAMETERS ===")
    print("  r_c0/c1:", round(float(m6.r_c0), 3), round(float(m6.r_c1), 3))
    print("  r_amp:", np.round(m6.r_amp.detach().numpy(), 3).tolist(), "r_freq:", np.round(m6.r_freq.detach().numpy(), 3).tolist(), "r_phase:", np.round(m6.r_phase.detach().numpy(), 3).tolist())
    print("  by (km):", np.round(m6.by.detach().numpy(), 3).tolist(), "bx (km):", np.round(m6._river_x(m6.by).detach().numpy(), 3).tolist())
    print("  detour_scale:", round(float(torch.exp(m6.log_detour_scale)), 4), "bridge_toll:", np.round(m6.bridge_toll.detach().numpy(), 3).tolist(), "global_toll:", round(float(m6.global_toll), 3))
    print("  veh_pace:", dict(zip(VEH_LIST, np.round(torch.exp(m6.veh_log_pace).detach().numpy(), 3).tolist())))
    print("  veh_rain_elast:", dict(zip(VEH_LIST, np.round(m6.veh_rain_elast.detach().numpy(), 3).tolist())))
    print("  b_items:", round(float(m6.b_items), 3), "b_items_hi:", round(float(m6.b_items_hi), 3), "b_cod:", round(float(m6.b_cod), 3), "b_p2_miss:", round(float(m6.b_p2_miss), 3))
    print("  hub_eve_start/end:", round(float(m6.hub_eve_start), 2), round(float(m6.hub_eve_end), 2), "t_eve:", round(float(m6.t_eve), 2))
    print("  v6 residual corrs (top 10):")
    chk = ["dist_clean_km","items_count","order_value","restaurant_rating","rider_rating","rider_age","hour_float","dow","day_idx_int","city_day_vol_ratio","city_dh_vol_ratio","pq_prev_15m","rq_prev_15m","r_rad_km","d_rad_km","detour","rx_km","ry_km","dx_km","dy_km","delta_x_km","delta_y_km"]
    cs = {c: round(float(va["r6"].corr(va[c])), 4) for c in chk if va[c].notna().sum() > 0}
    print("   ", {k: v for k, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:10]})


if __name__ == "__main__":
    main()
