"""10-second Fold-0 autopsy on v7_spline_disp (5.3105)! Hunt for the NEXT -0.15 to -0.30 RMSE bomb!"""
import pickle
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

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
    p_va = p_nd[m_va] + ss_va
    res = y[m_va] - p_va
    print(f"v7_spline_disp Fold 0 SS-EM RMSE = {np.sqrt(np.mean(res**2)):.4f} | par={tuple(round(x,3) for x in par)}")

    va = tr.loc[m_va].copy()
    va["p7"] = p_va
    va["res"] = res
    va["detour"] = o["detour"].numpy()[m_va]
    va["cross"] = o["cross"].numpy()[m_va]
    va["travel"] = o["travel"].numpy()[m_va]
    va["prep"] = o["prep_rest"].numpy()[m_va]
    va["day_tot"] = o["day_tot"].numpy()[m_va]
    va["q_tot"] = o["q_tot"].numpy()[m_va]
    va["disp_eff"] = o["disp_eff"].numpy()[m_va]
    va["prev_pred"] = pp[:len(tr)].numpy()[m_va]
    va["drop_w1"] = w1_va
    va["prev_busy"] = va["prev_pred"] - va["rs_dt_prev"]
    va["next_gap"] = va["rs_dt_next"] - va["p7"]

    # 1. Check river spline knots & north/south tips!
    print("\n=== 1. LEARNED SPLINE RIVER & LATITUDE BAND RMSE ===")
    ky = m.ky.numpy()
    kx = m.knot_x.detach().numpy()
    print("  Spline knots (y_km -> x_km):", [(round(float(y_),1), round(float(x_),2)) for y_, x_ in zip(ky[::2], kx[::2])])
    va["ry_band"] = pd.cut(va["r_lat_c"], [16.3, 16.445, 16.525, 16.605, 16.75])
    print(va.groupby("ry_band", observed=False)["res"].agg(n="size", rmse=lambda s: np.sqrt(np.mean(s**2)), mean="mean", max_abs=lambda s: np.max(np.abs(s))).round(3).to_string())

    # 2. Check **LightGBM RESIDUAL SPY** on Fold 0 (5-fold internal or train on f!=0? Train quick shallow LGBM on f!=0 v7 residuals!)
    tr_df = tr.loc[m_tr].copy()
    ss_tr, w1_tr, _ = exact_ss_em_free_mu0(
        y[m_tr] - p_nd[m_tr], tr.loc[m_tr, "drop_id"].to_numpy(), tr.loc[m_tr, "drop_id"].to_numpy(), meta["n_drop"], sig_eps2
    )
    tr_df["res"] = y[m_tr] - (p_nd[m_tr] + ss_tr)
    for k_df, m_df, w1_df, pp_df in [(tr_df, m_tr, w1_tr, pp[:len(tr)].numpy()[m_tr]), (va, m_va, w1_va, pp[:len(tr)].numpy()[m_va])]:
        k_df["p7"] = o["pred"].numpy()[m_df]
        k_df["travel"] = o["travel"].numpy()[m_df]
        k_df["prep"] = o["prep_rest"].numpy()[m_df]
        k_df["day_tot"] = o["day_tot"].numpy()[m_df]
        k_df["q_tot"] = o["q_tot"].numpy()[m_df]
        k_df["detour"] = o["detour"].numpy()[m_df]
        k_df["cross"] = o["cross"].numpy()[m_df]
        k_df["sr_river"] = o["sr_river"].numpy()[m_df]
        k_df["sd_river"] = o["sd_river"].numpy()[m_df]
        k_df["disp_eff"] = o["disp_eff"].numpy()[m_df]
        k_df["prev_pred"] = pp_df
        k_df["drop_w1"] = w1_df
        k_df["prev_busy"] = pp_df - k_df["rs_dt_prev"]
        k_df["next_gap"] = k_df["rs_dt_next"] - k_df["p7"]
        k_df["part_c"] = k_df["partner"].map({k: i for i, k in enumerate(PART_LIST)})
        k_df["veh_c"] = k_df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)})
        k_df["cui_c"] = k_df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)})
        k_df["cod_c"] = (k_df["payment"] == "cod").astype(int)
        # Also compute deadhead × day_mult and deadhead × hour_mult!
        k_df["dh_x_rain"] = k_df["rs_dh_pd"].clip(0, 25) * np.exp(k_df["day_tot"])
        k_df["dh_div_dt"] = k_df["rs_dh_pd"].clip(0, 25) / (k_df["rs_dt_prev"].clip(1, 2000))
        k_df["next_dt_div_p"] = k_df["rs_dt_next"].clip(0, 2000) / (k_df["p7"] + 1.0)
        k_df["log_dt_prev"] = np.log1p(k_df["rs_dt_prev"].clip(0, 5000))
        k_df["log_dt_next"] = np.log1p(k_df["rs_dt_next"].clip(0, 5000))

    spy_cols = [
        "part_c","veh_c","cui_c","cod_c","items_count","order_value","restaurant_rating","rider_rating","rider_age",
        "dist_clean_km","detour","cross","sr_river","sd_river","rx_km","ry_km","dx_km","dy_km","r_rad_km","d_rad_km",
        "hour_float","dow","is_weekend","day_idx_int","city_day_vol_ratio","city_dh_vol_ratio",
        "pq_prev_15m","pq_prev_30m","pq_exp_q10","pq_next_15m","rq_prev_15m","rq_exp_q10","rq_next_15m",
        "p7","travel","prep","day_tot","q_tot","disp_eff","drop_w1",
        "rs_dt_prev","rs_dt_next","log_dt_prev","log_dt_next","rs_dh_pd","rs_dh_pp","rs_dh_next",
        "rs_ord_in_day","rs_is_first_day","rs_is_last_day","rs_same_prev_rest","rs_same_next_rest","rs_prev_cross",
        "rs_cnt_60","rs_cnt_120","rs_cnt_240","rs_cnt_480","rs_exp_30","rs_exp_180","prev_pred","prev_busy","next_gap",
        "dh_x_rain","dh_div_dt","next_dt_div_p","true_rider_prob","is_pure_rider",
    ]
    dtr = lgb.Dataset(tr_df[spy_cols], label=tr_df["res"])
    dva = lgb.Dataset(va[spy_cols], label=va["res"], reference=dtr)
    gbm = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 60, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "seed": 42, "n_jobs": 4},
        dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    sp = gbm.predict(va[spy_cols], num_iteration=gbm.best_iteration)
    print(f"\n=== 2. LIGHTGBM RESIDUAL SPY ON v7 ({np.sqrt(np.mean(res**2)):.4f}) ===")
    print(f"  SPY Fold 0 RMSE = {np.sqrt(np.mean((res - sp)**2)):.4f} (gain = {np.sqrt(np.mean((res - sp)**2)) - np.sqrt(np.mean(res**2)):+.4f}!, best_iter={gbm.best_iteration})")
    imp = pd.Series(gbm.feature_importance("gain"), index=spy_cols).sort_values(ascending=False)
    print("  TOP 22 RESIDUAL SPY FEATURES BY GAIN:")
    for k, v in imp.head(22).items():
        print(f"    {k:20s}: {v:10.1f}")

    # 3. Top 12 worst errors & partner × pure/merged breakdown!
    print("\n=== 3. BREAKDOWN BY (partner, is_pure_rider) & WORST ERRORS ===")
    print(va.groupby(["partner", "is_pure_rider"])["res"].agg(n="size", rmse=lambda s: np.sqrt(np.mean(s**2)), mean="mean").round(4).to_string())
    print("  Top 10 worst riders (MSE %):")
    rs = va.groupby("true_rider_id").agg(n=("id","size"), rmse=("res", lambda s: np.sqrt(np.mean(s**2))), p=("partner","first"), v=("vehicle","first"), a=("rider_age","first"))
    rs["mse_pct"] = 100.0 * rs["n"] * rs["rmse"]**2 / float(np.sum(va["res"]**2))
    print(rs.sort_values("mse_pct", ascending=False).head(12).round(3).to_string())

    # 4. Check remaining `rs_dt_prev`, `rs_dt_next`, `prev_busy`, `next_gap` binned residuals!
    print("\n=== 4. REMAINING `rs_dt_prev` / `prev_busy` / `next_gap` NONLINEARITY ON v7! ===")
    va_p = va[va["is_pure_rider"] == 1]
    print("  Pure riders by rs_dt_prev:")
    print(va_p.groupby(pd.cut(va_p["rs_dt_prev"], [-1, 5, 10, 20, 35, 60, 120, 240, 600, 1500, 6000]), observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())
    print("  Pure riders by prev_busy (prev_pred - rs_dt_prev):")
    print(va_p.groupby(pd.cut(va_p["prev_busy"], [-5000, -100, -20, 0, 10, 20, 35, 100]), observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())
    print("  Pure riders by next_gap (rs_dt_next - p7):")
    print(va_p.groupby(pd.cut(va_p["next_gap"], [-200, -20, -10, 0, 10, 25, 60, 150, 6000]), observed=False)["res"].agg(["size", "mean", "std"]).round(2).to_string())

    # 5. Check residual correlation with `p7` / `rest_rating` / `order_value` / `is_rain`!
    print("\n=== 5. TOP 10 UNIVARIATE RESIDUAL CORRS ===")
    cs = {c: round(float(va["res"].corr(va[c])), 4) for c in ["dist_clean_km","items_count","order_value","restaurant_rating","rider_rating","hour_float","dow","city_day_vol_ratio","city_dh_vol_ratio","rs_dt_prev","rs_dt_next","rs_dh_pd","rs_dh_next","prev_busy","next_gap","travel","prep","day_tot","q_tot","drop_w1","detour"] if c in va.columns}
    print(" ", {k: v for k, v in sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:12]})


if __name__ == "__main__":
    main()
