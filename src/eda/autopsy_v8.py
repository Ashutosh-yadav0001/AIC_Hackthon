"""Fold-0 autopsy on v8_clean (5.1066): inspect residual spy, exact bimodal censoring curve P(dt_next | y), river knots & worst errors!"""
import pickle
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v8 import NavapurPhysicsV8, _make_tensors, exact_ss_em_free_mu0


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0

    b_tr_all = _make_tensors(
        tr,
        tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy(),
        tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy(),
        tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy(),
    )
    b_te_all = _make_tensors(
        te,
        te["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy(),
        te["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy(),
        te["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy(),
    )
    b_full = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}
    prev_idx_full = np.concatenate([tr["cs_prev_idx"].to_numpy(np.int32), te["cs_prev_idx"].to_numpy(np.int32)])

    m = NavapurPhysicsV8(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), int(b_tr_all["disp_mat"].shape[1]))
    m.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v8_clean.pt", weights_only=True))
    m.eval()
    with torch.no_grad():
        pf = m.forward(b_full, soft_cross=False, prev_pred=None, self_pred=None).numpy()
        pp = torch.tensor(np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32))
        sp = torch.tensor(pf.astype(np.float32))
        o = m.forward_components(b_tr_all, soft_cross=False, prev_pred=pp[:len(tr)], self_pred=sp[:len(tr)])
        p_raw = o["pred"].numpy()
        db_np = m.drop_bias.numpy()
        p_nd = p_raw - db_np[tr["drop_id"].to_numpy()]

    sig_eps2 = float(np.var(y[m_tr] - p_raw[m_tr]))
    d_tr = tr.loc[m_tr, "drop_id"].to_numpy()
    d_va = tr.loc[m_va, "drop_id"].to_numpy()
    ss_tr, w1_tr, _ = exact_ss_em_free_mu0(y[m_tr] - p_nd[m_tr], d_tr, d_tr, meta["n_drop"], sig_eps2)
    ss_va, w1_va, par = exact_ss_em_free_mu0(y[m_tr] - p_nd[m_tr], d_tr, d_va, meta["n_drop"], sig_eps2)
    p_tr_ss = p_nd[m_tr] + ss_tr
    p_va_ss = p_nd[m_va] + ss_va
    res_tr = y[m_tr] - p_tr_ss
    res_va = y[m_va] - p_va_ss
    print(f"v8_clean Fold 0 SS-EM = {np.sqrt(np.mean(res_va**2)):.4f} | par={tuple(round(x,3) for x in par)}")

    # 1. Exact snapped river knots & latitude band RMSE!
    print("\n=== 1. SNAPPED 25-KNOT RIVER & LATITUDE BAND RMSE ===")
    ky, kx = m.ky.numpy(), m.knot_x.detach().numpy()
    print("  knots:", [(round(float(a), 1), round(float(b), 2)) for a, b in zip(ky, kx)])
    va = tr.loc[m_va].copy()
    va["res"] = res_va
    va["p8"] = p_va_ss
    va["cross"] = o["cross"].numpy()[m_va]
    va["detour"] = o["detour"].numpy()[m_va]
    va["travel"] = o["travel"].numpy()[m_va]
    va["prep"] = o["prep_rest"].numpy()[m_va]
    va["day_tot"] = o["day_tot"].numpy()[m_va]
    va["drop_w1"] = w1_va
    print(va.groupby(pd.cut(va["r_lat_c"], [16.3, 16.445, 16.525, 16.605, 16.75]), observed=False)["res"].agg(n="size", rmse=lambda s: np.sqrt(np.mean(s**2)), mean="mean", max_abs=lambda s: np.max(np.abs(s))).round(3).to_string())

    # 2. Check exact 48 half-hour residuals (did 14:30 vanish?)!
    hh_m = va.groupby("half_hour_int")["res"].mean()
    print(f"\n=== 2. HALF-HOUR MAX |MEAN RES| = {hh_m.abs().max():.3f} | h=14:00 (28)={hh_m.get(28,0):+.3f}, h=14:30 (29)={hh_m.get(29,0):+.3f}, h=8:00 (16)={hh_m.get(16,0):+.3f}, h=8:30 (17)={hh_m.get(17,0):+.3f} ===")

    # 3. Check EXACT remaining MSE fraction from bimodal riders & non-bimodal RMSE!!
    rs_tr = pd.DataFrame({"r": tr.loc[m_tr, "true_rider_id"].to_numpy(), "res": res_tr}).groupby("r")["res"].std()
    bim_rids = set(rs_tr[rs_tr > 6.8].index.tolist())
    m_bim = va["true_rider_id"].isin(bim_rids)
    print(f"\n=== 3. BIMODAL vs NORMAL RIDERS ON v8_clean (n_bim_rids={len(bim_rids)}) ===")
    print(f"  NORMAL riders ({(~m_bim).sum():5d} rows, {100*(~m_bim).mean():.1f}%): RMSE = {np.sqrt(np.mean(va.loc[~m_bim, 'res']**2)):.4f} | MSE share = {100*np.sum(va.loc[~m_bim,'res']**2)/np.sum(va['res']**2):.1f}%")
    print(f"  BIMODAL riders ({m_bim.sum():4d} rows, {100*m_bim.mean():.1f}%): RMSE = {np.sqrt(np.mean(va.loc[m_bim, 'res']**2)):.4f} | MSE share = {100*np.sum(va.loc[m_bim,'res']**2)/np.sum(va['res']**2):.1f}%")
    # Also check NORMAL riders broken down by partner!
    print("  Normal RMSE by partner:", {p: round(float(np.sqrt(np.mean(g**2))), 4) for p, g in va.loc[~m_bim].groupby("partner")["res"]})

    # 4. Print **top 12 worst errors on NORMAL riders** (pure structural bugs left!)
    print("\n=== 4. TOP 12 WORST ERRORS ON NON-BIMODAL RIDERS! ===")
    nb = va.loc[~m_bim].reindex(va.loc[~m_bim, "res"].abs().sort_values(ascending=False).index)
    print(nb.head(12)[["id","partner","date_str","hour_int","vehicle","dist_clean_km","detour","cross","r_lat_c","r_lon_c","d_lat_c","d_lon_c","true_rider_id","delivery_minutes","p8","res"]].round(3).to_string())

    # 5. Quick LightGBM residual spy on v8_clean!
    tr_df = tr.loc[m_tr].copy()
    tr_df["res"] = res_tr
    for k_df, m_df, w1_df in [(tr_df, m_tr, w1_tr), (va, m_va, w1_va)]:
        k_df["p8"] = o["pred"].numpy()[m_df]
        k_df["travel"] = o["travel"].numpy()[m_df]
        k_df["prep"] = o["prep_rest"].numpy()[m_df]
        k_df["day_tot"] = o["day_tot"].numpy()[m_df]
        k_df["q_tot"] = o["q_tot"].numpy()[m_df]
        k_df["detour"] = o["detour"].numpy()[m_df]
        k_df["cross"] = o["cross"].numpy()[m_df]
        k_df["sr_river"] = o["sr_river"].numpy()[m_df]
        k_df["sd_river"] = o["sd_river"].numpy()[m_df]
        k_df["disp_eff"] = o["disp_eff"].numpy()[m_df]
        k_df["drop_w1"] = w1_df
        k_df["r_std"] = k_df["true_rider_id"].map(rs_tr).fillna(4.5)
        k_df["prev_busy"] = pp[:len(tr)].numpy()[m_df] - k_df["cs_dt_prev"]
        k_df["next_gap"] = k_df["cs_dt_next"] - k_df["p8"]
        k_df["part_c"] = k_df["partner"].map({k: i for i, k in enumerate(PART_LIST)})
        k_df["veh_c"] = k_df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)})
        k_df["cui_c"] = k_df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)})
        k_df["cod_c"] = (k_df["payment"] == "cod").astype(int)
        k_df["bim_x_ng"] = (k_df["r_std"] - 4.5).clip(0, 12) * k_df["next_gap"].clip(-60, 120) / 30.0

    spy_cols = [
        "part_c","veh_c","cui_c","cod_c","items_count","order_value","restaurant_rating","rider_rating","rider_age",
        "dist_clean_km","detour","cross","sr_river","sd_river","rx_km","ry_km","dx_km","dy_km",
        "hour_float","half_hour_int","dow","is_weekend","day_idx_int","city_day_vol_ratio","city_dh_vol_ratio",
        "pq_prev_15m","pq_exp_q10","rq_prev_15m","rq_exp_q10","p8","travel","prep","day_tot","q_tot","disp_eff","drop_w1",
        "cs_dt_prev","cs_dt_next","cs_dh_pd","cs_dh_next","cs_ord_in_day","cs_cnt_240","cs_prev_cross",
        "rs_dt_prev","rs_dt_next","rs_dh_pd","rs_cnt_120","rs_cnt_480","prev_busy","next_gap","r_std","bim_x_ng",
        "is_p2_merged","is_pure_rider",
    ]
    dtr = lgb.Dataset(tr_df[spy_cols], label=tr_df["res"])
    dva = lgb.Dataset(va[spy_cols], label=va["res"], reference=dtr)
    gbm = lgb.train(
        {"objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 60, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "seed": 42, "n_jobs": 4},
        dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    sp = gbm.predict(va[spy_cols], num_iteration=gbm.best_iteration)
    print(f"\n=== 5. LGBM RESIDUAL SPY ON v8_clean ({np.sqrt(np.mean(res_va**2)):.4f}) -> {np.sqrt(np.mean((res_va - sp)**2)):.4f} (gain={np.sqrt(np.mean((res_va-sp)**2))-np.sqrt(np.mean(res_va**2)):+.4f}, it={gbm.best_iteration}) ===")
    imp = pd.Series(gbm.feature_importance("gain"), index=spy_cols).sort_values(ascending=False)
    for k, v in imp.head(15).items():
        print(f"    {k:18s}: {v:10.1f}")

    # 6. Check if `delivery_minutes` on **`NORMAL` riders** still has ANY `date_str × hour_int` or `rest_id` or `drop_id` bias!
    print("\n=== 6. CHECK `bimodal` RIDERS: `v8` `res` STD & `P(slow)` BY `cs_dt_next` & `cs_dh_pd` ===")
    for rid in sorted(list(bim_rids))[:4]:
        sub = tr_df[tr_df["true_rider_id"] == rid]
        b = pd.cut(sub["cs_dt_next"], [0, 25, 45, 70, 120, 5000])
        print(f"  rid={rid:3d} ({sub['partner'].iloc[0][:2]}|{sub['vehicle'].iloc[0][:4]}, n={len(sub):3d}, std={sub['res'].std():.2f}):", sub.groupby(b, observed=False)["res"].mean().round(2).to_dict())

    # 7. Check `P(cs_dt_next - y < 0)` vs `cs_dt_next` for `is_pure_rider == 1`!
    pp_ok = tr_df[(tr_df["is_pure_rider"] == 1) & (tr_df["cs_dh_next"] >= 0)].copy()
    pp_ok["gap"] = pp_ok["cs_dt_next"] - pp_ok[TARGET_COL]
    print("\n=== 7. EXACT `P(dt_next - y)` DISTRIBUTION FOR BAYESIAN CENSORING EM (PURE RIDERS!) ===")
    print("  mean/med/q10/q25/q75/q90 of (dt_next - y):", pp_ok["gap"].quantile([0.05,0.1,0.2,0.3,0.5,0.7,0.9]).round(1).to_dict())
    print("  by hour_blk q10/q50:", {str(k): g.quantile([0.1, 0.5]).round(1).tolist() for k, g in pp_ok.groupby(pd.cut(pp_ok["hour_int"], [-1, 10, 14, 17, 23]), observed=False)["gap"]})


if __name__ == "__main__":
    main()
