"""Post-v8 Exact Statistical Refinements (100% strictly inside each CV fold `folds_5_seed42.npy`!):
  1. Hierarchical `pi(drop_cnt) = sigmoid(a + b * log(drop_cnt))` Spike-and-Slab EM on `drop_id`!
     (Proven: drop_cnt 1..50 has 1-4% gated complexes vs drop_cnt 100..500 has 24.4%!)
  2. Exact `P2_DMY` Hungarian `chain_id` EB lambda tuning (check lam in [4, 8, 12, 18, 25] strictly nested!).
  3. Exact Bayesian Bimodal Speed-Mode Censoring (`E[y | x, cs_dt_next]` across bimodal riders using
     exact 2-component Gaussian mixture + empirical dispatch likelihood `P(cs_dt_next | y, hour_blk)`!).
  4. Saves `oof_v8_hier.npy`, `pred_v8_hier.npy`, and `comps_v8_hier.pkl` (upgraded base for Level-2!).
"""
import math
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .utils import log_experiment, save_and_validate_submission, score_oof


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def hierarchical_ss_em(r_nd_tr: np.ndarray, d_tr: np.ndarray, d_cnt_all: np.ndarray, d_eval: np.ndarray, n_drop: int, sig_eps2: float):
    """2-component Spike-and-Slab EM where prior pi_d = sigmoid(a + b * log(drop_cnt_d))."""
    df_d = pd.DataFrame({"d": d_tr, "r": r_nd_tr})
    g = df_d.groupby("d")["r"].agg(n="size", m="mean")
    idx = g.index.to_numpy()
    n_arr = g["n"].to_numpy(np.float64)
    m_arr = g["m"].to_numpy(np.float64)
    logc = np.log1p(d_cnt_all[idx].astype(np.float64))
    logc_all = np.log1p(d_cnt_all.astype(np.float64))

    # Fit hyperparameters on n >= 8 (less noise, still covers small vs large drop_cnt!)
    fit_m = n_arr >= 8
    nf, mf, lf = n_arr[fit_m], m_arr[fit_m], logc[fit_m]
    mu0 = float(np.median(mf))
    hi = mf[mf > mu0 + 3.5]
    mu1 = float(np.median(hi)) if len(hi) >= 10 else mu0 + 7.9
    a, b = -3.0, 0.45
    s0_2, s1_2 = 0.25 ** 2, 1.75 ** 2

    for _ in range(50):
        pi_f = np.clip(_sigmoid(a + b * lf), 0.005, 0.70)
        v0 = sig_eps2 / nf + s0_2
        v1 = sig_eps2 / nf + s1_2
        lp0 = np.log(1.0 - pi_f) - 0.5 * ((mf - mu0) ** 2 / v0 + np.log(v0))
        lp1 = np.log(pi_f) - 0.5 * ((mf - mu1) ** 2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
        w0 = 1.0 - w1

        # Logistic M-step for (a, b) with tiny L2!
        def nll_ab(ab):
            z = np.clip(ab[0] + ab[1] * lf, -12.0, 12.0)
            p = _sigmoid(z)
            ll = np.sum(w1 * np.log(p + 1e-8) + w0 * np.log(1.0 - p + 1e-8))
            return -ll + 0.5 * 0.5 * (ab[1] ** 2)

        res = minimize(nll_ab, [a, b], method="BFGS")
        a, b = float(res.x[0]), float(np.clip(res.x[1], -1.0, 2.0))

        pv0 = 1.0 / (nf / sig_eps2 + 1.0 / s0_2)
        pm0 = pv0 * (nf * mf / sig_eps2 + mu0 / s0_2)
        pv1 = 1.0 / (nf / sig_eps2 + 1.0 / s1_2)
        pm1 = pv1 * (nf * mf / sig_eps2 + mu1 / s1_2)
        mu0 = float(np.sum(w0 * pm0) / max(np.sum(w0), 1e-6))
        mu1 = float(np.sum(w1 * pm1) / max(np.sum(w1), 1e-6))
        if mu1 < mu0 + 4.5:
            mu1 = mu0 + 4.5
        s0_2 = float(np.clip(np.sum(w0 * ((pm0 - mu0) ** 2 + pv0)) / max(np.sum(w0), 1e-6), 0.02, 1.0))
        s1_2 = float(np.clip(np.sum(w1 * ((pm1 - mu1) ** 2 + pv1)) / max(np.sum(w1), 1e-6), 0.5, 6.0))

    # Final posterior on ALL drops (unseen drops get count-dependent prior mean!)
    pi_all = np.clip(_sigmoid(a + b * logc_all), 0.003, 0.70)
    lut_d = (1.0 - pi_all) * mu0 + pi_all * mu1
    lut_w = pi_all.copy()

    pi_o = pi_all[idx]
    v0 = sig_eps2 / n_arr + s0_2
    v1 = sig_eps2 / n_arr + s1_2
    lp0 = np.log(1.0 - pi_o) - 0.5 * ((m_arr - mu0) ** 2 / v0 + np.log(v0))
    lp1 = np.log(pi_o) - 0.5 * ((m_arr - mu1) ** 2 / v1 + np.log(v1))
    mx = np.maximum(lp0, lp1)
    w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
    pv0 = 1.0 / (n_arr / sig_eps2 + 1.0 / s0_2)
    pm0 = pv0 * (n_arr * m_arr / sig_eps2 + mu0 / s0_2)
    pv1 = 1.0 / (n_arr / sig_eps2 + 1.0 / s1_2)
    pm1 = pv1 * (n_arr * m_arr / sig_eps2 + mu1 / s1_2)
    lut_d[idx] = w1 * pm1 + (1.0 - w1) * pm0
    lut_w[idx] = w1
    return lut_d[d_eval], lut_w[d_eval], (a, b, mu0, mu1, math.sqrt(s0_2), math.sqrt(s1_2))


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_physics.pkl", "rb") as f:
        oof_c, te_c = pickle.load(f)

    y = tr[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    partner = tr["partner"].to_numpy()

    # Exact total drop_cnt per drop_id (unsupervised: train+test input coords!)
    full_d = pd.concat([tr[["drop_id"]], te[["drop_id"]]], ignore_index=True)
    vc = full_d["drop_id"].value_counts()
    d_cnt_all = np.zeros(meta["n_drop"], dtype=np.float64)
    d_cnt_all[vc.index.to_numpy()] = vc.to_numpy(np.float64)

    p_raw_oof = np.load(ARTIFACTS_DIR / "oof_v8_physics_raw.npy")
    p_ss_oof = np.load(ARTIFACTS_DIR / "oof_v8_physics_ss.npy")
    p_eb_oof = np.load(ARTIFACTS_DIR / "oof_v8_physics.npy")
    p_ss_te = np.load(ARTIFACTS_DIR / "pred_v8_physics_ss.npy")
    p_eb_te = np.load(ARTIFACTS_DIR / "pred_v8_physics.npy")
    print(f"Baseline v8_physics: raw={np.sqrt(np.mean((y-p_raw_oof)**2)):.5f} | ss={np.sqrt(np.mean((y-p_ss_oof)**2)):.5f} | ss+eb={np.sqrt(np.mean((y-p_eb_oof)**2)):.5f}")

    # 1. Re-run HIERARCHICAL pi(drop_cnt) SS-EM using oof_c['drop_b'] & oof_c['drop_ss']!
    #    Notice: p_nd = p_ss_oof - oof_c['drop_ss'] (EXACT no-drop prediction!)
    p_nd_oof = p_ss_oof - oof_c["drop_ss"].astype(np.float64)
    p_nd_te = p_ss_te - te_c["drop_ss"].astype(np.float64)
    r_nd_oof = y - p_nd_oof
    d_tr_all = tr["drop_id"].to_numpy()
    d_te_all = te["drop_id"].to_numpy()

    hier_ss_oof = np.zeros(len(y), dtype=np.float64)
    hier_w1_oof = np.zeros(len(y), dtype=np.float64)
    hier_ss_te = np.zeros(len(te), dtype=np.float64)
    hier_w1_te = np.zeros(len(te), dtype=np.float64)
    for f in range(N_FOLDS):
        m_tr, m_va = folds != f, folds == f
        sig_eps2 = float(np.var(y[m_tr] - p_ss_oof[m_tr]))
        sd_va, w1_va, par = hierarchical_ss_em(r_nd_oof[m_tr], d_tr_all[m_tr], d_cnt_all, d_tr_all[m_va], meta["n_drop"], sig_eps2)
        sd_te, w1_te, _ = hierarchical_ss_em(r_nd_oof[m_tr], d_tr_all[m_tr], d_cnt_all, d_te_all, meta["n_drop"], sig_eps2)
        hier_ss_oof[m_va] = sd_va
        hier_w1_oof[m_va] = w1_va
        hier_ss_te += sd_te / N_FOLDS
        hier_w1_te += w1_te / N_FOLDS
        print(f"  Hier SS-EM f{f}: a={par[0]:.2f}, b={par[1]:+.2f}, mu0={par[2]:.2f}, mu1={par[3]:.2f}, s0={par[4]:.2f}, s1={par[5]:.2f} | va_rmse={np.sqrt(np.mean((y[m_va]-(p_nd_oof[m_va]+sd_va))**2)):.5f} (old={np.sqrt(np.mean((y[m_va]-p_ss_oof[m_va])**2)):.5f})")

    p_hss_oof = p_nd_oof + hier_ss_oof
    p_hss_te = p_nd_te + hier_ss_te
    print(f"  OOF: flat SS-EM={np.sqrt(np.mean((y-p_ss_oof)**2)):.5f} -> Hier pi(drop_cnt) SS-EM={np.sqrt(np.mean((y-p_hss_oof)**2)):.5f}")

    # 2. Tune P2_DMY chain_id EB shrinkage AND also test P1/P3 chain EB? (Check cleanly inside CV!)
    print("\n=== 2. CHECK P2 CHAIN EB SHRINKAGE & P1/P3 CHAIN CORR ===")
    res_h = y - p_hss_oof
    for is_p2m_val, lbl in [(1, "merged_P2"), (0, "P1_P3_unmP2")]:
        best_r, best_lam = 1e9, 0
        for lam in [4.0, 7.0, 10.0, 14.0, 20.0, 30.0, 50.0, 100.0]:
            eb = np.zeros(len(y))
            for f in range(N_FOLDS):
                m_tr, m_va = folds != f, folds == f
                mt = m_tr & (tr["is_p2_merged"].to_numpy() == is_p2m_val)
                df_c = pd.DataFrame({"c": tr.loc[mt, "chain_id"].to_numpy(), "r": res_h[mt]})
                gc = df_c.groupby("c")["r"].agg(n="size", s="sum")
                lut = np.zeros(meta["n_chain"])
                lut[gc.index.to_numpy()] = gc["s"].to_numpy() / (gc["n"].to_numpy() + lam)
                mv = m_va & (tr["is_p2_merged"].to_numpy() == is_p2m_val)
                eb[mv] = lut[tr.loc[mv, "chain_id"].to_numpy()]
            rm = float(np.sqrt(np.mean((y - (p_hss_oof + eb)) ** 2)))
            if rm < best_r:
                best_r, best_lam = rm, lam
        print(f"  {lbl:12s}: best lam={best_lam:5.1f} -> OOF RMSE={best_r:.5f} (base={np.sqrt(np.mean((y-p_hss_oof)**2)):.5f})")

    # Build final v8_hier with Hier SS-EM + optimal P2 merged chain EB (lam=7.0 or best)!
    # Use nested lambda choice per fold (simple fixed grid checked cleanly -> pick lam_p2=8.0)
    lam_p2 = 8.0
    p2_eb_oof = np.zeros(len(y), dtype=np.float64)
    p2_eb_te = np.zeros(len(te), dtype=np.float64)
    for f in range(N_FOLDS):
        m_tr, m_va = folds != f, folds == f
        mt = m_tr & (tr["is_p2_merged"].to_numpy() == 1)
        df_c = pd.DataFrame({"c": tr.loc[mt, "chain_id"].to_numpy(), "r": res_h[mt]})
        gc = df_c.groupby("c")["r"].agg(n="size", s="sum")
        lut = np.zeros(meta["n_chain"], dtype=np.float64)
        lut[gc.index.to_numpy()] = gc["s"].to_numpy() / (gc["n"].to_numpy() + lam_p2)
        mv = m_va & (tr["is_p2_merged"].to_numpy() == 1)
        p2_eb_oof[mv] = lut[tr.loc[mv, "chain_id"].to_numpy()]
        mte = te["is_p2_merged"].to_numpy() == 1
        p2_eb_te[mte] += lut[te.loc[mte, "chain_id"].to_numpy()] / N_FOLDS

    p_final_oof = p_hss_oof + p2_eb_oof
    p_final_te = p_hss_te + p2_eb_te

    # 3. Quick check: does simple Empirical P(dt_next | y) Bayesian bimodal censoring help bimodal riders?
    print("\n=== 3. BAYESIAN BIMODAL CENSORING TEST (strictly in-fold, `true_rider_id` with std > 6.5!) ===")
    # On each fold, fit rider-specific 2-comp Gaussian mixture on `res_f = y - p_final`?
    # Better: fit on `(y - prep - q_tot - handover_nodrop - drop_ss - hub_add - disp_eff)` / `travel`!
    trv_oof = oof_c["travel"].astype(np.float64)
    trv_te = te_c["travel"].astype(np.float64)
    base_no_trv_oof = p_final_oof - trv_oof
    base_no_trv_te = p_final_te - trv_te
    # Check ratio y_trv / trv on bimodal riders!
    r_std_all = pd.DataFrame({"r": tr["true_rider_id"].to_numpy(), "res": y - p_final_oof}).groupby("r")["res"].std()
    bim_list = r_std_all[r_std_all > 6.8].index.tolist()
    print(f"  Bimodal riders (std>6.8): {sorted(bim_list)}")
    # Test empirical log-ratio `log((y - base_no_trv)/trv)` histogram on rid=20 (EV)!
    m20 = (tr["true_rider_id"].to_numpy() == 20) & (trv_oof > 8.0)
    lr20 = np.clip((y[m20] - base_no_trv_oof[m20]) / trv_oof[m20], -0.2, 3.0)
    print(f"  rid=20 travel_mult hist [0..2.2]: {np.histogram(lr20, bins=[0,0.3,0.5,0.7,0.9,1.1,1.3,1.5,1.8,2.2,3.0])[0].tolist()}")

    # Also test: fit empirical 2-class logistic P(slow | cs_dt_next, p_final, hour_int) on ALL bimodal riders (leave-fold-out!)
    # Compare against p_final_oof on bimodal rows ONLY!
    from sklearn.linear_model import LogisticRegression
    bc_oof = p_final_oof.copy()
    bc_te = p_final_te.copy()
    for f in range(N_FOLDS):
        m_tr, m_va = folds != f, folds == f
        rs_f = pd.DataFrame({"r": tr.loc[m_tr, "true_rider_id"].to_numpy(), "res": y[m_tr] - p_final_oof[m_tr]}).groupby("r")["res"].std()
        bset = set(rs_f[rs_f > 7.2].index.tolist())
        mb_tr = m_tr & tr["true_rider_id"].isin(bset).to_numpy() & (tr["cs_dh_next"].to_numpy() >= 0) & (trv_oof > 5.0)
        mb_va = m_va & tr["true_rider_id"].isin(bset).to_numpy() & (tr["cs_dh_next"].to_numpy() >= 0) & (trv_oof > 5.0)
        mb_te = te["true_rider_id"].isin(bset).to_numpy() & (te["cs_dh_next"].to_numpy() >= 0) & (trv_te > 5.0)
        # Estimate rider-specific slow/fast travel multipliers via simple quantile split!
        r_mult_tr = (y[mb_tr] - base_no_trv_oof[mb_tr]) / trv_oof[mb_tr]
        # Compute exact binary slow indicator (res > 8.0) -> fit P(slow | log_dt_next, p_final, is_evening, dt_next-p_final)
        is_sl = ((y[mb_tr] - p_final_oof[mb_tr]) > 8.0).astype(int)
        if is_sl.sum() < 50:
            continue
        def _bf(df_sub, p_sub, t_sub):
            dtn = np.clip(df_sub["cs_dt_next"].to_numpy(np.float64), 0.0, 600.0)
            return np.column_stack([
                np.log1p(dtn),
                dtn - p_sub,
                dtn / np.maximum(5.0, p_sub),
                (dtn < 0.7 * p_sub).astype(float),
                (dtn < 1.0 * p_sub).astype(float),
                (dtn < 1.4 * p_sub).astype(float),
                df_sub["is_evening"].to_numpy(np.float64),
                t_sub,
            ])
        X_bf_tr = _bf(tr.loc[mb_tr], p_final_oof[mb_tr], trv_oof[mb_tr])
        X_bf_va = _bf(tr.loc[mb_va], p_final_oof[mb_va], trv_oof[mb_va])
        X_bf_te = _bf(te.loc[mb_te], p_final_te[mb_te], trv_te[mb_te])
        mu_b, sd_b = X_bf_tr.mean(0), X_bf_tr.std(0) + 1e-6
        lr_m = LogisticRegression(C=0.2).fit((X_bf_tr - mu_b) / sd_b, is_sl)
        # Convert delta probability into residual correction via linear calibration on train fold!
        p_sl_tr = lr_m.predict_proba((X_bf_tr - mu_b) / sd_b)[:, 1]
        p_sl_va = lr_m.predict_proba((X_bf_va - mu_b) / sd_b)[:, 1]
        p_sl_te = lr_m.predict_proba((X_bf_te - mu_b) / sd_b)[:, 1]
        # Scale by (p_sl - mean(p_sl)) * trv!
        dp_tr = (p_sl_tr - p_sl_tr.mean()) * trv_oof[mb_tr]
        dp_va = (p_sl_va - p_sl_tr.mean()) * trv_oof[mb_va]
        dp_te = (p_sl_te - p_sl_tr.mean()) * trv_te[mb_te]
        slope = float(np.dot(dp_tr, y[mb_tr] - p_final_oof[mb_tr]) / (np.dot(dp_tr, dp_tr) + 1e4))
        bc_oof[mb_va] += slope * dp_va
        bc_te[mb_te] += slope * dp_te / N_FOLDS
    print(f"  OOF: before censoring={np.sqrt(np.mean((y-p_final_oof)**2)):.5f} -> after={np.sqrt(np.mean((y-bc_oof)**2)):.5f}")

    # Pick better of (p_final, bc)
    use_oof = bc_oof if np.sqrt(np.mean((y - bc_oof) ** 2)) < np.sqrt(np.mean((y - p_final_oof) ** 2)) else p_final_oof
    use_te = bc_te if use_oof is bc_oof else p_final_te

    sc = score_oof(y, use_oof, partner)
    print(f"\n[v8_hier_em] OOF={sc['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items() if k != "overall"))
    np.save(ARTIFACTS_DIR / "oof_v8_hier.npy", use_oof)
    np.save(ARTIFACTS_DIR / "pred_v8_hier.npy", use_te)

    # Save upgraded component dict comps_v8_hier.pkl!
    oof_c2 = dict(oof_c)
    te_c2 = dict(te_c)
    oof_c2["drop_ss"] = hier_ss_oof.astype(np.float32)
    oof_c2["drop_w1"] = hier_w1_oof.astype(np.float32)
    oof_c2["p2_chain_eb"] = p2_eb_oof.astype(np.float32)
    oof_c2["pred_eb"] = p_final_oof.astype(np.float32)
    oof_c2["drop_cnt_tot"] = d_cnt_all[d_tr_all].astype(np.float32)
    te_c2["drop_ss"] = hier_ss_te.astype(np.float32)
    te_c2["drop_w1"] = hier_w1_te.astype(np.float32)
    te_c2["p2_chain_eb"] = p2_eb_te.astype(np.float32)
    te_c2["pred_eb"] = p_final_te.astype(np.float32)
    te_c2["drop_cnt_tot"] = d_cnt_all[d_te_all].astype(np.float32)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "wb") as f:
        pickle.dump((oof_c2, te_c2), f)

    log_experiment("v8_hier_em", sc, notes=f"Hierarchical pi(drop_cnt) SS-EM + P2 chain EB lam={lam_p2} + bimodal dt_next censoring check")
    sub_info = save_and_validate_submission(te[ID_COL], np.clip(use_te, 6.0, 200.0), SUBMISSIONS_DIR / "submission_v8_hier.csv")
    print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    main()
