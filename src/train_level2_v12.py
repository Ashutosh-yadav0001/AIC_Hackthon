"""ZERO-ECHO, Travel-Variance-Weighted (`var_d`) Multi-Family Level-2 Stack for v12_physics!

Upgrades over train_level2_v9.py:
  1. Uses exact `var_i = a_r + b_r * travel_i^2` inverse-variance training sample weights
     (strictly in-fold using `rider_v5_id` + `base_trav` — NEVER passed as features!).
  2. Adds 100% UNSUPERVISED zero-echo features proven in the v11 residual autopsy:
     - `lp_1h`, `lp_1h_x_dist` (circadian dispatch preference, p=2e-140)
     - `lp_rz`, `lp_rz_x_expd` (pickup-zone preference, p=9.2e-12 on d<2km)
     - `d_home`, `exp_d_short`, `is_p1_slot_coll`, `is_p2_regime_mix`
     - `ch_rx`, `ch_ry`, `ch_hf` (P2m chain-mean home-zone — unmixes R122 south fast rider!)
     - `min_s_riv_approx` (unsupervised distance to fixed baseline river curve)
     - `ry_km_south` (`relu(-ry_km - 2)`), `is_rain_x_dist`
  3. Trains 4 diverse model families (5-seed LGBM, 2-seed CatBoost, 3-seed XGBoost, 3-seed PyTorch ResNet)
     with identical `folds_5_seed42.npy`!
"""
import argparse
import pickle
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import ARTIFACTS_DIR, N_FOLDS, SEED, SUBMISSIONS_DIR
from .level2_features import build_clean_l2_tables
from .structural_v8 import _INIT_KX, _INIT_KY
from .structural_v12 import compute_unsupervised_v12_feats, estimate_var_travel_infold
from .train_level2_v9 import CleanTabularResNet, _add_pure_geo_feats
from .utils import log_experiment, save_and_validate_submission, score_oof


def add_unsupervised_v12_l2_feats(X_tr: pd.DataFrame, X_te: pd.DataFrame, comp_tag: str):
    X_tr, X_te = _add_pure_geo_feats(X_tr, X_te)
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr_e, te_e, meta = pickle.load(f)
    lp1_tr, lp1_te, lprz_tr, lprz_te, dh_tr, dh_te, p2sp_tr, p2sp_te = compute_unsupervised_v12_feats(tr_e, te_e)
    full = pd.concat([
        tr_e[["chain_id", "hour_float"]],
        te_e[["chain_id", "hour_float"]],
    ], ignore_index=True)
    ch_hf = full.groupby("chain_id")["hour_float"].transform("mean").to_numpy(np.float32)
    n_tr = len(tr_e)

    for X, df_e, lp1, lprz, dh, p2s, chf in [
        (X_tr, tr_e, lp1_tr, lprz_tr, dh_tr, p2sp_tr, ch_hf[:n_tr]),
        (X_te, te_e, lp1_te, lprz_te, dh_te, p2sp_te, ch_hf[n_tr:]),
    ]:
        dist = X["dist_clean_km"].to_numpy(np.float32)
        expd = np.exp(-dist / 2.5).astype(np.float32)
        X["lp_1h"] = lp1.astype(np.float32)
        X["lp_1h_x_dist"] = (lp1 * dist).astype(np.float32)
        X["lp_rz"] = lprz.astype(np.float32)
        X["lp_rz_x_expd"] = (lprz * expd).astype(np.float32)
        X["d_home"] = dh.astype(np.float32)
        X["exp_d_short"] = expd
        X["is_p1_slot_coll"] = df_e["is_p1_slot_coll"].to_numpy(np.float32)
        X["is_p2_regime_mix"] = df_e["is_p2_regime_mix"].to_numpy(np.float32)
        X["ch_rx"] = p2s[:, 4].astype(np.float32)
        X["ch_ry"] = p2s[:, 5].astype(np.float32)
        X["ch_hf"] = chf.astype(np.float32)
        # Unsupervised fixed-curve river distance (zero target echo!)
        xr = np.interp(df_e["ry_km"].to_numpy(np.float32), _INIT_KY, _INIT_KX)
        xd = np.interp(df_e["dy_km"].to_numpy(np.float32), _INIT_KY, _INIT_KX)
        sr = df_e["rx_km"].to_numpy(np.float32) - xr
        sd = df_e["dx_km"].to_numpy(np.float32) - xd
        X["min_s_riv_init"] = np.minimum(np.abs(sr), np.abs(sd)).astype(np.float32)
        X["cross_init"] = (sr * sd < 0.0).astype(np.float32)
        X["is_fest_win"] = ((X["hour_float"] >= 16.9) & (X["hour_float"] <= 22.5)).astype(np.float32)
        X["fest_x_vol"] = X["is_fest_win"] * np.maximum(0.0, X["city_day_vol_ratio"] - 1.0)
        X["u_hh"] = np.clip((X["hour_float"] * 2.0 - X["half_hour_int"]) - 0.5, -0.5, 0.5).astype(np.float32)
    return X_tr, X_te, tr_e["rider_v5_id"].to_numpy(), int(meta["n_rider_v5"])


def _infold_var_d_w(rt, rid_tr, trav_tr, base_tr, n_rider, power=1.0):
    if power <= 0.0:
        return np.ones(len(rt), dtype=np.float32)
    var_tot, _, _, _ = estimate_var_travel_infold(rt, rid_tr, trav_tr, base_tr, n_rider=n_rider, prior_n=30.0)
    w = (1.0 / var_tot) ** power
    return (w / np.mean(w)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", default="v12_physics")
    ap.add_argument("--models", default="lgbm,catboost,xgb,resnet")
    ap.add_argument("--w-pow", type=float, default=1.0)
    ap.add_argument("--tag-suf", default="_v12")
    args = ap.parse_args()
    models = [s.strip() for s in args.models.split(",") if s.strip()]

    X_tr, X_te, cats_tr, cats_te, base_oof, base_te, y, folds, partner_tr, te_ids = build_clean_l2_tables(args.comp)
    X_tr, X_te, rid_all, n_rider = add_unsupervised_v12_l2_feats(X_tr, X_te, args.comp)
    with open(ARTIFACTS_DIR / f"comps_{args.comp}.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    # Used strictly INSIDE training fold for sample_weight only (NEVER passed as feature!)
    trav_oof = np.asarray(oof_c["travel"], dtype=np.float64)
    feat_cols = [c for c in X_tr.columns if c != "base_pred"]
    print(f"Base {args.comp} OOF RMSE = {np.sqrt(np.mean((y - base_oof)**2)):.5f} | ZERO-ECHO feats = {len(feat_cols)} | var_d w_pow={args.w_pow}")

    suf = args.tag_suf
    if "lgbm" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids)); imp_sum = np.zeros(len(feat_cols))
        lgb_seeds = (42, 1337, 2026, 777, 9999)
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_var_d_w(rt, rid_all[mt], trav_oof[mt], base_oof[mt], n_rider, power=args.w_pow)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            for sd in lgb_seeds:
                dtr = lgb.Dataset(X_tr.loc[mt, feat_cols], label=rt, weight=wt)
                dva = lgb.Dataset(X_tr.loc[mv, feat_cols], label=rv, reference=dtr)
                gbm = lgb.train(
                    {"objective": "regression", "metric": "rmse", "learning_rate": 0.02, "num_leaves": 31,
                     "max_depth": 6, "min_child_samples": 120, "feature_fraction": 0.62, "bagging_fraction": 0.80,
                     "bagging_freq": 1, "lambda_l1": 3.0, "lambda_l2": 35.0, "verbose": -1, "seed": sd + f * 17, "n_jobs": 10},
                    dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)],
                )
                vp += gbm.predict(X_tr.loc[mv, feat_cols], num_iteration=gbm.best_iteration) / len(lgb_seeds)
                tp += gbm.predict(X_te[feat_cols], num_iteration=gbm.best_iteration) / len(lgb_seeds)
                imp_sum += gbm.feature_importance("gain") / (len(lgb_seeds) * N_FOLDS)
            oof[mv] = base_oof[mv] + vp
            pred_te += (base_te + tp) / N_FOLDS
            print(f"  [lgbm{suf}] f{f}: {np.sqrt(np.mean((y[mv]-oof[mv])**2)):.5f} (base={np.sqrt(np.mean(rv**2)):.5f})")
        sc = score_oof(y, oof, partner_tr)
        print(f"[l2_lgbm{suf}] OOF={sc['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items() if k != "overall") + f" ({time.time()-t0:.1f}s)")
        print("  Top 12 clean gains:", dict(pd.Series(imp_sum, index=feat_cols).sort_values(ascending=False).head(12).round(0).items()))
        np.save(ARTIFACTS_DIR / f"oof_l2_lgbm{suf}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_l2_lgbm{suf}.npy", pred_te)
        log_experiment(f"l2_lgbm{suf}", sc, notes=f"ZERO-ECHO 5-seed LGBM residual on {args.comp}, var_d w_pow={args.w_pow}, {len(feat_cols)} feats")

    if "catboost" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids))
        cat_c = list(cats_tr.columns)
        num_cb = [c for c in feat_cols if c not in cat_c]
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_var_d_w(rt, rid_all[mt], trav_oof[mt], base_oof[mt], n_rider, power=args.w_pow)
            tr_df = pd.concat([X_tr.loc[mt, num_cb], cats_tr.loc[mt].astype(str)], axis=1)
            va_df = pd.concat([X_tr.loc[mv, num_cb], cats_tr.loc[mv].astype(str)], axis=1)
            te_df = pd.concat([X_te[num_cb], cats_te.astype(str)], axis=1)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            for sd in (42, 2026):
                cb = CatBoostRegressor(
                    iterations=2800, learning_rate=0.035, depth=6, l2_leaf_reg=20.0, border_count=128,
                    loss_function="RMSE", eval_metric="RMSE", random_seed=sd + f * 19,
                    thread_count=10, early_stopping_rounds=100, verbose=False,
                )
                cb.fit(Pool(tr_df, rt, cat_features=cat_c, weight=wt), eval_set=Pool(va_df, rv, cat_features=cat_c), use_best_model=True)
                vp += cb.predict(Pool(va_df, cat_features=cat_c)) / 2.0
                tp += cb.predict(Pool(te_df, cat_features=cat_c)) / 2.0
            oof[mv] = base_oof[mv] + vp
            pred_te += (base_te + tp) / N_FOLDS
            print(f"  [catboost{suf}] f{f}: {np.sqrt(np.mean((y[mv]-oof[mv])**2)):.5f} (base={np.sqrt(np.mean(rv**2)):.5f})")
        sc = score_oof(y, oof, partner_tr)
        print(f"[l2_catboost{suf}] OOF={sc['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items() if k != "overall") + f" ({time.time()-t0:.1f}s)")
        np.save(ARTIFACTS_DIR / f"oof_l2_catboost{suf}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_l2_catboost{suf}.npy", pred_te)
        log_experiment(f"l2_catboost{suf}", sc, notes=f"ZERO-ECHO 2-seed CatBoost residual on {args.comp}, var_d w_pow={args.w_pow}, {len(feat_cols)} feats")

    if "xgb" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids))
        xgb_seeds = (42, 2026, 777)
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_var_d_w(rt, rid_all[mt], trav_oof[mt], base_oof[mt], n_rider, power=args.w_pow)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            for sd in xgb_seeds:
                reg = xgb.XGBRegressor(
                    n_estimators=2500, learning_rate=0.02, max_depth=5, min_child_weight=80,
                    subsample=0.80, colsample_bytree=0.58, reg_alpha=2.0, reg_lambda=30.0,
                    tree_method="hist", eval_metric="rmse", early_stopping_rounds=100,
                    random_state=sd + f * 13, n_jobs=10,
                )
                reg.fit(X_tr.loc[mt, feat_cols], rt, sample_weight=wt, eval_set=[(X_tr.loc[mv, feat_cols], rv)], verbose=False)
                vp += reg.predict(X_tr.loc[mv, feat_cols]) / len(xgb_seeds)
                tp += reg.predict(X_te[feat_cols]) / len(xgb_seeds)
            oof[mv] = base_oof[mv] + vp
            pred_te += (base_te + tp) / N_FOLDS
            print(f"  [xgb{suf}] f{f}: {np.sqrt(np.mean((y[mv]-oof[mv])**2)):.5f} (base={np.sqrt(np.mean(rv**2)):.5f})")
        sc = score_oof(y, oof, partner_tr)
        print(f"[l2_xgb{suf}] OOF={sc['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items() if k != "overall") + f" ({time.time()-t0:.1f}s)")
        np.save(ARTIFACTS_DIR / f"oof_l2_xgb{suf}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_l2_xgb{suf}.npy", pred_te)
        log_experiment(f"l2_xgb{suf}", sc, notes=f"ZERO-ECHO 3-seed XGBoost hist residual on {args.comp}, var_d w_pow={args.w_pow}, {len(feat_cols)} feats")

    if "resnet" in models:
        torch.set_num_threads(8)
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids))
        Xn_all = X_tr[feat_cols].to_numpy(np.float32)
        Xn_te_raw = X_te[feat_cols].to_numpy(np.float32)
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt = (y[mt] - base_oof[mt]).astype(np.float32)
            rv = (y[mv] - base_oof[mv]).astype(np.float32)
            wt = _infold_var_d_w(rt, rid_all[mt], trav_oof[mt], base_oof[mt], n_rider, power=args.w_pow)
            xtr, xva, xte = Xn_all[mt].copy(), Xn_all[mv].copy(), Xn_te_raw.copy()
            med = np.nanmedian(xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
            xtr = np.where(np.isfinite(xtr), xtr, med); xva = np.where(np.isfinite(xva), xva, med); xte = np.where(np.isfinite(xte), xte, med)
            mu = xtr.mean(0); sd = np.where(xtr.std(0) < 1e-6, 1.0, xtr.std(0))
            xtr = np.clip((xtr - mu) / sd, -10.0, 10.0); xva = np.clip((xva - mu) / sd, -10.0, 10.0); xte = np.clip((xte - mu) / sd, -10.0, 10.0)
            t_xva, t_xte = torch.tensor(xva), torch.tensor(xte)
            vb = np.zeros(mv.sum()); tb = np.zeros(len(te_ids))
            for sd_i in (42, 1337, 2026):
                torch.manual_seed(sd_i + f * 101); np.random.seed(sd_i + f * 101)
                dl = DataLoader(TensorDataset(torch.tensor(xtr), torch.tensor(rt), torch.tensor(wt)), batch_size=512, shuffle=True)
                mdl = CleanTabularResNet(xtr.shape[1], hidden=192, n_blocks=3, dropout=0.30)
                opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=3e-2)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=2e-5)
                br, bvp, btp = 1e9, None, None
                for ep in range(18):
                    mdl.train()
                    for bx, by, bw in dl:
                        opt.zero_grad(); loss = (bw * (mdl(bx) - by) ** 2).mean(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
                    sch.step(); mdl.eval()
                    with torch.no_grad():
                        pv = mdl(t_xva).numpy()
                        rm = float(np.sqrt(np.mean((rv - pv) ** 2)))
                        if rm < br:
                            br, bvp, btp = rm, pv.copy(), mdl(t_xte).numpy().copy()
                vb += bvp / 3.0; tb += btp / 3.0
            oof[mv] = base_oof[mv] + vb
            pred_te += (base_te + tb) / N_FOLDS
            print(f"  [resnet{suf}] f{f}: {np.sqrt(np.mean((y[mv]-oof[mv])**2)):.5f} (base={np.sqrt(np.mean(rv**2)):.5f})")
        sc = score_oof(y, oof, partner_tr)
        print(f"[l2_resnet{suf}] OOF={sc['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items() if k != "overall") + f" ({time.time()-t0:.1f}s)")
        np.save(ARTIFACTS_DIR / f"oof_l2_resnet{suf}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_l2_resnet{suf}.npy", pred_te)
        log_experiment(f"l2_resnet{suf}", sc, notes=f"ZERO-ECHO 3-seed PyTorch Tabular ResNet residual on {args.comp}, var_d w_pow={args.w_pow}, {len(feat_cols)} feats")


if __name__ == "__main__":
    main()
