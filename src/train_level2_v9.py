"""ZERO-ECHO, Heteroscedastic-Aware Multi-Family Level-2 Stack on v9_physics!

Trains 4 genuinely diverse model families on identical `folds_5_seed42.npy`:
  1. `l2_lgbm_v9`     — 3-seed leaf-wise LightGBM residual (supports --ablate-w to test 1/sigma^2 weights!)
  2. `l2_catboost_v9` — 2-seed symmetric oblivious-tree CatBoost residual (low-card cats only!)
  3. `l2_xgb_v9`      — 2-seed depth-wise XGBoost hist residual
  4. `l2_resnet_v9`   — 3-seed PyTorch Tabular ResNet residual (no entity IDs!)
STRICTLY ZERO-ECHO: zero eb_*, zero IDs, zero counts/ages/ratings, zero ph_* vectors!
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import ARTIFACTS_DIR, N_FOLDS, SEED, SUBMISSIONS_DIR
from .level2_features import build_clean_l2_tables
from .utils import log_experiment, save_and_validate_submission, score_oof


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout * 0.5),
        )

    def forward(self, x):
        return x + self.net(x)


class CleanTabularResNet(nn.Module):
    def __init__(self, n_num: int, hidden: int = 192, n_blocks: int = 3, dropout: float = 0.30):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(n_num, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def _infold_hetero_w(rt: np.ndarray, rid_tr: np.ndarray, base_tr: np.ndarray, power: float = 1.0) -> np.ndarray:
    if power <= 0.0:
        return np.ones(len(rt), dtype=np.float32)
    df_r = pd.DataFrame({"r": rid_tr, "s2": rt ** 2})
    g = df_r.groupby("r")["s2"].agg(n="size", s="sum")
    glob = float(np.mean(rt ** 2))
    s2_lut = (g["s"] + 30.0 * glob) / (g["n"] + 30.0)
    var_r = pd.Series(rid_tr).map(s2_lut).to_numpy(np.float64)
    var_tot = np.clip(0.65 * var_r + 0.35 * ((0.105 * np.maximum(base_tr, 15.0)) ** 2), 9.0, 260.0)
    w = (1.0 / var_tot) ** power
    return (w / np.mean(w)).astype(np.float32)


def _add_pure_geo_feats(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    for X in (X_tr, X_te):
        X["l1_dist"] = np.abs(X["delta_x_km"]) + np.abs(X["delta_y_km"])
        X["l1_minus_l2"] = X["l1_dist"] - X["dist_clean_km"]
        X["is_am_blk"] = (X["hour_float"] < 11.5).astype(np.float32)
        X["bank_cross_approx"] = ((X["rx_km"] > 0.0) != (X["dx_km"] > 0.0)).astype(np.float32)
        X["log_dt_prev_x_rain"] = X["log_cs_dt_prev"] * np.maximum(0.0, X["city_day_vol_ratio"] - 1.0)
        X["dist_x_rain"] = X["dist_clean_km"] * np.maximum(0.0, X["city_day_vol_ratio"] - 1.0)
    return X_tr, X_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", default="v9_physics")
    ap.add_argument("--models", default="lgbm,catboost,xgb,resnet")
    ap.add_argument("--w-pow", type=float, default=0.75)
    ap.add_argument("--tag-suf", default="_v9")
    ap.add_argument("--ablate-w", action="store_true")
    args = ap.parse_args()
    models = [s.strip() for s in args.models.split(",") if s.strip()]

    X_tr, X_te, cats_tr, cats_te, base_oof, base_te, y, folds, partner_tr, te_ids = build_clean_l2_tables(args.comp)
    X_tr, X_te = _add_pure_geo_feats(X_tr, X_te)
    feat_cols = [c for c in X_tr.columns if c != "base_pred"]

    # Load rider_v5_id ONLY for computing strictly in-fold training sample_weight (NEVER passed as a feature!!)
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr_e, _, _ = pickle.load(f)
    rid_all = tr_e["rider_v5_id"].to_numpy()
    print(f"Base {args.comp} OOF RMSE = {np.sqrt(np.mean((y - base_oof)**2)):.5f} | ZERO-ECHO feats = {len(feat_cols)} | w_pow={args.w_pow}")

    if args.ablate_w:
        print("=== ABLATE SAMPLE_WEIGHT POWER ON 5-FOLD LGBM (1 seed, fast!) ===")
        for wp in (0.0, 0.5, 0.75, 1.0):
            oof = np.zeros(len(y))
            for f in range(N_FOLDS):
                mt, mv = folds != f, folds == f
                rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
                wt = _infold_hetero_w(rt, rid_all[mt], base_oof[mt], power=wp)
                dtr = lgb.Dataset(X_tr.loc[mt, feat_cols], label=rt, weight=wt)
                dva = lgb.Dataset(X_tr.loc[mv, feat_cols], label=rv, reference=dtr)
                gbm = lgb.train(
                    {"objective": "regression", "metric": "rmse", "learning_rate": 0.025, "num_leaves": 31,
                     "max_depth": 6, "min_child_samples": 120, "feature_fraction": 0.65, "bagging_fraction": 0.80,
                     "bagging_freq": 1, "lambda_l1": 3.0, "lambda_l2": 30.0, "verbose": -1, "seed": 42 + f * 17, "n_jobs": 10},
                    dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
                )
                oof[mv] = base_oof[mv] + gbm.predict(X_tr.loc[mv, feat_cols], num_iteration=gbm.best_iteration)
            sc = score_oof(y, oof, partner_tr)
            print(f"  w_pow={wp:.2f}: OOF={sc['overall']:.5f} | P1={sc['P1_YMD']:.4f}, P2={sc['P2_DMY']:.4f}, P3={sc['P3_ISO']:.4f}")
        return

    suf = args.tag_suf
    if "lgbm" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids)); imp_sum = np.zeros(len(feat_cols))
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_hetero_w(rt, rid_all[mt], base_oof[mt], power=args.w_pow)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            lgb_seeds = (42, 1337, 2026, 777, 9999)
            for sd in lgb_seeds:
                dtr = lgb.Dataset(X_tr.loc[mt, feat_cols], label=rt, weight=wt)
                dva = lgb.Dataset(X_tr.loc[mv, feat_cols], label=rv, reference=dtr)
                gbm = lgb.train(
                    {"objective": "regression", "metric": "rmse", "learning_rate": 0.02, "num_leaves": 31,
                     "max_depth": 6, "min_child_samples": 120, "feature_fraction": 0.65, "bagging_fraction": 0.80,
                     "bagging_freq": 1, "lambda_l1": 3.0, "lambda_l2": 30.0, "verbose": -1, "seed": sd + f * 17, "n_jobs": 10},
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
        log_experiment(f"l2_lgbm{suf}", sc, notes=f"ZERO-ECHO 3-seed LGBM residual on {args.comp}, w_pow={args.w_pow}, {len(feat_cols)} feats")
        save_and_validate_submission(te_ids, np.clip(pred_te, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_l2_lgbm{suf}.csv")

    if "catboost" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids))
        cat_c = list(cats_tr.columns)
        num_cb = [c for c in feat_cols if c not in cat_c]
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_hetero_w(rt, rid_all[mt], base_oof[mt], power=args.w_pow)
            tr_df = pd.concat([X_tr.loc[mt, num_cb], cats_tr.loc[mt].astype(str)], axis=1)
            va_df = pd.concat([X_tr.loc[mv, num_cb], cats_tr.loc[mv].astype(str)], axis=1)
            te_df = pd.concat([X_te[num_cb], cats_te.astype(str)], axis=1)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            for sd in (42, 2026):
                cb = CatBoostRegressor(
                    iterations=2500, learning_rate=0.04, depth=6, l2_leaf_reg=18.0, border_count=128,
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
        log_experiment(f"l2_catboost{suf}", sc, notes=f"ZERO-ECHO 2-seed CatBoost residual on {args.comp}, w_pow={args.w_pow}")

    if "xgb" in models:
        t0 = time.time()
        oof = np.zeros(len(y)); pred_te = np.zeros(len(te_ids))
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
            wt = _infold_hetero_w(rt, rid_all[mt], base_oof[mt], power=args.w_pow)
            vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
            xgb_seeds = (42, 2026, 777)
            for sd in xgb_seeds:
                reg = xgb.XGBRegressor(
                    n_estimators=2500, learning_rate=0.02, max_depth=5, min_child_weight=80,
                    subsample=0.80, colsample_bytree=0.60, reg_alpha=2.0, reg_lambda=25.0,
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
        log_experiment(f"l2_xgb{suf}", sc, notes=f"ZERO-ECHO 2-seed XGBoost hist residual on {args.comp}, w_pow={args.w_pow}")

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
            wt = _infold_hetero_w(rt, rid_all[mt], base_oof[mt], power=args.w_pow)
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
        log_experiment(f"l2_resnet{suf}", sc, notes=f"ZERO-ECHO 3-seed PyTorch Tabular ResNet residual on {args.comp}, w_pow={args.w_pow}")


if __name__ == "__main__":
    main()
