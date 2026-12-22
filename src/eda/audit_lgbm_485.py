"""URGENT PARANOID AUDIT: Why did l2_lgbm_res smash 5.00107 -> 4.85621 (-0.1449!!)?
1. Check top-25 feature importances by gain!
2. Test dropping `eb_*` group by group on Fold 0!
3. Check for ANY subtle target leakage (e.g. from `oof_v8` stacking feedback, `eb_rider_std`, `eb_dh_res`, `drop_w1`, `p2_chain_eb`)!
"""
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..level2_features import add_fold_eb_features, build_base_l2_tables


def main():
    X_tr_b, X_te_b, e_tr, e_te, y, folds, partner, meta = build_base_l2_tables("v8_hier")
    base = X_tr_b["base_pred"].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0
    r_tr = y[m_tr] - base[m_tr]
    r_va = y[m_va] - base[m_va]

    Xtr_f, Xva_f, Xte_f = add_fold_eb_features(
        X_tr_b.loc[m_tr], X_tr_b.loc[m_va], X_te_b,
        e_tr.loc[m_tr], e_tr.loc[m_va], e_te, r_tr,
    )
    cols = list(Xtr_f.columns)

    def eval_cols(use_cols, lbl):
        dtr = lgb.Dataset(Xtr_f[use_cols], label=r_tr)
        dva = lgb.Dataset(Xva_f[use_cols], label=r_va, reference=dtr)
        g = lgb.train(
            {"objective": "regression", "metric": "rmse", "learning_rate": 0.025, "num_leaves": 31,
             "min_child_samples": 60, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 1.0, "lambda_l2": 15.0, "verbose": -1, "seed": 42, "n_jobs": 4},
            dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        p = g.predict(Xva_f[use_cols], num_iteration=g.best_iteration)
        rm = float(np.sqrt(np.mean((r_va - p) ** 2)))
        print(f"  {lbl:34s}: Fold0 RMSE = {rm:.5f} (delta={rm - float(np.sqrt(np.mean(r_va**2))):+.5f}, it={g.best_iteration})")
        return g

    print(f"Base v8_hier Fold 0 RMSE = {np.sqrt(np.mean(r_va**2)):.5f}")
    g_all = eval_cols(cols, "ALL 167 features")
    imp = pd.Series(g_all.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print("\nTOP 25 FEATURES BY GAIN IN l2_lgbm_res:")
    for k, v in imp.head(25).items():
        print(f"  {k:24s}: {v:12.1f}")

    print("\n=== ABLATION (DROP SUSPECT GROUPS ONE BY ONE!) ===")
    eval_cols([c for c in cols if not c.startswith("eb_")], "DROP ALL eb_* (in-fold TE)")
    eval_cols([c for c in cols if not c.startswith("eb_") and "bimodal_" not in c], "DROP ALL eb_* + bimodal_*")
    eval_cols([c for c in cols if c not in {"eb_dh_res"}], "DROP eb_dh_res only")
    eval_cols([c for c in cols if c not in {"eb_drop_res", "ph_drop_ss", "ph_drop_w1", "drop_w1_x_rain", "drop_w1_x_eve"}], "DROP drop_ss/w1/eb_drop")
    eval_cols([c for c in cols if c not in {"ph_p2_chain_eb"}], "DROP ph_p2_chain_eb only")
    eval_cols([c for c in cols if c not in {"eb_rider_std", "eb_rider_iqr", "eb_rider_p_slow", "eb_rider_p_fast"} and "bimodal_" not in c], "DROP rider std/p_slow/bimodal")
    eval_cols([c for c in cols if c not in {"eb_rest_res", "eb_prest_res", "eb_r_rain_res", "eb_rest_eve_res", "eb_naive_r_res"}], "DROP other entity eb_*")

    # CRITICAL TEST: CHECK `oof_v8_hier` residual correlation with `eb_drop_res` & `eb_dh_res`!!
    print("\n=== CHECK `r_va` vs `eb_*` (CORRELATION ON UNTOUCHED FOLD 0 VAL!) ===")
    for c in [c for c in cols if c.startswith("eb_") or c == "ph_p2_chain_eb" or c == "bimodal_x_next_gap"]:
        print(f"  corr(r_va, {c:22s}) = {np.corrcoef(r_va, Xva_f[c].to_numpy())[0,1]:+.4f} | corr(r_tr, {c:22s}) = {np.corrcoef(r_tr, Xtr_f[c].to_numpy())[0,1]:+.4f}")


if __name__ == "__main__":
    main()
