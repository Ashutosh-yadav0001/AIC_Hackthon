"""15-second definitive echo check on l2_lgbm_clean (4.88588 vs 5.00107)!
Compare Fold 0 LGBM residual model trained with:
  A. All 126 clean features on `oof_v8_hier` (4.9971)
  B. NO `ph_*` / `base_pred` features at all (ONLY raw + spatial + time + queues + Markov cs_*/rs_*!)
  C. Same 126 clean features, BUT test exact `r_va` vs `r_tr` prediction correlation & `ph_prep_rest`/`ph_handover`/`ph_travel`!
  D. CRITICAL TEST: Evaluate Fold-0 LGBM's prediction vs **Fold-0 `state_f0` ONLY** (`test` mimics `state_f0` — zero cross-fold echo!)!
"""
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..level2_features import build_clean_l2_tables
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v8 import NavapurPhysicsV8, _make_tensors


def main():
    X_tr, X_te, cats_tr, cats_te, base_oof, base_te, y, folds, partner, te_ids = build_clean_l2_tables("v8_hier")
    cols_all = [c for c in X_tr.columns if c != "base_pred"]
    cols_noph = [c for c in cols_all if not c.startswith("ph_") and not c.endswith("_share") and c not in {"log_base_pred", "day_mult", "rain_flag", "prev_busy", "prev_busy_relu", "next_gap", "next_gap_ratio", "next_gap_rs", "dh_x_day", "dh_x_long", "river_min_abs", "sr_x_sd", "detour_x_rain", "drop_w1_x_rain", "drop_w1_x_eve", "cross_x_veh"}]

    mt, mv = folds != 0, folds == 0
    rt, rv = y[mt] - base_oof[mt], y[mv] - base_oof[mv]
    print(f"Base v8_hier Fold 0 RMSE = {np.sqrt(np.mean(rv**2)):.5f}")

    def run_lgb(cols, lbl, target_tr=rt, target_va=rv):
        dtr = lgb.Dataset(X_tr.loc[mt, cols], label=target_tr)
        dva = lgb.Dataset(X_tr.loc[mv, cols], label=target_va, reference=dtr)
        g = lgb.train(
            {"objective": "regression", "metric": "rmse", "learning_rate": 0.025, "num_leaves": 31,
             "min_child_samples": 100, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 2.0, "lambda_l2": 25.0, "verbose": -1, "seed": 42, "n_jobs": 8},
            dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        p = g.predict(X_tr.loc[mv, cols], num_iteration=g.best_iteration)
        p_tr = g.predict(X_tr.loc[mt, cols], num_iteration=g.best_iteration)
        rm_va = float(np.sqrt(np.mean((target_va - p) ** 2)))
        rm_tr = float(np.sqrt(np.mean((target_tr - p_tr) ** 2)))
        print(f"  {lbl:38s}: tr={rm_tr:.5f} | va={rm_va:.5f} (delta={rm_va-float(np.sqrt(np.mean(target_va**2))):+.5f}, it={g.best_iteration})")
        return p, g

    p_all, g_all = run_lgb(cols_all, f"A. ALL {len(cols_all)} clean feats")
    p_noph, _ = run_lgb(cols_noph, f"B. NO ph_* at all ({len(cols_noph)} feats!)")
    # C. Test ONLY `ph_day_tot`, `ph_h_log`, `ph_cross`, `ph_detour`, `ph_d_eff`, `ph_disp_eff` (zero rest/drop/rider params inside!)
    cols_safe_ph = cols_noph + [c for c in ["ph_day_tot", "ph_h_log", "ph_cross", "ph_detour", "ph_d_eff", "ph_sr_river", "ph_sd_river", "ph_q_tot", "ph_hub_add", "ph_hub_route", "ph_disp_eff", "ph_drop_w1", "day_mult", "rain_flag", "prev_busy", "prev_busy_relu", "next_gap", "next_gap_ratio", "next_gap_rs", "dh_x_day", "dh_x_long", "river_min_abs", "sr_x_sd", "detour_x_rain", "drop_w1_x_rain", "drop_w1_x_eve", "cross_x_veh"] if c in cols_all]
    p_sph, _ = run_lgb(cols_safe_ph, f"C. STRICT non-entity ph ({len(cols_safe_ph)} feats)")

    # D. CHECK **EXACT** `pred_te` distribution & variance of `p_all` on TEST vs `va`!!
    #    (If a model exploits echo, `std(p_va)` >> `std(p_te)` OR `mean(p_te)` differs!)
    p_va_te = g_all.predict(X_te[cols_all], num_iteration=g_all.best_iteration)
    print(f"\n  PREDICTION STD CHECK (if echo leak, std(p_va) != std(p_te)!!):")
    print(f"    std(p_all_va) = {np.std(p_all):.4f} | std(p_all_te) = {np.std(p_va_te):.4f} | mean_va={np.mean(p_all):+.4f} | mean_te={np.mean(p_va_te):+.4f}")

    # E. CHECK `corr(y - base_oof_f, p)` on Fold 0! What if `ph_prep_rest`/`ph_handover`/`ph_travel` IS slightly different on `va` vs `te`?
    #    Check by comparing `p_all` on `X_tr[mv]` vs **purely `state_f0` components** (`corr` & `rmse`!)
    #    (Here `base_oof[mv]` IS `state_f0`, so `p_va_te` vs `p_all` compares test-like avg vs fold-0!)
    #    AND test replacing `ph_prep_rest` with `X_te`-like **noise**? No, check `rv` correlations with `ph_prep_rest`, `ph_handover`, `ph_travel`!
    print("\n  RESIDUAL CORR CHECK (va vs tr):")
    for c in ["ph_prep_rest", "ph_handover", "ph_travel", "ph_d_eff", "ph_disp_eff", "ph_day_tot", "log_base_pred", "prep_share", "travel_share", "ph_drop_w1"]:
        print(f"    {c:16s}: corr(rv)={np.corrcoef(rv, X_tr.loc[mv, c])[0,1]:+.4f} | corr(rt)={np.corrcoef(rt, X_tr.loc[mt, c])[0,1]:+.4f}")

    # F. CRITICAL TEST: What about `drop_id` / `rest_id` variance of `p_all` vs `p_sph` vs `p_noph`?!
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr_e, _, _ = pickle.load(f)
    # Check mean residual of p_all vs rv grouped by rest_id!
    rm_rv = pd.DataFrame({"r": tr_e.loc[mv, "rest_id"].to_numpy(), "rv": rv, "pa": p_all, "ps": p_sph, "pn": p_noph}).groupby("r").mean()
    print(f"\n  BY REST_ID CORR WITH UNTOUCHED `rv`: all={rm_rv['rv'].corr(rm_rv['pa']):+.4f}, safe_ph={rm_rv['rv'].corr(rm_rv['ps']):+.4f}, no_ph={rm_rv['rv'].corr(rm_rv['pn']):+.4f}")
    print(f"  BY REST_ID MEAN PRED STD: all={rm_rv['pa'].std():.3f}, safe_ph={rm_rv['ps'].std():.3f}, no_ph={rm_rv['pn'].std():.3f}")
    # Also check `test` vs `va` variance of `p_all` by `rest_id`!
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        _, te_e, _ = pickle.load(f)
    rm_te = pd.DataFrame({"r": te_e["rest_id"].to_numpy(), "pa": p_va_te}).groupby("r")["pa"].mean()
    print(f"  BY REST_ID MEAN PRED STD (VA vs TEST!!): va={rm_rv['pa'].std():.3f} vs test={rm_te.std():.3f}")


if __name__ == "__main__":
    main()
