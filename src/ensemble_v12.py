"""Final Nested-CV Multi-Generation (v9 + v10 + v11 + v12) SLSQP Ensemble + Calibration Audit!"""
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .utils import log_experiment, save_and_validate_submission, score_oof


CANDIDATES = [
    ("v9_physics",        "oof_v9_physics.npy",        "pred_v9_physics.npy"),
    ("v10_physics",       "oof_v10_physics.npy",       "pred_v10_physics.npy"),
    ("v11_physics",       "oof_v11_physics.npy",       "pred_v11_physics.npy"),
    ("v12_physics",       "oof_v12_physics.npy",       "pred_v12_physics.npy"),
    ("l2_lgbm_v9",        "oof_l2_lgbm_v9.npy",        "pred_l2_lgbm_v9.npy"),
    ("l2_xgb_v9",         "oof_l2_xgb_v9.npy",         "pred_l2_xgb_v9.npy"),
    ("l2_lgbm_v10",       "oof_l2_lgbm_v10.npy",       "pred_l2_lgbm_v10.npy"),
    ("l2_catboost_v10",   "oof_l2_catboost_v10.npy",   "pred_l2_catboost_v10.npy"),
    ("l2_xgb_v10",        "oof_l2_xgb_v10.npy",        "pred_l2_xgb_v10.npy"),
    ("l2_resnet_v10",     "oof_l2_resnet_v10.npy",     "pred_l2_resnet_v10.npy"),
    ("l2_lgbm_v11",       "oof_l2_lgbm_v11.npy",       "pred_l2_lgbm_v11.npy"),
    ("l2_catboost_v11",   "oof_l2_catboost_v11.npy",   "pred_l2_catboost_v11.npy"),
    ("l2_xgb_v11",        "oof_l2_xgb_v11.npy",        "pred_l2_xgb_v11.npy"),
    ("l2_resnet_v11",     "oof_l2_resnet_v11.npy",     "pred_l2_resnet_v11.npy"),
    ("l2_lgbm_v12",       "oof_l2_lgbm_v12.npy",       "pred_l2_lgbm_v12.npy"),
    ("l2_catboost_v12",   "oof_l2_catboost_v12.npy",   "pred_l2_catboost_v12.npy"),
    ("l2_xgb_v12",        "oof_l2_xgb_v12.npy",        "pred_l2_xgb_v12.npy"),
    ("l2_resnet_v12",     "oof_l2_resnet_v12.npy",     "pred_l2_resnet_v12.npy"),
]


def fit_nn_simplex(O: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = O.shape[1]
    res = minimize(
        lambda w: float(np.mean((O @ w - y) ** 2)),
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    partner = tr["partner"].to_numpy()
    te_ids = te[ID_COL]

    avail = []
    for name, oof_f, pred_f in CANDIDATES:
        op, pp = ARTIFACTS_DIR / oof_f, ARTIFACTS_DIR / pred_f
        if op.exists() and pp.exists():
            avail.append((name, np.load(op), np.load(pp)))

    print("=== 1. INDIVIDUAL 5-FOLD OOF SCORES ===")
    for name, o, _ in avail:
        sc = score_oof(y, o, partner)
        print(f"  {name:20s}: OOF={sc['overall']:.5f} | P1={sc['P1_YMD']:.4f}, P2={sc['P2_DMY']:.4f}, P3={sc['P3_ISO']:.4f}")

    best_single = min(float(np.sqrt(np.mean((y - o) ** 2))) for _, o, _ in avail)
    strong = [(n, o, p) for n, o, p in avail if float(np.sqrt(np.mean((y - o) ** 2))) <= best_single + 0.16]
    names = [n for n, _, _ in strong]
    O = np.column_stack([o for _, o, _ in strong])
    P = np.column_stack([p for _, _, p in strong])

    oof_g, pred_g, ws = np.zeros(len(y)), np.zeros(len(te)), []
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        wf = fit_nn_simplex(O[mt], y[mt])
        ws.append(wf)
        oof_g[mv] = O[mv] @ wf
        pred_g += (P @ wf) / N_FOLDS
    w_mean = np.mean(ws, axis=0)
    sc_g = score_oof(y, oof_g, partner)
    print("\n=== 2. NESTED-CV GLOBAL SLSQP ENSEMBLE (v9+v10+v11+v12) ===")
    print("  Weights:", {n: round(float(w), 4) for n, w in zip(names, w_mean) if w >= 0.001})
    print(f"  Global OOF RMSE: {sc_g['overall']:.5f} | P1={sc_g['P1_YMD']:.4f}, P2={sc_g['P2_DMY']:.4f}, P3={sc_g['P3_ISO']:.4f}")

    # Test strictly nested-CV linear calibration `y ~ a + b * p` (since v11 had slope=0.9952, se=0.00095!)
    oof_cal, pred_cal = np.zeros(len(y)), np.zeros(len(te))
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        X_mt = np.column_stack([np.ones(mt.sum()), oof_g[mt]])
        beta, *_ = np.linalg.lstsq(X_mt, y[mt], rcond=None)
        oof_cal[mv] = beta[0] + beta[1] * oof_g[mv]
        pred_cal += (beta[0] + beta[1] * pred_g) / N_FOLDS
    sc_cal = score_oof(y, oof_cal, partner)
    print(f"  +Nested LinCal : {sc_cal['overall']:.5f} (delta={sc_cal['overall']-sc_g['overall']:+.5f})")

    if sc_cal["overall"] < sc_g["overall"] - 0.0004:
        use_oof, use_pred, label = oof_cal, pred_cal, "final_v12_ens_global_cal"
    else:
        use_oof, use_pred, label = oof_g, pred_g, "final_v12_ens_global"

    # Also test v12-only 4-family ensemble for comparison
    v12_only = [(n, o, p) for n, o, p in avail if n.endswith("_v12")]
    if len(v12_only) >= 2:
        O12 = np.column_stack([o for _, o, _ in v12_only])
        oof12 = np.zeros(len(y))
        for f in range(N_FOLDS):
            mt, mv = folds != f, folds == f
            w12 = fit_nn_simplex(O12[mt], y[mt])
            oof12[mv] = O12[mv] @ w12
        print(f"  [v12-only {len(v12_only)}-fam]: {score_oof(y, oof12, partner)['overall']:.5f}")

    oof_c, pred_c = np.clip(use_oof, 6.0, 250.0), np.clip(use_pred, 6.0, 250.0)
    sc_fin = score_oof(y, oof_c, partner)
    fold_rmses = [round(float(np.sqrt(np.mean((y[folds == f] - oof_c[folds == f]) ** 2))), 5) for f in range(N_FOLDS)]
    print(f"\n[{label}] FINAL OOF RMSE = {sc_fin['overall']:.5f} | P1={sc_fin['P1_YMD']:.4f}, P2={sc_fin['P2_DMY']:.4f}, P3={sc_fin['P3_ISO']:.4f}")
    print(f"  Per-fold RMSEs: {fold_rmses}")

    # Zero-echo check against best pure physics base!
    phys_cands = [(n, o, p) for n, o, p in avail if n.endswith("_physics")]
    bn, bo, bp = min(phys_cands, key=lambda x: float(np.sqrt(np.mean((y - x[1]) ** 2))))
    d_oo_std = float(pd.DataFrame({"r": tr["rest_id"].to_numpy(), "d": oof_c - bo}).groupby("r")["d"].mean().std())
    d_te_std = float(pd.DataFrame({"r": te["rest_id"].to_numpy(), "d": pred_c - bp}).groupby("r")["d"].mean().std())
    print(f"  [ZERO-ECHO CHECK vs {bn}] rest_mean_std(delta): OOF={d_oo_std:.4f} vs TEST={d_te_std:.4f}")

    np.save(ARTIFACTS_DIR / "oof_final_v12_ensemble.npy", oof_c)
    np.save(ARTIFACTS_DIR / "pred_final_v12_ensemble.npy", pred_c)
    log_experiment(label, sc_fin, notes=f"weights={ {n: round(float(w), 4) for n, w in zip(names, w_mean) if w >= 0.001} }")

    info1 = save_and_validate_submission(te_ids, pred_c, SUBMISSIONS_DIR / "submission_FINAL_v12_ensemble.csv")
    print("[PRIMARY v12 Validated]", info1)
    info2 = save_and_validate_submission(te_ids, np.clip(bp, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_BACKUP_{bn}.csv")
    print(f"[BACKUP #2 ({bn}) Validated]", info2)


if __name__ == "__main__":
    main()
