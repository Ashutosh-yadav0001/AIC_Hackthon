"""Final Nested-CV Multi-Family SLSQP Ensemble + Calibration + Submission Validator!

Blends all completed clean ZERO-ECHO models on exact shared `folds_5_seed42.npy`,
prints residual correlation matrix, compares global vs partner-specific nested-CV SLSQP,
checks [6, 250] physical sanity bounds & decile calibration, and writes validated
`submission_FINAL_ensemble.csv` (primary) and `submission_BACKUP_<best_physics>.csv` (diverse #2).
"""
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .utils import log_experiment, save_and_validate_submission, score_oof


CANDIDATES = [
    ("v8_hier",            "oof_v8_hier.npy",            "pred_v8_hier.npy"),
    ("v9_physics",         "oof_v9_physics.npy",         "pred_v9_physics.npy"),
    ("v10_physics",        "oof_v10_physics.npy",        "pred_v10_physics.npy"),
    ("v11_physics",        "oof_v11_physics.npy",        "pred_v11_physics.npy"),
    ("l2_lgbm_v9",         "oof_l2_lgbm_v9.npy",         "pred_l2_lgbm_v9.npy"),
    ("l2_xgb_v9",          "oof_l2_xgb_v9.npy",          "pred_l2_xgb_v9.npy"),
    ("l2_lgbm_v10",        "oof_l2_lgbm_v10.npy",        "pred_l2_lgbm_v10.npy"),
    ("l2_catboost_v10",    "oof_l2_catboost_v10.npy",    "pred_l2_catboost_v10.npy"),
    ("l2_xgb_v10",         "oof_l2_xgb_v10.npy",         "pred_l2_xgb_v10.npy"),
    ("l2_resnet_v10",      "oof_l2_resnet_v10.npy",      "pred_l2_resnet_v10.npy"),
    ("l2_lgbm_v11",        "oof_l2_lgbm_v11.npy",        "pred_l2_lgbm_v11.npy"),
    ("l2_catboost_v11",    "oof_l2_catboost_v11.npy",    "pred_l2_catboost_v11.npy"),
    ("l2_xgb_v11",         "oof_l2_xgb_v11.npy",         "pred_l2_xgb_v11.npy"),
    ("l2_resnet_v11",      "oof_l2_resnet_v11.npy",      "pred_l2_resnet_v11.npy"),
    ("l2_catboost_clean",  "oof_l2_catboost_clean.npy",  "pred_l2_catboost_clean.npy"),
    ("l2_lgbm_clean",      "oof_l2_lgbm_clean.npy",      "pred_l2_lgbm_clean.npy"),
    ("l2_resnet_clean",    "oof_l2_resnet_clean.npy",    "pred_l2_resnet_clean.npy"),
]


def fit_nn_simplex(O: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = O.shape[1]
    w0 = np.ones(k) / k
    res = minimize(
        lambda w: float(np.mean((O @ w - y) ** 2)),
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    partner = tr["partner"].to_numpy()
    te_partner = te["partner"].to_numpy()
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
    strong = [(n, o, p) for n, o, p in avail if float(np.sqrt(np.mean((y - o) ** 2))) <= best_single + 0.12]
    names = [n for n, _, _ in strong]
    O = np.column_stack([o for _, o, _ in strong])
    P = np.column_stack([p for _, _, p in strong])

    print("\n=== 2. RESIDUAL CORRELATION MATRIX ===")
    print(pd.DataFrame({n: y - o for n, o, _ in strong}).corr().round(4).to_string())

    oof_g, pred_g, ws = np.zeros(len(y)), np.zeros(len(te)), []
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        wf = fit_nn_simplex(O[mt], y[mt])
        ws.append(wf)
        oof_g[mv] = O[mv] @ wf
        pred_g += (P @ wf) / N_FOLDS
    w_mean = np.mean(ws, axis=0)
    sc_g = score_oof(y, oof_g, partner)
    print("\n=== 3. NESTED-CV GLOBAL SLSQP ENSEMBLE ===")
    print("  Weights:", {n: round(float(w), 4) for n, w in zip(names, w_mean)})
    print(f"  Global OOF RMSE: {sc_g['overall']:.5f} | P1={sc_g['P1_YMD']:.4f}, P2={sc_g['P2_DMY']:.4f}, P3={sc_g['P3_ISO']:.4f}")

    oof_p, pred_p = np.zeros(len(y)), np.zeros(len(te))
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        for pn in ["P1_YMD", "P2_DMY", "P3_ISO"]:
            mp_t, mp_v, mp_te = mt & (partner == pn), mv & (partner == pn), te_partner == pn
            wp = fit_nn_simplex(O[mp_t], y[mp_t])
            oof_p[mp_v] = O[mp_v] @ wp
            pred_p[mp_te] += (P[mp_te] @ wp) / N_FOLDS
    sc_p = score_oof(y, oof_p, partner)
    print(f"  Partner OOF RMSE:{sc_p['overall']:.5f} | P1={sc_p['P1_YMD']:.4f}, P2={sc_p['P2_DMY']:.4f}, P3={sc_p['P3_ISO']:.4f}")

    has_v11 = any(n.endswith("_v11") for n, _, _ in avail)
    tag_pref = "final_v11_ens" if has_v11 else "final_v10_ens"
    if sc_p["overall"] < sc_g["overall"] - 0.0005:
        use_oof, use_pred, label = oof_p, pred_p, f"{tag_pref}_partner"
    else:
        use_oof, use_pred, label = oof_g, pred_g, f"{tag_pref}_global"

    oof_c = np.clip(use_oof, 6.0, 250.0)
    pred_c = np.clip(use_pred, 6.0, 250.0)
    cal = pd.DataFrame({"y": y, "p": oof_c}).groupby(pd.qcut(oof_c, 10), observed=False).agg(
        n=("y", "size"), y_m=("y", "mean"), p_m=("p", "mean")
    )
    cal["bias"] = cal["y_m"] - cal["p_m"]
    print("\n=== 4. DECILE CALIBRATION ([6, 250] bounds) ===\n" + cal.round(3).to_string())

    sc_fin = score_oof(y, oof_c, partner)
    print(f"\n[{label}] OOF RMSE = {sc_fin['overall']:.5f} | P1={sc_fin['P1_YMD']:.4f}, P2={sc_fin['P2_DMY']:.4f}, P3={sc_fin['P3_ISO']:.4f}")
    # Zero-echo leakage check relative to best physics base
    phys_cands = [(n, o, p) for n, o, p in avail if n.endswith("_physics")]
    bn, bo, bp = min(phys_cands, key=lambda x: float(np.sqrt(np.mean((y - x[1]) ** 2))))
    d_oo_std = float(pd.DataFrame({"r": tr["rest_id"].to_numpy(), "d": oof_c - bo}).groupby("r")["d"].mean().std())
    d_te_std = float(pd.DataFrame({"r": te["rest_id"].to_numpy(), "d": pred_c - bp}).groupby("r")["d"].mean().std())
    print(f"  [ZERO-ECHO CHECK vs {bn}] rest_mean_std(delta): OOF={d_oo_std:.4f} vs TEST={d_te_std:.4f} (safe when OOF <= TEST + 0.02!)")
    out_tag = "v11" if has_v11 else "v10"
    np.save(ARTIFACTS_DIR / f"oof_final_{out_tag}_ensemble.npy", oof_c)
    np.save(ARTIFACTS_DIR / f"pred_final_{out_tag}_ensemble.npy", pred_c)
    log_experiment(label, sc_fin, notes=f"weights={ {n: round(float(w), 4) for n, w in zip(names, w_mean)} }")

    info1 = save_and_validate_submission(te_ids, pred_c, SUBMISSIONS_DIR / f"submission_FINAL_{out_tag}_ensemble.csv")
    print("[PRIMARY Validated]", info1)

    # Diverse #2 backup: best pure physics model (v10_physics or v9_physics)!
    info2 = save_and_validate_submission(te_ids, np.clip(bp, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_BACKUP_{bn}.csv")
    print(f"[BACKUP #2 ({bn}) Validated]", info2)


if __name__ == "__main__":
    main()
