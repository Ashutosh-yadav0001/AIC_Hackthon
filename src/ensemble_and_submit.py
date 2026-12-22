"""Optimal Multi-Family Ensemble + Post-Processing + Top-2 Diverse Submissions Validator!

Loads all completed 5-fold OOF & test predictions on exact shared `folds_5_seed42.npy`:
  - Prints correlation matrix of residuals across diverse model families.
  - Fits non-negative SLSQP ensemble weights (sum = 1, w >= 0).
  - Checks nested-CV (out-of-fold) partner-specific SLSQP weights vs global SLSQP weights!
  - Verifies post-processing clipping bounds [6, 182] and decile calibration.
  - Saves best ensemble submission CSV + strong diverse backup submission CSV (<5 MB, exact schema).
"""
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .utils import log_experiment, save_and_validate_submission, score_oof


CANDIDATES = [
    ("v8_physics",        "oof_v8_physics.npy",        "pred_v8_physics.npy"),
    ("v8_hier",           "oof_v8_hier.npy",           "pred_v8_hier.npy"),
    ("l2_lgbm_clean",     "oof_l2_lgbm_clean.npy",     "pred_l2_lgbm_clean.npy"),
    ("l2_catboost_clean", "oof_l2_catboost_clean.npy", "pred_l2_catboost_clean.npy"),
    ("l2_xgb_clean",      "oof_l2_xgb_clean.npy",      "pred_l2_xgb_clean.npy"),
    ("l2_resnet_clean",   "oof_l2_resnet_clean.npy",   "pred_l2_resnet_clean.npy"),
    ("v3_fourier",        "oof_v3_fourier.npy",        "pred_v3_fourier.npy"),
    ("v0_lgbm",           "oof_v0_lgbm.npy",           "pred_v0_lgbm.npy"),
]


def fit_nn_simplex(O: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = O.shape[1]
    w0 = np.ones(k) / k

    def obj(w):
        diff = O @ w - y
        return float(np.mean(diff ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bnds = [(0.0, 1.0)] * k
    res = minimize(obj, w0, method="SLSQP", bounds=bnds, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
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
        print(f"  {name:18s}: OOF={sc['overall']:.5f} | P1={sc['P1_YMD']:.4f}, P2={sc['P2_DMY']:.4f}, P3={sc['P3_ISO']:.4f}")

    # Keep only strong diverse models (within +0.35 of best) for blending
    best_single = min(float(np.sqrt(np.mean((y - o) ** 2))) for _, o, _ in avail)
    strong = [(n, o, p) for n, o, p in avail if float(np.sqrt(np.mean((y - o) ** 2))) <= best_single + 0.35]
    names = [n for n, _, _ in strong]
    O = np.column_stack([o for _, o, _ in strong])
    P = np.column_stack([p for _, _, p in strong])

    # Residual correlation matrix
    print("\n=== 2. RESIDUAL CORRELATION MATRIX (vs y) ===")
    res_df = pd.DataFrame({n: y - o for n, o, _ in strong})
    print(res_df.corr().round(4).to_string())

    # Nested CV global SLSQP weights (strictly out-of-fold!)
    oof_ens = np.zeros(len(y), dtype=np.float64)
    pred_ens = np.zeros(len(te), dtype=np.float64)
    ws_folds = []
    for f in range(N_FOLDS):
        m_tr, m_va = folds != f, folds == f
        wf = fit_nn_simplex(O[m_tr], y[m_tr])
        ws_folds.append(wf)
        oof_ens[m_va] = O[m_va] @ wf
        pred_ens += (P @ wf) / N_FOLDS
    w_mean = np.mean(ws_folds, axis=0)
    print("\n=== 3. NESTED-CV GLOBAL NON-NEGATIVE SLSQP ENSEMBLE ===")
    print("  Weights:", {n: round(float(w), 4) for n, w in zip(names, w_mean)})
    sc_g = score_oof(y, oof_ens, partner)
    print(f"  OOF RMSE (nested CV): {sc_g['overall']:.5f} | P1={sc_g['P1_YMD']:.4f}, P2={sc_g['P2_DMY']:.4f}, P3={sc_g['P3_ISO']:.4f}")

    # Nested CV partner-specific SLSQP weights (keep ONLY if strictly beats global!)
    oof_ens_p = np.zeros(len(y), dtype=np.float64)
    pred_ens_p = np.zeros(len(te), dtype=np.float64)
    te_partner = te["partner"].to_numpy()
    for f in range(N_FOLDS):
        m_tr, m_va = folds != f, folds == f
        for p_name in ["P1_YMD", "P2_DMY", "P3_ISO"]:
            mp_tr = m_tr & (partner == p_name)
            mp_va = m_va & (partner == p_name)
            mp_te = te_partner == p_name
            wp = fit_nn_simplex(O[mp_tr], y[mp_tr])
            oof_ens_p[mp_va] = O[mp_va] @ wp
            pred_ens_p[mp_te] += (P[mp_te] @ wp) / N_FOLDS
    sc_p = score_oof(y, oof_ens_p, partner)
    print(f"  OOF RMSE (nested partner-specific): {sc_p['overall']:.5f} | P1={sc_p['P1_YMD']:.4f}, P2={sc_p['P2_DMY']:.4f}, P3={sc_p['P3_ISO']:.4f}")

    use_oof, use_pred, label = (oof_ens_p, pred_ens_p, "ens_partner_slsqp") if sc_p["overall"] < sc_g["overall"] - 0.0005 else (oof_ens, pred_ens, "ens_global_slsqp")

    # Clipping bound check (physical sanity [6, 250] — do NOT overfit hard cap to single train max=182 row!)
    print("\n=== 4. CLIPPING & CALIBRATION CHECK ===")
    for lo, hi in [(1.0, 250.0), (6.0, 250.0), (6.0, 200.0)]:
        rm = float(np.sqrt(np.mean((y - np.clip(use_oof, lo, hi)) ** 2)))
        print(f"  clip [{lo:4.1f}, {hi:5.1f}]: OOF RMSE = {rm:.5f}")
    best_lo, best_hi = 6.0, 250.0
    oof_c = np.clip(use_oof, best_lo, best_hi)
    pred_c = np.clip(use_pred, best_lo, best_hi)
    # Check bias across deciles
    dec = pd.qcut(oof_c, 10)
    cal = pd.DataFrame({"y": y, "p": oof_c}).groupby(dec, observed=False).agg(n=("y", "size"), y_m=("y", "mean"), p_m=("p", "mean"))
    cal["bias"] = cal["y_m"] - cal["p_m"]
    print("  Decile calibration:\n", cal.round(3).to_string())

    sc_final = score_oof(y, oof_c, partner)
    print(f"\n[FINAL ENSEMBLE: {label}] OOF RMSE = {sc_final['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in sc_final.items() if k != "overall"))
    np.save(ARTIFACTS_DIR / "oof_final_ensemble.npy", oof_c)
    np.save(ARTIFACTS_DIR / "pred_final_ensemble.npy", pred_c)
    log_experiment(f"final_{label}", sc_final, notes=f"weights={ {n: round(float(w), 4) for n, w in zip(names, w_mean)} }")

    info1 = save_and_validate_submission(te_ids, pred_c, SUBMISSIONS_DIR / "submission_FINAL_ensemble.csv")
    print("[PRIMARY Submission Validated]", info1)

    # Also save diverse #2 backup submission: pure structural physics (v8_hier if exists else v8_physics)!
    backup_name, backup_o, backup_p = sorted(
        [(n, o, p) for n, o, p in strong if n.startswith("v8")],
        key=lambda x: float(np.sqrt(np.mean((y - x[1]) ** 2))),
    )[0]
    info2 = save_and_validate_submission(te_ids, np.clip(backup_p, best_lo, best_hi), SUBMISSIONS_DIR / f"submission_BACKUP_{backup_name}.csv")
    print(f"[BACKUP #{2} ({backup_name}) Validated]", info2)


if __name__ == "__main__":
    main()
