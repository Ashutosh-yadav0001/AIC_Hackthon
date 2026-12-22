"""Phase 0 baseline: exact starter benchmark + harmonized LightGBM v0 submission."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .utils import (
    get_or_create_folds,
    harmonize,
    load_raw,
    log_experiment,
    save_and_validate_submission,
    score_oof,
)


def run_starter_lr(train_h: pd.DataFrame, folds: np.ndarray, y: np.ndarray) -> dict:
    num_cols = [c for c in train_h.select_dtypes("number").columns if c not in (ID_COL, TARGET_COL, "dist_km")]
    oof = np.zeros(len(train_h))
    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        pipe = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
        pipe.fit(train_h.loc[tr, num_cols], y[tr])
        oof[va] = pipe.predict(train_h.loc[va, num_cols])
    scores = score_oof(y, oof, train_h["partner"])
    print(f"[Starter LR] CV RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
    log_experiment("v0_starter_lr", scores, notes=f"Numeric-only raw columns ({len(num_cols)}): {num_cols}")
    return scores


def run_harmonized_lgbm_v0(train_h: pd.DataFrame, test_h: pd.DataFrame, folds: np.ndarray, y: np.ndarray):
    import lightgbm as lgb

    def basic_features(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "restaurant_rating", "rider_rating", "items_count", "order_value", "rider_age", "dist_km"]:
            out[c] = df[c]
        out["dlat"] = df["drop_lat"] - df["restaurant_lat"]
        out["dlon"] = df["drop_lon"] - df["restaurant_lon"]
        out["abs_dlat"] = out["dlat"].abs()
        out["abs_dlon"] = out["dlon"].abs()
        dt = df["dt_ist"]
        out["hour"] = dt.dt.hour + dt.dt.minute / 60.0
        out["dow"] = dt.dt.dayofweek
        out["day_idx"] = (dt - pd.Timestamp("2026-10-01")).dt.total_seconds() / 86400.0
        out["age_missing"] = df["rider_age"].isna().astype(np.int8)
        for c in ["partner", "cuisine", "vehicle", "payment"]:
            out[c] = df[c].astype("category")
        return out

    X = basic_features(train_h)
    X_te = basic_features(test_h)
    cat_cols = ["partner", "cuisine", "vehicle", "payment"]
    for c in cat_cols:
        cats = sorted(set(X[c].cat.categories) | set(X_te[c].cat.categories))
        X[c] = pd.Categorical(X[c], categories=cats)
        X_te[c] = pd.Categorical(X_te[c], categories=cats)

    oof = np.zeros(len(train_h))
    preds = np.zeros(len(test_h))
    params = dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample_for_bin=100000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    best_iters = []
    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        model = lgb.LGBMRegressor(**params, n_estimators=4000)
        model.fit(
            X.iloc[tr], y[tr],
            eval_set=[(X.iloc[va], y[va])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        best_iters.append(model.best_iteration_)
        oof[va] = model.predict(X.iloc[va])
        preds += model.predict(X_te) / N_FOLDS

    scores = score_oof(y, oof, train_h["partner"])
    print(f"[Harmonized LGBM v0] CV RMSE = {scores['overall']:.4f} | best_iters={best_iters} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
    np.save(ARTIFACTS_DIR / "oof_v0_lgbm.npy", oof)
    np.save(ARTIFACTS_DIR / "pred_v0_lgbm.npy", preds)
    log_experiment("v0_harmonized_lgbm", scores, notes="Harmonized partner/IST/vehicle/payment + dist_km + basic time; no entity/weather/bridge yet", extra={"best_iters": best_iters})

    sub_info = save_and_validate_submission(test_h[ID_COL], np.clip(preds, 1.0, 250.0), SUBMISSIONS_DIR / "submission_v0_lgbm.csv")
    print("[Submission Validated]", sub_info)
    return scores, sub_info


def main():
    train_raw, test_raw, _ = load_raw()
    train_h = harmonize(train_raw)
    test_h = harmonize(test_raw)
    y = train_h[TARGET_COL].to_numpy(dtype=np.float64)
    folds = get_or_create_folds(train_h)

    print(f"Constant mean RMSE: {np.std(y):.4f}")
    run_starter_lr(train_h, folds, y)
    run_harmonized_lgbm_v0(train_h, test_h, folds, y)


if __name__ == "__main__":
    main()
