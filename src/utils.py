"""Shared preprocessing, partner harmonization, CV, metrics, and submission utilities."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from .config import (
    ARTIFACTS_DIR,
    ID_COL,
    METRICS_PATH,
    N_FOLDS,
    SAMPLE_SUB_PATH,
    SEED,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
)

# Exact partner regexes verified across 100% of train (77,382) and test (33,061)
_RE_DMY = re.compile(r"^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$")
_RE_YMD = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
_RE_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

VEHICLE_MAP = {
    "bike": "motorcycle",
    "motorcycle": "motorcycle",
    "scooty": "scooter",
    "scooter": "scooter",
    "ev": "ev",
    "e-scooter": "ev",
    "electric_scooter": "ev",
    "cycle": "bicycle",
    "bicycle": "bicycle",
}

PAYMENT_MAP = {
    "upi": "upi",
    "cash": "cod",
    "cod": "cod",
    "cash_on_delivery": "cod",
    "card": "card",
    "wallet": "wallet",
}


def detect_partner(order_time_series: pd.Series) -> pd.Series:
    """Identify the originating delivery partner system from timestamp format."""
    s = order_time_series.astype(str)
    out = pd.Series("UNKNOWN", index=s.index, dtype="object")
    out.loc[s.str.match(_RE_YMD)] = "P1_YMD"
    out.loc[s.str.match(_RE_DMY)] = "P2_DMY"
    out.loc[s.str.match(_RE_ISO)] = "P3_ISO"
    if (out == "UNKNOWN").any():
        bad = s.loc[out == "UNKNOWN"].head(5).tolist()
        raise ValueError(f"Unrecognized order_time formats detected: {bad}")
    return out


def parse_order_time_ist(order_time_series: pd.Series, partner: pd.Series) -> pd.Series:
    """Parse timestamps from all 3 partners into unified timezone-naive IST datetimes."""
    dt = pd.Series(pd.NaT, index=order_time_series.index, dtype="datetime64[ns]")

    m1 = partner == "P1_YMD"
    m2 = partner == "P2_DMY"
    m3 = partner == "P3_ISO"

    if m1.any():
        dt.loc[m1] = pd.to_datetime(order_time_series.loc[m1], format="%Y-%m-%d %H:%M:%S")
    if m2.any():
        dt.loc[m2] = pd.to_datetime(order_time_series.loc[m2], format="%d-%m-%Y %H:%M")
    if m3.any():
        # ISO timestamps end in Z (UTC); shift +05:30 to align with Navapur IST
        dt.loc[m3] = pd.to_datetime(
            order_time_series.loc[m3], format="%Y-%m-%dT%H:%M:%SZ"
        ) + pd.Timedelta(hours=5, minutes=30)

    if dt.isna().any():
        raise ValueError(f"Failed to parse {dt.isna().sum()} timestamps")
    return dt


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized haversine great-circle distance in kilometers."""
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def load_raw():
    """Load train, test, and sample_submission CSVs."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    return train, test, sample


def harmonize(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize schemas across the 3 merged partner systems without losing partner metadata."""
    out = df.copy()
    out["partner"] = detect_partner(out["order_time"])
    out["dt_ist"] = parse_order_time_ist(out["order_time"], out["partner"])
    out["vehicle"] = out["rider_vehicle"].str.lower().map(VEHICLE_MAP)
    out["payment"] = out["payment_method"].str.lower().map(PAYMENT_MAP)
    if out["vehicle"].isna().any():
        raise ValueError(f"Unmapped vehicles: {out.loc[out['vehicle'].isna(), 'rider_vehicle'].unique()}")
    if out["payment"].isna().any():
        raise ValueError(f"Unmapped payments: {out.loc[out['payment'].isna(), 'payment_method'].unique()}")
    out["dist_km"] = haversine_km(
        out["restaurant_lat"].to_numpy(),
        out["restaurant_lon"].to_numpy(),
        out["drop_lat"].to_numpy(),
        out["drop_lon"].to_numpy(),
    )
    return out


def get_or_create_folds(train_h: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Create deterministic StratifiedKFold (partner × target quantile bins) and cache to disk."""
    fold_path = ARTIFACTS_DIR / f"folds_{n_splits}_seed{seed}.npy"
    if fold_path.exists():
        folds = np.load(fold_path)
        if len(folds) == len(train_h):
            return folds
    y_bin = pd.qcut(train_h[TARGET_COL], q=10, labels=False, duplicates="drop").astype(str)
    strata = train_h["partner"].astype(str) + "_" + y_bin
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(train_h), dtype=np.int32)
    for f, (_, val_idx) in enumerate(skf.split(train_h, strata)):
        folds[val_idx] = f
    np.save(fold_path, folds)
    return folds


def score_oof(y_true: np.ndarray, oof_pred: np.ndarray, partner: pd.Series | None = None) -> dict:
    """Compute overall and per-partner RMSE."""
    res = {"overall": float(root_mean_squared_error(y_true, oof_pred))}
    if partner is not None:
        p = np.asarray(partner)
        for name in sorted(np.unique(p)):
            m = p == name
            res[name] = float(root_mean_squared_error(y_true[m], oof_pred[m]))
    return res


def log_experiment(name: str, scores: dict, notes: str = "", extra: dict | None = None) -> None:
    """Append experiment metrics as a structured JSON line for full auditability."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "scores": {k: round(v, 5) for k, v in scores.items()},
        "notes": notes,
    }
    if extra:
        record["extra"] = extra
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def save_and_validate_submission(test_ids: pd.Series, preds: np.ndarray, out_path: Path) -> dict:
    """Save submission CSV and run strict portal compliance checks."""
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    preds = np.asarray(preds, dtype=np.float64)
    if len(preds) != len(sample):
        raise ValueError(f"Row count mismatch: {len(preds)} vs {len(sample)}")
    if not np.all(np.isfinite(preds)):
        raise ValueError("Predictions contain NaN or Inf!")
    if not np.array_equal(np.asarray(test_ids), sample[ID_COL].to_numpy()):
        raise ValueError("test IDs do not match sample_submission.csv order exactly!")

    sub = pd.DataFrame({ID_COL: sample[ID_COL].to_numpy(), TARGET_COL: np.round(preds, 4)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)

    size_bytes = out_path.stat().st_size
    if size_bytes >= 5 * 1024 * 1024:
        raise ValueError(f"File exceeds 5 MB portal limit: {size_bytes} bytes")

    # Reload and verify exact schema
    chk = pd.read_csv(out_path)
    assert list(chk.columns) == [ID_COL, TARGET_COL], f"Bad columns: {list(chk.columns)}"
    assert len(chk) == len(sample)
    assert chk[TARGET_COL].isna().sum() == 0
    assert chk[ID_COL].nunique() == len(sample)

    return {
        "path": str(out_path),
        "rows": len(chk),
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "min": round(float(chk[TARGET_COL].min()), 3),
        "mean": round(float(chk[TARGET_COL].mean()), 3),
        "std": round(float(chk[TARGET_COL].std()), 3),
        "max": round(float(chk[TARGET_COL].max()), 3),
    }
