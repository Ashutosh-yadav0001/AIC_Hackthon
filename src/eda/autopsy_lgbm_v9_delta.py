"""NUCLEAR REVERSE-ENGINEERING: Inspect `delta = l2_lgbm_v9 - v9_physics` (the exact -0.086 RMSE function!)

Why did a 99-feat ZERO-ECHO tree gain -0.079 on P1, -0.086 on P2_unm, -0.089 on P2_mrg, -0.037 on P3?
1. Print distribution & biggest |delta| rows!
2. Inspect 1D curves of `delta` vs top 15 features (`rs_dh_pd`, `cs_dh_pd`, `rs_exp_180`, `city_vol_pm60m`, `hour_float` @ 15-min, `cs_dt_prev`, `cs_dt_next`, `items_count`, `dist_clean_km`).
3. Fit a shallow depth-3 decision tree to `delta` to print the EXACT rules!
4. Check `15-min` (96-bin!) clock curve across all 24 hours on `y - v9` (did we misplace 14:30 -> 14:15 / 14:00, etc.?!)!
5. Check `city_vol_pm60m` vs `y - v9` AND **`rs_dh_pd - cs_dh_pd`** (WAIT: WHY was `rs_dh_pd` gain #1 = 115,436 even ABOVE `cs_dh_pd` = 109,428?!)!
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from ..config import ARTIFACTS_DIR, TARGET_COL
from ..level2_features import build_clean_l2_tables


def main():
    X_tr, X_te, _, _, v9, _, y, folds, partner, _ = build_clean_l2_tables("v9_physics")
    l9 = np.load(ARTIFACTS_DIR / "oof_l2_lgbm_v9.npy")
    delta = l9 - v9
    r9 = y - v9
    print(f"delta = l2_lgbm_v9 - v9: std={delta.std():.3f}, min={delta.min():.2f}, max={delta.max():.2f}, corr(delta, r9)={np.corrcoef(delta, r9)[0,1]:.4f}")
    print(f"  quantiles: {np.round(np.quantile(delta, [0.001,0.01,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99,0.999]), 2)}")
    print(f"  mean(delta^2) = {np.mean(delta**2):.4f}  (RMSE gain^2 = {np.mean(r9**2) - np.mean((y-l9)**2):.4f})")

    # 1. Shallow variance breakdown of `delta` by feature!
    print("\n=== 1. TOP 20 FEATURES BY CORRELATION WITH `delta` & `|delta|` ===")
    rows = []
    for c in X_tr.columns:
        x = X_tr[c].to_numpy(np.float64)
        ok = np.isfinite(x)
        if ok.sum() > 100 and np.std(x[ok]) > 1e-12:
            rows.append((c, np.corrcoef(x[ok], delta[ok])[0, 1], np.corrcoef(x[ok], np.abs(delta[ok]))[0, 1]))
    df_c = pd.DataFrame(rows, columns=["col", "c_d", "c_abs"])
    print("  By |corr(col, delta)|:\n", df_c.reindex(df_c["c_d"].abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False))
    print("\n  By |corr(col, |delta|)|:\n", df_c.reindex(df_c["c_abs"].abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False))

    # 2. Check **TOP 25 BIGGEST |delta| ROWS**!!
    print("\n=== 2. TOP 20 BIGGEST |delta| ROWS (WHAT IS L2 FIXING?!) ===")
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, _, _ = pickle.load(f)
    show = tr[["partner", "vehicle", "cuisine", "day_idx_int", "hour_float", "dist_clean_km", "items_count", "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "rs_dh_pd", "is_p2_merged", "city_dh_vol_ratio", "rs_exp_180", "delivery_minutes"]].copy()
    show["v9"] = v9.round(1); show["l9"] = l9.round(1); show["delta"] = delta.round(2); show["r9"] = r9.round(1)
    print(show.reindex(np.abs(delta).argsort()[::-1][:20]).to_string())

    # 3. FIT DEPTH-4 DECISION TREE TO `delta`!
    print("\n=== 3. DEPTH-4 TREE RULES ON `delta = l2_lgbm_v9 - v9` ===")
    cols = [c for c in X_tr.columns]
    X_np = X_tr.fillna(-999.0).to_numpy(np.float32)
    dt = DecisionTreeRegressor(max_depth=4, min_samples_leaf=500, random_state=42)
    dt.fit(X_np, delta)
    print(f"  Depth-4 tree R2 on delta = {dt.score(X_np, delta):.4f}")
    print(export_text(dt, feature_names=cols, decimals=2))

    # 4. CHECK **EXACT 15-MIN (96-BIN!) CLOCK CURVE** ON `r9` & `delta`!!
    print("\n=== 4. 15-MIN CLOCK BINS WHERE |mean(delta)| > 0.35 OR |mean(r9)| > 0.35 ===")
    q15 = np.clip((tr["hour_float"].to_numpy() * 4.0).astype(int), 0, 95)
    g15 = pd.DataFrame({"q": q15, "r9": r9, "d": delta, "p": partner}).groupby("q").agg(n=("r9", "size"), r9=("r9", "mean"), d=("d", "mean"))
    g15_big = g15[(g15["r9"].abs() > 0.30) | (g15["d"].abs() > 0.30)]
    for q, r in g15_big.iterrows():
        print(f"  {q//4:02d}:{(q%4)*15:02d} (n={int(r['n']):4d}): r9={r['r9']:+5.2f} | delta={r['d']:+5.2f}")

    # 5. **WHOA**: CHECK `delta` BY `is_p2_merged`, `items_count`, `vehicle`, `partner`!
    print("\n=== 5. `mean(delta)` AND `std(delta)` BY `partner`, `vehicle`, `items_count`, `is_p2_merged`, `is_rain` ===")
    tr["d"] = delta; tr["r9"] = r9; tr["is_rain"] = (tr["city_day_vol_ratio"] > 1.2).astype(int)
    for col in ["partner", "vehicle", "items_count", "is_p2_merged", "is_rain", "payment", "cuisine"]:
        print(f"  {col}:", tr.groupby(col)["d"].agg(n="size", m="mean", sd="std").round(3).to_string())

    # 6. **WAIT A SECOND**: Check **EXACT `std(delta)` BY `rs_dt_prev < 15` / `rs_dh_pd` / `rs_prev_dist` / `city_vol_pm60m` / `rs_dh_pd - cs_dh_pd`**!
    print("\n=== 6. CHECK `delta` ON `items_count >= 6` vs `1..5` AND `|r9| > 10` ===")
    print("  items >= 6: n=", (tr["items_count"] >= 6).sum(), "mean r9=", r9[tr["items_count"] >= 6].mean().round(2), "mean d=", delta[tr["items_count"] >= 6].mean().round(2))
    print("  Variance of `delta` explained by SINGLE features (decile means std):")
    stds = []
    for c in X_tr.columns:
        try:
            q = pd.qcut(X_tr[c], 10, duplicates="drop")
            m_std = pd.Series(delta).groupby(q, observed=False).mean().std()
            stds.append((c, m_std))
        except Exception:
            pass
    for c, s in sorted(stds, key=lambda x: -x[1])[:20]:
        print(f"    {c:24s}: decile_mean_std(delta) = {s:.3f}")


if __name__ == "__main__":
    main()
