"""1. Deep-dive R126 (8.2% of ALL MSE, skew=-1.28) & R38 (skew=-2.54) & R104 & R1!
   Does R126 contain 1 super-fast rider (~0.25x) or 1 bimodal rider (0.5/2.1)?
   Check mean(res) and mean(lr) by ry_km, rest_id, hour, and chain_id!
2. Run a 5-fold LightGBM classifier on pooled 9 bimodal riders (2,502 orders)
   to verify ONCE AND FOR ALL whether `is_slow` (32%) has ANY hidden nonlinear trigger!
3. Check the EXACT variance ratio of `R126` mean(res) by `ry_km`, `hour`, `rest_id`, `chain_id`!
"""
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y; df["v8"] = v8; df["res"] = y - v8; df["trv"] = trv
    df["lr"] = np.where(trv > 8.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["r_jit"] = np.hypot((df["restaurant_lat"] - df["r_lat_c"]) * 111.0, (df["restaurant_lon"] - df["r_lon_c"]) * 106.4)
    df["d_jit"] = np.hypot((df["drop_lat"] - df["d_lat_c"]) * 111.0, (df["drop_lon"] - df["d_lon_c"]) * 106.4)
    df["ts_sec"] = df["dt_ist"].dt.second
    df["id_num"] = pd.to_numeric(df["id"].astype(str).str.replace(r"\D+", "", regex=True), errors="coerce").fillna(-1)

    # 1. R126: IS mean(res) AND mean(lr) STRONGLY PREDICTABLE?!
    print("=== 1. R126 (P2_DMY merged scooter, 8.19% of ALL MSE!) ===")
    s126 = df[df["true_rider_id"] == 126].copy()
    s126["f60"] = (s126["lr"] < 0.60).astype(float)
    s126["s145"] = (s126["lr"] > 1.45).astype(float)
    print(f"  n={len(s126)}, RMSE={np.sqrt(np.mean(s126['res']**2)):.3f}, skew={s126['res'].skew():+.3f}")
    print("  By ry_km bins:")
    print(s126.groupby(pd.cut(s126["ry_km"], [-16, -6, -3, 0, 3, 6, 16]), observed=False).agg(
        n=("res", "size"), m_res=("res", "mean"), m_lr=("lr", "mean"), f60=("f60", "mean"), s145=("s145", "mean"), rmse=("res", lambda s: np.sqrt(np.mean(s**2)))
    ).round(3).to_string())
    print("\n  By hour bins:")
    print(s126.groupby(pd.cut(s126["hour_float"], [0, 9, 12, 15, 18, 21, 24]), observed=False).agg(
        n=("res", "size"), m_res=("res", "mean"), m_lr=("lr", "mean"), f60=("f60", "mean"), s145=("s145", "mean"), rmse=("res", lambda s: np.sqrt(np.mean(s**2)))
    ).round(3).to_string())
    print("\n  By rest_id (n>=15) sorted by m_res:")
    gr126 = s126.groupby("rest_id").agg(n=("res", "size"), m_res=("res", "mean"), m_lr=("lr", "mean"), f60=("f60", "mean"), s145=("s145", "mean"), ry=("ry_km", "mean"))
    print(gr126[gr126["n"] >= 15].sort_values("m_res").head(10).round(3).to_string())
    print("  Highest m_res:\n", gr126[gr126["n"] >= 15].sort_values("m_res", ascending=False).head(8).round(3).to_string())
    # Check chain-level mean(lr) distribution for chains with >= 4 orders!
    sc = s126[s126["lr"].notna()].groupby("chain_id").agg(n=("lr", "size"), m_lr=("lr", "mean"), m_res=("res", "mean"), f60=("f60", "mean"), ry=("ry_km", "mean"))
    scb = sc[sc["n"] >= 4]
    print(f"\n  R126 Hungarian chains (n>=4, k={len(scb)}): m_lr quantiles = {np.round(np.quantile(scb['m_lr'], [0.05,0.1,0.2,0.5,0.8,0.9,0.95]), 2)}")
    print(f"    chains with m_lr < 0.7: {(scb['m_lr'] < 0.7).sum()} / {len(scb)} | m_lr > 1.3: {(scb['m_lr'] > 1.3).sum()} / {len(scb)}")
    print("  R126 chains with lowest m_lr:\n", scb.sort_values("m_lr").head(8).round(2).to_string())
    # WAIT: Check `mean(y)` of R126 rest_id=488 in OTHER riders vs R126!
    print("\n  Check ALL riders on R126's fast rest_ids [488, 491, 554, 445, 609]:")
    print(df[df["rest_id"].isin([488, 491, 554, 445, 609])].assign(is126=lambda d: d["true_rider_id"] == 126).groupby(["rest_id", "is126"]).agg(n=("res", "size"), m_res=("res", "mean"), m_lr=("lr", "mean")).round(3).to_string())

    # 2. Check ALL 10 merged P2_DMY groups: is mean(res) predictable from (ry_km, rx_km, hour, rest_id)?!
    print("\n=== 2. ALL 10 MERGED P2_DMY GROUPS: R2 OF PREDICTING `res` FROM (rx,ry,dx,dy,hr) VIA 5-FOLD LGBM! ===")
    p2_groups = sorted(df.loc[df["is_p2_merged"] == 1, "true_rider_id"].unique())
    feats_geo = ["rx_km", "ry_km", "dx_km", "dy_km", "r_rad_km", "d_rad_km", "hour_float", "dow", "dist_clean_km", "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_next", "trv"]
    for gid in p2_groups:
        sg = df[df["true_rider_id"] == gid].reset_index(drop=True)
        X = sg[feats_geo].to_numpy(np.float32)
        rr = sg["res"].to_numpy(np.float64)
        base_rmse = np.sqrt(np.mean(rr ** 2))
        oof = np.zeros(len(sg))
        for k in range(5):
            mv = (np.arange(len(sg)) % 5) == k
            mt = ~mv
            m = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=40, verbose=-1, random_state=42)
            m.fit(X[mt], rr[mt])
            oof[mv] = m.predict(X[mv])
        new_rmse = np.sqrt(np.mean((rr - oof) ** 2))
        print(f"  P2m G{gid:3d} ({sg['vehicle'].iloc[0]:10s}, n={len(sg):4d}, skew={pd.Series(rr).skew():+.2f}): base={base_rmse:.3f} -> geo+hr+chain LGBM={new_rmse:.3f} (delta={new_rmse-base_rmse:+.3f}!)")

    # 3. Check R38 (skew=-2.54) & R104 (skew=+0.94) & R1 (P3 bike) fine lr histogram!
    print("\n=== 3. FINE lr HISTOGRAM OF R126 (south vs north), R38, R104, R1 ===")
    edges = np.linspace(-0.2, 2.6, 29)
    for lbl, sub in [
        ("R126 ry < -2", df[(df["true_rider_id"] == 126) & (df["ry_km"] < -2) & df["lr"].notna()]),
        ("R126 ry > +2", df[(df["true_rider_id"] == 126) & (df["ry_km"] > 2) & df["lr"].notna()]),
        ("R126 hr 10-14", df[(df["true_rider_id"] == 126) & df["hour_float"].between(10, 14) & df["lr"].notna()]),
        ("R126 hr 18-22", df[(df["true_rider_id"] == 126) & df["hour_float"].between(18, 22) & df["lr"].notna()]),
        ("R38 ALL", df[(df["true_rider_id"] == 38) & df["lr"].notna()]),
        ("R104 ALL", df[(df["true_rider_id"] == 104) & df["lr"].notna()]),
        ("R1 P3 bike", df[(df["true_rider_id"] == 1) & df["lr"].notna()]),
    ]:
        cnt, _ = np.histogram(np.clip(sub["lr"].to_numpy(), -0.2, 2.6), bins=edges)
        print(f"  {lbl:16s} (n={len(sub):4d}, m_res={sub['res'].mean():+5.2f}, m_lr={sub['lr'].mean():.2f}): " + " ".join(f"{(a+b)/2:.1f}:{c}" for a, b, c in zip(edges[:-1], edges[1:], cnt) if c > 0))

    # 4. CHECK 5-FOLD LGBM ON ALL 9 BIMODAL RIDERS: DOES *ANY* NONLINEAR COMBINATION PREDICT `is_slow`?!
    print("\n=== 4. 5-FOLD LGBM CLASSIFIER FOR `is_slow` ON 9 BIMODAL RIDERS ===")
    b_rids = [20, 90, 91, 39, 33, 122, 34, 71, 92]
    sb = df[df["true_rider_id"].isin(b_rids) & df["lr"].notna()].copy()
    sb["is_slow"] = (sb["lr"] > 1.25).astype(int)
    # Add rich neighbor & rider-relative features!
    sb["dt_ratio"] = sb["cs_dt_next"] / np.maximum(1.0, sb["v8"])
    sb["idle_next"] = sb["cs_dt_next"] - sb["v8"]
    sb["idle_prev"] = sb["cs_dt_prev"] - sb["trv"]
    sb["dx_dist"] = sb["rx_km"] - sb["dx_km"]
    sb["dy_dist"] = sb["ry_km"] - sb["dy_km"]
    num_f = [c for c in sb.select_dtypes(include=[np.number]).columns if c not in ("delivery_minutes", "y", "v8", "res", "lr", "is_slow", "p")]
    X_b = sb[num_f].to_numpy(np.float32)
    y_b = sb["is_slow"].to_numpy(int)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof_p = np.zeros(len(sb))
    for mt, mv in skf.split(X_b, y_b):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, colsample_bytree=0.7, verbose=-1, random_state=42)
        clf.fit(X_b[mt], y_b[mt])
        oof_p[mv] = clf.predict_proba(X_b[mv])[:, 1]
    print(f"  9 bimodal riders (n={len(sb)}, slow={y_b.mean():.3f}): 5-fold LGBM AUC = {roc_auc_score(y_b, oof_p):.4f}!!")
    # Also train a direct regressor on `res` for 9 bimodal riders!
    oof_r = np.zeros(len(sb))
    rb = sb["res"].to_numpy(np.float64)
    for mt, mv in skf.split(X_b, y_b):
        reg = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.8, colsample_bytree=0.7, verbose=-1, random_state=42)
        reg.fit(X_b[mt], rb[mt])
        oof_r[mv] = reg.predict(X_b[mv])
    print(f"  9 bimodal riders: base RMSE = {np.sqrt(np.mean(rb**2)):.4f} -> LGBM = {np.sqrt(np.mean((rb-oof_r)**2)):.4f}")
    # Top 15 features from clf
    imp = pd.Series(clf.feature_importances_, index=num_f).sort_values(ascending=False).head(15)
    print("  Top 15 split counts:\n", imp.to_dict())

    # 5. CHECK IF `R126` & `R38` `fast` IS IN **PREV/NEXT ORDER** -> COMPARE `y_fast` OF `R126` TO `0.25x`!!
    print("\n=== 5. TEST IF R126 FAST ORDERS ARE REALLY A `~0.25x` RIDER! ===")
    s126_ok = s126[s126["lr"].notna()]
    f_m = s126_ok["lr"] < 0.60
    print(f"  R126 fast (n={f_m.sum()}): lr mean={s126_ok.loc[f_m,'lr'].mean():.3f}, sd={s126_ok.loc[f_m,'lr'].std():.3f} | res mean={s126_ok.loc[f_m,'res'].mean():.2f}")
    print(f"  R126 norm (n={(~f_m).sum()}): lr mean={s126_ok.loc[~f_m,'lr'].mean():.3f}, sd={s126_ok.loc[~f_m,'lr'].std():.3f} | res mean={s126_ok.loc[~f_m,'res'].mean():.2f}")


if __name__ == "__main__":
    main()
