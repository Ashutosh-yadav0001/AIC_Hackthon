"""Phase 1 deep forensic EDA: adversarial val, river/bridges, latent entities, weather, tail."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import DBSCAN
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..config import FIGURES_DIR, ROOT_DIR, SEED, TARGET_COL
from ..utils import harmonize, load_raw


def run_adversarial_validation(tr: pd.DataFrame, te: pd.DataFrame) -> float:
    import lightgbm as lgb

    cols = ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "restaurant_rating", "rider_rating", "items_count", "order_value", "rider_age", "dist_km"]
    def build(df):
        x = df[cols].copy()
        x["day_idx"] = (df["dt_ist"] - pd.Timestamp("2026-10-01")).dt.total_seconds() / 86400.0
        x["hour"] = df["dt_ist"].dt.hour + df["dt_ist"].dt.minute / 60.0
        x["dow"] = df["dt_ist"].dt.dayofweek
        for c in ["partner", "cuisine", "vehicle", "payment"]:
            x[c] = df[c].astype("category")
        return x

    X = pd.concat([build(tr), build(te)], ignore_index=True)
    for c in ["partner", "cuisine", "vehicle", "payment"]:
        X[c] = X[c].astype("category")
    y = np.concatenate([np.zeros(len(tr)), np.ones(len(te))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    for ti, vi in skf.split(X, y):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
        m.fit(X.iloc[ti], y[ti])
        oof[vi] = m.predict_proba(X.iloc[vi])[:, 1]
    auc = float(roc_auc_score(y, oof))
    # Also check ID vs split correlation
    id_auc = float(roc_auc_score(y, np.concatenate([tr["id"].to_numpy(), te["id"].to_numpy()])))
    print(f"[Adversarial Val] Features AUC={auc:.4f} (0.50 = uniform random split), ID AUC={id_auc:.4f}")
    return auc


def analyze_restaurants(full: pd.DataFrame, n_tr: int):
    # Scale lat/lon to meters around 16.52°N
    lat0 = 16.52
    mx = (full["restaurant_lon"].to_numpy() - 75.04) * 111320.0 * np.cos(np.radians(lat0))
    my = (full["restaurant_lat"].to_numpy() - lat0) * 111320.0
    coords_m = np.column_stack([mx, my])

    # Check raw spatial DBSCAN (eps=35m) to inspect true jitter & multi-restaurant hubs
    db = DBSCAN(eps=35.0, min_samples=3).fit(coords_m)
    full = full.copy()
    full["raw_rcluster"] = db.labels_
    n_noise = int((db.labels_ == -1).sum())
    n_clust = int(db.labels_.max() + 1)

    # Check cuisine purity & partner exclusivity inside raw_rcluster
    valid = full[full["raw_rcluster"] >= 0]
    grp = valid.groupby("raw_rcluster")
    n_cuis = grp["cuisine"].nunique()
    n_part = grp["partner"].nunique()
    n_rrat_p1 = valid[valid["partner"] == "P1_YMD"].groupby("raw_rcluster")["restaurant_rating"].nunique()
    n_rrat_p2 = valid[valid["partner"] == "P2_DMY"].groupby("raw_rcluster")["restaurant_rating"].nunique()
    n_rrat_p3 = valid[valid["partner"] == "P3_ISO"].groupby("raw_rcluster")["restaurant_rating"].nunique()

    # Cluster strictly by (partner, cuisine) + DBSCAN eps=40m to count exact restaurants per partner
    part_counts = {}
    full["rest_id"] = -1
    next_id = 0
    jitter_stds = []
    for (p, cui), idx in full.groupby(["partner", "cuisine"]).groups.items():
        c_sub = coords_m[idx]
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(c_sub)
        # Split further by restaurant_rating ONLY if distinct clusters exist? First inspect!
        full.loc[idx, "rest_id"] = lbl + next_id
        next_id += int(lbl.max() + 1)
    tr_sub = full.iloc[:n_tr]
    te_sub = full.iloc[n_tr:]
    for p in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        sub = full[full["partner"] == p]
        g = sub.groupby("rest_id")
        multi_rrat = int((g["restaurant_rating"].nunique() > 1).sum())
        sizes = g.size()
        part_counts[p] = {
            "n_clusters": int(len(sizes)),
            "n_ge10": int((sizes >= 10).sum()),
            "n_multi_rrat": multi_rrat,
            "median_size": float(sizes.median()),
            "max_size": int(sizes.max()),
        }
        # Measure within-cluster coord std on pure big clusters
        big_pure = sizes[(sizes >= 50) & (g["restaurant_rating"].nunique() == 1)].index
        if len(big_pure) > 0:
            sb = sub[sub["rest_id"].isin(big_pure)]
            sx = sb.groupby("rest_id")["restaurant_lon"].std().median() * 111320.0 * np.cos(np.radians(lat0))
            sy = sb.groupby("rest_id")["restaurant_lat"].std().median() * 111320.0
            part_counts[p]["jitter_std_m_lon_lat"] = (round(float(sx), 2), round(float(sy), 2))

    # Check if P3_ISO rating actually drifts or has multiple restaurants at same (cuisine, 45m)!
    p3_multi = full[full["partner"] == "P3_ISO"].groupby("rest_id").agg(
        n=("id", "size"),
        n_rrat=("restaurant_rating", "nunique"),
        r_min=("restaurant_rating", "min"),
        r_max=("restaurant_rating", "max"),
    )
    p3_drift_sample = p3_multi[p3_multi["n_rrat"] > 1].sort_values("n", ascending=False).head(10)

    # Check if (partner, cuisine, 45m) overlaps train & test
    tr_ids = set(tr_sub["rest_id"])
    te_in_tr = te_sub["rest_id"].isin(tr_ids).mean()

    print(f"\n=== RESTAURANTS ===")
    print(f"Raw 35m DBSCAN: {n_clust} clusters, {n_noise} noise rows ({n_noise/len(full):.3%})")
    print(f"  >1 cuisine: {(n_cuis > 1).sum()}/{len(n_cuis)}, >1 partner: {(n_part > 1).sum()}/{len(n_part)}")
    print(f"  >1 rrat within P1={int((n_rrat_p1>1).sum())}, P2={int((n_rrat_p2>1).sum())}, P3={int((n_rrat_p3>1).sum())}")
    print(f"By (partner, cuisine, 45m DBSCAN): total={next_id}, test rows in train cluster={te_in_tr:.4%}")
    for k, v in part_counts.items():
        print(f"  {k}: {v}")
    if len(p3_drift_sample) > 0:
        print("  P3_ISO clusters with >1 rrat:")
        print(p3_drift_sample.to_string())

    # Check single-restaurant exact P3_ISO time vs rrat drift!
    big_p3 = p3_multi.sort_values("n", ascending=False).head(1).index[0]
    bp3 = full[full["rest_id"] == big_p3].sort_values("dt_ist")
    print(f"  Largest P3_ISO cluster rrat values: {bp3['restaurant_rating'].value_counts().head(5).to_dict()}")

    # Check partner bias AFTER controlling for shared-location restaurant!
    # Look for (cuisine, 45m) clusters that span >1 partner
    cross_res = []
    for cui, idx in full.groupby("cuisine").groups.items():
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(coords_m[idx])
        sub = full.loc[idx].copy()
        sub["loc_c"] = lbl
        for lc, g in sub.groupby("loc_c"):
            if g["partner"].nunique() >= 2:
                gt = g[g["id"].isin(full.iloc[:n_tr]["id"])]
                if gt["partner"].nunique() >= 2:
                    m = gt.groupby("partner")[TARGET_COL].agg(["count", "mean"])
                    d = gt.groupby("partner")["dist_km"].mean()
                    if (m["count"] >= 20).sum() >= 2:
                        cross_res.append((cui, len(gt), {p: (int(m.loc[p, "count"]), round(float(m.loc[p, "mean"] - 5 * d.loc[p]), 2)) for p in m.index if m.loc[p, "count"] >= 20}))
    print(f"  Shared (cuisine, 45m) multi-partner clusters (n>=20 each): {len(cross_res)}")
    for item in sorted(cross_res, key=lambda x: -x[1])[:8]:
        print("   ", item)

    return full["rest_id"].to_numpy()


def analyze_riders(full: pd.DataFrame, n_tr: int):
    tr = full.iloc[:n_tr].copy()
    print("\n=== RIDERS ===")
    for p in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        sub = tr[(tr["partner"] == p) & (tr["rider_age"].notna())].copy()
        sub["rkey"] = sub["vehicle"] + "_" + sub["rider_age"].astype(int).astype(str) + "_" + sub["rider_rating"].astype(str)
        # Check rating drift within (vehicle, age) for P3_ISO!
        va_n = sub.groupby(["vehicle", "rider_age"])["rider_rating"].nunique()
        print(f"  {p}: unique rkey={sub['rkey'].nunique()}, unique (veh,age)={len(va_n)}, max vrat per (veh,age)={int(va_n.max())}, median={float(va_n.median()):.1f}")
        if p == "P3_ISO":
            # Check correlation between time and rider_rating inside largest (veh, age)!
            top_va = sub.groupby(["vehicle", "rider_age"]).size().idxmax()
            s2 = sub[(sub["vehicle"] == top_va[0]) & (sub["rider_age"] == top_va[1])].sort_values("dt_ist")
            print(f"    P3 top (veh,age)={top_va} n={len(s2)} unique vrat={s2['rider_rating'].nunique()}: {s2['rider_rating'].value_counts().head(8).to_dict()}")
        if p == "P1_YMD":
            top_va = sub.groupby(["vehicle", "rider_age"]).size().idxmax()
            s2 = sub[(sub["vehicle"] == top_va[0]) & (sub["rider_age"] == top_va[1])]
            print(f"    P1 top (veh,age)={top_va} n={len(s2)} unique vrat={s2['rider_rating'].nunique()}: {s2['rider_rating'].value_counts().head(8).to_dict()}")

    # Check if rider_rating varies within exact (partner, vehicle, age) across TIME or is discrete static riders!
    # Check temporal correlation of residuals for same (partner, veh, age, vrat) vs same (partner, veh, age) diff vrat
    adj_all = tr[TARGET_COL] - 5.0 * tr["dist_km"]
    tr["adj"] = adj_all
    p1 = tr[tr["partner"] == "P1_YMD"].copy()
    p1["rkey"] = p1["vehicle"] + "_" + p1["rider_age"].astype(int).astype(str) + "_" + p1["rider_rating"].astype(str)
    # Check if rkey is restricted to a spatial zone (home zone) or city-wide!
    rstats = p1.groupby("rkey").agg(
        n=("id", "size"),
        mean_adj=("adj", "mean"),
        std_rlat=("restaurant_lat", "std"),
        std_rlon=("restaurant_lon", "std"),
        mean_rlat=("restaurant_lat", "mean"),
        mean_rlon=("restaurant_lon", "mean"),
    )
    print(f"  P1 rider spatial std median (lat, lon): ({rstats['std_rlat'].median():.4f}, {rstats['std_rlon'].median():.4f}) vs city ({p1['restaurant_lat'].std():.4f}, {p1['restaurant_lon'].std():.4f})")
    print(f"  P1 rider mean_adj range (n>=50): [{rstats[rstats['n']>=50]['mean_adj'].min():.2f}, {rstats[rstats['n']>=50]['mean_adj'].max():.2f}]")
    # Check order concurrency: can same P1 rkey have TWO orders within 10 minutes?!
    overlaps = 0
    total_pairs = 0
    for rk, g in p1.groupby("rkey"):
        ts = np.sort(g["dt_ist"].astype("int64").to_numpy() / 6e10) # minutes
        if len(ts) >= 2:
            diffs = np.diff(ts)
            overlaps += int((diffs < 25).sum())
            total_pairs += len(diffs)
    print(f"  P1 same-rkey consecutive orders <25 min apart: {overlaps}/{total_pairs} ({overlaps/total_pairs:.3%})")


def analyze_drops(full: pd.DataFrame, n_tr: int):
    lat0 = 16.52
    mx = (full["drop_lon"].to_numpy() - 75.04) * 111320.0 * np.cos(np.radians(lat0))
    my = (full["drop_lat"].to_numpy() - lat0) * 111320.0
    coords_m = np.column_stack([mx, my])
    db = DBSCAN(eps=50.0, min_samples=5).fit(coords_m)
    lbl = db.labels_
    n_clust = int(lbl.max() + 1)
    n_noise = int((lbl == -1).sum())
    tr = full.iloc[:n_tr].copy()
    tr["dclust"] = lbl[:n_tr]
    tr["adj"] = tr[TARGET_COL] - 5.0 * tr["dist_km"]
    sizes = tr[tr["dclust"] >= 0].groupby("dclust").agg(
        n=("id", "size"),
        mean_adj=("adj", "mean"),
        lat=("drop_lat", "mean"),
        lon=("drop_lon", "mean"),
        std_lat_m=("drop_lat", lambda s: s.std() * 111320.0),
        std_lon_m=("drop_lon", lambda s: s.std() * 111320.0),
    ).sort_values("n", ascending=False)
    print(f"\n=== DROP CLUSTERS (50m DBSCAN) ===")
    print(f"Clusters={n_clust}, noise rows={n_noise}/{len(full)} ({n_noise/len(full):.2%}), median std_m=({sizes['std_lat_m'].median():.1f}, {sizes['std_lon_m'].median():.1f})")
    print("Top 12 drop clusters:")
    print(sizes.head(12).to_string())


def analyze_river_and_geometry(tr: pd.DataFrame, rest_id_tr: np.ndarray):
    # Compute de-confounded residual removing restaurant, cuisine, vehicle, rider_rating, items, payment, hour
    df = tr.copy()
    df["rest_id"] = rest_id_tr
    df["hour_int"] = df["dt_ist"].dt.hour
    # Simple baseline: per-vehicle slope + rest mean
    rm = df.groupby("rest_id")[TARGET_COL].transform("mean")
    df["raw_res"] = df[TARGET_COL] - 5.0 * df["dist_km"]
    # Subtract rest median residual
    rm2 = df.groupby("rest_id")["raw_res"].transform("mean")
    df["res"] = df["raw_res"] - rm2
    # Wait — restaurant could systematically cross the river more if on one side, so ALSO use raw y - veh_slope*dist - cuisine_mean - partner_mean!
    veh_sl = {"motorcycle": 4.25, "scooter": 5.88, "ev": 6.46, "bicycle": 9.22}
    df["v_est"] = df["dist_km"] * df["vehicle"].map(veh_sl)
    base_res = df[TARGET_COL] - df["v_est"]
    df["res_norst"] = base_res - df.groupby(["partner", "cuisine"])[TARGET_COL].transform(lambda s: (s - df.loc[s.index, "v_est"]).mean())

    # Plot 1: Navapur Map (restaurants, drops, partner colors, river crossing residuals!)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    ax = axes[0, 0]
    for p, col in [("P1_YMD", "#1f77b4"), ("P2_DMY", "#2ca02c"), ("P3_ISO", "#d62728")]:
        s = df[df["partner"] == p]
        ax.scatter(s["restaurant_lon"], s["restaurant_lat"], s=1.5, alpha=0.25, c=col, label=p)
    ax.set_title("Restaurant Locations by Partner")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(markerscale=5)

    ax = axes[0, 1]
    ax.scatter(df["drop_lon"], df["drop_lat"], s=1.0, alpha=0.12, c="#444444")
    ax.set_title("Drop Locations (Navapur)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    # 2D heatmap of midpoint residual!
    ax = axes[1, 0]
    mlon = 0.5 * (df["restaurant_lon"] + df["drop_lon"])
    mlat = 0.5 * (df["restaurant_lat"] + df["drop_lat"])
    hb = ax.hexbin(mlon, mlat, C=df["res_norst"], gridsize=35, cmap="RdYlBu_r", mincnt=15, vmin=-10, vmax=20)
    plt.colorbar(hb, ax=ax, label="Mean residual (min)")
    ax.set_title("Midpoint Mean Residual (No Restaurant Sub)")
    ax.set_xlabel("Mid Longitude"); ax.set_ylabel("Mid Latitude")

    # Crossing-segment residual heatmap: plot straight segments colored by residual for high-res (>+12 min) vs fast
    ax = axes[1, 1]
    slow = df[df["res_norst"] > 20].sample(min(1500, int((df["res_norst"] > 20).sum())), random_state=SEED)
    # Show grid of cross-vertical-line residual jump vs (lon, lat)!
    lons = np.linspace(74.96, 75.12, 33)
    lats = np.linspace(16.41, 16.63, 23)
    mat = np.full((len(lats) - 1, len(lons) - 1), np.nan)
    rlon = df["restaurant_lon"].to_numpy(); dlon = df["drop_lon"].to_numpy()
    rlat = df["restaurant_lat"].to_numpy(); dlat = df["drop_lat"].to_numpy()
    rv = df["res_norst"].to_numpy()
    # Sample midpoint of segment crossing each lon bin!
    for j in range(len(lons) - 1):
        xc = 0.5 * (lons[j] + lons[j + 1])
        cross = (np.minimum(rlon, dlon) <= xc) & (np.maximum(rlon, dlon) >= xc) & (np.abs(dlon - rlon) > 1e-6)
        t = np.zeros_like(rlon)
        t[cross] = (xc - rlon[cross]) / (dlon[cross] - rlon[cross])
        yc = rlat + t * (dlat - rlat)
        for i in range(len(lats) - 1):
            m = cross & (yc >= lats[i]) & (yc < lats[i + 1])
            if m.sum() >= 25:
                mat[i, j] = rv[m].mean()
    im = ax.imshow(mat, origin="lower", aspect="auto",
                   extent=[lons[0], lons[-1], lats[0], lats[-1]],
                   cmap="RdYlBu_r", vmin=-5, vmax=20)
    plt.colorbar(im, ax=ax, label="Crossing residual (min)")
    ax.set_title("River Tracer: Residual When Segment Crosses (lon, lat)")
    ax.set_xlabel("Crossing Longitude"); ax.set_ylabel("Crossing Latitude")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_navapur_map_and_river.png", dpi=150)
    plt.close(fig)

    # Print top river-crossing cells!
    print("\n=== RIVER TRACER PEAK CELLS (Crossing Residual > +10 min) ===")
    coords_peak = []
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]) and mat[i, j] >= 10.0:
                coords_peak.append((round(float(0.5*(lons[j]+lons[j+1])), 4), round(float(0.5*(lats[i]+lats[i+1])), 4), round(float(mat[i, j]), 2)))
    for x, y, v in sorted(coords_peak, key=lambda t: (t[1], t[0])):
        print(f"  lon={x:.4f}, lat={y:.4f} -> res={v:+.2f} min")

    # Also test N-S vs E-W crossing and check exact restaurant-controlled crossing residuals!
    print("\n=== RESTAURANT-CONTROLLED RIVER CROSSING CHECK ===")
    for xc in np.arange(75.00, 75.085, 0.01):
        cross = (np.minimum(rlon, dlon) <= xc) & (np.maximum(rlon, dlon) >= xc)
        t = np.where(cross & (np.abs(dlon - rlon) > 1e-6), (xc - rlon) / np.where(np.abs(dlon - rlon) > 1e-6, dlon - rlon, 1.0), 0.0)
        yc = rlat + t * (dlat - rlat)
        mid_cross = cross & (yc >= 16.45) & (yc <= 16.60)
        print(f"  lon={xc:.2f} (lat 16.45-16.60): n={mid_cross.sum():5d}, mean_res={df.loc[mid_cross, 'res'].mean():+6.2f} (norst={df.loc[mid_cross, 'res_norst'].mean():+6.2f})")

    # Check if crossing penalty depends on angle / detours (e.g., check specific lat slices at lon=75.035!)
    print("\n=== FINE LATITUDE PROFILE CROSSING lon=75.035 (RESTAURANT-CONTROLLED) ===")
    xc = 75.035
    cross = (np.minimum(rlon, dlon) <= xc) & (np.maximum(rlon, dlon) >= xc) & (np.abs(dlon - rlon) > 1e-6)
    t = np.zeros_like(rlon)
    t[cross] = (xc - rlon[cross]) / (dlon[cross] - rlon[cross])
    yc = rlat + t * (dlat - rlat)
    for la in np.arange(16.41, 16.62, 0.015):
        m = cross & (yc >= la) & (yc < la + 0.015)
        if m.sum() >= 30:
            print(f"  lat [{la:.3f}, {la+0.015:.3f}): n={m.sum():4d}, rest_res={df.loc[m, 'res'].mean():+6.2f}, norst={df.loc[m, 'res_norst'].mean():+6.2f}, mean_dist={df.loc[m, 'dist_km'].mean():.2f}")

    # Check optimal Manhattan rotation angle (street grid orientation)!
    print("\n=== OPTIMAL STREET GRID ROTATION (P1_YMD, motorcycle) ===")
    p1m = df[(df["partner"] == "P1_YMD") & (df["vehicle"] == "motorcycle")]
    dx = (p1m["drop_lon"].to_numpy() - p1m["restaurant_lon"].to_numpy()) * 111.32 * np.cos(np.radians(16.52))
    dy = (p1m["drop_lat"].to_numpy() - p1m["restaurant_lat"].to_numpy()) * 111.32
    yv = p1m[TARGET_COL].to_numpy()
    best_a, best_r = 0, -1
    for deg in range(0, 90, 5):
        th = np.radians(deg)
        man = np.abs(dx * np.cos(th) + dy * np.sin(th)) + np.abs(-dx * np.sin(th) + dy * np.cos(th))
        r = np.corrcoef(man, yv)[0, 1]
        if r > best_r:
            best_r, best_a = r, deg
    r_eucl = np.corrcoef(np.hypot(dx, dy), yv)[0, 1]
    print(f"  Eucl corr={r_eucl:.5f}, Best rotated Manhattan angle={best_a}° corr={best_r:.5f}")


def analyze_weather_and_time(tr: pd.DataFrame, te: pd.DataFrame):
    df = tr.copy()
    veh_sl = {"motorcycle": 4.25, "scooter": 5.88, "ev": 6.46, "bicycle": 9.22}
    df["v_est"] = df["dist_km"] * df["vehicle"].map(veh_sl)
    df["adj"] = df[TARGET_COL] - df["v_est"]
    df["adj"] -= df.groupby(["partner", "cuisine"])["adj"].transform("mean")
    df["date"] = df["dt_ist"].dt.floor("D")
    df["hour"] = df["dt_ist"].dt.hour
    df["adj_nh"] = df["adj"] - df.groupby("hour")["adj"].transform("mean")
    df["ratio"] = df[TARGET_COL] / np.maximum(5.0, df["v_est"] + 20.0)

    # Daily mean & std time series
    daily = df.groupby("date").agg(
        n=("id", "size"),
        mean_res=("adj_nh", "mean"),
        std_res=("adj_nh", "std"),
        mean_y=(TARGET_COL, "mean"),
        mean_ratio=("ratio", "mean"),
    )
    daily_p1 = df[df["partner"] == "P1_YMD"].groupby("date")["adj_nh"].mean()
    daily_p2 = df[df["partner"] == "P2_DMY"].groupby("date")["adj_nh"].mean()
    daily_p3 = df[df["partner"] == "P3_ISO"].groupby("date")["adj_nh"].mean()

    # Check hourly lag autocorrelations cleanly!
    dh = df.groupby(["date", "hour"]).agg(n=("id", "size"), res=("adj_nh", "mean")).reset_index()
    dh["dt_h"] = dh["date"] + pd.to_timedelta(dh["hour"], unit="h")
    s_dh = dh.set_index("dt_h")["res"].reindex(pd.date_range("2026-10-01", "2027-01-28 23:00:00", freq="h"))
    print("\n=== TEMPORAL AUTOCORRELATION OF DATE×HOUR RESIDUALS ===")
    for lag in [1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72, 168]:
        c = s_dh.autocorr(lag=lag)
        print(f"  lag={lag:3d}h -> autocorr={c:+.4f}")

    # Check within-day hourly distribution on a slow day (2026-11-24, 2026-10-23) vs fast day!
    print("\n=== HOURLY RESIDUAL PROFILE ON TOP 3 SLOWEST DAYS (Step/Rain Window Check!) ===")
    slow_days = daily.sort_values("mean_res", ascending=False).head(3).index
    for d in slow_days:
        sub = s_dh.loc[d : d + pd.Timedelta(hours=23)]
        vals = " ".join(f"{h:02d}:{sub.iloc[h]:+4.0f}" if np.isfinite(sub.iloc[h]) else f"{h:02d}:  ." for h in range(24))
        print(f"  {d.strftime('%Y-%m-%d')} (mean={daily.loc[d,'mean_res']:+.1f}): {vals}")
    fast_days = daily.sort_values("mean_res").head(2).index
    for d in fast_days:
        sub = s_dh.loc[d : d + pd.Timedelta(hours=23)]
        vals = " ".join(f"{h:02d}:{sub.iloc[h]:+4.0f}" if np.isfinite(sub.iloc[h]) else f"{h:02d}:  ." for h in range(24))
        print(f"  {d.strftime('%Y-%m-%d')} (mean={daily.loc[d,'mean_res']:+.1f}): {vals}")

    # Plot daily mean residual across 120 days colored by partner + hourly ACF + distribution
    fig, axes = plt.subplots(3, 1, figsize=(15, 11))
    ax = axes[0]
    ax.plot(daily.index, daily["mean_res"], color="black", lw=1.4, label="All")
    ax.plot(daily_p1.index, daily_p1.values, alpha=0.5, lw=0.9, label="P1_YMD")
    ax.plot(daily_p2.index, daily_p2.values, alpha=0.5, lw=0.9, label="P2_DMY")
    ax.plot(daily_p3.index, daily_p3.values, alpha=0.4, lw=0.8, label="P3_ISO")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title("Daily Mean De-trended Residual Across All 3 Partners (Oct 2026 – Jan 2027)")
    ax.set_ylabel("Residual (min)")
    ax.legend(ncol=4)

    ax = axes[1]
    ax.hist(daily["mean_res"], bins=30, edgecolor="white")
    ax.set_title("Distribution of Daily Mean Residual (Bimodal = Rain / Clear Regimes?)")
    ax.set_xlabel("Daily mean residual (min)")

    ax = axes[2]
    lags = list(range(1, 73))
    acfs = [s_dh.autocorr(lag=l) for l in lags]
    ax.bar(lags, acfs, color="#1f77b4")
    ax.set_title("Hourly Residual Autocorrelation (Lags 1–72 hours)")
    ax.set_xlabel("Lag (hours)"); ax.set_ylabel("Autocorrelation")
    ax.axvline(24, color="red", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(48, color="red", ls="--", lw=0.8, alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_weather_temporal_dynamics.png", dpi=150)
    plt.close(fig)

    # Check rain/surge effect: additive vs multiplicative with distance & vehicle!
    slow_set = set(daily[daily["mean_res"] > 5.0].index)
    fast_set = set(daily[daily["mean_res"] < -1.0].index)
    print(f"\n=== SLOW DAYS (>+5 min, n={len(slow_set)}) vs FAST DAYS (<-1 min, n={len(fast_set)}) ===")
    for v in ["bicycle", "ev", "scooter", "motorcycle"]:
        ss = df[(df["vehicle"] == v) & (df["date"].isin(slow_set))]
        sf = df[(df["vehicle"] == v) & (df["date"].isin(fast_set))]
        s_sl, s_in, *_ = stats.linregress(ss["dist_km"], ss[TARGET_COL])
        f_sl, f_in, *_ = stats.linregress(sf["dist_km"], sf[TARGET_COL])
        print(f"  {v:10s}: FAST int={f_in:5.2f} sl={f_sl:5.2f} | SLOW int={s_in:5.2f} sl={s_sl:5.2f} | Δint={s_in-f_in:+5.2f} ratio_sl={s_sl/f_sl:.3f}")

    # Check order volume vs daily mean residual (using train+test combined volume!)
    all_dt = pd.concat([tr[["dt_ist"]], te[["dt_ist"]]], ignore_index=True)
    vol_d = all_dt["dt_ist"].dt.floor("D").value_counts()
    aligned = daily.join(vol_d.rename("tot_vol"))
    print(f"  Daily tot_vol vs mean_res corr = {aligned['tot_vol'].corr(aligned['mean_res']):+.4f}")

    # Check day-of-week & spatial correlation of weather!
    df["dow"] = df["dt_ist"].dt.dayofweek
    print("  Day-of-week mean residual (adj_nh):", df.groupby("dow")["adj_nh"].mean().round(2).to_dict())
    print("  Daily mean_res > +5 min by month:", daily[daily["mean_res"] > 5.0].index.to_period("M").value_counts().sort_index().to_dict())
    print("  Total days by month:", daily.index.to_period("M").value_counts().sort_index().to_dict())

    # Check multiplicative heterogeneity: is residual std proportional to mean_y?
    oof_v0 = ROOT_DIR / "artifacts" / "oof_v0_lgbm.npy"
    if oof_v0.exists():
        p = np.load(oof_v0)
        err = df[TARGET_COL].to_numpy() - p
        bins = pd.qcut(p, 10)
        cal = pd.DataFrame({"pred": p, "y": df[TARGET_COL].to_numpy(), "err": err, "bin": bins}).groupby("bin", observed=True).agg(
            mean_pred=("pred", "mean"),
            mean_y=("y", "mean"),
            std_err=("err", "std"),
            skew_err=("err", lambda s: stats.skew(s)),
        )
        print("\n=== HETEROSCEDASTICITY & CALIBRATION (v0 LGBM OOF) ===")
        print(cal.round(3).to_string())


def main():
    train_raw, test_raw, _ = load_raw()
    tr = harmonize(train_raw)
    te = harmonize(test_raw)
    full = pd.concat([tr.assign(is_test=0), te.assign(is_test=1)], ignore_index=True)

    run_adversarial_validation(tr, te)
    rest_ids = analyze_restaurants(full, len(tr))
    analyze_riders(full, len(tr))
    analyze_drops(full, len(tr))
    analyze_river_and_geometry(tr, rest_ids[: len(tr)])
    analyze_weather_and_time(tr, te)


if __name__ == "__main__":
    main()
