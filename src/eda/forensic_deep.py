"""Phase 1b: Pinpoint exact mathematical structure of river/bridges, weather, riders, restaurants, drops, queues."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import DBSCAN

from ..config import FIGURES_DIR, TARGET_COL
from ..utils import harmonize, haversine_km, load_raw


def assign_entities(full: pd.DataFrame):
    """Exact latent Restaurant, Rider, and Drop cluster assignment (unsupervised inputs only)."""
    lat0 = 16.52
    cos_lat = np.cos(np.radians(lat0))

    # Restaurants: (partner, cuisine, 45m DBSCAN) split by rrat gap > 0.05 to split the 3 mall collisions
    rmx = (full["restaurant_lon"].to_numpy() - 75.04) * 111320.0 * cos_lat
    rmy = (full["restaurant_lat"].to_numpy() - lat0) * 111320.0
    rcoords = np.column_stack([rmx, rmy])
    rest_id = np.full(len(full), -1, dtype=np.int32)
    nid = 0
    for (p, cui), idx in full.groupby(["partner", "cuisine"]).groups.items():
        idx_arr = np.asarray(idx)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[idx_arr])
        for sub_l in np.unique(lbl):
            m = idx_arr[lbl == sub_l]
            rr = full["restaurant_rating"].to_numpy()[m]
            # Split only if distinct rating cluster (>0.15 jump)
            if rr.max() - rr.min() > 0.15:
                rl = DBSCAN(eps=0.10, min_samples=1).fit_predict(rr[:, None])
                for s2 in np.unique(rl):
                    rest_id[m[rl == s2]] = nid
                    nid += 1
            else:
                rest_id[m] = nid
                nid += 1

    # Drops: 50m DBSCAN
    dmx = (full["drop_lon"].to_numpy() - 75.04) * 111320.0 * cos_lat
    dmy = (full["drop_lat"].to_numpy() - lat0) * 111320.0
    drop_id = DBSCAN(eps=50.0, min_samples=1).fit_predict(np.column_stack([dmx, dmy]))

    # Riders: exact (partner, vehicle, age_str, vrat_str)
    age_s = full["rider_age"].fillna(-1).astype(int).astype(str)
    rider_key = full["partner"].astype(str) + "|" + full["vehicle"].astype(str) + "|" + age_s + "|" + full["rider_rating"].astype(str)
    return rest_id, drop_id, rider_key


def main():
    tr_raw, te_raw, _ = load_raw()
    tr = harmonize(tr_raw)
    te = harmonize(test_raw := te_raw)
    n_tr = len(tr)
    full = pd.concat([tr.assign(is_test=0), te.assign(is_test=1)], ignore_index=True)
    rest_id, drop_id, rider_key = assign_entities(full)
    full["rest_id"] = rest_id
    full["drop_id"] = drop_id
    full["rider_key"] = rider_key
    full["date"] = full["dt_ist"].dt.floor("D")
    full["hour"] = full["dt_ist"].dt.hour

    tr_df = full.iloc[:n_tr].copy()
    print(f"Entities: {tr_df['rest_id'].nunique()} train restaurants (test coverage: {full.iloc[n_tr:]['rest_id'].isin(set(tr_df['rest_id'])).mean():.4%}), "
          f"{full['drop_id'].nunique()} drop clusters, {full['rider_key'].nunique()} rider keys")

    # Quick alternating decomposition (just for EDA diagnostics, NO CV claims!)
    y = tr_df[TARGET_COL].to_numpy(dtype=np.float64)
    dist = tr_df["dist_km"].to_numpy()
    # Rough vehicle pace
    veh_map = {"motorcycle": 4.2, "scooter": 5.5, "ev": 6.2, "bicycle": 8.8}
    vp = tr_df["vehicle"].map(veh_map).to_numpy()
    rest_eff = pd.Series(0.0, index=tr_df.index)
    rider_eff = pd.Series(0.0, index=tr_df.index)
    date_mult = pd.Series(1.0, index=tr_df.index)
    hour_mult = pd.Series(1.0, index=tr_df.index)

    # Fit simple additive rest + multiplicative day/hour on travel!
    for it in range(6):
        travel_est = vp * dist * date_mult.to_numpy() * hour_mult.to_numpy()
        res_r = y - travel_est - rider_eff.to_numpy()
        r_m = pd.Series(res_r, index=tr_df.index).groupby(tr_df["rest_id"]).transform("mean")
        rest_eff = r_m

        res_ri = (y - rest_eff.to_numpy()) - travel_est
        rider_eff = pd.Series(res_ri, index=tr_df.index).groupby(tr_df["rider_key"]).transform("mean")
        rider_eff -= rider_eff.mean()

        # Fit multiplicative day factor on (y - rest - rider) / (vp * dist * hour)
        num = y - rest_eff.to_numpy() - rider_eff.to_numpy()
        den = np.maximum(0.5, vp * dist * hour_mult.to_numpy())
        # Ridge-style ratio per date: sum(num*den)/sum(den^2)
        tmp = pd.DataFrame({"date": tr_df["date"], "num": num, "den": den})
        dm = tmp.groupby("date").apply(lambda g: (g["num"] * g["den"]).sum() / (g["den"] ** 2).sum(), include_groups=False)
        dm = dm / dm.median()
        date_mult = tr_df["date"].map(dm)

        den2 = np.maximum(0.5, vp * dist * date_mult.to_numpy())
        tmp2 = pd.DataFrame({"hour": tr_df["hour"], "num": num, "den": den2})
        hm = tmp2.groupby("hour").apply(lambda g: (g["num"] * g["den"]).sum() / (g["den"] ** 2).sum(), include_groups=False)
        hm = hm / hm.median()
        hour_mult = tr_df["hour"].map(hm)

    pred_eda = rest_eff.to_numpy() + rider_eff.to_numpy() + vp * dist * date_mult.to_numpy() * hour_mult.to_numpy()
    res = y - pred_eda
    print(f"Crude EDA alternating decomposition RMSE (in-sample diagnostic only): {np.sqrt(np.mean(res**2)):.4f}")

    # 1. Exact weather regime inspection!
    print("\n=== 1. ALL 120 DAYS MULTIPLIER (Top 30 + Bottom 10) ===")
    dm_sorted = dm.sort_values(ascending=False)
    for dt_v, m in dm_sorted.head(30).items():
        n_d = int((tr_df["date"] == dt_v).sum())
        n_te = int((full.iloc[n_tr:]["date"] == dt_v).sum())
        # Check hourly multiplier variance inside this day!
        s = tr_df[tr_df["date"] == dt_v].copy()
        s["rm"] = (y[tr_df["date"] == dt_v] - rest_eff[tr_df["date"] == dt_v].to_numpy() - rider_eff[tr_df["date"] == dt_v].to_numpy()) / np.maximum(1.0, vp[tr_df["date"] == dt_v] * dist[tr_df["date"] == dt_v] * hour_mult[tr_df["date"] == dt_v].to_numpy())
        am = s[s["hour"] < 12]["rm"].median()
        pm = s[s["hour"] >= 12]["rm"].median()
        print(f"  {dt_v.strftime('%Y-%m-%d')} ({dt_v.strftime('%a')}): mult={m:.3f} (AM={am:.2f}, PM={pm:.2f}), n_tr={n_d:3d}, n_te={n_te:3d}")
    print("  ...")
    for dt_v, m in dm_sorted.tail(5).items():
        print(f"  {dt_v.strftime('%Y-%m-%d')} ({dt_v.strftime('%a')}): mult={m:.3f}")
    print(f"  Days with mult > 1.35: {(dm > 1.35).sum()}, [1.10, 1.35]: {((dm >= 1.10) & (dm <= 1.35)).sum()}, < 1.10: {(dm < 1.10).sum()}")

    # Check if weather is EVEN BETTER captured as additive OR multiplicative with prep/bridge!
    print("\n=== 1b. HOURLY TRAVEL MULTIPLIER (IST) ===")
    print({int(k): round(float(v), 3) for k, v in hm.sort_index().items()})

    # 2. RAZOR-SHARP RIVER & BRIDGE MAP using de-weathered, de-restauranted, de-ridered residuals!
    tr_df["res"] = res
    tr_df["ratio_travel"] = (y - rest_eff.to_numpy() - rider_eff.to_numpy()) / np.maximum(1.0, vp * dist * date_mult.to_numpy() * hour_mult.to_numpy())
    # Fit exact river line by searching slope & intercept for crossing jump on `res`!
    rlon = tr_df["restaurant_lon"].to_numpy()
    rlat = tr_df["restaurant_lat"].to_numpy()
    dlon = tr_df["drop_lon"].to_numpy()
    dlat = tr_df["drop_lat"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    # (a) Crossing residual map using CLEAN residuals!
    lons = np.linspace(74.96, 75.12, 49)
    lats = np.linspace(16.41, 16.63, 45)
    mat = np.full((len(lats) - 1, len(lons) - 1), np.nan)
    for j in range(len(lons) - 1):
        xc = 0.5 * (lons[j] + lons[j + 1])
        cross = (np.minimum(rlon, dlon) <= xc) & (np.maximum(rlon, dlon) >= xc) & (np.abs(dlon - rlon) > 1e-6)
        t = np.zeros_like(rlon)
        t[cross] = (xc - rlon[cross]) / (dlon[cross] - rlon[cross])
        yc = rlat + t * (dlat - rlat)
        for i in range(len(lats) - 1):
            m = cross & (yc >= lats[i]) & (yc < lats[i + 1])
            if m.sum() >= 30:
                mat[i, j] = res[m].mean()
    im = axes[0].imshow(mat, origin="lower", aspect="auto", extent=[lons[0], lons[-1], lats[0], lats[-1]], cmap="RdYlBu_r", vmin=-3, vmax=15)
    plt.colorbar(im, ax=axes[0], label="Clean residual (min)")
    axes[0].set_title("Clean Crossing Residual (After Rest/Rider/Weather)")
    axes[0].set_xlabel("lon"); axes[0].set_ylabel("lat")

    # (b) Find EXACT line separating two banks: grid search (angle, offset) maximizing crossing residual mean!
    # Parameterize river line: (lon - 75.045)*cos(phi) - (lat - 16.525)*sin(phi) = d0
    # Wait: slope lat vs lon ≈ 2.0 => tan(theta)=2 => normal is (-2, 1)/sqrt(5)
    best_line = None
    cos_lat = np.cos(np.radians(16.52))
    rx = (rlon - 75.045) * 111.32 * cos_lat
    ry = (rlat - 16.525) * 111.32
    dx = (dlon - 75.045) * 111.32 * cos_lat
    dy = (dlat - 16.525) * 111.32
    best_score = -1
    for deg in np.arange(0, 180, 5):
        th = np.radians(deg)
        nx, ny = -np.sin(th), np.cos(th)  # normal to line at angle deg
        sr = rx * nx + ry * ny
        sd = dx * nx + dy * ny
        for c in np.arange(-2.0, 2.01, 0.25):
            cr = (sr - c) * (sd - c) < 0
            if cr.sum() > 2000:
                sc = res[cr].mean() * np.sqrt(cr.sum())
                if sc > best_score:
                    best_score = sc
                    best_line = (deg, c, int(cr.sum()), float(res[cr].mean()))
    print(f"\n=== 2. BEST STRAIGHT RIVER LINE (angle deg from East, normal offset km, n_cross, mean_res) ===")
    print(" ", best_line)
    deg, c_off, _, _ = best_line
    th = np.radians(deg)
    nx, ny = -np.sin(th), np.cos(th)
    ux, uy = np.cos(th), np.sin(th)
    sr = rx * nx + ry * ny - c_off
    sd = dx * nx + dy * ny - c_off
    cr = sr * sd < 0
    # Position along river (km) where each straight segment crosses the river line!
    t_cross = np.zeros_like(sr)
    t_cross[cr] = sr[cr] / (sr[cr] - sd[cr])
    cx_km = rx + t_cross * (dx - rx)
    cy_km = ry + t_cross * (dy - ry)
    s_along = cx_km * ux + cy_km * uy  # km along river!
    clon = cx_km / (111.32 * cos_lat) + 75.045
    clat = cy_km / 111.32 + 16.525

    axes[0].plot(clon[cr][::50], clat[cr][::50], "k.", ms=0.5, alpha=0.3)

    # Profile along the river! (Bridges = sharp dips to 0!!)
    bins = np.linspace(-10, 10, 41)
    mids = 0.5 * (bins[:-1] + bins[1:])
    prof_m = []
    prof_n = []
    print("\n=== 2b. BRIDGE PROFILE ALONG RIVER LINE (s_along km -> mean clean res) ===")
    for i in range(len(mids)):
        m = cr & (s_along >= bins[i]) & (s_along < bins[i + 1])
        prof_n.append(int(m.sum()))
        prof_m.append(float(res[m].mean()) if m.sum() >= 20 else np.nan)
        if m.sum() >= 20:
            blon = (mids[i] * ux + c_off * nx) / (111.32 * cos_lat) + 75.045
            blat = (mids[i] * uy + c_off * ny) / 111.32 + 16.525
            print(f"  s={mids[i]:+5.2f} km ({blat:.4f}, {blon:.4f}): n={m.sum():4d}, mean_res={res[m].mean():+6.2f}, p50={np.median(res[m]):+6.2f}")
    axes[1].plot(mids, prof_m, "o-", color="#d62728")
    axes[1].axhline(0, color="gray", ls="--")
    axes[1].set_title("Clean Residual Along River Line (Dips = Bridges!)")
    axes[1].set_xlabel("Position along river (km)"); axes[1].set_ylabel("Mean residual (min)")

    # (c) Restaurant-level pure residual check & Drop-cluster residual check!
    rest_df = tr_df.groupby("rest_id").agg(
        n=("id", "size"),
        partner=("partner", "first"),
        cuisine=("cuisine", "first"),
        rrat=("restaurant_rating", "mean"),
        prep=("res", lambda s: s.mean()),
        lat=("restaurant_lat", "mean"),
        lon=("restaurant_lon", "mean"),
    )
    # Also compute actual rest_eff by partner & cuisine!
    tr_df["rest_eff"] = rest_eff
    print("\n=== 3. RESTAURANT BASE TIME BY PARTNER & CUISINE (CHECK PARTNER BIAS!) ===")
    piv = tr_df.groupby(["cuisine", "partner"])["rest_eff"].mean().unstack()
    print(piv.round(2).to_string())
    # Drop cluster variance AFTER removing rest/rider/weather!
    dc = tr_df.groupby("drop_id").agg(n=("id", "size"), m_res=("res", "mean"), lat=("drop_lat", "mean"), lon=("drop_lon", "mean"))
    dc_big = dc[dc["n"] >= 50]
    axes[2].hist(dc_big["m_res"], bins=30, edgecolor="white")
    axes[2].set_title(f"Drop Cluster Residual Mean (n>=50, k={len(dc_big)})")
    axes[2].set_xlabel("Mean residual (min)")
    print(f"\n=== 4. DROP CLUSTER SIGNAL (n>=50, k={len(dc_big)}) ===")
    print(f"  std(cluster mean res) = {dc_big['m_res'].std():.3f} (iid noise ~ {res.std()/np.sqrt(dc_big['n'].median()):.3f})")
    print("  Top 8 slowest drop clusters (n>=50):")
    print(dc_big.sort_values("m_res", ascending=False).head(8).round(3).to_string())
    print("  Top 5 fastest drop clusters (n>=50):")
    print(dc_big.sort_values("m_res").head(5).round(3).to_string())

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_river_bridges_and_drops.png", dpi=150)
    plt.close(fig)

    # 5. KITCHEN QUEUE / CONCURRENT RESTAURANT ORDER TEST!
    print("\n=== 5. RESTAURANT KITCHEN QUEUE & RIDER BATCHING TEST ===")
    all_ts = full[["rest_id", "dt_ist"]].copy()
    all_ts["ts_min"] = all_ts["dt_ist"].astype("int64") / 6e10
    # Compute count of other orders at same rest within ±15 min (using train+test timestamps!)
    order_q15 = np.zeros(len(full), dtype=np.int32)
    order_q30 = np.zeros(len(full), dtype=np.int32)
    for rid, grp in all_ts.groupby("rest_id"):
        idx = grp.index.to_numpy()
        t = grp["ts_min"].to_numpy()
        o = np.argsort(t)
        ts = t[o]
        lo15 = np.searchsorted(ts, ts - 15.0, side="left")
        hi15 = np.searchsorted(ts, ts + 15.0, side="right")
        lo30 = np.searchsorted(ts, ts - 30.0, side="left")
        hi30 = np.searchsorted(ts, ts + 30.0, side="right")
        order_q15[idx[o]] = (hi15 - lo15) - 1
        order_q30[idx[o]] = (hi30 - lo30) - 1
    tr_df["q15"] = order_q15[:n_tr]
    tr_df["q30"] = order_q30[:n_tr]
    print(f"  corr(clean_res, rest_queue_±15m) = {tr_df['res'].corr(tr_df['q15']):+.4f}")
    print(f"  corr(clean_res, rest_queue_±30m) = {tr_df['res'].corr(tr_df['q30']):+.4f}")
    print("  mean clean_res by q15 bucket:", tr_df.groupby(tr_df["q15"].clip(0, 5))["res"].agg(["count", "mean"]).round(2).to_dict())

    # Check city-wide concurrent orders ±15m vs clean residual!
    ts_all = np.sort(all_ts["ts_min"].to_numpy())
    tr_t = all_ts["ts_min"].to_numpy()[:n_tr]
    c_q15 = np.searchsorted(ts_all, tr_t + 15.0, "right") - np.searchsorted(ts_all, tr_t - 15.0, "left") - 1
    print(f"  corr(clean_res, city_queue_±15m) = {pd.Series(res).corr(pd.Series(c_q15)):+.4f}")

    # 6. Check RIDER overlap / batching (<25 min apart for same P1 rider) on CLEAN residual!
    p1 = tr_df[tr_df["partner"] == "P1_YMD"].copy()
    p1["ts_min"] = p1["dt_ist"].astype("int64") / 6e10
    p1 = p1.sort_values(["rider_key", "ts_min"])
    p1["prev_gap"] = p1.groupby("rider_key")["ts_min"].diff()
    print(f"\n=== 6. P1 RIDER CONSECUTIVE GAP TEST ===")
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 120), (120, 1e9)]:
        m = (p1["prev_gap"] >= lo) & (p1["prev_gap"] < hi)
        if m.sum() > 10:
            print(f"  gap [{lo:3.0f}, {hi:4.0f}) min: n={m.sum():5d}, mean_res={p1.loc[m, 'res'].mean():+6.2f}")

    # 7. Check P1 rider_key & P3 rider_key: are rider speed effects MULTIPLICATIVE or ADDITIVE?!
    print("\n=== 7. RIDER EFFECT: ADDITIVE vs MULTIPLICATIVE (P1_YMD, top 6 fastest vs slowest riders) ===")
    r_m = p1.groupby("rider_key").agg(n=("id", "size"), mr=("res", "mean"))
    r_m = r_m[r_m["n"] >= 100]
    p1_r = tr_df[tr_df["partner"] == "P1_YMD"].copy()
    p1_r["rider_eff"] = rider_eff[tr_df["partner"] == "P1_YMD"].to_numpy()
    p1_r["rest_eff"] = rest_eff[tr_df["partner"] == "P1_YMD"].to_numpy()
    p1_r["y_norst"] = p1_r[TARGET_COL] - p1_r["rest_eff"]
    p1_r["trav_b"] = p1_r["dist_km"] * p1_r["vehicle"].map(veh_map) * date_mult[tr_df["partner"] == "P1_YMD"].to_numpy() * hour_mult[tr_df["partner"] == "P1_YMD"].to_numpy()
    # Top 15% fastest riders vs bottom 15% slowest riders: regress y_norst on trav_b!
    q15, q85 = p1_r["rider_eff"].quantile(0.15), p1_r["rider_eff"].quantile(0.85)
    for lbl, sub in [("FAST riders (<=p15)", p1_r[p1_r["rider_eff"] <= q15]), ("SLOW riders (>=p85)", p1_r[p1_r["rider_eff"] >= q85])]:
        sl, ic, *_ = stats.linregress(sub["trav_b"], sub["y_norst"])
        print(f"  {lbl}: n={len(sub):5d}, intercept={ic:+6.2f}, slope_on_trav={sl:.3f}")

    # 8. Check P1 & P3 items_count, payment, order_value, restaurant_rating, rider_age on CLEAN residual!
    print("\n=== 8. CLEAN RESIDUAL vs REMAINING FEATURES (ALL TRAIN) ===")
    print("  payment:", tr_df.groupby("payment")["res"].mean().round(3).to_dict())
    print("  items_count:", tr_df.groupby(tr_df["items_count"].clip(1, 7))["res"].mean().round(3).to_dict())
    print("  corr(res, order_value):", round(float(tr_df["res"].corr(tr_df["order_value"])), 4))
    print("  corr(res, val/items):", round(float(tr_df["res"].corr(tr_df["order_value"] / tr_df["items_count"])), 4))
    print("  corr(res, restaurant_rating):", round(float(tr_df["res"].corr(tr_df["restaurant_rating"])), 4))
    print("  corr(res, rider_rating):", round(float(tr_df["res"].corr(tr_df["rider_rating"])), 4))
    print("  corr(res, rider_age):", round(float(tr_df["res"].corr(tr_df["rider_age"])), 4))
    print("  partner:", tr_df.groupby("partner")["res"].agg(["mean", "std"]).round(3).to_dict())

    # 9. Check P3_ISO rider_rating clustering — are riders in P3 exact fixed tuples or drifting?
    p3 = tr_df[tr_df["partner"] == "P3_ISO"].copy()
    p3_top = p3.groupby(["vehicle", "rider_age"]).size().idxmax()
    s3 = p3[(p3["vehicle"] == p3_top[0]) & (p3["rider_age"] == p3_top[1])]
    print(f"\n=== 9. P3_ISO RIDER CHECK {p3_top} ===")
    print(s3.groupby("rider_rating")["res"].agg(["count", "mean", "std"]).round(2).to_string())

    # 10. Check P1_YMD order_time rounding / DMY_HM missing rider_age!
    p2 = tr_df[tr_df["partner"] == "P2_DMY"]
    print(f"\n=== 10. P2_DMY MISSING rider_age CHECK ===")
    print(p2.groupby(p2["rider_age"].isna())["res"].agg(["count", "mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
