"""Phase 1c: Micro-forensics on river curve, bridge coords, kitchen queue causality, 6 festival days, drop hubs."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import TARGET_COL
from ..forensic_deep import assign_entities
from ..utils import harmonize, haversine_km, load_raw


def main():
    tr_raw, te_raw, _ = load_raw()
    tr = harmonize(tr_raw)
    te = harmonize(te_raw)
    n_tr = len(tr)
    full = pd.concat([tr.assign(is_test=0), te.assign(is_test=1)], ignore_index=True)
    rest_id, drop_id, rider_key = assign_entities(full)
    full["rest_id"] = rest_id
    full["drop_id"] = drop_id
    full["rider_key"] = rider_key
    full["date"] = full["dt_ist"].dt.floor("D")
    full["hour"] = full["dt_ist"].dt.hour
    full["ts_min"] = full["dt_ist"].astype("int64") / 6e10

    # Also build physical location rest cluster (ignoring partner) to test cross-partner kitchen queue!
    from sklearn.cluster import DBSCAN
    cos_lat = np.cos(np.radians(16.52))
    rcoords = np.column_stack([
        (full["restaurant_lon"].to_numpy() - 75.04) * 111320.0 * cos_lat,
        (full["restaurant_lat"].to_numpy() - 16.52) * 111320.0,
    ])
    phys_rest = np.full(len(full), -1, dtype=np.int32)
    nid = 0
    for cui, idx in full.groupby("cuisine").groups.items():
        idx_arr = np.asarray(idx)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[idx_arr])
        phys_rest[idx_arr] = lbl + nid
        nid += int(lbl.max() + 1)
    full["phys_rest"] = phys_rest

    tr_df = full.iloc[:n_tr].copy()
    y = tr_df[TARGET_COL].to_numpy(dtype=np.float64)

    # Check exact AM/PM/Evening profile of the 6 medium days + 2026-11-08 (Diwali?) + normal days!
    veh_map = {"motorcycle": 4.2, "scooter": 5.5, "ev": 6.2, "bicycle": 8.8}
    vp = tr_df["vehicle"].map(veh_map).to_numpy()
    dist = tr_df["dist_km"].to_numpy()
    base_res = y - vp * dist
    # Remove restaurant mean quickly
    base_res = base_res - pd.Series(base_res, index=tr_df.index).groupby(tr_df["rest_id"]).transform("mean").to_numpy()
    # Remove hour mean from clear days
    clear_mask = ~tr_df["date"].isin(pd.to_datetime([
        "2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19",
        "2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27",
        "2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15",
        "2026-10-20","2026-12-25","2026-10-25","2026-12-31","2026-11-22","2026-11-07"
    ]))
    hm_clear = pd.Series(base_res[clear_mask]).groupby(tr_df.loc[clear_mask, "hour"].to_numpy()).mean()
    tr_df["res_c"] = base_res - tr_df["hour"].map(hm_clear).to_numpy()

    print("=== 1. HOURLY RESIDUAL ON THE 6 MEDIUM DAYS (PLUS DIWALI 11-08 & 10-03 RAIN) ===")
    for ds in ["2026-10-20", "2026-10-25", "2026-11-07", "2026-11-22", "2026-12-25", "2026-12-31", "2026-11-08", "2026-10-03"]:
        d = pd.Timestamp(ds)
        s = tr_df[tr_df["date"] == d].groupby("hour")["res_c"].mean()
        line = " ".join(f"{h:02d}:{s.get(h, np.nan):+4.0f}" if h in s.index else f"{h:02d}:  ." for h in range(24))
        print(f"  {ds} ({d.strftime('%a')}): {line}")

    print("\n=== 1b. CHECK SUB-DAY RAIN EVENTS ON THE 95 'CLEAR' DAYS ===")
    dh_cl = tr_df[clear_mask].groupby(["date", "hour"]).agg(n=("id", "size"), m=("res_c", "mean"))
    dh_big = dh_cl[dh_cl["n"] >= 20].sort_values("m", ascending=False)
    print("  Top 10 slowest date×hours inside 'clear' days (n>=20):")
    print(dh_big.head(10).round(2).to_string())
    print(f"  std(date×hour mean on clear days, n>=20) = {dh_big['m'].std():.3f} (iid ~ {tr_df.loc[clear_mask, 'res_c'].std()/np.sqrt(dh_big['n'].median()):.3f})")

    # 2. Check KITCHEN QUEUE causality (BEFORE vs AFTER `t`, per `rest_id` vs per `phys_rest`, and exact windows!)
    print("\n=== 2. KITCHEN QUEUE CAUSALITY TEST (BEFORE vs AFTER ORDER TIME) ===")
    res_q = tr_df.loc[clear_mask, "res_c"].to_numpy()
    idx_cl = tr_df.index[clear_mask].to_numpy()
    for group_col in ["rest_id", "phys_rest"]:
        for w in [5, 10, 15, 20, 30, 45, 60]:
            prev_c = np.zeros(len(full), dtype=np.int32)
            next_c = np.zeros(len(full), dtype=np.int32)
            for gid, grp in full.groupby(group_col):
                idx = grp.index.to_numpy()
                t = grp["ts_min"].to_numpy()
                o = np.argsort(t)
                ts = t[o]
                # Count strictly before in [t - w, t)
                lo = np.searchsorted(ts, ts - w, side="left")
                hi_self = np.searchsorted(ts, ts, side="left")
                prev_c[idx[o]] = hi_self - lo
                # Count strictly after in (t, t + w]
                lo_self = np.searchsorted(ts, ts, side="right")
                hi = np.searchsorted(ts, ts + w, side="right")
                next_c[idx[o]] = hi - lo_self
            # Check correlation & mean slope on clear days!
            cp = np.corrcoef(prev_c[idx_cl], res_q)[0, 1]
            cn = np.corrcoef(next_c[idx_cl], res_q)[0, 1]
            # Multiple regression [prev, next] to disentangle genuine causality vs rush-hour confound!
            X2 = np.column_stack([np.ones(len(idx_cl)), prev_c[idx_cl], next_c[idx_cl]])
            beta, *_ = np.linalg.lstsq(X2, res_q, rcond=None)
            print(f"  {group_col:9s} W={w:2d}m | corr(prev)={cp:+.4f}, corr(next)={cn:+.4f} | OLS b_prev={beta[1]:+.3f}, b_next={beta[2]:+.3f}")

    # 2b. Also check partner-specific vs cross-partner queue for `P2_DMY` (remember 5-min timestamp rounding!)
    print("\n=== 2c. CHECK SAME-RESTAURANT QUEUE FOR `P1_YMD` vs `P2_DMY` vs `P3_ISO` (W=30m) ===")
    prev30 = np.zeros(len(full), dtype=np.int32)
    next30 = np.zeros(len(full), dtype=np.int32)
    for gid, grp in full.groupby("rest_id"):
        idx = grp.index.to_numpy()
        t = grp["ts_min"].to_numpy()
        o = np.argsort(t); ts = t[o]
        prev30[idx[o]] = np.searchsorted(ts, ts, "left") - np.searchsorted(ts, ts - 30.0, "left")
        next30[idx[o]] = np.searchsorted(ts, ts + 30.0, "right") - np.searchsorted(ts, ts, "right")
    for p in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        m = clear_mask & (tr_df["partner"] == p).to_numpy()
        Xp = np.column_stack([np.ones(m.sum()), prev30[:n_tr][m], next30[:n_tr][m]])
        bp, *_ = np.linalg.lstsq(Xp, tr_df.loc[m, "res_c"].to_numpy(), rcond=None)
        print(f"  {p}: b_prev30={bp[1]:+.3f}, b_next30={bp[2]:+.3f}")

    # 3. FIT EXACT RIVER LINE + 3 (OR 2) BRIDGE COORDINATES VIA SCIPY OPTIMIZE!
    # Work on clear days motorcycle/all, de-restauranted!
    print("\n=== 3. EXACT RIVER + BRIDGE GEOMETRY FIT ===")
    # Convert to km relative to (16.52, 75.04)
    rx = (tr_df["restaurant_lon"].to_numpy() - 75.04) * 111.32 * cos_lat
    ry = (tr_df["restaurant_lat"].to_numpy() - 16.52) * 111.32
    dx = (tr_df["drop_lon"].to_numpy() - 75.04) * 111.32 * cos_lat
    dy = (tr_df["drop_lat"].to_numpy() - 16.52) * 111.32
    r_c = tr_df["res_c"].to_numpy()
    vp_arr = vp
    # Remove rider mean effect quickly for razor-sharp river residual
    r_c = r_c - pd.Series(r_c, index=tr_df.index).groupby(tr_df["rider_key"]).transform("mean").to_numpy()
    # Focus on clear days so rain factor ~ 1.0
    m_cl = clear_mask.to_numpy()
    rx_c, ry_c, dx_c, dy_c = rx[m_cl], ry[m_cl], dx[m_cl], dy[m_cl]
    d_dir = np.hypot(dx_c - rx_c, dy_c - ry_c)
    y_c = r_c[m_cl]
    v_c = vp_arr[m_cl]

    # Fit straight river line (deg, c_off) + K bridge positions (s_k along river) + bridge_scale
    def fit_k_bridges(k_init, name):
        def loss(params):
            deg, c_off, mult_d, toll = params[0], params[1], params[2], params[3]
            bs = params[4:]
            th = np.radians(deg)
            nx, ny = -np.sin(th), np.cos(th)
            ux, uy = np.cos(th), np.sin(th)
            sr = rx_c * nx + ry_c * ny - c_off
            sd = dx_c * nx + dy_c * ny - c_off
            cr = (sr * sd) < 0
            if cr.sum() < 500:
                return 1e9
            # Compute detour distance via closest bridge (bx, by) on river line!
            det = np.zeros_like(d_dir)
            r_cr_x, r_cr_y = rx_c[cr], ry_c[cr]
            d_cr_x, d_cr_y = dx_c[cr], dy_c[cr]
            best_bd = np.full(cr.sum(), 1e9)
            for s in bs:
                bx = s * ux + c_off * nx
                by = s * uy + c_off * ny
                bd = np.hypot(bx - r_cr_x, by - r_cr_y) + np.hypot(d_cr_x - bx, d_cr_y - by)
                best_bd = np.minimum(best_bd, bd)
            det[cr] = np.maximum(0.0, best_bd - d_dir[cr])
            pred = mult_d * v_c * det + toll * cr
            return np.mean((y_c - pred) ** 2)

        x0 = [70.0, 0.0, 1.0, 0.0] + list(k_init)
        res_opt = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 600})
        p = res_opt.x
        th = np.radians(p[0])
        nx, ny = -np.sin(th), np.cos(th)
        ux, uy = np.cos(th), np.sin(th)
        b_ll = []
        for s in sorted(p[4:]):
            bx = s * ux + p[1] * nx
            by = s * uy + p[1] * ny
            b_ll.append((round(by / 111.32 + 16.52, 4), round(bx / (111.32 * cos_lat) + 75.04, 4), round(s, 2)))
        print(f"  {name}: MSE={res_opt.fun:.4f} (base={np.mean(y_c**2):.4f}), deg={p[0]:.2f}, c_off={p[1]:.3f} km, mult_d={p[2]:.3f}, toll={p[3]:+.3f}")
        print(f"    bridges (lat, lon, s_km): {b_ll}")
        return p

    p1 = fit_k_bridges([1.0], "1-bridge")
    p3 = fit_k_bridges([-9.0, 1.0, 8.5], "3-bridge")
    p4 = fit_k_bridges([-9.0, 1.0, 8.5, -14.0], "4-bridge")

    # 3b. Check exact crossing RESIDUAL after subtracting 3-bridge detour! (See if river curves or has extra bridges!)
    deg, c_off, mult_d, toll = p3[0], p3[1], p3[2], p3[3]
    bs = p3[4:]
    th = np.radians(deg)
    nx, ny = -np.sin(th), np.cos(th)
    ux, uy = np.cos(th), np.sin(th)
    sr = rx_c * nx + ry_c * ny - c_off
    sd = dx_c * nx + dy_c * ny - c_off
    cr = (sr * sd) < 0
    best_bd = np.full(cr.sum(), 1e9)
    for s in bs:
        bx = s * ux + c_off * nx
        by = s * uy + c_off * ny
        bd = np.hypot(bx - rx_c[cr], by - ry_c[cr]) + np.hypot(dx_c[cr] - bx, dy_c[cr] - by)
        best_bd = np.minimum(best_bd, bd)
    det = np.zeros_like(d_dir)
    det[cr] = np.maximum(0.0, best_bd - d_dir[cr])
    rem = y_c - (mult_d * v_c * det + toll * cr)
    print(f"  Post-3-bridge RMSE on clear crossers: raw={np.sqrt(np.mean(y_c[cr]**2)):.3f} -> after={np.sqrt(np.mean(rem[cr]**2)):.3f}")

    # Check drop cluster variance AFTER subtracting 3-bridge detour!
    tmp_d = tr_df.loc[m_cl, ["drop_id", "drop_lat", "drop_lon"]].copy()
    tmp_d["rem"] = rem
    dc = tmp_d.groupby("drop_id").agg(n=("rem", "size"), m=("rem", "mean"), lat=("drop_lat", "mean"), lon=("drop_lon", "mean"))
    dc_big = dc[dc["n"] >= 40]
    print(f"\n=== 4. DROP CLUSTER SIGNAL AFTER 3-BRIDGE DETOUR (n>=40, k={len(dc_big)}) ===")
    print(f"  std(cluster mean rem) = {dc_big['m'].std():.3f} (iid noise ~ {rem.std()/np.sqrt(dc_big['n'].median()):.3f})")
    print("  Top 6 slowest drop clusters post-bridge:")
    print(dc_big.sort_values("m", ascending=False).head(6).round(3).to_string())
    print("  Top 6 fastest drop clusters post-bridge:")
    print(dc_big.sort_values("m").head(6).round(3).to_string())

    # 5. Check entity stability across time (Oct-Nov vs Dec-Jan) for riders & restaurants!
    print("\n=== 5. RIDER & RESTAURANT STABILITY (OCT-NOV vs DEC-JAN) ===")
    m1 = m_cl & (tr_df["dt_ist"] < "2026-12-01").to_numpy()
    m2 = m_cl & (tr_df["dt_ist"] >= "2026-12-01").to_numpy()
    # raw adjusted y (no entity sub)
    adj_raw = y - vp * dist - tr_df["hour"].map(hm_clear).to_numpy()
    for col in ["rest_id", "rider_key", "drop_id"]:
        g1 = pd.Series(adj_raw[m1]).groupby(tr_df.loc[m1, col].to_numpy()).agg(["count", "mean"])
        g2 = pd.Series(adj_raw[m2]).groupby(tr_df.loc[m2, col].to_numpy()).agg(["count", "mean"])
        j = g1.join(g2, lsuffix="_1", rsuffix="_2", how="inner")
        j = j[(j["count_1"] >= 15) & (j["count_2"] >= 15)]
        print(f"  {col:10s} (n>=15 each half, k={len(j):4d}): corr(OctNov, DecJan) = {j['mean_1'].corr(j['mean_2']):+.4f}")

    # Check P3_ISO rider stability specifically!
    p3m1 = m1 & (tr_df["partner"] == "P3_ISO").to_numpy()
    p3m2 = m2 & (tr_df["partner"] == "P3_ISO").to_numpy()
    ar2 = adj_raw - pd.Series(adj_raw).groupby(tr_df["rest_id"].to_numpy()).transform("mean").to_numpy()
    g1 = pd.Series(ar2[p3m1]).groupby(tr_df.loc[p3m1, "rider_key"].to_numpy()).agg(["count", "mean"])
    g2 = pd.Series(ar2[p3m2]).groupby(tr_df.loc[p3m2, "rider_key"].to_numpy()).agg(["count", "mean"])
    j3 = g1.join(g2, lsuffix="_1", rsuffix="_2", how="inner")
    j3 = j3[(j3["count_1"] >= 15) & (j3["count_2"] >= 15)]
    print(f"  P3_ISO rider_key (n>=15 each, k={len(j3)}): corr(OctNov, DecJan) = {j3['mean_1'].corr(j3['mean_2']):+.4f}")

    # Check P2_DMY rider stability specifically!
    p2m1 = m1 & (tr_df["partner"] == "P2_DMY").to_numpy() & tr_df["rider_age"].notna().to_numpy()
    p2m2 = m2 & (tr_df["partner"] == "P2_DMY").to_numpy() & tr_df["rider_age"].notna().to_numpy()
    g1 = pd.Series(ar2[p2m1]).groupby(tr_df.loc[p2m1, "rider_key"].to_numpy()).agg(["count", "mean"])
    g2 = pd.Series(ar2[p2m2]).groupby(tr_df.loc[p2m2, "rider_key"].to_numpy()).agg(["count", "mean"])
    j2 = g1.join(g2, lsuffix="_1", rsuffix="_2", how="inner")
    j2 = j2[(j2["count_1"] >= 15) & (j2["count_2"] >= 15)]
    print(f"  P2_DMY rider_key (n>=15 each, k={len(j2)}): corr(OctNov, DecJan) = {j2['mean_1'].corr(j2['mean_2']):+.4f}")

    # Check P1_YMD rider stability specifically!
    p1m1 = m1 & (tr_df["partner"] == "P1_YMD").to_numpy()
    p1m2 = m2 & (tr_df["partner"] == "P1_YMD").to_numpy()
    g1 = pd.Series(ar2[p1m1]).groupby(tr_df.loc[p1m1, "rider_key"].to_numpy()).agg(["count", "mean"])
    g2 = pd.Series(ar2[p1m2]).groupby(tr_df.loc[p1m2, "rider_key"].to_numpy()).agg(["count", "mean"])
    j1 = g1.join(g2, lsuffix="_1", rsuffix="_2", how="inner")
    j1 = j1[(j1["count_1"] >= 15) & (j1["count_2"] >= 15)]
    print(f"  P1_YMD rider_key (n>=15 each, k={len(j1)}): corr(OctNov, DecJan) = {j1['mean_1'].corr(j1['mean_2']):+.4f}")


if __name__ == "__main__":
    main()
