"""Crack the 4 remaining hidden mechanisms discovered by micro_bombs.py!"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import ARTIFACTS_DIR, FIGURES_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p = np.load(ARTIFACTS_DIR / "oof_v3_fourier.npy")
    tr = tr.copy()
    tr["pred"] = p
    tr["res"] = y - p
    tr["ratio"] = y / np.clip(p, 1.0, None)

    # 1. RIDER 40 SHIFT / DAY / CHANGEPOINT TEST!
    print("=== 1. RIDER_ID × DATE VARIANCE TEST (ACROSS ALL RIDERS!) ===")
    rd = tr.groupby(["rider_id", "date_str"])["res"].agg(n="size", m="mean")
    rd_big = rd[rd["n"] >= 3]
    iid_s = tr["res"].std() / np.sqrt(rd_big["n"].median())
    print(f"  rider_id × date (k={len(rd_big)}, med_n={rd_big['n'].median():.0f}): mean_std={rd_big['m'].std():.3f} vs iid≈{iid_s:.3f} (ratio={rd_big['m'].std()/iid_s:.2f}x)")
    # Specifically for HIGH-slr riders (40, 16, 15, 49, 111, 148, 147, 50)
    print("  Per-rider daily variance (ratio > 1.3x = rider has DAY-LEVEL speed mode!):")
    for rid in [40, 16, 15, 49, 111, 148, 147, 50, 74, 79]:
        sr = tr[tr["rider_id"] == rid]
        g = sr.groupby("date_str")["res"].agg(n="size", m="mean")
        gb = g[g["n"] >= 3]
        if len(gb) >= 5:
            iid_r = sr["res"].std() / np.sqrt(gb["n"].median())
            # Also check within-day correlation of rider's orders!
            print(f"    rider {rid:3d} ({sr['partner'].iloc[0]}|{sr['vehicle'].iloc[0]:10s}|age={sr['rider_age'].iloc[0]}|rat={sr['rider_rating'].iloc[0]}, n={len(sr):3d}): std_res={sr['res'].std():5.2f}, day_mean_std={gb['m'].std():5.2f} vs iid={iid_r:4.2f} ({gb['m'].std()/iid_r:.2f}x)")
    print("\n  rider 40 chronological daily means (n>=4):")
    r40 = tr[tr["rider_id"] == 40].groupby("date_str")["res"].agg(n="size", m="mean", my=lambda s: tr.loc[s.index, TARGET_COL].mean())
    r40 = r40[r40["n"] >= 4].head(25)
    print(r40.round(2).to_string())

    # 1b. Check SAME-DAY rider pairs: does rider 40 switch mode AT MIDNIGHT or randomly per order?!
    print("\n  rider 40 orders on 2026-10-23, 2026-11-19, 2026-11-24, 2027-01-26:")
    s40 = tr[(tr["rider_id"] == 40) & (tr["date_str"].isin(["2026-10-23", "2026-11-19", "2026-11-24", "2027-01-26"]))].sort_values("dt_ist")
    print(s40[["date_str", "hour_int", "dist_clean_km", "cuisine", "delivery_minutes", "pred", "res", "ratio"]].round(2).to_string())

    # 1c. Check GLOBAL rider_id × date for NORMAL riders vs HIGH-slr riders!
    # Check ALL riders where slr > 0.22
    rg = tr.groupby("rider_id").agg(n=("id", "size"), slr=("res", lambda s: (np.log(tr.loc[s.index, TARGET_COL]) - np.log(tr.loc[s.index, "pred"].clip(1))).std()))
    hi_r = set(rg[rg["slr"] > 0.22].index)
    print(f"\n  Total riders with slr>0.22: {len(hi_r)} / {len(rg)}")
    for lbl, sub in [("HI-slr riders (>0.22)", tr[tr["rider_id"].isin(hi_r)]), ("NORMAL riders (<=0.22)", tr[~tr["rider_id"].isin(hi_r)])]:
        g = sub.groupby(["rider_id", "date_str"])["res"].agg(n="size", m="mean")
        gb = g[g["n"] >= 3]
        iid_x = sub["res"].std() / np.sqrt(gb["n"].median())
        print(f"    {lbl:24s}: rows={len(sub):5d}, std_res={sub['res'].std():.2f}, day_mean_std={gb['m'].std():.2f} vs iid={iid_x:.2f} ({gb['m'].std()/iid_x:.2f}x)")

    # 2. CHECK THE 2 EVENING-CONGESTION HOTSPOTS `(16.530, 75.010)` AND `(16.501, 74.991)`!!
    print("\n=== 2. SPATIAL x HOUR CONGESTION MAP (EVE - AM RESIDUAL!) ===")
    tr["eve"] = (tr["hour_float"] >= 17.0).astype(int)
    # Test BOTH pickup AND drop AND midpoint!
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (lat_c, lon_c, title) in zip(axes, [
        ("r_lat_c", "r_lon_c", "Pickup EVE - AM Residual"),
        ("d_lat_c", "d_lon_c", "Drop EVE - AM Residual"),
        ("mlat", "mlon", "Midpoint EVE - AM Residual"),
    ]):
        if lat_c == "mlat":
            la = 0.5 * (tr["r_lat_c"] + tr["d_lat_c"])
            lo = 0.5 * (tr["r_lon_c"] + tr["d_lon_c"])
        else:
            la, lo = tr[lat_c], tr[lon_c]
        tmp = pd.DataFrame({"la": (la * 100).round() / 100.0, "lo": (lo * 100).round() / 100.0, "eve": tr["eve"], "res": tr["res"]})
        g = tmp.groupby(["la", "lo", "eve"])["res"].agg(n="size", m="mean").reset_index()
        piv = g[g["n"] >= 15].pivot(index=["la", "lo"], columns="eve", values="m").dropna()
        piv["diff"] = piv[1] - piv[0]
        sc = ax.scatter(piv.index.get_level_values(1), piv.index.get_level_values(0), c=piv["diff"], s=45, cmap="RdYlBu_r", vmin=-6, vmax=8)
        plt.colorbar(sc, ax=ax, label="EVE - AM (min)")
        ax.set_xlim(74.93, 75.15); ax.set_ylim(16.40, 16.64)
        ax.set_title(title)
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
        if title.startswith("Pickup") or title.startswith("Drop"):
            print(f"\n  Top 8 {title} cells (EVE - AM):")
            print(piv.reindex(piv["diff"].abs().sort_values(ascending=False).index).head(8).round(2).to_string())
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_spatial_eve_am_hotspots.png", dpi=150)
    plt.close(fig)

    # Check exact hourly curve INSIDE (16.52..16.54, 75.00..75.02) drop hub!
    hub1 = tr[(tr["d_lat_c"].between(16.520, 16.540)) & (tr["d_lon_c"].between(75.000, 75.020))]
    hub2 = tr[(tr["d_lat_c"].between(16.490, 16.510)) & (tr["d_lon_c"].between(74.985, 75.005))]
    print("\n  Drop Hub 1 (16.53, 75.01) residual by hour (n=", len(hub1), "):")
    print("   ", hub1.groupby("hour_int")["res"].mean().round(2).to_dict())
    print("  Drop Hub 2 (16.50, 74.995) residual by hour (n=", len(hub2), "):")
    print("   ", hub2.groupby("hour_int")["res"].mean().round(2).to_dict())
    # Compare with rest-of-city!
    rest_city = tr[~tr.index.isin(hub1.index) & ~tr.index.isin(hub2.index)]
    print("  Rest of city residual by hour:")
    print("   ", rest_city.groupby("hour_int")["res"].mean().round(2).to_dict())

    # 2b. Check IF (16.53, 75.01) is ALSO true for PICKUP (restaurants inside that zone!)
    phub1 = tr[(tr["r_lat_c"].between(16.520, 16.540)) & (tr["r_lon_c"].between(75.000, 75.020))]
    print("  Pickup Hub 1 (16.53, 75.01) residual by hour (n=", len(phub1), "):")
    print("   ", phub1.groupby("hour_int")["res"].mean().round(2).to_dict())

    # 3. CHECK REST_ID 695 (P3_ISO Biryani) & NON-LINEAR QUEUE!
    print("\n=== 3. REST_ID 695 & NON-LINEAR QUEUE (ALL RESTAURANTS!) ===")
    r695 = tr[tr["rest_id"] == 695]
    print(f"  rest_id=695 (n={len(r695)}, {r695['partner'].iloc[0]}, {r695['cuisine'].iloc[0]}, lat={r695['r_lat_c'].iloc[0]:.4f}, lon={r695['r_lon_c'].iloc[0]:.4f}):")
    print("   by rq_prev_15m:", r695.groupby(r695["rq_prev_15m"].clip(0, 5).astype(int))["res"].agg(["count", "mean"]).round(2).to_dict())
    print("   by pq_prev_15m:", r695.groupby(r695["pq_prev_15m"].clip(0, 5).astype(int))["res"].agg(["count", "mean"]).round(2).to_dict())
    print("   by rq_prev_10m:", r695.groupby(r695["rq_prev_10m"].clip(0, 5).astype(int))["res"].agg(["count", "mean"]).round(2).to_dict())
    # Compare with top 5 busiest restaurants!
    top_r = tr["rest_id"].value_counts().head(6).index.tolist()
    print("  Top 6 busiest restaurants queue slopes (y_res vs pq_prev_15m):")
    for rid in top_r:
        sr = tr[tr["rest_id"] == rid]
        c = sr["res"].corr(sr["pq_prev_15m"])
        gm = sr.groupby(sr["pq_prev_15m"].clip(0, 4).astype(int))["res"].mean().round(1).to_dict()
        print(f"    rest {rid:3d} ({sr['partner'].iloc[0]}|{sr['cuisine'].iloc[0]:12s}, n={len(sr):4d}, my={sr[TARGET_COL].mean():4.1f}): corr={c:+.3f}, mean_res={gm}")

    # 4. CHECK RIVER AT EXTREME NORTH/SOUTH (lat < 16.44 or lat > 16.60)
    print("\n=== 4. RIVER CHECK AT EXTREME NORTH (>16.60) & SOUTH (<16.445) ===")
    for name, m in [
        ("SOUTH (mid_lat < 16.445)", 0.5 * (tr["r_lat_c"] + tr["d_lat_c"]) < 16.445),
        ("NORTH (mid_lat > 16.605)", 0.5 * (tr["r_lat_c"] + tr["d_lat_c"]) > 16.605),
    ]:
        s = tr[m].copy()
        print(f"  {name}: n={len(s)}, mean_res={s['res'].mean():+.2f}, rmse={np.sqrt(np.mean(s['res']**2)):.2f}, abs>20={(s['res'].abs()>20).sum()}")
        # Print any huge error pairs!
        print(s.reindex(s["res"].abs().sort_values(ascending=False).index).head(5)[["rest_id","r_lat_c","r_lon_c","d_lat_c","d_lon_c","dist_clean_km","delivery_minutes","pred","res"]].round(4).to_string())


if __name__ == "__main__":
    main()
