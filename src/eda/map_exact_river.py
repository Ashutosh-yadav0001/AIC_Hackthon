"""Map the EXACT Navapur river shoreline with 10m accuracy using short trips (dist < 2.5 km)!

On opposite banks between bridges, a 0.2-2.0 km trip takes +40 to +100 minutes (detour to bridge).
On the same bank, it takes normal time. So short trips act as a laser scanner of the exact river!
"""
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

    # Rough de-trended excess time using median restaurant prep per restaurant on LONG/CLEAR?
    # Better: use median y per (rest_id) isn't safe for river-bank restaurants; use cuisine median + vehicle*dist + items + cod!
    y = tr[TARGET_COL].to_numpy(np.float64)
    veh_pace = tr["vehicle"].map({"motorcycle": 4.2, "scooter": 5.3, "ev": 6.0, "bicycle": 8.0}).to_numpy()
    cui_base = tr.groupby("cuisine")[TARGET_COL].transform("median").to_numpy()
    base = cui_base + veh_pace * tr["dist_clean_km"].to_numpy() - 10.0 + 0.9 * (tr["items_count"].to_numpy() - 2)
    # Better: use tr median residual per restaurant ONLY from trips with dist < 1.5 and smallest 40%? Or simply use exact y - veh_pace*d - rest_q30!
    tr = tr.copy()
    tr["adj0"] = y - veh_pace * tr["dist_clean_km"].to_numpy() - 0.9 * tr["items_count"].to_numpy()
    r_q25 = tr.groupby("rest_id")["adj0"].transform(lambda s: np.quantile(s, 0.25)).to_numpy()
    tr["excess"] = tr["adj0"] - r_q25

    # Short trips (< 2.5 km) where excess > 35 min MUST cross the river far from any bridge!
    short = tr[tr["dist_clean_km"] < 2.5].copy()
    # Also check drop_id=32 & rest_id=795 specifically!
    print("=== SPECIFIC CHECK: rest_id=795 & drop_id=32 & drop_id=760 ===")
    for label, sub in [
        ("rest_id=795", tr[tr["rest_id"] == 795]),
        ("drop_id=32", tr[tr["drop_id"] == 32]),
        ("drop_id=760", tr[tr["drop_id"] == 760]),
    ]:
        print(f"  {label}: n={len(sub)}, lat={sub['r_lat_c' if 'rest' in label else 'd_lat_c'].iloc[0]:.5f}, lon={sub['r_lon_c' if 'rest' in label else 'd_lon_c'].iloc[0]:.5f}, mean_y={sub[TARGET_COL].mean():.1f}, max_y={sub[TARGET_COL].max():.1f}")
    # Cross-bank pairs: check 795 -> 32 vs 795 -> 760
    for did in [32, 760, 185]:
        s = tr[(tr["rest_id"] == 795) & (tr["drop_id"] == did)]
        if len(s):
            print(f"    795 -> drop {did} ({s['d_lat_c'].iloc[0]:.5f}, {s['d_lon_c'].iloc[0]:.5f}): n={len(s)}, dist={s['dist_clean_km'].iloc[0]:.3f} km, y={sorted(s[TARGET_COL].tolist())[:15]}")

    cross_short = short[short["excess"] > 30.0]
    same_short = short[short["excess"] < 15.0]
    print(f"\nShort trips (<2.5 km): total={len(short)}, excess>30={len(cross_short)}, excess<15={len(same_short)}")

    # Print midpoints of extreme excess>40 & dist<1.2 km!
    ultra = tr[(tr["dist_clean_km"] < 1.2) & (tr["excess"] > 35.0)].copy()
    ultra["mlat"] = 0.5 * (ultra["r_lat_c"] + ultra["d_lat_c"])
    ultra["mlon"] = 0.5 * (ultra["r_lon_c"] + ultra["d_lon_c"])
    print(f"Ultra-short crossing laser points (dist<1.2 km, excess>35 min): n={len(ultra)}")
    # Bin by lat in 0.01° steps and print median/min/max lon!
    ultra["lat_bin"] = (ultra["mlat"] * 100).round() / 100.0
    print("\n=== LASER-SCANNED RIVER COORDINATES (lat_bin -> crossing lon) ===")
    prof = ultra.groupby("lat_bin").agg(
        n=("id", "size"),
        lon_min=("mlon", "min"),
        lon_med=("mlon", "median"),
        lon_max=("mlon", "max"),
        mean_exc=("excess", "mean"),
    )
    print(prof.round(4).to_string())

    # Plot the exact laser-scanned shoreline!
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
    ax = axes[0]
    ax.scatter(
        0.5 * (same_short["r_lon_c"] + same_short["d_lon_c"]),
        0.5 * (same_short["r_lat_c"] + same_short["d_lat_c"]),
        s=1, alpha=0.12, c="#1f77b4", label="Same bank (exc<15)"
    )
    for _, r in cross_short.iterrows():
        ax.plot([r["r_lon_c"], r["d_lon_c"]], [r["r_lat_c"], r["d_lat_c"]], color="#d62728", alpha=0.15, lw=0.7)
    ax.set_xlim(74.98, 75.10); ax.set_ylim(16.43, 16.62)
    ax.set_title(f"Short Cross-Bank Trips (<2.5km, exc>30, n={len(cross_short)})")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    # Zoomed panel: plot ACTUAL endpoint pairs for dist < 1.2 km, exc > 35!
    ax = axes[1]
    for _, r in ultra.iterrows():
        ax.plot([r["r_lon_c"], r["d_lon_c"]], [r["r_lat_c"], r["d_lat_c"]], color="red", alpha=0.35, lw=0.8)
    ax.scatter(ultra["mlon"], ultra["mlat"], s=6, c="black", zorder=5, label="Midpoint")
    # Also draw river-bank restaurants (std_r1 high)
    ax.set_xlim(75.00, 75.085); ax.set_ylim(16.45, 16.60)
    ax.set_title(f"Ultra-Short River Laser (<1.2km, exc>35, n={len(ultra)})")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    # Third panel: Fit polyline / smooth curve vs straight line AND plot `mlon` vs `mlat`!
    ax = axes[2]
    ax.scatter(ultra["mlon"], ultra["mlat"], s=8, c=ultra["excess"], cmap="plasma", alpha=0.7)
    # Also add ALL trips with dist < 1.0 km, excess > 25 min!
    ultra2 = tr[(tr["dist_clean_km"] < 1.0) & (tr["excess"] > 25.0)]
    u2_lat = 0.5 * (ultra2["r_lat_c"] + ultra2["d_lat_c"])
    u2_lon = 0.5 * (ultra2["r_lon_c"] + ultra2["d_lon_c"])
    # Check residuals of linear vs cubic vs sin fit of lon(lat)
    p1 = np.polyfit(ultra["mlat"], ultra["mlon"], 1)
    p2 = np.polyfit(ultra["mlat"], ultra["mlon"], 2)
    p3 = np.polyfit(ultra["mlat"], ultra["mlon"], 3)
    ys = np.linspace(16.44, 16.61, 200)
    ax.plot(np.polyval(p1, ys), ys, "g--", lw=1.5, label=f"deg1 (rmse={np.sqrt(np.mean((ultra['mlon']-np.polyval(p1,ultra['mlat']))**2))*106700:.0f}m)")
    ax.plot(np.polyval(p2, ys), ys, "b-", lw=1.5, label=f"deg2 (rmse={np.sqrt(np.mean((ultra['mlon']-np.polyval(p2,ultra['mlat']))**2))*106700:.0f}m)")
    ax.plot(np.polyval(p3, ys), ys, "r-", lw=1.5, label=f"deg3 (rmse={np.sqrt(np.mean((ultra['mlon']-np.polyval(p3,ultra['mlat']))**2))*106700:.0f}m)")
    # Check straight line passing through bridges too!
    ax.set_xlim(75.00, 75.085); ax.set_ylim(16.44, 16.61)
    ax.set_title("Exact River Centerline Fit: lon = f(lat)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_exact_river_laser_scan.png", dpi=160)
    plt.close(fig)

    print("\n=== RIVER CURVE POLYNOMIALS (lon as function of (lat - 16.52)) ===")
    dl = ultra["mlat"].to_numpy() - 16.52
    lo = ultra["mlon"].to_numpy()
    for d in [1, 2, 3, 4]:
        pp = np.polyfit(dl, lo, d)
        err_m = np.sqrt(np.mean((lo - np.polyval(pp, dl)) ** 2)) * 106700.0
        print(f"  deg={d}: rmse={err_m:.1f} m | coeffs={np.round(pp, 6).tolist()}")

    # Print exact equation check: is it a straight line in (lat, lon)?
    # Check `lon(lat)` at every 0.01 lat with BOTH cross endpoints!
    # Even better: check if ALL segments in `ultra` cross the line lon = 75.04 + 0.40*(lat-16.52)
    print("\n=== TEST: DOES EVERY ULTRA-SHORT CROSSING STRADDLE A STRAIGHT OR SINUSOIDAL RIVER? ===")
    for name, fn in [
        ("straight (75.04 + 0.4*(lat-16.52))", lambda la: 75.04 + 0.4 * (la - 16.52)),
        ("deg3 fit", lambda la: np.polyval(p3, la)),
    ]:
        r_side = ultra["r_lon_c"] - fn(ultra["r_lat_c"])
        d_side = ultra["d_lon_c"] - fn(ultra["d_lat_c"])
        hit = ((r_side * d_side) < 0).mean()
        print(f"  {name:38s}: straddles {hit:.2%} of {len(ultra)} ultra-short crossings")

    # Save exact restaurant-drop pairs where excess>35 and dist<1.2 for inspection
    # Check if there are multiple segments (e.g. piecewise river!)
    print("\n=== SAMPLE OF 15 ULTRA-SHORT CROSSING PAIRS (lat/lon endpoints) ===")
    print(ultra[["id", "dist_clean_km", "r_lat_c", "r_lon_c", "d_lat_c", "d_lon_c", "vehicle", "delivery_minutes", "excess"]].sort_values("mlat").iloc[::max(1, len(ultra)//15)].round(5).to_string())


if __name__ == "__main__":
    main()
