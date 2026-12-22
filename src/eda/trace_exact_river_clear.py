"""Trace the EXACT 100% noise-free Navapur river boundary using clear days + signed graph check."""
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

    # Clear days only! (Known from earlier 100% trimodal separation: exclude the 19 rain + 6 evening days)
    bad_dates = {
        "2026-10-29","2026-12-02","2026-12-03","2026-11-24","2026-11-30","2026-11-19",
        "2026-11-11","2026-12-23","2026-10-23","2026-12-08","2026-10-21","2026-10-27",
        "2026-11-04","2026-10-05","2026-10-03","2026-10-07","2026-11-08","2026-11-01","2026-11-15",
        "2026-10-20","2026-12-25","2026-10-25","2026-12-31","2026-11-22","2026-11-07",
    }
    cl = tr[~tr["date_str"].isin(bad_dates)].copy()
    vp = cl["vehicle"].map({"motorcycle": 4.0, "scooter": 5.1, "ev": 5.7, "bicycle": 7.6}).to_numpy()
    cl["adj"] = cl[TARGET_COL].to_numpy() - vp * cl["dist_clean_km"].to_numpy() - 0.9 * cl["items_count"].to_numpy()
    # Subtract hour median & rest 25th percentile (so bridge-crossers don't corrupt rest baseline!)
    cl["adj"] -= cl.groupby("hour_int")["adj"].transform("median")
    cl["adj"] -= cl.groupby("rider_id")["adj"].transform("median")
    r_base = cl.groupby("rest_id")["adj"].transform(lambda s: np.quantile(s, 0.25))
    cl["exc"] = cl["adj"] - r_base

    # Check exact rest_id=795 on CLEAR DAYS!
    print("=== CLEAR DAYS CHECK: rest_id=795 -> ALL drops < 1.5 km ===")
    s795 = cl[(cl["rest_id"] == 795) & (cl["dist_clean_km"] < 1.5)].groupby("drop_id").agg(
        n=("id", "size"),
        dlat=("d_lat_c", "first"),
        dlon=("d_lon_c", "first"),
        dist=("dist_clean_km", "first"),
        exc_med=("exc", "median"),
        exc_min=("exc", "min"),
        exc_max=("exc", "max"),
    ).sort_values("exc_med", ascending=False)
    print(s795.round(4).to_string())

    # Ultra-clean laser points: clear days, dist < 1.5 km, exc > 25 min!
    cross = cl[(cl["dist_clean_km"] < 1.5) & (cl["exc"] > 28.0)].copy()
    same = cl[(cl["dist_clean_km"] < 1.5) & (cl["exc"] < 12.0)].copy()
    # Also group by (rest_id, drop_id) pair for rock-solid pairs (n>=2 or exc>32)
    pair_c = cross.groupby(["rest_id", "drop_id"]).agg(
        n=("id", "size"),
        rlat=("r_lat_c", "first"), rlon=("r_lon_c", "first"),
        dlat=("d_lat_c", "first"), dlon=("d_lon_c", "first"),
        dist=("dist_clean_km", "first"), exc=("exc", "median"),
    ).reset_index()
    pair_c = pair_c[pair_c["exc"] > 30.0]
    pair_s = same.groupby(["rest_id", "drop_id"]).agg(
        n=("id", "size"),
        rlat=("r_lat_c", "first"), rlon=("r_lon_c", "first"),
        dlat=("d_lat_c", "first"), dlon=("d_lon_c", "first"),
        dist=("dist_clean_km", "first"), exc=("exc", "median"),
    ).reset_index()
    print(f"\nClean pairs (dist<1.5km): CROSS={len(pair_c)}, SAME={len(pair_s)}")

    # Print exact lat-slice lon range of pair_c!
    pair_c["mlat"] = 0.5 * (pair_c["rlat"] + pair_c["dlat"])
    pair_c["mlon"] = 0.5 * (pair_c["rlon"] + pair_c["dlon"])
    pair_c["lat_bin"] = (pair_c["mlat"] * 200).round() / 200.0  # 0.005° ~ 550m bins!
    print("\n=== NOISE-FREE 0.005° (~550m) RIVER PROFILE (cross pairs, dist<1.5km, exc>30) ===")
    print(pair_c.groupby("lat_bin").agg(
        n=("n", "sum"),
        pairs=("n", "size"),
        lon_min=("mlon", "min"),
        lon_med=("mlon", "median"),
        lon_max=("mlon", "max"),
        exc_med=("exc", "median"),
    ).round(4).to_string())

    # Plot ultra-clean zoomed view!
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    ax = axes[0]
    # Check if there's a river segment OR TWO separate polygons/barriers OR a continuous meandering river!
    for _, r in pair_s.sample(min(2500, len(pair_s)), random_state=42).iterrows():
        ax.plot([r["rlon"], r["dlon"]], [r["rlat"], r["dlat"]], color="#3388cc", alpha=0.06, lw=0.6)
    for _, r in pair_c.iterrows():
        ax.plot([r["rlon"], r["dlon"]], [r["rlat"], r["dlat"]], color="#dd2222", alpha=0.65, lw=1.1)
    ax.scatter(pair_c["mlon"], pair_c["mlat"], s=10, c="black", zorder=5)
    ax.set_xlim(75.00, 75.085); ax.set_ylim(16.44, 16.61)
    ax.set_title(f"Noise-Free River Map (Clear Days, dist<1.5km): {len(pair_c)} CROSS pairs")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.25)

    # Also test: fit BOTH a sine-river and a piecewise-linear river directly on (bank_id) graph!
    # Check exact crossing pairs in the SOUTH (16.46..16.52) and NORTH (16.54..16.60) zooms!
    ax = axes[1]
    # Color ALL restaurants by their mean residual on clear days? No, plot endpoints of CROSS pairs with arrow from west to east
    # Check if a single polyline matches 100% of cross pairs!
    for _, r in pair_c.iterrows():
        ax.plot([r["rlon"], r["dlon"]], [r["rlat"], r["dlat"]], color="#dd2222", alpha=0.5, lw=1.0)
    # Plot same-bank pairs right next to the river (`dist < 0.8 km`, `75.015 < mlon < 75.075`)
    near_s = pair_s[(pair_s["dist"] < 0.8) & (0.5*(pair_s["rlon"]+pair_s["dlon"]).between(75.015, 75.075))]
    for _, r in near_s.iterrows():
        ax.plot([r["rlon"], r["dlon"]], [r["rlat"], r["dlat"]], color="#11aa44", alpha=0.25, lw=0.7)
    ax.set_xlim(75.020, 75.072); ax.set_ylim(16.465, 16.595)
    ax.set_title("RED = CROSS (>30 min excess), GREEN = SAME (<12 min, <0.8 km)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_river_red_green_exact.png", dpi=180)
    plt.close(fig)

    # Also check: fit `side` using signed graph spectral / label propagation? Even simpler: check straight line THROUGH the two main segments!
    # Wait: test a TWO-SEGMENT / SINUSOIDAL / STEP curve or simply print BOTH `CROSS` and `SAME` pairs around 16.490..16.496!
    print("\n=== ZOOM: ALL PAIRS (exc > 25 vs exc < 10) NEAR (16.490..16.500, 75.026..75.040) ===")
    zm = cl[(cl["dist_clean_km"] < 1.2) & (0.5*(cl["r_lat_c"]+cl["d_lat_c"]).between(16.485, 16.502)) & (0.5*(cl["r_lon_c"]+cl["d_lon_c"]).between(75.026, 75.040))]
    zmg = zm.groupby(["rest_id", "drop_id"]).agg(
        n=("id","size"), rlat=("r_lat_c","first"), rlon=("r_lon_c","first"),
        dlat=("d_lat_c","first"), dlon=("d_lon_c","first"), dist=("dist_clean_km","first"), exc=("exc","median")
    )
    print("CROSS (exc>25):")
    print(zmg[zmg["exc"] > 25].sort_values("rlat").head(15).round(5).to_string())
    print("SAME (exc<10):")
    print(zmg[zmg["exc"] < 10].sort_values("rlat").head(15).round(5).to_string())


if __name__ == "__main__":
    main()
