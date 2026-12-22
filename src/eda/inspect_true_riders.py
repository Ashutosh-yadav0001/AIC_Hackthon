"""Forensic unsupervised audit of ground-truth rider mechanics using P3_ISO (13 pure riders), P1_YMD, and P2_DMY."""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    print(f"Full rows: {len(full)} | n_days={full['day_idx_int'].nunique()} ({full['date_str'].min()} -> {full['date_str'].max()})")
    print("Cols:", full.columns.tolist())
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0

    # 1. Exact partner rider-order counts & age distributions
    print("\n=== 1. PARTNER RIDER COUNTS & AGE-MISSING RATIO ===")
    for p, gp in full.groupby("partner"):
        n_na = gp["rider_age"].isna().sum()
        print(f"  {p}: rows={len(gp)}, age_na={n_na} ({100*n_na/len(gp):.2f}%), naive_r={gp['rider_id'].nunique()}, true_r={gp['true_rider_id'].nunique()}")
        print("    by vehicle:", gp.groupby("vehicle")["id"].size().to_dict())
        va = gp[gp["rider_age"].notna()].groupby(["vehicle", "rider_age"]).size()
        if len(va):
            print(f"    known (veh,age) groups={len(va)}, row count min={va.min()}, med={va.median():.0f}, max={va.max()}")

    # 2. P3_ISO (13 pure riders!): exact kinematics, spatial home zone, hours, dow, rating FFT!
    print("\n=== 2. P3_ISO PURE RIDERS (n=13) ===")
    p3 = full[full["partner"] == "P3_ISO"].copy().sort_values(["true_rider_id", "ts_min"])
    rows = []
    for rid, g in p3.groupby("true_rider_id"):
        dt_min = g["ts_min"].diff()
        jump_km = np.hypot(g["rx_km"] - g["dx_km"].shift(1), g["ry_km"] - g["dy_km"].shift(1))
        m_close = (dt_min < 20) & (dt_min >= 0)
        # Check rating period via day_idx_int FFT (daily mean rating)
        daily = g.groupby("day_idx_int")["rider_rating"].mean().sort_index()
        # Center & pad FFT to find dominant period in days
        x = daily.reindex(range(120)).interpolate().bfill().ffill().to_numpy()
        x = x - x.mean()
        fft_mag = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), d=1.0)
        k_top = int(np.argmax(fft_mag[1:]) + 1)
        dom_per = 1.0 / freqs[k_top] if freqs[k_top] > 0 else np.inf
        # Check whether rating jumps happen on Monday/week boundary or day_idx%7==0!
        d_rat = daily.diff().abs()
        jump_days = d_rat[d_rat > 0.005].index.to_numpy()
        dow_jump = (pd.to_datetime(full["date_str"].min()) + pd.to_timedelta(jump_days, unit="D")).dayofweek.value_counts().head(3).to_dict() if len(jump_days) else {}
        mod7 = pd.Series(jump_days % 7).value_counts().head(3).to_dict() if len(jump_days) else {}
        rows.append({
            "rid": rid, "veh": g["vehicle"].iloc[0], "age": int(g["rider_age"].iloc[0]), "n": len(g),
            "r_min": g["rider_rating"].min(), "r_max": g["rider_rating"].max(),
            "dom_per_d": round(dom_per, 1),
            "n_jumps": len(jump_days),
            "mod7": mod7,
            "rx_m": round(g["rx_km"].mean(), 2), "rx_s": round(g["rx_km"].std(), 2),
            "ry_m": round(g["ry_km"].mean(), 2), "ry_s": round(g["ry_km"].std(), 2),
            "hr_min": int(g["hour_int"].min()), "hr_max": int(g["hour_int"].max()),
            "pct_dt20": round(float(m_close.mean()), 3),
            "med_jmp20": round(float(jump_km[m_close].median()), 2) if m_close.any() else np.nan,
            "n_rest": int(g["rest_id"].nunique()),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Print exact first 21 days rating sequence for first 2 P3 riders
    print("\n  First 25 days rating of P3 riders 0 and 1 (exact step schedule!):")
    for rid in p3["true_rider_id"].unique()[:2]:
        g = p3[p3["true_rider_id"] == rid]
        daily = g.groupby("day_idx_int")["rider_rating"].agg(["nunique", "first"]).head(25)
        print(f"    rid={rid} (age={int(g['rider_age'].iloc[0])}):", [(int(d), round(float(r['first']), 2), int(r['nunique'])) for d, r in daily.iterrows()])

    # Check exact shift/hour distribution & day-of-week distribution of P3 riders
    print("\n  P3 rider day-of-week & hour-mean spread:")
    print("    dow counts (first 4 riders):")
    for rid in p3["true_rider_id"].unique()[:4]:
        g = p3[p3["true_rider_id"] == rid]
        print(f"      rid={rid}: dow={g['dow'].value_counts().sort_index().to_dict()}, h_q10/50/90={g['hour_int'].quantile([0.1,0.5,0.9]).round(1).tolist()}")

    # Check if P3 riders overlap in EXACT (rx_km, ry_km) vs distinct home zone (west vs east)!
    print("\n  P3 rider east/west bank fraction (rx_km > 0.6):")
    print(p3.groupby("true_rider_id").apply(lambda g: round(float((g["rx_km"] > 0.6).mean()), 3), include_groups=False).to_dict())

    # 3. Check P2_DMY age=NaN vs age!=NaN: is it 25% MCAR masking of known riders?!
    print("\n=== 3. P2_DMY age=NaN FORENSICS ===")
    p2 = full[full["partner"] == "P2_DMY"].copy()
    print("  P2 age=NaN fraction by month:", p2.groupby(p2["date_str"].str[:7])["rider_age"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict())
    print("  P2 age=NaN fraction by vehicle:", p2.groupby("vehicle")["rider_age"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict())
    print("  P2 age=NaN fraction by rider_rating:", p2.groupby("rider_rating")["rider_age"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict())
    print("  P2 age=NaN fraction by hour_int:", p2.groupby("hour_int")["rider_age"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict())
    print("  P2 known (veh,age) counts & ratings:")
    p2k = p2[p2["rider_age"].notna()]
    p2k_sum = p2k.groupby(["vehicle", "rider_age"]).agg(
        n=("id", "size"),
        r_vals=("rider_rating", lambda s: s.value_counts().sort_index().to_dict()),
        rx_m=("rx_km", "mean"), ry_m=("ry_km", "mean"),
        rx_s=("rx_km", "std"), ry_s=("ry_km", "std"),
    )
    print(p2k_sum.round(2).to_string())

    # 4. Check P1_YMD (veh, age) group order counts & weekly multiplicity!
    print("\n=== 4. P1_YMD (vehicle, age) GROUP SIZES & TRUE RIDER COUNT CHECK ===")
    p1 = full[full["partner"] == "P1_YMD"].copy()
    p1_rows = []
    for (v, a), g in p1.groupby(["vehicle", "rider_age"]):
        wk_nu = g.groupby(g["day_idx_int"] // 7)["rider_rating"].nunique()
        k_est = int(g["true_rider_id"].nunique())
        per_r = len(g) / k_est
        # Check daily rating nunique (is daily always == wk?)
        d_nu = g.groupby("day_idx_int")["rider_rating"].nunique()
        p1_rows.append({
            "veh": v, "age": int(a), "n": len(g), "k_est": k_est, "n_per_r": round(per_r, 0),
            "r_min": round(g["rider_rating"].min(), 2), "r_max": round(g["rider_rating"].max(), 2),
            "wk_nu_med": round(float(wk_nu.median()), 2), "wk_nu_max": int(wk_nu.max()),
            "d_nu_max": int(d_nu.max()),
            "rx_s": round(float(g["rx_km"].std()), 2),
            "ry_s": round(float(g["ry_km"].std()), 2),
        })
    p1_df = pd.DataFrame(p1_rows).sort_values("n_per_r", ascending=False)
    print(p1_df.to_string(index=False))

    # 5. Check P1 riders' rating jump mod7 day!
    p1_1r = p1_df[p1_df["k_est"] == 1].head(5)
    print("\n  P1 single-rider rating transition day (day_idx%7):")
    for _, rw in p1_1r.iterrows():
        g = p1[(p1["vehicle"] == rw["veh"]) & (p1["rider_age"] == rw["age"])]
        daily = g.groupby("day_idx_int")["rider_rating"].mean().sort_index()
        jd = daily.diff().abs()
        jdays = jd[jd > 0.05].index.to_numpy()
        print(f"    {rw['veh']}|{rw['age']}: n_jumps={len(jdays)}, mod7={pd.Series(jdays % 7).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
