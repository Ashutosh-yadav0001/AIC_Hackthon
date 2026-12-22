"""15-second laser verification of the 4 HUGE v10 physics discoveries from autopsy_lgbm_v9_delta.py!

1. Exact `disp_eff` curve: `y - (v9 - disp_eff)` vs `cs_dh_pd`, `cs_dt_prev`, `same_day`, `rs_exp_180`, `chain_size`!
   (Exposes the exact -4.24 min cross-day deadhead bug + exact +3.84 min festival/surge backlog!)
2. Inspect days with `city_dh_vol_ratio > 2.0` (19, 37, 85, 91, ...): is it `city_vol_pm60m`, `festival`, OR `rider queue`?
3. Inspect TRUE `y - (v9 - prep_hh - travel_hh)` at 10-min resolution around 08:30, 12:30, 14:15, 16:30, 18:00!
4. Inspect `items_count = 1..9` exact linear vs exp vs concave law!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v9_physics.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    v9 = np.load(ARTIFACTS_DIR / "oof_v9_physics.npy")
    disp = oof_c["disp_eff"].astype(np.float64)
    trv = oof_c["travel"].astype(np.float64)
    prep = oof_c["prep_rest"].astype(np.float64)
    r9 = y - v9
    # Target with disp_eff removed!
    r_nod = y - (v9 - disp)

    df = tr.copy()
    df["y"] = y; df["v9"] = v9; df["disp"] = disp; df["r9"] = r9; df["r_nod"] = r_nod
    df["trv"] = trv; df["prep"] = prep
    df["same_day_prev"] = (df["cs_dt_prev"] < 900) & (df["cs_dh_pd"] >= 0) & (df["cs_ord_in_day"] > 0)
    df["is_rain"] = (df["city_day_vol_ratio"] > 1.2).astype(int)

    # 1. CHECK `r_nod` vs `cs_dh_pd` ON `SAME-DAY` vs `FIRST-OF-DAY (overnight)`!!
    print("=== 1. TRUE DISPATCH `r_nod = y - (v9 - disp_eff)` BY `cs_dh_pd` (SAME-DAY vs FIRST-OF-DAY!) ===")
    dh_b = [-2, -0.1, 1.0, 2.5, 4.5, 7.0, 10.0, 14.0, 30.0]
    for lbl, m in [
        ("CLEAN SAME-DAY (ord>0, dt<90)", (df["is_p2_merged"] == 0) & (df["cs_ord_in_day"] > 0) & (df["cs_dt_prev"] < 90)),
        ("CLEAN SAME-DAY (ord>0, dt 90..400)", (df["is_p2_merged"] == 0) & (df["cs_ord_in_day"] > 0) & df["cs_dt_prev"].between(90, 400)),
        ("CLEAN FIRST-OF-DAY (ord==0, has_p)", (df["is_p2_merged"] == 0) & (df["cs_ord_in_day"] == 0) & (df["cs_dh_pd"] >= 0)),
        ("CLEAN FIRST-OF-DAY (ord==0, rs_dh)", (df["is_p2_merged"] == 0) & (df["cs_ord_in_day"] == 0) & (df["rs_dh_pd"] >= 0)),
    ]:
        col = "rs_dh_pd" if "rs_dh" in lbl else "cs_dh_pd"
        sub = df[m]
        g = sub.groupby(pd.cut(sub[col], dh_b), observed=False).agg(n=("r_nod", "size"), r_nod=("r_nod", "mean"), v9_disp=("disp", "mean"), r9=("r9", "mean"))
        print(f"\n  [{lbl}]:\n" + g[g["n"] >= 30].round(2).to_string())

    # 2. CHECK **EXACT** `r_nod` BY `cs_dt_prev` (controlling for `cs_dh_pd` in [1.5, 4.5])!
    print("\n=== 2. TRUE `r_nod` BY `rs_exp_180` AND `city_dh_vol_ratio` AND `chain_size`!! ===")
    # Check `r9` on `city_dh_vol_ratio > 1.7` BY `day_idx_int`!!
    hi = df[df["city_dh_vol_ratio"] > 1.7]
    print(f"  High surge rows (city_dh_vol_ratio > 1.7): n={len(hi)}, mean r9={hi['r9'].mean():+.3f}")
    print("  Top 10 days inside city_dh_vol_ratio > 1.7:\n", hi.groupby("day_idx_int").agg(n=("r9", "size"), ratio=("city_dh_vol_ratio", "mean"), r9=("r9", "mean"), exp180=("rs_exp_180", "mean")).sort_values("n", ascending=False).head(10).round(2).to_string())
    # Check `r9` by `rs_exp_180` x `is_rain` AND `chain_size` x `city_dh_vol_ratio`!
    print("\n  Mean r9 by `city_dh_vol_ratio` (>1.6 vs <=1.6) x `chain_size`:")
    df["cs_b"] = pd.cut(df["chain_size"], [0, 3, 6, 9, 12, 16, 40])
    df["sur"] = np.where(df["city_dh_vol_ratio"] > 1.7, "SURGE>1.7", np.where(df["city_dh_vol_ratio"] > 1.25, "MID1.25-1.7", "NORM<=1.25"))
    print(df.pivot_table(index="cs_b", columns="sur", values="r9", aggfunc=["count", "mean"], observed=False).round(2).to_string())
    # ALSO: **WAIT A SECOND** — check `r9` on `SURGE > 1.7` BY `hour_float` AND `cs_ord_in_day` AND `rs_exp_180`!!
    print("\n  Mean r9 on `NORM<=1.25` by `rs_exp_180` x `cs_ord_in_day` (0 vs 1-3 vs 4+):")
    df["ord_b"] = np.where(df["cs_ord_in_day"] == 0, "0_FIRST", np.where(df["cs_ord_in_day"] <= 3, "1-3", "4+"))
    df["e180_b"] = pd.cut(df["rs_exp_180"], [-0.1, 0.01, 0.5, 1.2, 2.5, 4.5, 30])
    print(df.pivot_table(index="e180_b", columns=["sur", "ord_b"], values="r9", aggfunc="mean", observed=False).round(2).to_string())

    # 3. **CHECK `r_nod` FOR `rs_exp_180 == 0` vs `> 0` ON CLEAN `ord == 0`!!**
    print("\n=== 3. `r9` FOR `cs_is_first_day == 1` vs `rs_is_first_day == 1` vs `ord_in_day == 0..10` ===")
    print(df[df["is_p2_merged"] == 0].groupby(df["cs_ord_in_day"].clip(0, 10).astype(int)).agg(n=("r9", "size"), r9=("r9", "mean"), v9_disp=("disp", "mean"), r_nod=("r_nod", "mean"), dh=("cs_dh_pd", "mean")).round(2).to_string())

    # 4. **EXACT 15-MIN `r9` AND `r_hh` CHECK — IS IT A LINEAR SLOPE INSIDE `08:30`, `12:30`, `14:00`, `16:30`, `18:00`?!**
    print("\n=== 4. WITHIN-30-MIN SAWTOOTH TEST! (`minute % 30` IN `[0..5, 5..10, 10..15, 15..20, 20..25, 25..30)`!) ===")
    df["m30"] = (df["hour_float"].to_numpy() * 60.0) % 30.0
    print("  ALL rows (y - v9) by (minute % 30) — should be FLAT ~0 if true curve is 30-min steps!:")
    print(df.groupby(pd.cut(df["m30"], [0, 5, 10, 15, 20, 25, 30], include_lowest=True), observed=False).agg(n=("r9", "size"), r9=("r9", "mean"), p1=("r9", lambda s: s[df.loc[s.index,"partner"]=="P1_YMD"].mean()), p2=("r9", lambda s: s[df.loc[s.index,"partner"]=="P2_DMY"].mean()), p3=("r9", lambda s: s[df.loc[s.index,"partner"]=="P3_ISO"].mean())).round(3).to_string())

    # ALSO check `minute % 60`!!
    df["m60"] = (df["hour_float"].to_numpy() * 60.0) % 60.0
    print("\n  ALL rows (y - v9) by (minute % 60) [12 x 5-min bins]:")
    g60 = df.groupby(pd.cut(df["m60"], np.linspace(0, 60, 13), include_lowest=True), observed=False).agg(n=("r9", "size"), r9=("r9", "mean"), p1=("r9", lambda s: s[df.loc[s.index,"partner"]=="P1_YMD"].mean()), p2=("r9", lambda s: s[df.loc[s.index,"partner"]=="P2_DMY"].mean()), p3=("r9", lambda s: s[df.loc[s.index,"partner"]=="P3_ISO"].mean()))
    print(g60.round(3).to_string())

    # Check if the sawtooth happens ONLY inside rising hours or ALL hours!
    df["m_of_hh"] = df["m30"] < 15.0  # first half vs second half of each half-hour bin
    print("\n  Mean `r9(2nd 15m) - r9(1st 15m)` for top 10 half-hours:")
    hh_df = df.groupby(["half_hour_int", "m_of_hh"])["r9"].mean().unstack()
    hh_df["diff_2nd_minus_1st"] = hh_df[False] - hh_df[True]
    hh_df["n"] = df.groupby("half_hour_int").size()
    print(hh_df[hh_df["n"] >= 300].reindex(hh_df[hh_df["n"] >= 300]["diff_2nd_minus_1st"].abs().sort_values(ascending=False).index).head(12).round(3).to_string())

    # 5. **WHOA**: `items_count = 1..9` exact residual vs `prep_rest`!
    print("\n=== 5. EXACT `items_count` LAW (v9 `exp` vs LINEAR!) ===")
    df["r_it"] = df["r9"]
    print(df.groupby("items_count").agg(n=("r9", "size"), r9=("r9", "mean"), prep=("prep", "mean"), y=("y", "mean")).round(2).to_string())
    # Check slope of r9 vs prep when items_count >= 5!
    hi_it = df[df["items_count"] >= 5]
    print("  For items>=5 by prep quartile:\n", hi_it.groupby(pd.qcut(hi_it["prep"], 4), observed=False).agg(n=("r9", "size"), r9=("r9", "mean"), prep=("prep", "mean")).round(2).to_string())

    # 6. **CHECK `city_dh_vol_ratio` * `day_tot`!!** WAIT: CHECK `v9` RESIDUAL ON `FESTIVAL` DAYS!
    print("\n=== 6. CHECK `y - v9` ON TOP 6 FESTIVAL/SURGE DAYS (19, 24, 37, 52, 85, 91) BY HOUR ===")
    for d0 in [19, 24, 37, 52, 85, 91]:
        sd = df[df["day_idx_int"] == d0]
        print(f"  Day {d0:2d} (n={len(sd):3d}, r9={sd['r9'].mean():+.2f}): " + " ".join(f"{int(h):02d}:{v:+.1f}" for h, v in sd.groupby("hour_int")["r9"].mean().items() if abs(v) > 0.8))


if __name__ == "__main__":
    main()
