"""10-second exact functional-form microscope for v10_physics:
1. Exact hourly residual of 6 Festival days (19,24,37,52,85,91) vs 19 Rain days vs 95 Clear days!
2. Exact 5-min curve at key transitions (08:00-11:00, 12:00-15:00, 16:00-19:00, 21:00-22:30):
   are they continuous LINEAR ramps OR sharp 15-min/30-min/1-hr steps?!
3. Exact `v9` dispatch shape: `y - (v9 - disp_eff)` by `cs_dh_pd` (0..22 km) and `cs_dt_prev` (0..2000m)
   PLUS `is_p2_merged & cs_ord==0` (missing +3.8 min?!)
4. Exact `prep_rest` vs `items_count` (is it `rest_base * (1 + a*(items-2))`, `sqrt(items)`, or capped at 5?!)
5. Exact `city_vol_pm60m` / `city_dh_vol_ratio` / `rs_exp_180` inside Clear vs Rain vs Festival!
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
    df = tr.copy()
    df["y"] = y; df["v9"] = v9; df["r9"] = y - v9; df["r_nod"] = y - (v9 - disp); df["disp"] = disp
    df["day_tot"] = oof_c["day_tot"].astype(np.float64)

    # 1. Exact hourly curve on 6 Festival days vs 19 Rain days vs 95 Clear days!
    fest_days = [19, 24, 37, 52, 85, 91]
    day_m = df.groupby("day_idx_int")["day_tot"].mean()
    rain_days = sorted(day_m[(day_m > 0.15) & (~day_m.index.isin(fest_days))].index.tolist())
    df["dtype"] = np.where(df["day_idx_int"].isin(fest_days), "FEST(6)", np.where(df["day_idx_int"].isin(rain_days), f"RAIN({len(rain_days)})", "CLEAR"))
    print("=== 1. EXACT HOURLY `y - v9` BY DAY TYPE (FESTIVAL vs RAIN vs CLEAR) ===")
    piv = df.pivot_table(index="hour_int", columns="dtype", values="r9", aggfunc="mean")
    print(piv.round(2).to_string())
    # Also check FESTIVAL at 30-min resolution from 15:00 to 23:30!
    print("\n  FESTIVAL (6 days) 30-min profile 15:00-23:30 (y - v9) & day_tot:")
    fsub = df[(df["dtype"] == "FEST(6)") & (df["hour_float"] >= 15.0)]
    print(fsub.groupby("half_hour_int").agg(n=("r9", "size"), r9=("r9", "mean"), day_tot=("day_tot", "mean"), ratio=("city_dh_vol_ratio", "mean")).round(2).to_string())

    # 2. Exact 5-min curve at key transitions (to distinguish smooth linear ramp vs step!)
    print("\n=== 2. 5-MIN `r9` PROFILE (P1+P3 exact sec!) AT 08:15-09:15 & 12:15-13:15 & 16:15-17:15 ===")
    p13 = df[df["partner"].isin(["P1_YMD", "P3_ISO"])].copy()
    p13["m5"] = ((p13["hour_float"].to_numpy() * 60.0) // 5).astype(int) * 5
    for title, lo, hi in [("08:15-09:15", 495, 555), ("12:15-13:15", 735, 795), ("14:00-14:45", 840, 885), ("16:15-17:15", 975, 1035), ("17:45-18:45", 1065, 1125)]:
        g = p13[p13["m5"].between(lo, hi)].groupby("m5")["r9"].agg(n="size", m="mean")
        print(f"  {title}: " + " | ".join(f"{int(k)//60:02d}:{int(k)%60:02d}:{r['m']:+.2f}" for k, r in g.iterrows()))

    # 3. Exact `is_p2_merged & cs_ord_in_day == 0` check!
    print("\n=== 3. `is_p2_merged` DISPATCH GAP (`cs_ord==0` vs `ord>0`) ===")
    print(df[df["is_p2_merged"] == 1].groupby(df["cs_ord_in_day"].clip(0, 5).astype(int)).agg(n=("r9", "size"), r9=("r9", "mean"), disp=("disp", "mean"), r_nod=("r_nod", "mean"), has_cs=("cs_dh_pd", lambda s: (s >= 0).mean())).round(2).to_string())

    # 4. Exact `dh_pd` 1D curve on CLEAN chains (dt < 90 vs dt 90..360 vs dt > 360 / ord==0)!
    print("\n=== 4. `r_nod` BY FINE `dh_pd` (0..20 km) ON CLEAN `ord>0, dt>=90` vs `ord==0` ===")
    cln = df[(df["is_p2_merged"] == 0) & (df["cs_dh_pd"] >= 0)].copy()
    edges = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 25]
    p_s = cln[cln["cs_ord_in_day"] > 0].groupby(pd.cut(cln.loc[cln["cs_ord_in_day"] > 0, "cs_dh_pd"], edges), observed=False).agg(n=("r_nod", "size"), r_nod=("r_nod", "mean"), disp=("disp", "mean"))
    p_0 = cln[cln["cs_ord_in_day"] == 0].groupby(pd.cut(cln.loc[cln["cs_ord_in_day"] == 0, "cs_dh_pd"], edges), observed=False).agg(n=("r_nod", "size"), r_nod=("r_nod", "mean"), disp=("disp", "mean"))
    print(p_s.join(p_0, lsuffix="_same", rsuffix="_ord0").round(2).to_string())

    # 5. Check `FEST(6)` vs `RAIN` vs `CLEAR` — `r9` vs `rs_exp_180` AND `city_vol_pm60m`!
    print("\n=== 5. `r9` BY `day_type` x `city_dh_vol_ratio` (DOES RAIN/CLEAR ALSO DEPEND ON `city_dh_vol_ratio`?!) ===")
    df["dr_b"] = pd.cut(df["city_dh_vol_ratio"], [0, 0.9, 1.05, 1.25, 1.6, 2.0, 4.0])
    print(df.pivot_table(index="dr_b", columns="dtype", values="r9", aggfunc="mean", observed=False).round(2).to_string())
    # Also check `FEST(6)` by `dist_clean_km` vs `trv` vs `prep` (is festival additive OR multiplicative on travel OR prep?!)
    print("\n=== 6. ON `FEST(6)` AT `17:00-20:30`: IS EXTRA `r9` PROPORTIONAL TO `dist_clean_km` OR `prep` OR CONSTANT? ===")
    fe = df[(df["dtype"] == "FEST(6)") & df["hour_float"].between(17.0, 20.5)]
    print("  by dist:\n", fe.groupby(pd.qcut(fe["dist_clean_km"], 5), observed=False).agg(n=("r9", "size"), r9=("r9", "mean"), dist=("dist_clean_km", "mean")).round(2).to_string())
    print("  by veh:\n", fe.groupby("vehicle").agg(n=("r9", "size"), r9=("r9", "mean")).round(2).to_string())
    print("  by items:\n", fe.groupby("items_count").agg(n=("r9", "size"), r9=("r9", "mean")).round(2).to_string())

    # 7. Exact `items_count` multiplicative vs additive residual check on `items=1..8`!
    print("\n=== 7. EXACT `y - (v9 - prep_rest)` vs `prep_rest / exp(0.075*(items-2))` FOR items 1..8! ===")
    pr_raw = oof_c["prep_rest"].astype(np.float64)
    y_no_p = y - (v9 - pr_raw)
    pr_base = pr_raw / np.exp(0.075 * (df["items_count"].to_numpy(np.float64) - 2.0))
    df["y_no_p"] = y_no_p; df["pr_base"] = pr_base
    g_it = df.groupby("items_count").agg(n=("y", "size"), y_nop=("y_no_p", "mean"), pr_b=("pr_base", "mean"))
    g_it["mult_ratio"] = g_it["y_nop"] / g_it["pr_b"]
    g_it["diff_add"] = g_it["y_nop"] - g_it["pr_b"]
    print(g_it.round(3).to_string())


if __name__ == "__main__":
    main()
