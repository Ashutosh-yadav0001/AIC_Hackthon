"""LASER-SCAN the exact Top-4 gains remaining in v9_physics (4.90424 -> 4.84563 in L2!):
1. `dh_pd` & `dh_next` x (`dt_prev`, `dt_next`, `vehicle`, `rain`, `cross`)!
2. `city_vol_pm60m` / `city_vol_pm30m` / `city_dh_vol_ratio` (clear vs rain, travel mult vs additive)!
3. `rs_exp_180` / `cs_ord_in_day` rider fatigue / workload curve!
4. `min_to_1430` & `sin_hf`: EXACT 5-min bins around 06:30, 08:30, 10:30, 12:00, 14:30, 18:00, 22:00
   + check `14:30` interaction with `partner`, `vehicle`, `dist`, `rest_prep`, `rain`!
5. Compare `l2_lgbm_v9` (`4.84563`) vs `v9_physics` (`4.90424`) by segment & verify ZERO echo!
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
    l9 = np.load(ARTIFACTS_DIR / "oof_l2_lgbm_v9.npy")
    x9 = np.load(ARTIFACTS_DIR / "oof_l2_xgb_v9.npy")
    ens9 = 0.5 * l9 + 0.5 * x9
    print(f"v9={np.sqrt(np.mean((y-v9)**2)):.5f} | lgbm_v9={np.sqrt(np.mean((y-l9)**2)):.5f} | xgb_v9={np.sqrt(np.mean((y-x9)**2)):.5f} | 50/50={np.sqrt(np.mean((y-ens9)**2)):.5f}")

    df = tr.copy()
    df["r9"] = y - v9
    df["rl"] = y - l9
    df["trv"] = oof_c["travel"].astype(np.float64)
    df["is_rain"] = (df["city_day_vol_ratio"] > 1.2).astype(int)
    df["min_of_day"] = (df["hour_float"] * 60.0).round().astype(int)

    # 1. DEADHEAD x dt_prev x vehicle x rain (on v9 residuals r9!)
    print("\n=== 1. EXACT `cs_dh_pd` LAW STILL IN v9 (`y - v9`) ===")
    hp = df[(df["cs_dh_pd"] >= 0) & (df["is_p2_merged"] == 0)].copy()  # clean P1+P3+unm P2!
    hp["dt_b"] = pd.cut(hp["cs_dt_prev"], [0, 10, 20, 35, 55, 90, 160, 400, 5000])
    hp["dh_b"] = pd.cut(hp["cs_dh_pd"], [0, 1.5, 3.0, 5.0, 8.0, 25.0])
    print("  Mean r9 (cs_dt_prev x cs_dh_pd) on CLEAN chains:\n", hp.pivot_table(index="dt_b", columns="dh_b", values="r9", aggfunc="mean", observed=False).round(2).to_string())
    print("\n  Mean r9 (cs_dh_pd x vehicle) when cs_dt_prev < 90:")
    hp90 = hp[hp["cs_dt_prev"] < 90]
    print(hp90.pivot_table(index="dh_b", columns="vehicle", values="r9", aggfunc="mean", observed=False).round(2).to_string())
    print("\n  Mean r9 (cs_dh_pd x is_rain) when cs_dt_prev < 90:")
    print(hp90.pivot_table(index="dh_b", columns="is_rain", values="r9", aggfunc="mean", observed=False).round(2).to_string())
    # ALSO check `cs_dh_pd` x `cs_dt_prev` on **P3_ISO** and **P1_YMD**!
    print("\n  EXACT `cs_dh_next` x `cs_dt_next` on CLEAN chains (y - v9):")
    hn = df[(df["cs_dh_next"] >= 0) & (df["is_p2_merged"] == 0)].copy()
    hn["dtn_b"] = pd.cut(hn["cs_dt_next"], [0, 15, 30, 50, 80, 130, 300, 5000])
    hn["dhn_b"] = pd.cut(hn["cs_dh_next"], [0, 1.5, 3.0, 5.0, 8.0, 25.0])
    print(hn.pivot_table(index="dtn_b", columns="dhn_b", values="r9", aggfunc="mean", observed=False).round(2).to_string())
    # Slope of r9 vs dh_pd by `dt_prev` bin!
    print("\n  Linear slope d(r9)/d(cs_dh_pd) [min/km] by `cs_dt_prev` bin (clean chains):")
    for idx, sg in hp.groupby("dt_b", observed=False):
        if len(sg) > 200:
            x = np.clip(sg["cs_dh_pd"].to_numpy(), 0, 20)
            sl = np.polyfit(x, sg["r9"].to_numpy(), 1)[0]
            print(f"    dt {str(idx):16s} (n={len(sg):5d}): slope = {sl:+.3f} min/km | mean r9 = {sg['r9'].mean():+.3f}")
    # Slope of r9 vs dh_pd by `vehicle` when dt_prev in [0, 45]!
    print("\n  EXACT `dh_pd` slope [min/km] by `dt_prev` x `vehicle` (dt < 55, n>=200):")
    hp55 = hp[hp["cs_dt_prev"] < 55]
    for v in ["motorcycle", "scooter", "ev", "bicycle"]:
        sv = hp55[hp55["vehicle"] == v]
        x = np.clip(sv["cs_dh_pd"].to_numpy(), 0, 20)
        print(f"    {v:10s} (n={len(sv):4d}): slope = {np.polyfit(x, sv['r9'].to_numpy(), 1)[0]:+.3f} min/km | mean r9 = {sv['r9'].mean():+.3f}")
    # Check **EXACT `cs_dh_pd` > 0** when `cs_dt_prev > 160` (long idle!)
    print("\n  LONG IDLE (dt_prev > 180) d(r9)/d(cs_dh_pd) by partner:")
    hpl = hp[hp["cs_dt_prev"] > 180]
    for p_n in ["P1_YMD", "P2_DMY", "P3_ISO"]:
        sp = hpl[hpl["partner"] == p_n]
        print(f"    {p_n}: n={len(sp):5d}, slope={np.polyfit(np.clip(sp['cs_dh_pd'],0,20), sp['r9'], 1)[0]:+.3f} min/km")

    # 2. EXACT `city_vol_pm60m` & `city_dh_vol_ratio` CURVE (CLEAR vs RAIN!)
    print("\n=== 2. `city_vol_pm60m` & `city_dh_vol_ratio` RESIDUAL (y - v9) ===")
    for col in ["city_vol_pm30m", "city_vol_pm60m", "city_dh_vol_ratio", "rs_exp_180"]:
        print(f"\n  by {col} (CLEAR vs RAIN):")
        q = pd.qcut(df[col], 8, duplicates="drop")
        print(df.pivot_table(index=q, columns="is_rain", values="r9", aggfunc=["count", "mean"], observed=False).round(3).to_string())

    # 3. EXACT 5-MIN BIN CHECK AROUND `14:30`, `08:30`, `10:30`, `18:00`, `19:00`!
    print("\n=== 3. EXACT 5-MIN PROFILE OF `y - v9` AROUND 14:30 (13:55 to 15:10) ===")
    m14 = df[df["min_of_day"].between(835, 910)].copy()
    m14["m5"] = (m14["min_of_day"] // 5) * 5
    g14 = m14.groupby("m5").agg(n=("r9", "size"), r9=("r9", "mean"), rl=("rl", "mean"), p1=("r9", lambda s: s[m14.loc[s.index,"partner"]=="P1_YMD"].mean()), p3=("r9", lambda s: s[m14.loc[s.index,"partner"]=="P3_ISO"].mean()))
    for mm, r in g14.iterrows():
        print(f"  {mm//60:02d}:{mm%60:02d} (n={int(r['n']):3d}): r9={r['r9']:+5.2f} | rl={r['rl']:+5.2f} | P1={r['p1']:+5.2f} | P3={r['p3']:+5.2f}")

    # Check if `14:30` cliff interacts with `vehicle` / `cuisine` / `is_rain` / `partner`!
    print("\n=== 3b. `r9` FOR [12:00..14:30] vs [14:30..17:00] BY `partner` x `vehicle` x `is_rain` ===")
    ml = df[df["hour_float"].between(12.0, 17.0)].copy()
    ml["pre1430"] = (ml["hour_float"] < 14.5).astype(int)
    print(ml.pivot_table(index="pre1430", columns=["partner", "is_rain"], values="r9", aggfunc="mean").round(3).to_string())
    # Check ALL 48 half-hours by `partner`!
    piv_p = df.pivot_table(index="half_hour_int", columns="partner", values="r9", aggfunc="mean")
    piv_p["spread"] = piv_p.max(axis=1) - piv_p.min(axis=1)
    print("\n  Top 8 half-hours with BIGGEST P1/P2/P3 spread in `y - v9`:\n", piv_p.sort_values("spread", ascending=False).head(8).round(3).to_string())

    # 4. CHECK `r9` vs **`cs_dt_prev` (fine bins)** on PURE/CLEAN riders (`dh_pd` controlled!)
    print("\n=== 4. `r9` BY `cs_dt_prev` FINE BINS (CLEAN CHAINS!) ===")
    dt_edges = [0, 5, 10, 15, 20, 28, 40, 55, 75, 110, 170, 260, 450, 900, 1500, 5000]
    hp["dtf"] = pd.cut(hp["cs_dt_prev"], dt_edges)
    print(hp.groupby("dtf", observed=False).agg(n=("r9", "size"), r9=("r9", "mean"), rl=("rl", "mean"), dh=("cs_dh_pd", "mean")).round(3).to_string())

    # 5. CHECK `rs_exp_180` vs **`cs_dh_pd`**! (WAIT: does `rs_exp_180` just correlate with `cs_dt_prev`?)
    print("\n=== 5. CORR(r9, cs_dh_pd) ON `v9` & `l2_lgbm_v9` + `v9` RESIDUAL `P2` `chain` CHECK ===")
    print("  Clean chains: corr(r9, rs_dh_pd)=", round(hp["r9"].corr(hp["rs_dh_pd"].clip(0, 20)), 4), "vs corr(rl, rs_dh_pd)=", round(hp["rl"].corr(hp["rs_dh_pd"].clip(0, 20)), 4))
    print("  Clean chains: corr(r9, rs_exp_180)=", round(hp["r9"].corr(hp["rs_exp_180"]), 4), "vs corr(rl, rs_exp_180)=", round(hp["rl"].corr(hp["rs_exp_180"]), 4))
    print("  All rows:     corr(r9, city_vol_pm60m)=", round(df["r9"].corr(df["city_vol_pm60m"]), 4), "vs corr(rl, city_vol_pm60m)=", round(df["rl"].corr(df["city_vol_pm60m"]), 4))
    # CHECK `r9` **DIFF** BY `true_rider_prob`, `is_p2_merged`, `is_p1_slot_coll`!
    print("\n=== 6. `y - v9` BY `rest_cnt` / `drop_cnt` / `items_count` / `payment` / `cuisine` ===")
    print("  By items_count:", df.groupby("items_count")["r9"].agg(n="size", m="mean").round(3).to_dict()["m"])
    print("  By is_p1_slot_coll:", df.groupby("is_p1_slot_coll")["r9"].agg(n="size", m="mean", rmse=lambda s: np.sqrt(np.mean(s**2))).round(3).to_string())
    print("  By is_p2_regime_mix:", df.groupby("is_p2_regime_mix")["r9"].agg(n="size", m="mean", rmse=lambda s: np.sqrt(np.mean(s**2))).round(3).to_string())

    # 7. SEGMENT BREAKDOWN: `v9` -> `l2_lgbm_v9`!
    print("\n=== 7. SEGMENT BREAKDOWN: `v9_physics` (4.90424) -> `l2_lgbm_v9` (4.84563) ===")
    b = [20, 90, 91, 92, 39, 33, 122, 34, 71]
    mb = df["orig_rider_v4_id"].isin(b); m126 = df["orig_rider_v4_id"] == 126; mo = (~mb) & (~m126)
    for l, mm in [("9 bimodal", mb), ("R126", m126), ("oth P1_YMD", mo & (df.partner == "P1_YMD")), ("oth P2_DMY unm", mo & (df.partner == "P2_DMY") & (df.is_p2_merged == 0)), ("oth P2_DMY mrg", mo & (df.is_p2_merged == 1)), ("oth P3_ISO", mo & (df.partner == "P3_ISO"))]:
        e9 = np.sqrt(np.mean(df.loc[mm, "r9"] ** 2))
        el = np.sqrt(np.mean(df.loc[mm, "rl"] ** 2))
        print(f"  {l:16s}: v9={e9:.4f} -> lgbm_v9={el:.4f} (d={el-e9:+.4f})")


if __name__ == "__main__":
    main()
