"""Quick 4-question check before building entities_v3 + structural_v7:
A. Exact interaction of `dt_prev`, `dh_pd`, `prev_busy`, `dt_next` with `day_mult` & `is_rider_wait` (rider deadhead!).
B. Why P3_ISO had corr(res, items_count) = +0.1122 (items × prep_mult? items × partner? items × cuisine?).
C. Why P2/P3 had corr(res, city_day_vol_ratio) = +0.05..+0.06 (partner × rain? festival days × partner?).
D. Drop-id residual histogram on clean v6 residuals (check why SS-EM jumped to sig1=5.00!).
"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v6 import NavapurPhysicsV6, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)

    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        o6 = m6.forward_components(b6, soft_cross=False)
        pred = o6["pred"].numpy()
        dm = np.exp(o6["day_tot"].numpy())
        prep = o6["prep_rest"].numpy()
        trv = o6["travel"].numpy()
        p6_nd = pred - m6.drop_bias.numpy()[tr["drop_id"].to_numpy()]

    df = tr.copy()
    df["p6"] = pred
    df["res"] = y - pred
    df["day_m"] = dm
    df["prep"] = prep
    df["trv"] = trv
    df["is_va"] = (folds == 0).astype(int)
    va = df[df["is_va"] == 1].copy()

    # Question B: P3_ISO items_count slope!
    print("=== B. EXACT items_count SLOPE BY PARTNER, CUISINE, PREP_HOUR, RAIN ===")
    bi = float(m6.b_items.detach())
    bh = float(m6.b_items_hi.detach())
    va["it_eff"] = va["res"] + bi * (va["items_count"] - 2.0) + bh * np.maximum(0.0, va["items_count"] - 6.0)
    for p, gp in va.groupby("partner"):
        sl, ic = np.polyfit(gp["items_count"], gp["it_eff"], 1)
        print(f"  partner {p:6s} (n={len(gp):4d}): slope={sl:+.3f} min/item (model bi={bi:.3f})")
    for c, gc in va.groupby("cuisine"):
        sl, _ = np.polyfit(gc["items_count"], gc["it_eff"], 1)
        print(f"  cuisine {c:12s}: slope={sl:+.3f} min/item")
    for lbl, mm in [("lunch 12-14", va["hour_int"].between(12,14)), ("dinner 19-21", va["hour_int"].between(19,21)), ("other", ~va["hour_int"].isin([12,13,14,19,20,21]))]:
        s = va[mm]
        sl, _ = np.polyfit(s["items_count"], s["it_eff"], 1)
        print(f"  hour {lbl:12s}: slope={sl:+.3f} min/item")
    for lbl, mm in [("clear", va["day_m"] < 1.25), ("rain", va["day_m"] >= 1.25)]:
        s = va[mm]
        sl, _ = np.polyfit(s["items_count"], s["it_eff"], 1)
        print(f"  wx   {lbl:12s}: slope={sl:+.3f} min/item")
    # Check P3 items_count binned!
    print("  P3_ISO it_eff by items_count:", va[va["partner"]=="P3_ISO"].groupby("items_count")["it_eff"].agg(["size", "mean"]).round(2).to_dict("index"))
    print("  P1_YMD it_eff by items_count:", va[va["partner"]=="P1_YMD"].groupby("items_count")["it_eff"].agg(["size", "mean"]).round(2).to_dict("index"))
    # Check items_count × restaurant mean prep!
    va["prep_q"] = pd.qcut(va["prep"], 3)
    print("  slope by prep tercile:", {str(k): round(float(np.polyfit(g["items_count"], g["it_eff"], 1)[0]), 3) for k, g in va.groupby("prep_q", observed=False)})

    # Question C: partner × day_mult / rain / festival / hour!
    print("\n=== C. PARTNER × RAIN / FESTIVAL / EVENING RESIDUALS ===")
    va["rain_b"] = (va["day_m"] > 1.25).astype(int)
    print("  by (partner, rain):", va.groupby(["partner", "rain_b"])["res"].agg(["size", "mean", "std"]).round(3).to_string())
    fest_d = {"2026-10-20","2026-10-25","2026-11-07","2026-11-22","2026-12-25","2026-12-31"}
    va["fest"] = va["date_str"].isin(fest_d).astype(int)
    print("  by (partner, fest, is_evening):", va[va["fest"]==1].groupby(["partner", "is_evening"])["res"].agg(["size", "mean", "std"]).round(3).to_string())
    # Check travel ratio on rain days by partner!
    print("  by (partner, fest==1, rain==0) res corr with vol_dh:", {p: round(float(gp["res"].corr(gp["city_dh_vol_ratio"])), 4) for p, gp in va.groupby("partner")})
    # Check top 8 worst dates by RMSE and mean residual!
    dm_d = va.groupby("date_str").agg(n=("id","size"), m=("res","mean"), rmse=("res", lambda s: np.sqrt(np.mean(s**2))), vol=("city_day_vol_ratio","first"), fest=("fest","first"), rain=("rain_b","first"))
    print("  Top 8 worst dates by |mean res|:")
    print(dm_d.reindex(dm_d["m"].abs().sort_values(ascending=False).index).head(8).round(3).to_string())
    # Check partner × date correlation of residual!
    piv = va.pivot_table(index="date_str", columns="partner", values="res", aggfunc="mean")
    print("  Cross-partner daily mean residual corr:\n", piv.corr().round(3).to_string())
    # Check day_m x partner travel slope!
    for p, gp in va[va["rain_b"] == 1].groupby("partner"):
        print(f"  RAIN {p:6s}: corr(res, trv)={gp['res'].corr(gp['trv']):+.4f}, corr(res, dist)={gp['res'].corr(gp['dist_clean_km']):+.4f}, corr(res, hour)={gp['res'].corr(gp['hour_float']):+.4f}")

    # Question D: drop_id histogram on train fold (y - p6_nd)!
    print("\n=== D. CLEAN v6 DROP_ID HISTOGRAM (n_tr >= 20) ===")
    df_d = pd.DataFrame({"d": tr.loc[folds != 0, "drop_id"].to_numpy(), "r": y[folds != 0] - p6_nd[folds != 0]})
    g_d = df_d.groupby("d")["r"].agg(["size", "mean"])
    big = g_d[g_d["size"] >= 20]["mean"]
    print(f"  n_clusters(>=20)={len(big)}, hist[-4..12]:", np.histogram(big, bins=[-4,-2,-1,0,1,2,3,4,5,6,7,8,9,10,12,20])[0].tolist())
    print(f"  percentiles: {big.quantile([0.05,0.25,0.5,0.75,0.85,0.9,0.95,0.99]).round(2).to_dict()}")
    print(f"  n>3.0: {(big>3).sum()}, n>5.0: {(big>5).sum()}, mean(n<=3): {big[big<=3].mean():.3f}, std(n<=3): {big[big<=3].std():.3f}, mean(n>3): {big[big>3].mean():.3f}, std(n>3): {big[big>3].std():.3f}")

    # Question A2: check P1_YMD `dt_prev` / `dh_pd` ON ALL TRAIN (not just pure!) AND check if `dh_pd` correlates with `dt_prev` even within `dt_prev == [0, 15]` vs `prev_y`!
    print("\n=== A. QUICK CHECK: `res` vs `r_prev_y` AT `dt_prev < 15` (STACKED) & `dt_prev > 180` (IDLE) ON PURE RIDERS ===")
    # Also check `dh_pd` vs `dist_prev_rest_to_curr_rest` AND `dt_prev` on **`day_idx` = 0..119**!
    grp_k = tr.groupby(["partner", "vehicle", "rider_age"])["true_rider_id"].nunique()
    pure_va = grp_k[grp_k == 1].index
    # Check if `res` of `is_first` or `dt_prev > 600` depends on `r_pos - city_center` OR `prev_drop`!
    df_p = df[df.set_index(["partner", "vehicle", "rider_age"]).index.isin(pure_va) & df["partner"].isin(["P1_YMD", "P3_ISO"])].copy()
    df_p["ts"] = df_p["day_idx_int"] * 1440.0 + df_p["hour_float"] * 60.0
    df_p = df_p.sort_values(["true_rider_id", "ts"])
    df_p["dt_prev"] = df_p.groupby("true_rider_id")["ts"].diff()
    df_p["dh_pd"] = np.hypot(df_p["rx_km"] - df_p.groupby("true_rider_id")["dx_km"].shift(1), df_p["ry_km"] - df_p.groupby("true_rider_id")["dy_km"].shift(1))
    df_p["prev_cross"] = ((df_p.groupby("true_rider_id")["dx_km"].shift(1) - 0.6) * (df_p["rx_km"] - 0.6) < 0).astype(float)
    s_long = df_p[(df_p["dt_prev"] > 180) & df_p["dh_pd"].notna() & (df_p["res"].abs() < 20)]
    print(f"  dt_prev>180 (|res|<20, n={len(s_long)}): corr(dh_pd)={s_long['res'].corr(s_long['dh_pd']):+.4f}, corr(prev_cross)={s_long['res'].corr(s_long['prev_cross']):+.4f}")
    print("  mean res by prev_cross (0 vs 1) at dt_prev>180:", s_long.groupby("prev_cross")["res"].agg(["size", "mean"]).round(3).to_dict("index"))
    # OH!! CHECK `res` BY `dh_pd` AT `rain == 0` vs `rain == 1`!!
    s_long["rain"] = (s_long["day_m"] > 1.25).astype(int)
    for r in [0, 1]:
        sr = s_long[s_long["rain"] == r]
        sl, ic = np.polyfit(sr["dh_pd"], sr["res"], 1)
        print(f"  dt_prev>180, rain={r} (n={len(sr):4d}): res = {ic:+.2f} + {sl:+.3f} * dh_pd_km")
    # CHECK `res` BY `dh_pd` AT `morning` vs `evening`!!
    for lbl, hm in [("offpeak", ~s_long["hour_int"].isin([18,19,20,21])), ("eve 18-21", s_long["hour_int"].isin([18,19,20,21]))]:
        sr = s_long[hm]
        sl, ic = np.polyfit(sr["dh_pd"], sr["res"], 1)
        print(f"  dt_prev>180, {lbl:9s} (n={len(sr):4d}): res = {ic:+.2f} + {sl:+.3f} * dh_pd_km")


if __name__ == "__main__":
    main()
