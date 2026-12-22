"""Quantify exact MSE headroom in:
1. `P2_DMY` 0.5-rounding `wk % 9` boundary crossings (`R87+R88`, `R104+...`, `R126+...`, etc.)!
2. `P1_YMD` colliding `(vehicle, age)` groups (like `R38+R39`)!
3. Why `P3_ISO` (100% pure 13 riders!) still has `RMSE = 5.154` (EV=5.415, bike=6.514 vs P2 EV=4.117, P1 bike=4.775)!
   If pure `P3_ISO` itself has a missing physics term, we'll find it in 5 seconds!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    ens = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["v8"] = v8; df["res_e"] = y - ens; df["res_v8"] = y - v8
    df["trv"] = oof_c["travel"].astype(np.float64)
    df["wk"] = df["day_idx_int"] // 7
    df["w9"] = df["wk"] % 9

    # 1. P2_DMY (vehicle, age) groups showing `wk % 9` slides!
    print("=== 1. P2_DMY (vehicle, age_group) CROSS-RATING wk%9 SLIDES ===")
    p2 = df[df["partner"] == "P2_DMY"].copy()
    p2["age_g"] = p2["rider_age"].fillna(-1).astype(int)
    for (veh, ag), sg in p2.groupby(["vehicle", "age_g"]):
        if sg["true_rider_id"].nunique() >= 2 or sg["rider_rating"].nunique() >= 2:
            if len(sg) < 200:
                continue
            piv_n = sg.pivot_table(index="true_rider_id", columns="w9", values="y", aggfunc="size", fill_value=0)
            # Only print groups where at least one rider has big count swing (max/min > 2.5 or zeros!)
            has_swing = any((row.min() == 0 and row.max() >= 15) or (row.max() > 2.5 * max(row.min(), 1)) for _, row in piv_n.iterrows())
            if has_swing:
                print(f"\n  [{veh} | age={ag} | n={len(sg)}]:")
                piv_r = sg.pivot_table(index="true_rider_id", columns="w9", values="res_e", aggfunc="mean")
                for rid in piv_n.index:
                    rat = sg.loc[sg["true_rider_id"] == rid, "rider_rating"].iloc[0]
                    rmse_r = np.sqrt(np.mean(sg.loc[sg["true_rider_id"] == rid, "res_e"] ** 2))
                    p2m = int(sg.loc[sg["true_rider_id"] == rid, "is_p2_merged"].iloc[0])
                    s_line = " ".join(f"{int(piv_n.loc[rid, w]):3d}" for w in range(9))
                    print(f"    R{int(rid):3d} (rat={rat:.1f}, p2m={p2m}, rmse={rmse_r:4.2f}) cnt: {s_line}")

    # 2. P3_ISO: ALL 13 PURE RIDERS AUTOPSY (WHY IS EV=5.415, bike=6.514, P3=5.154?!)
    print("\n=== 2. ALL 13 PURE P3_ISO RIDERS (100% ZERO COLLISION!) ===")
    p3 = df[df["partner"] == "P3_ISO"].copy()
    g3 = p3.groupby("true_rider_id").agg(
        n=("y", "size"), veh=("vehicle", "first"), age=("rider_age", "first"),
        y_m=("y", "mean"), trv_m=("trv", "mean"), dist_m=("dist_clean_km", "mean"),
        rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))),
        sd_lr=("res_e", lambda s: (s / np.maximum(p3.loc[s.index, "trv"], 5.0)).std()),
        skew=("res_e", lambda s: s.skew()),
        q95=("res_e", lambda s: s.abs().quantile(0.95)),
    )
    print(g3.round(3).to_string())

    # Compare P3_ISO vs P1_YMD vs P2_DMY `|res_e|` normalized by `y` and by `trv` and by `v8`!
    print("\n=== 3. ERROR SCALING: std(res_e) BY `trv` QUINTILE & PARTNER ===")
    df["trv_q"] = pd.cut(df["trv"], [0, 8, 12, 16, 22, 32, 100])
    print(df.groupby(["partner", "trv_q"], observed=False).agg(n=("res_e", "size"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))), sd_rel=("res_e", lambda s: (s / np.maximum(df.loc[s.index, "trv"], 1)).std())).round(3).unstack(0).to_string())

    # Check P3_ISO residual autocorrelation & `res_e` vs EVERY feature (including `trv`, `y_prev`, `second`, `dist`!)
    print("\n=== 4. PURE P3_ISO ONLY: CHECK `res_e` vs `y_prev`, `res_prev`, `dt_prev`, `dt_next`, `items`, `order_value`, `rest_rating` ===")
    p3s = p3.sort_values(["true_rider_id", "ts_min"]).copy()
    sm = (p3s["true_rider_id"].to_numpy()[1:] == p3s["true_rider_id"].to_numpy()[:-1]) & (p3s["day_idx_int"].to_numpy()[1:] == p3s["day_idx_int"].to_numpy()[:-1])
    dt = p3s["ts_min"].to_numpy()[1:] - p3s["ts_min"].to_numpy()[:-1]
    r1, r0 = p3s["res_e"].to_numpy()[1:], p3s["res_e"].to_numpy()[:-1]
    print(f"  P3 pure same-day pairs: n={sm.sum()}, corr(r_t, r_t-1) = {np.corrcoef(r1[sm], r0[sm])[0,1]:+.4f}")
    for lo, hi in [(0, 20), (20, 45), (45, 90), (90, 240), (240, 1440)]:
        m = sm & (dt >= lo) & (dt < hi)
        if m.sum() > 50:
            print(f"    dt [{lo:3d}, {hi:4d}): n={m.sum():4d} | corr(r_t, r_t-1)={np.corrcoef(r1[m], r0[m])[0,1]:+.4f} | mean={r1[m].mean():+.3f} | rmse={np.sqrt(np.mean(r1[m]**2)):.3f}")

    # CHECK P3_ISO residual vs `trv` & `prep`!
    print("\n=== 5. PURE P3_ISO ONLY: `res_e` DISTRIBUTION SHAPE (GAUSSIAN? LOG-NORMAL? MIXTURE? BIMODAL?) ===")
    print("  P3 quantiles:", np.round(np.quantile(p3["res_e"], [0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.995]), 2))
    print("  P3 res_e / trv (trv>10) quantiles:", np.round(np.quantile((p3.loc[p3.trv>10, "res_e"] / p3.loc[p3.trv>10, "trv"]), [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), 3))
    print("  P3 |res_e| / v8 quantiles:", np.round(np.quantile(p3["res_e"].abs() / p3["v8"], [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]), 3))
    # CHECK `P3_ISO` `res_e` BY `city_day_vol_ratio` (CLEAR vs RAIN!) AND `rider_rating` AND `trv_q`!
    print("\n  P3_ISO CLEAR vs RAIN (vol_ratio > 1.2) by vehicle:")
    p3["is_rain"] = (p3["city_day_vol_ratio"] > 1.2).astype(int)
    print(p3.groupby(["is_rain", "vehicle"]).agg(n=("res_e", "size"), m=("res_e", "mean"), rmse=("res_e", lambda s: np.sqrt(np.mean(s**2))), rel_sd=("res_e", lambda s: (s / p3.loc[s.index, "v8"]).std())).round(3).to_string())

    # 6. Check P3_ISO `res_e` vs **time since rider's last drop** (`dt_prev - y_prev`) and **kitchen queue**!
    print("\n=== 6. PURE P3_ISO `res_e` BY `res_e` OF SAME `phys_rest_id` WITHIN ±15 MIN! ===")
    df_s = df.sort_values(["phys_rest_id", "ts_min"])
    sp = df_s["phys_rest_id"].to_numpy()[1:] == df_s["phys_rest_id"].to_numpy()[:-1]
    dtp = df_s["ts_min"].to_numpy()[1:] - df_s["ts_min"].to_numpy()[:-1]
    r1, r0 = df_s["res_e"].to_numpy()[1:], df_s["res_e"].to_numpy()[:-1]
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 45), (45, 120)]:
        m = sp & (dtp >= lo) & (dtp < hi)
        if m.sum() > 50:
            print(f"    same phys_rest dt [{lo:2d}, {hi:3d}): n={m.sum():5d} | corr(r_t, r_t-1) = {np.corrcoef(r1[m], r0[m])[0,1]:+.4f}")

    # 7. Check **P3_ISO** `R0..R12`: is `res_e` **correlated with `sin(2pi*t/...)`**, `items_count`, `order_value`, `r_rad_km`, `d_rad_km`?
    # Print ALL P3_ISO `corr(res_e, col)` with |corr| > 0.025!
    print("\n=== 7. P3_ISO ONLY: FEATURES WITH |corr(res_e, col)| > 0.022 ===")
    num_c = [c for c in p3.select_dtypes(include=[np.number]).columns if c not in ("delivery_minutes", "y", "ens", "v8", "res_e", "res_v8")]
    hits = []
    for c in num_c:
        x = p3[c].to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() > 200 and np.std(x[ok]) > 1e-12:
            cr = np.corrcoef(x[ok], p3["res_e"].to_numpy()[ok])[0, 1]
            if abs(cr) > 0.022:
                hits.append((c, round(cr, 4)))
    print(" ", sorted(hits, key=lambda t: -abs(t[1])))


if __name__ == "__main__":
    main()
