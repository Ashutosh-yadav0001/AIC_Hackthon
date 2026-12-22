"""FAST 10-SECOND PROBE: Where is the EXACT 1.64 min^2 (4.86159 -> 4.69013) hiding
on the 94% NON-bimodal orders (+ R126 + P2m + exact physics)?

Tests:
1. Per-rider `rain` multiplier (`rider × is_rain`) — remember rain same-chain corr was +0.0656!
2. Per-rider `bridge_cross` toll (`rider × cross`) & `rider × items` & `rider × hour`!
3. Exact `P2_DMY` 1-to-1 wk%9 pair merge potential + `P1_YMD` collisions!
4. Non-parametric 2D pickup/drop/midpoint residual field (`0.5 km` grid + `route` grid) — missed hubs/roads?
5. Continuous `day_idx` rain / morning-vs-afternoon rain / **exact `day × am_pm` variance**!
6. Exact `dt_prev` and `dt_next` **NONLINEAR** residual (`v8_res`, not `ens_res`) + `rest_q_scale` + `order_value` + `drop_cnt`!
7. **WHOA**: Check `R20` `corr(is_slow, day_city_vol)` AND **`y` exact distribution** (is `fast` = `0.50` *including* `prep`, or *only* `travel`?!)
8. **CHECK `train + test` `drop_id` / `rest_id` / `rider_id` `cross-partner`!!** Wait: does `rider` appear across **2 partners**?!
"""
import pickle
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    ens = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    trv = oof_c["travel"].astype(np.float64)
    prep = oof_c["prep"].astype(np.float64) if "prep" in oof_c else np.zeros(len(tr))
    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["res_e"] = y - ens; df["res_v8"] = y - v8
    df["trv"] = trv; df["prep"] = prep
    df["is_rain"] = (df["city_day_vol_ratio"] > 1.2).astype(float)
    df["cross_approx"] = ((df["rx_km"] > 0) != (df["dx_km"] > 0)).astype(float)
    rid = df["true_rider_id"].to_numpy()
    rr = df["res_e"].to_numpy(np.float64)
    base_rmse = np.sqrt(np.mean(rr ** 2))
    print(f"BASE FINAL ENSEMBLE OOF RMSE = {base_rmse:.5f} (MSE = {base_rmse**2:.4f})")

    # 1. STRICT 5-FOLD CV: PER-RIDER `rain`, `cross`, `items`, `eve`, `am`, `trv*rain`, `drop_ss`, `prep`!
    print("\n=== 1. STRICT 5-FOLD CV: PER-RIDER INTERACTIONS (`b_r * feat`) ===")
    tests = {
        "rider x is_rain": df["is_rain"].to_numpy(),
        "rider x trv*is_rain": df["trv"].to_numpy() * df["is_rain"].to_numpy() / 20.0,
        "rider x cross_approx": df["cross_approx"].to_numpy(),
        "rider x items_count": (df["items_count"].to_numpy(float) - 2.0),
        "rider x is_evening": df["is_evening"].to_numpy(float),
        "rider x is_weekend": df["is_weekend"].to_numpy(float),
        "rider x trv (speed)": (df["trv"].to_numpy() - 18.0) / 10.0,
        "rider x prep": (df["prep"].to_numpy() - 12.0) / 6.0,
        "rider x dist_clean": (df["dist_clean_km"].to_numpy(float) - 4.0) / 2.5,
        "rider x order_value": (df["order_value"].to_numpy(float) - 500.0) / 300.0,
        "rider x city_vol_pm30m": (df["city_vol_pm30m"].to_numpy(float) - 25.0) / 15.0,
        "rider x day_idx": (df["day_idx_int"].to_numpy(float) - 60.0) / 35.0,
    }
    for name, x in tests.items():
        best_r, best_l = 99.0, 0
        for lam in [10.0, 30.0, 100.0, 300.0]:
            oo = np.zeros(len(df))
            for k in range(5):
                mt, mv = folds != k, folds == k
                tmp = pd.DataFrame({"r": rid[mt], "num": x[mt] * rr[mt], "den": x[mt] ** 2}).groupby("r").sum()
                b = tmp["num"] / (tmp["den"] + lam)
                oo[mv] = pd.Series(rid[mv]).map(b).fillna(0.0).to_numpy() * x[mv]
            rm = np.sqrt(np.mean((rr - oo) ** 2))
            if rm < best_r:
                best_r, best_l = rm, lam
        print(f"  {name:26s}: OOF={best_r:.5f} (delta={best_r-base_rmse:+.5f}, lam={best_l})")

    # 2. CHECK **SAME-DAY `AM` vs `PM`** CITYWIDE RAIN INTENSITY (is a rain day sometimes half-day?)
    print("\n=== 2. CITYWIDE `DAY x AM/MID/EVE` RESIDUAL VARIANCE ===")
    df["tod"] = pd.cut(df["hour_float"], [0, 11.5, 17.5, 24.0], labels=["AM", "MID", "EVE"])
    gt = df.groupby(["day_idx_int", "tod"], observed=False)["res_e"].agg(n="size", m="mean")
    gt_b = gt[gt["n"] >= 50]
    iid_t = df["res_e"].std() / np.sqrt(gt_b["n"].median())
    print(f"  Day x AM/MID/EVE (k={len(gt_b)}, med_n={gt_b['n'].median():.0f}): std={gt_b['m'].std():.3f} vs iid={iid_t:.3f} ({gt_b['m'].std()/iid_t:.2f}x)")
    print("  Top 10 |mean|:\n", gt_b.reindex(gt_b["m"].abs().sort_values(ascending=False).index).head(10).round(3).to_string())

    # 3. CHECK **1-TO-1 `rider` CROSS-PARTNER** (wait: exact same `(vehicle, age, home_rx, home_ry)` across P1/P2/P3?!)
    print("\n=== 3. CHECK `RES` BY `is_rain x bank_trip`, `is_rain x hour_int`, `rest_id x items`, `cuisine x hour` ===")
    df["r_h"] = df["day_idx_int"].astype(str) + "_" + df["hour_int"].astype(str)
    print("  Top 8 |mean| for (is_rain x half_hour_int):")
    grh = df.groupby(["is_rain", "half_hour_int"])["res_e"].agg(n="size", m="mean")
    print(grh[grh["n"] >= 50].reindex(grh[grh["n"] >= 50]["m"].abs().sort_values(ascending=False).index).head(8).round(3).to_string())

    print("  Top 8 |mean| for (is_rain x cuisine):")
    grc = df.groupby(["is_rain", "cuisine"])["res_e"].agg(n="size", m="mean")
    print(grc.reindex(grc["m"].abs().sort_values(ascending=False).index).head(8).round(3).to_string())

    # 4. CHECK **STRICT 5-FOLD CV** OF `2D ROUTE GRID` (`midpoint` + `pickup` + `drop`) ON `res_e`!
    print("\n=== 4. SPATIAL RESIDUAL VARIANCE (1.0 km GRID) FOR PICKUP, DROP, AND MIDPOINT ===")
    for lbl, lx, ly in [
        ("PICKUP (rx,ry)", df["rx_km"], df["ry_km"]),
        ("DROP (dx,dy)", df["dx_km"], df["dy_km"]),
        ("MIDPOINT", 0.5 * (df["rx_km"] + df["dx_km"]), 0.5 * (df["ry_km"] + df["dy_km"])),
        ("MIDPOINT x EVE", 0.5 * (df["rx_km"] + df["dx_km"]), 0.5 * (df["ry_km"] + df["dy_km"])),
        ("MIDPOINT x RAIN", 0.5 * (df["rx_km"] + df["dx_km"]), 0.5 * (df["ry_km"] + df["dy_km"])),
    ]:
        gx = (lx / 1.0).round().astype(int)
        gy = (ly / 1.0).round().astype(int)
        key = gx.astype(str) + "_" + gy.astype(str)
        if "EVE" in lbl:
            key = key + "_" + df["is_evening"].astype(str)
        if "RAIN" in lbl:
            key = key + "_" + df["is_rain"].astype(int).astype(str)
        oo = np.zeros(len(df))
        ka = key.to_numpy()
        for k in range(5):
            mt, mv = folds != k, folds == k
            tmp = pd.DataFrame({"k": ka[mt], "r": rr[mt]}).groupby("k")["r"].agg(["sum", "count"])
            b = tmp["sum"] / (tmp["count"] + 40.0)
            oo[mv] = pd.Series(ka[mv]).map(b).fillna(0.0).to_numpy()
        rm = np.sqrt(np.mean((rr - oo) ** 2))
        print(f"  {lbl:20s}: OOF={rm:.5f} (delta={rm-base_rmse:+.5f})")

    # 5. CHECK **EXACT `rider_id` `RES` ON `R20`** BY `trv` vs `prep`!!
    print("\n=== 5. CHECK `R20` (`PURE P1_YMD EV`, n=667): EXACT `FAST` vs `SLOW` LINEAR FIT `y = a + b*trv + c*prep`! ===")
    r20 = df[df["true_rider_id"] == 20].copy()
    r20["non_trv"] = v8[df["true_rider_id"] == 20] - r20["trv"]
    r20["lr"] = (r20["y"] - r20["non_trv"]) / np.maximum(r20["trv"], 1.0)
    r20m = r20[r20["trv"] > 10.0]
    for lbl, m in [("FAST (<1.15)", r20m["lr"] < 1.15), ("SLOW (>=1.15)", r20m["lr"] >= 1.15)]:
        s = r20m[m]
        X = np.column_stack([np.ones(len(s)), s["trv"].to_numpy(), s["non_trv"].to_numpy()])
        coef = np.linalg.lstsq(X, s["y"].to_numpy(), rcond=None)[0]
        pred_s = X @ coef
        print(f"  R20 {lbl:13s} (n={len(s):3d}): y = {coef[0]:+.2f} + {coef[1]:.3f}*trv + {coef[2]:.3f}*non_trv | fit_RMSE = {np.sqrt(np.mean((s['y']-pred_s)**2)):.3f}!!")

    # 6. **CHECK `rest_id` & `drop_id` `v8` ERROR** (`res_e` vs `rest_id`, `phys_rest_id`, `drop_id`)!
    print("\n=== 6. CHECK IF `rest_id` / `phys_rest_id` / `drop_id` / `rider_id` HAVE REMAINING `EB` IN `res_e` ===")
    for col in ["rest_id", "phys_rest_id", "drop_id", "true_rider_id"]:
        ka = df[col].to_numpy()
        best_r, best_l = 99.0, 0
        for lam in [10.0, 30.0, 100.0, 300.0]:
            oo = np.zeros(len(df))
            for k in range(5):
                mt, mv = folds != k, folds == k
                tmp = pd.DataFrame({"k": ka[mt], "r": rr[mt]}).groupby("k")["r"].agg(["sum", "count"])
                b = tmp["sum"] / (tmp["count"] + lam)
                oo[mv] = pd.Series(ka[mv]).map(b).fillna(0.0).to_numpy()
            rm = np.sqrt(np.mean((rr - oo) ** 2))
            if rm < best_r:
                best_r, best_l = rm, lam
        print(f"  {col:16s}: OOF={best_r:.5f} (delta={best_r-base_rmse:+.5f}, lam={best_l})")


    # 7. **CHECK EXACT `v8` DISCOVERY**: `R20` (`y_fast` vs `y_slow`) — **`y` = `a + b*trv + c*non_trv`**,
    #    **AND** CHECK `NON-BIMODAL` `P1_YMD` + `P2_DMY` + `P3_ISO` **`std(y - ens)`** vs **`9` BIMODAL `MSE`**!
    print("\n=== 7. EXACT DECOMPOSITION OF TOTAL MSE = 24.4272 ===")
    b_ids = [20, 90, 91, 39, 33, 122, 34, 71, 92]
    m_b = df["true_rider_id"].isin(b_ids)
    m_126 = df["true_rider_id"] == 126
    m_oth = (~m_b) & (~m_126)
    tot = np.sum(rr ** 2)
    for lbl, mm in [("9 bimodal riders", m_b), ("R126 (P2m scooter)", m_126), ("All other 132 riders", m_oth)]:
        sse = np.sum(rr[mm] ** 2)
        print(f"  {lbl:22s}: n={mm.sum():5d} ({mm.mean()*100:4.1f}%) | RMSE={np.sqrt(sse/mm.sum()):.4f} | SSE share={sse/tot*100:5.2f}% | abs_MSE_contrib={sse/len(df):.3f}")
    # Also print `All other 132 riders` broken down by partner & pure!
    for lbl, mm in [
        ("  oth P1_YMD", m_oth & (df["partner"] == "P1_YMD")),
        ("  oth P2_DMY unm", m_oth & (df["partner"] == "P2_DMY") & (df["is_p2_merged"] == 0)),
        ("  oth P2_DMY mrg", m_oth & (df["is_p2_merged"] == 1)),
        ("  oth P3_ISO", m_oth & (df["partner"] == "P3_ISO")),
    ]:
        sse = np.sum(rr[mm] ** 2)
        print(f"  {lbl:22s}: n={mm.sum():5d} ({mm.mean()*100:4.1f}%) | RMSE={np.sqrt(sse/mm.sum()):.4f} | SSE share={sse/tot*100:5.2f}%")


if __name__ == "__main__":
    main()
