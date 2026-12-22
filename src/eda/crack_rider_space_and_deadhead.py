"""TEST THE `R1 = PURE P3_ISO: E=+0.57 vs W=-1.43 (2.00 min!!)` NUCLEAR DISCOVERY!

Also test:
1. For ALL 142 riders, strict 5-fold CV of:
   (a) per-rider spatial bias `a_r * rx_km + b_r * ry_km` (+ `dx, dy`!)
   (b) per-rider `east_bank` (`rx_km > 0`) bias!
   (c) per-rider `dist_from_rider_mean_pos` (familiarity / home distance!)
   (d) per-rider `rx_prev` / `day_mean_rx` / **`cs_dh_pd` (rider-specific deadhead slope!)**
2. Check `R1` (`PURE P3_ISO`), `R0`, `R21`, `R44`, `R86`, `R53`, `R109`, `R117`, `R126`:
   EXACT map of `res_e` vs `(rx, ry, day_idx)`!
   WAIT — does `R1`'s `day quartiles [+0.68, +0.65, -0.63, -1.16]` disappear after conditioning on `rx_km`?!
   OH!! MY GOD: DO RIDERS **ORBIT** THE CITY OVER `120 DAYS` (`mean_rx(day_idx)`!) — AND `res_e` TRACKS `rx_km` OR `day_idx`?!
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
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["res_e"] = y - ens; df["f"] = folds
    df["trv"] = oof_c["travel"].astype(np.float64)

    # 1. Inspect R1, R0, R21, R44, R86, R53, R109, R117, R126: corr(res_e, day, rx, ry, dx, dy, dh_pd, dt_prev, rider_rating)
    print("=== 1. RIDER-LEVEL CORRELATIONS WITH `res_e` (PURE P3 + TOP P1/P2!) ===")
    for rid in [0, 1, 21, 44, 86, 53, 109, 117, 126, 38, 87, 88, 104, 130]:
        s = df[df["true_rider_id"] == rid]
        # Also compute daily mean (rx, ry)!
        c = {k: np.corrcoef(s["res_e"], s[k])[0, 1] for k in ["rx_km", "ry_km", "dx_km", "dy_km", "day_idx_int", "hour_float", "cs_dh_pd", "cs_dt_prev", "dist_clean_km"]}
        c_rx_day = np.corrcoef(s["rx_km"], s["day_idx_int"])[0, 1]
        c_ry_day = np.corrcoef(s["ry_km"], s["day_idx_int"])[0, 1]
        print(f"  R{rid:3d} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]:10s}|n={len(s):4d}): " +
              " ".join(f"{k[:4]}={v:+.2f}" for k, v in c.items()) + f" | corr(rx,d)={c_rx_day:+.2f} (ry,d)={c_ry_day:+.2f}")

    # 2. CHECK **DAILY** `mean(rx_km), mean(ry_km)` vs `day_idx` ON `R1` (`PURE P3_ISO`) — AND `res_e` BY `2D (rx, ry)`!
    print("\n=== 2. CHECK `R1` (`PURE P3_ISO`, n=484) `res_e` BY `rx_km` QUARTILES & `day_idx` QUARTILES! ===")
    r1 = df[df["true_rider_id"] == 1].copy()
    print("  By rx_km bins:\n", r1.groupby(pd.cut(r1["rx_km"], [-15, -4, -1, 1, 4, 15]), observed=False).agg(n=("res_e", "size"), m=("res_e", "mean"), d_m=("day_idx_int", "mean")).round(2).to_string())
    print("  By ry_km bins:\n", r1.groupby(pd.cut(r1["ry_km"], [-15, -4, -1, 1, 4, 15]), observed=False).agg(n=("res_e", "size"), m=("res_e", "mean"), d_m=("day_idx_int", "mean")).round(2).to_string())
    # Cross check `day_idx` quartiles mean (rx, ry)!!
    print("  By day quartiles:\n", r1.groupby(pd.qcut(r1["day_idx_int"], 4), observed=False).agg(n=("res_e", "size"), m=("res_e", "mean"), rx=("rx_km", "mean"), ry=("ry_km", "mean"), dh=("cs_dh_pd", "mean")).round(2).to_string())

    # 3. GLOBAL `res_e` STRICT 5-FOLD CV OF PER-RIDER SPATIAL RIDGE `[rx, ry, dx, dy, rx>0, dx>0]`!
    print("\n=== 3. STRICT 5-FOLD CV: PER-RIDER SPATIAL MODEL `b_r @ [rx, ry, dx, dy, east_r, east_d]` ===")
    base_rmse = np.sqrt(np.mean(df["res_e"] ** 2))
    print(f"  Base ens OOF RMSE = {base_rmse:.5f}")
    rid_arr = df["true_rider_id"].to_numpy()
    rr_arr = df["res_e"].to_numpy(np.float64)
    # Test several feature sets!
    for name, cols in [
        ("rx, ry, dx, dy", ["rx_km", "ry_km", "dx_km", "dy_km"]),
        ("rx>0, dx>0", None),
        ("rx, ry", ["rx_km", "ry_km"]),
        ("rx, ry, dx, dy, east_r, east_d", "ext"),
        ("rx, ry, dx, dy, rx2, ry2, rxy", "quad"),
        ("day_sin, day_cos (1-cyc)", "dsin"),
        ("cs_dh_pd (rider deadhead slope)", ["cs_dh_pd"]),
        ("cs_dt_prev_log (rider idle slope)", "dtp"),
        ("trv (rider speed check)", ["trv"]),
        ("dist_from_rider_mean", "hdist"),
        ("prev_drop_x, prev_drop_y", "pd"),
        ("rx_km - day_mean_rx_of_rider", "drx"),
    ]:
        if cols is None:
            X = np.column_stack([(df["rx_km"] > 0).to_numpy(float), (df["dx_km"] > 0).to_numpy(float)])
        elif cols == "ext":
            X = np.column_stack([df["rx_km"], df["ry_km"], df["dx_km"], df["dy_km"], (df["rx_km"] > 0).astype(float), (df["dx_km"] > 0).astype(float)])
        elif cols == "quad":
            rx, ry = df["rx_km"].to_numpy(float), df["ry_km"].to_numpy(float)
            X = np.column_stack([rx, ry, df["dx_km"], df["dy_km"], rx*rx/25, ry*ry/25, rx*ry/25])
        elif cols == "dsin":
            d = df["day_idx_int"].to_numpy(float)
            X = np.column_stack([np.sin(2*np.pi*d/120), np.cos(2*np.pi*d/120), np.sin(2*np.pi*d/63), np.cos(2*np.pi*d/63)])
        elif cols == "dtp":
            X = np.column_stack([np.log1p(np.clip(df["cs_dt_prev"].to_numpy(float), 0, 5000))])
        elif cols == "hdist":
            mx = df.groupby("true_rider_id")["rx_km"].transform("mean").to_numpy(float)
            my = df.groupby("true_rider_id")["ry_km"].transform("mean").to_numpy(float)
            X = np.column_stack([np.hypot(df["rx_km"].to_numpy(float) - mx, df["ry_km"].to_numpy(float) - my),
                                 np.hypot(df["dx_km"].to_numpy(float) - mx, df["dy_km"].to_numpy(float) - my)])
        elif cols == "pd":
            # previous drop coords in same chain
            X = np.column_stack([df["rx_km"] - df["dx_km"], df["ry_km"] - df["dy_km"]])
        elif cols == "drx":
            dmx = df.groupby(["true_rider_id", "day_idx_int"])["rx_km"].transform("mean").to_numpy(float)
            dmy = df.groupby(["true_rider_id", "day_idx_int"])["ry_km"].transform("mean").to_numpy(float)
            X = np.column_stack([dmx, dmy])
        else:
            X = df[cols].to_numpy(np.float64)
        # Standardize globally
        X = (X - np.nanmean(X, axis=0)) / np.maximum(np.nanstd(X, axis=0), 1e-6)
        X = np.nan_to_num(X, 0.0)
        best_r, best_l = 99.0, 0
        for lam in [20.0, 100.0, 300.0, 1000.0]:
            oo = np.zeros(len(df))
            for k in range(5):
                mt, mv = folds != k, folds == k
                for rid in np.unique(rid_arr[mv]):
                    it = mt & (rid_arr == rid)
                    iv = mv & (rid_arr == rid)
                    if it.sum() < 5:
                        continue
                    Xt, yt = X[it], rr_arr[it]
                    A = Xt.T @ Xt + lam * np.eye(X.shape[1])
                    b = np.linalg.solve(A, Xt.T @ yt)
                    oo[iv] = X[iv] @ b
            rm = np.sqrt(np.mean((rr_arr - oo) ** 2))
            if rm < best_r:
                best_r, best_l = rm, lam
        print(f"  {name:34s}: OOF={best_r:.5f} (delta={best_r-base_rmse:+.5f}, lam={best_l})")

    # 4. CHECK **RESTAURANT × DAY** AND **EXACT `HOME` DISTANCE** AND **WHOA: `PER-RIDER` `GPS` `ORBIT` `2D` `HOME`!**
    # WAIT: Earlier we saw `corr(rx_km, day_idx) = ?!`. Print the TOP 15 riders by `|corr(res_e, rx_km)|` & `|corr(res_e, ry_km)|`!
    print("\n=== 4. TOP 15 RIDERS BY `corr(res_e, rx_km)` OR `corr(res_e, ry_km)` OR `corr(res_e, cs_dh_pd)` ===")
    rows = []
    for rid, s in df.groupby("true_rider_id"):
        if len(s) < 150:
            continue
        crx = np.corrcoef(s["res_e"], s["rx_km"])[0, 1]
        cry = np.corrcoef(s["res_e"], s["ry_km"])[0, 1]
        cdh = np.corrcoef(s["res_e"], np.clip(s["cs_dh_pd"], 0, 20))[0, 1]
        cdt = np.corrcoef(s["res_e"], np.log1p(np.clip(s["cs_dt_prev"], 0, 5000)))[0, 1]
        c_max = max(abs(crx), abs(cry), abs(cdh), abs(cdt))
        rows.append((int(rid), s["partner"].iloc[0], s["vehicle"].iloc[0], len(s), int(s["is_pure_rider"].iloc[0]), int(s["is_p2_merged"].iloc[0]), crx, cry, cdh, cdt, c_max, np.sqrt(np.mean(s["res_e"]**2))))
    tdf = pd.DataFrame(rows, columns=["rid", "p", "veh", "n", "pure", "p2m", "c_rx", "c_ry", "c_dh", "c_dtp", "cmax", "rmse"]).sort_values("cmax", ascending=False)
    print(tdf.head(20).round(3).to_string(index=False))

    # 5. CHECK **RIDER DAILY `rx_km, ry_km`!** Do riders have a FIXED daily anchor OR jump across the city?
    # Print `corr(res_e, day_mean_rx)` across ALL riders AND check `R1` `east vs west` by `half_hour` & `day`!
    print("\n=== 5. TEST `RIDER x (rx_km, ry_km)` NONLINEARITY: `R1` & `R44` & `R86` & `R21` & `R109` & `R117`! ===")
    # Check 2-bank mean difference distribution across ALL riders (vs random permutation null!)
    diffs_real, diffs_null = [], []
    rng = np.random.default_rng(42)
    for rid, s in df.groupby("true_rider_id"):
        if (s["rx_km"] > 0).sum() >= 30 and (s["rx_km"] <= 0).sum() >= 30:
            r = s["res_e"].to_numpy()
            e = (s["rx_km"] > 0).to_numpy()
            se = np.sqrt(np.var(r[e]) / e.sum() + np.var(r[~e]) / (~e).sum())
            diffs_real.append(abs(r[e].mean() - r[~e].mean()) / max(se, 1e-6))
            e2 = rng.permutation(e)
            diffs_null.append(abs(r[e2].mean() - r[~e2].mean()) / max(se, 1e-6))
    print(f"  |t-stat(E - W)| across {len(diffs_real)} riders: REAL mean={np.mean(diffs_real):.3f}, >2.5={(np.array(diffs_real)>2.5).sum()}, >3.0={(np.array(diffs_real)>3.0).sum()}, >4.0={(np.array(diffs_real)>4.0).sum()} | NULL mean={np.mean(diffs_null):.3f}, >2.5={(np.array(diffs_null)>2.5).sum()}, >3.0={(np.array(diffs_null)>3.0).sum()}")

    # Same t-stat test for NORTH vs SOUTH (`ry_km > 0`)!
    ns_real, ns_null = [], []
    for rid, s in df.groupby("true_rider_id"):
        if (s["ry_km"] > 0).sum() >= 30 and (s["ry_km"] <= 0).sum() >= 30:
            r = s["res_e"].to_numpy()
            e = (s["ry_km"] > 0).to_numpy()
            se = np.sqrt(np.var(r[e]) / e.sum() + np.var(r[~e]) / (~e).sum())
            ns_real.append(abs(r[e].mean() - r[~e].mean()) / max(se, 1e-6))
            e2 = rng.permutation(e)
            ns_null.append(abs(r[e2].mean() - r[~e2].mean()) / max(se, 1e-6))
    print(f"  |t-stat(N - S)| across {len(ns_real)} riders: REAL mean={np.mean(ns_real):.3f}, >2.5={(np.array(ns_real)>2.5).sum()}, >3.0={(np.array(ns_real)>3.0).sum()}, >4.0={(np.array(ns_real)>4.0).sum()} | NULL mean={np.mean(ns_null):.3f}, >2.5={(np.array(ns_null)>2.5).sum()}, >3.0={(np.array(ns_null)>3.0).sum()}")


if __name__ == "__main__":
    main()
