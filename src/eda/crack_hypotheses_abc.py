"""Test Hypotheses A, B, C on the 10 bimodal riders causing 36%+ of ALL MSE!

Hyp A: Observable trigger (130+ cols, river, bank, bridge, bearing, day, rain, rest, drop, jitter, id, sec, next/prev)
Hyp B: TWO hidden riders (one 0.25x fast, one 1.00x normal) colliding on the EXACT same key!
       Test: compare dh_pd (prev_drop -> curr_pick) and dt_prev when (fast_{t-1} == fast_t) vs (fast_{t-1} != fast_t)!
       If Hyp B is true, SAME-MODE consecutive orders have tiny dh_pd (~2 km) and DIFF-MODE have huge dh_pd (~10 km)!
Hyp C: Same rider switching randomly (i.i.d. or Markov chain) between fast/normal mode!
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y
    df["v8"] = v8
    df["res"] = y - v8
    df["trv"] = trv
    df["non_trv"] = non_trv
    df["lr"] = np.where(trv > 8.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["is_slow"] = np.where(df["lr"].notna(), (df["lr"] > 1.25).astype(float), np.nan)
    df["id_num"] = pd.to_numeric(df["id"].astype(str).str.replace(r"\D+", "", regex=True), errors="coerce").fillna(-1)
    df["val_per_item"] = df["order_value"] / np.maximum(1, df["items_count"])
    df["r_jit"] = np.hypot((df["restaurant_lat"] - df["r_lat_c"]) * 111.0, (df["restaurant_lon"] - df["r_lon_c"]) * 106.4)
    df["d_jit"] = np.hypot((df["drop_lat"] - df["d_lat_c"]) * 111.0, (df["drop_lon"] - df["d_lon_c"]) * 106.4)
    df["ts_sec"] = df["dt_ist"].dt.second
    df["ts_min_h"] = df["dt_ist"].dt.minute
    df["rx_side"] = (df["rx_km"] > 0).astype(float)
    df["dx_side"] = (df["dx_km"] > 0).astype(float)
    df["cross_approx"] = (df["rx_side"] != df["dx_side"]).astype(float)
    df["l1_dist"] = np.abs(df["delta_x_km"]) + np.abs(df["delta_y_km"])
    df["idle_next"] = df["cs_dt_next"] - df["v8"]
    df["log_dtn"] = np.log1p(np.maximum(df["cs_dt_next"], 0))
    df["log_dtp"] = np.log1p(np.maximum(df["cs_dt_prev"], 0))
    df["est_rain"] = oof_c["rain_day"].astype(float) if "rain_day" in oof_c else df["city_day_vol_ratio"]
    df["drop_ss"] = oof_c["drop_ss"].astype(float)
    df["prep"] = oof_c["prep"].astype(float) if "prep" in oof_c else 0.0

    # Key 8 pure/unmerged bimodal riders!
    b_rids = [20, 90, 91, 39, 33, 122, 34, 71]
    sub = df[df["true_rider_id"].isin(b_rids) & df["is_slow"].notna()].copy()
    print(f"=== POOLED 8 BIMODAL RIDERS (n={len(sub)}, slow_rate={sub['is_slow'].mean():.3f}) ===")

    # HYPOTHESIS B TEST: Consecutive orders inside SAME DAY of each rider!
    print("\n=== HYPOTHESIS B TEST: ARE THESE 2 COLLIDING RIDERS (GPS + MODE MARKOV)? ===")
    same_mode_dh, diff_mode_dh = [], []
    same_mode_dt, diff_mode_dt = [], []
    p_slow_given_slow, p_slow_given_fast = [], []
    # Also check R126 and R38 separately!
    for label, rlist in [("8 bimodal (20,90,91,39,33,122,34,71)", b_rids), ("R20 ONLY (pure P1 EV)", [20]), ("R39 ONLY (P1 moto)", [39]), ("R90 ONLY (P2 bike)", [90]), ("R126 ONLY (P2m scooter)", [126]), ("R38 ONLY (P1 moto skew=-2.7)", [38])]:
        s_dh, d_dh, s_dt, d_dt = [], [], [], []
        trans = np.zeros((2, 2), int)
        # Sort by true_rider_id + ts_min (for P2m R126, check BOTH raw rider_id and Hungarian chain_id!)
        grp_col = "chain_id" if label.startswith("R126") else "true_rider_id"
        sdf = df[df["true_rider_id"].isin(rlist) & df["is_slow"].notna()].sort_values([grp_col, "ts_min"])
        if label.startswith("R126"):
            # Separate 0.25x (<0.65) vs normal (>=0.65)!
            m_mode = (sdf["lr"] >= 0.65).astype(int).to_numpy()
        elif label.startswith("R38"):
            m_mode = (sdf["lr"] >= 0.65).astype(int).to_numpy()
        else:
            m_mode = sdf["is_slow"].astype(int).to_numpy()
        g = sdf[grp_col].to_numpy()
        day = sdf["day_idx_int"].to_numpy()
        ts = sdf["ts_min"].to_numpy()
        rx, ry = sdf["rx_km"].to_numpy(), sdf["ry_km"].to_numpy()
        dx, dy = sdf["dx_km"].to_numpy(), sdf["dy_km"].to_numpy()
        for i in range(1, len(sdf)):
            if g[i] == g[i - 1] and day[i] == day[i - 1]:
                dh = np.hypot(rx[i] - dx[i - 1], ry[i] - dy[i - 1])
                dt = ts[i] - ts[i - 1]
                trans[m_mode[i - 1], m_mode[i]] += 1
                if m_mode[i] == m_mode[i - 1]:
                    s_dh.append(dh); s_dt.append(dt)
                else:
                    d_dh.append(dh); d_dt.append(dt)
        p00 = trans[0, 0] / max(trans[0].sum(), 1)
        p11 = trans[1, 1] / max(trans[1].sum(), 1)
        print(f"  {label:36s}: pairs={trans.sum():4d} | P(0->0)={p00:.3f} P(1->1)={p11:.3f} | SAME dh_med={np.median(s_dh) if s_dh else -1:5.2f} dt_med={np.median(s_dt) if s_dt else -1:5.0f} | DIFF dh_med={np.median(d_dh) if d_dh else -1:5.2f} dt_med={np.median(d_dt) if d_dt else -1:5.0f}")
        print(f"     transition matrix [[0->0, 0->1],[1->0, 1->1]] = {trans.tolist()}")

    # Also test R126 and R38 FAST (<0.65) vs NORMAL (>=0.65) by DAY and HOUR and COORDS!
    print("\n=== CHECK R126 (<0.65 vs >=0.65) & R38 (<0.65 vs >=0.65) ===")
    for rid in [126, 38]:
        s = df[(df["true_rider_id"] == rid) & df["lr"].notna()].copy()
        s["is_norm"] = (s["lr"] >= 0.65).astype(int)
        print(f"  R{rid}: n={len(s)}, fast(<0.65)={(s['is_norm']==0).sum()} ({(s['is_norm']==0).mean()*100:.1f}%)")
        gd = s.groupby("day_idx_int")["is_norm"].agg(n="size", f_rate=lambda x: 1 - x.mean())
        print(f"    day fast_rate mean={gd['f_rate'].mean():.3f} std={gd['f_rate'].std():.3f} (0% days={(gd['f_rate']==0).sum()}, 100% days={(gd['f_rate']==1).sum()} / {len(gd)})")
        # Check AUC of ALL features on R126!
        # Check spatial distribution of fast vs norm on R126!
        print(f"    FAST mean(rx,ry,dx,dy)=({s.loc[s.is_norm==0,['rx_km','ry_km','dx_km','dy_km']].mean().round(2).to_dict()})")
        print(f"    NORM mean(rx,ry,dx,dy)=({s.loc[s.is_norm==1,['rx_km','ry_km','dx_km','dy_km']].mean().round(2).to_dict()})")

    # Also test if R20 fast/slow is SAME ACROSS THE ENTIRE DAY (day-level mode?) or order-level!
    print("\n=== CHECK R20, R90, R39, R33, R122, R34, R71, R91 DAY-LEVEL MODE ===")
    for rid in b_rids:
        s = df[(df["true_rider_id"] == rid) & df["is_slow"].notna()]
        gd = s.groupby("day_idx_int")["is_slow"].agg(n="size", sr="mean")
        gb = gd[gd["n"] >= 3]
        p0 = s["is_slow"].mean()
        iid_sd = np.sqrt(p0 * (1 - p0) / gb["n"].median())
        print(f"  R{rid:3d}: p_slow={p0:.3f} | days(n>=3)={len(gb):2d} | day_sr_std={gb['sr'].std():.3f} vs iid={iid_sd:.3f} ({gb['sr'].std()/iid_sd:.2f}x) | 0%_days={(gb['sr']==0).sum()} 100%_days={(gb['sr']==1).sum()}")

    # HYPOTHESIS A: Scan ALL 130+ numeric columns + categoricals for AUC predicting is_slow on pooled 8 riders!
    print("\n=== HYPOTHESIS A: SCAN ALL NUMERIC FEATURES FOR AUC(feature -> is_slow) ON 8 BIMODAL RIDERS ===")
    yv = sub["is_slow"].to_numpy(int)
    num_cols = [c for c in sub.select_dtypes(include=[np.number]).columns if c not in ("delivery_minutes", "y", "v8", "res", "lr", "is_slow", "p")]
    aucs = []
    for c in num_cols:
        x = sub[c].to_numpy(np.float64)
        ok = np.isfinite(x)
        if ok.sum() > 200 and np.std(x[ok]) > 1e-12:
            a = roc_auc_score(yv[ok], x[ok])
            aucs.append((c, a, abs(a - 0.5)))
    adf = pd.DataFrame(aucs, columns=["col", "auc", "dev"]).sort_values("dev", ascending=False)
    print(adf.head(25).round(4).to_string(index=False))

    # Categorical slow rates!
    print("\n=== CATEGORICAL SLOW RATES (POOLED 8 BIMODAL RIDERS) ===")
    for cat in ["cuisine", "payment", "dow", "cross_approx", "rx_side", "dx_side", "is_weekend"]:
        print(f"  {cat}:", sub.groupby(cat)["is_slow"].agg(n="size", sr="mean").round(3).to_dict()["sr"])

    # Check rest_id & drop_id variance of is_slow!
    for ent in ["rest_id", "drop_id", "day_idx_int", "half_hour_int"]:
        ge = sub.groupby(ent)["is_slow"].agg(n="size", sr="mean")
        gb = ge[ge["n"] >= 8]
        if len(gb) >= 5:
            p0 = sub["is_slow"].mean()
            iid = np.sqrt(p0 * (1 - p0) / gb["n"].median())
            print(f"  {ent:14s} (n>=8, k={len(gb):3d}, med={gb['n'].median():.0f}): sr_std={gb['sr'].std():.3f} vs iid={iid:.3f} ({gb['sr'].std()/iid:.2f}x)")

    # Check R126 & R38 with exact same AUC scan!
    print("\n=== HYPOTHESIS A FOR R126 (is_fast = lr < 0.65) ===")
    s126 = df[(df["true_rider_id"] == 126) & df["lr"].notna()].copy()
    y126 = (s126["lr"] < 0.65).astype(int).to_numpy()
    a126 = []
    for c in num_cols:
        x = s126[c].to_numpy(np.float64)
        ok = np.isfinite(x)
        if ok.sum() > 200 and np.std(x[ok]) > 1e-12:
            a = roc_auc_score(y126[ok], x[ok])
            a126.append((c, a, abs(a - 0.5)))
    print(pd.DataFrame(a126, columns=["col", "auc", "dev"]).sort_values("dev", ascending=False).head(15).round(4).to_string(index=False))

    # Check R20 first 30 orders chronologically on days with >= 4 orders!
    print("\n=== R20 CHRONOLOGICAL SAMPLE (FIRST 6 BUSY DAYS) ===")
    r20 = df[(df["true_rider_id"] == 20) & df["lr"].notna()].sort_values("ts_min")
    days_b = r20.groupby("day_idx_int").size()
    days_b = days_b[days_b >= 4].index[:6]
    cols = ["day_idx_int", "hour_float", "dist_clean_km", "rx_km", "ry_km", "dx_km", "dy_km", "cross_approx", "cs_dt_prev", "cs_dt_next", "trv", "lr", "y", "v8"]
    print(r20[r20["day_idx_int"].isin(days_b)][cols].round(2).to_string())


if __name__ == "__main__":
    main()
