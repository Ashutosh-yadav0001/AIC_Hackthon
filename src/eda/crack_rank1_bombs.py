"""Crack the exact #1 goldmine:
1. Exact distribution of idle = cs_dt_next - y on PURE riders (is dt_next >= y? exact censoring law!)
2. Exact 2-mode speed/travel distribution on top 15 worst riders (36%+ of ALL MSE!)
3. Exact Bayesian posterior gain of P(slow | dt_next, v8_pred, rider) on those riders!
4. Inspect rider 126 (8.2% of ALL MSE, skew=-1.29) & rider 38 (skew=-2.70) — mixed or bimodal?
5. Check whether v8_pred > cs_dt_next happens and how often y <= cs_dt_next!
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
    p = np.load(ARTIFACTS_DIR / "oof_final_ensemble.npy")
    v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    trv = oof_c["travel"].astype(np.float64)
    non_trv = v8 - trv

    df = tr.copy()
    df["y"] = y
    df["p"] = p
    df["v8"] = v8
    df["res"] = y - p
    df["trv"] = trv
    df["non_trv"] = non_trv
    df["lr"] = np.where(trv > 6.0, (y - non_trv) / np.maximum(trv, 1.0), np.nan)
    df["idle_true"] = df["cs_dt_next"] - df["y"]
    df["idle_pred"] = df["cs_dt_next"] - df["p"]

    # 1. EXACT idle = cs_dt_next - y ON PURE RIDERS (same day, cs_dt_next < 600)
    print("=== 1. EXACT DISTRIBUTION OF idle = cs_dt_next - y (SAME DAY) ===")
    for lbl, m in [
        ("PURE (P1+P3, dt_next < 600)", (df["is_pure_rider"] == 1) & (df["cs_dt_next"] < 600)),
        ("PURE (P3_ISO exact sec!)", (df["partner"] == "P3_ISO") & (df["cs_dt_next"] < 600)),
        ("PURE (P1_YMD exact sec!)", (df["partner"] == "P1_YMD") & (df["is_pure_rider"] == 1) & (df["cs_dt_next"] < 600)),
        ("P2_DMY unmerged", (df["partner"] == "P2_DMY") & (df["is_p2_merged"] == 0) & (df["cs_dt_next"] < 600)),
        ("P2_DMY Hungarian merged", (df["is_p2_merged"] == 1) & (df["cs_dt_next"] < 600)),
        ("P1_YMD colliding", (df["partner"] == "P1_YMD") & (df["is_pure_rider"] == 0) & (df["cs_dt_next"] < 600)),
    ]:
        s = df.loc[m, "idle_true"].to_numpy()
        qs = np.quantile(s, [0.001, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"  {lbl:28s}: n={len(s):5d} | <0: {(s<0).mean()*100:5.2f}% | <-5: {(s<-5).mean()*100:5.2f}% | <-15: {(s<-15).mean()*100:5.2f}% | qs={np.round(qs, 1)}")

    # Histogram of idle_true near 0 for P3_ISO exact!
    s3 = df.loc[(df["partner"] == "P3_ISO") & (df["cs_dt_next"] < 300), "idle_true"].to_numpy()
    edges = [-60, -30, -20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300]
    cnt, _ = np.histogram(s3, bins=edges)
    print("\n  P3_ISO histogram of (dt_next - y):")
    for a, b, c in zip(edges[:-1], edges[1:], cnt):
        print(f"    [{a:4d}, {b:4d}): {c:5d}  {'#' * (c // 25)}")

    # Check mean(y - p) when p > dt_next (exact censoring violation!!)!
    print("\n=== 2. RESIDUAL WHEN idle_pred = cs_dt_next - p IS SMALL / NEGATIVE! ===")
    for lbl, m in [
        ("PURE P1+P3", df["is_pure_rider"] == 1),
        ("P1_YMD coll", (df["partner"] == "P1_YMD") & (df["is_pure_rider"] == 0)),
        ("P2_DMY unm", (df["partner"] == "P2_DMY") & (df["is_p2_merged"] == 0)),
        ("P2_DMY mrg", df["is_p2_merged"] == 1),
    ]:
        sub = df.loc[m & (df["cs_dt_next"] < 600)]
        bins = [-100, -30, -15, -5, 0, 5, 15, 30, 60, 120, 600]
        g = sub.groupby(pd.cut(sub["idle_pred"], bins), observed=False).agg(
            n=("res", "size"), m_res=("res", "mean"), sd=("res", "std"),
            m_trv=("trv", "mean"), pct_y_le_dt=("idle_true", lambda x: (x >= 0).mean() * 100),
        )
        print(f"\n  [{lbl}]:\n" + g.round(2).to_string())

    # 3. TOP 15 WORST RIDERS: BIMODALITY & dt_next SEPARATION!
    print("\n=== 3. TOP 15 WORST RIDERS — BIMODALITY, MODES, AND dt_next SIGNAL ===")
    top_rids = [126, 20, 90, 39, 122, 33, 91, 34, 71, 38, 21, 0, 88, 6, 5]
    for rid in top_rids:
        sub = df[df["true_rider_id"] == rid].copy()
        res_s = sub["res"].to_numpy()
        lr_s = sub["lr"].dropna().to_numpy()
        lr_q = np.quantile(lr_s, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(lr_s) > 20 else [0] * 5
        # Check residual split by threshold 0 on res vs cs_dt_next and idle_pred!
        m_dt = sub["cs_dt_next"] < 600
        sd_all = np.sqrt(np.mean(res_s ** 2))
        c_dt = np.corrcoef(sub.loc[m_dt, "res"], sub.loc[m_dt, "cs_dt_next"])[0, 1] if m_dt.sum() > 20 else 0
        c_id = np.corrcoef(sub.loc[m_dt, "res"], sub.loc[m_dt, "idle_pred"])[0, 1] if m_dt.sum() > 20 else 0
        c_logid = np.corrcoef(sub.loc[m_dt, "res"], np.log1p(np.maximum(sub.loc[m_dt, "cs_dt_next"], 0)))[0, 1] if m_dt.sum() > 20 else 0
        # Compare rider's res vs dt_prev, hour, trv, dist, items, day_idx, rain proxy!
        c_trv = np.corrcoef(sub["res"], sub["trv"])[0, 1]
        c_dp = np.corrcoef(sub.loc[sub["cs_dt_prev"] < 600, "res"], sub.loc[sub["cs_dt_prev"] < 600, "cs_dt_prev"])[0, 1] if (sub["cs_dt_prev"] < 600).sum() > 20 else 0
        c_hr = np.corrcoef(sub["res"], sub["hour_float"])[0, 1]
        c_day = np.corrcoef(sub["res"], sub["day_idx_int"])[0, 1]
        # Autocorr along chain!
        s_ord = sub.sort_values(["chain_id", "ts_min"])
        sm = (s_ord["chain_id"].to_numpy()[1:] == s_ord["chain_id"].to_numpy()[:-1]) & (s_ord["ts_min"].to_numpy()[1:] - s_ord["ts_min"].to_numpy()[:-1] < 180)
        ac = np.corrcoef(s_ord["res"].to_numpy()[1:][sm], s_ord["res"].to_numpy()[:-1][sm])[0, 1] if sm.sum() > 20 else 0
        # Print 10-bin histogram of res
        hist_r, _ = np.histogram(res_s, bins=[-40, -20, -12, -6, -2, 2, 6, 12, 20, 40, 100])
        # Compute fast vs slow fraction in lr!
        print(f"\n  RIDER {rid:3d} ({sub['partner'].iloc[0]}|{sub['vehicle'].iloc[0]:10s}|pure={sub['is_pure_rider'].iloc[0]}|p2m={sub['is_p2_merged'].iloc[0]}|n={len(sub):4d}): RMSE={sd_all:5.2f} skew={pd.Series(res_s).skew():+.2f}")
        print(f"    lr_qs={np.round(lr_q, 2)} | corr(res): dt_n={c_dt:+.3f} id_p={c_id:+.3f} log_dtn={c_logid:+.3f} dt_p={c_dp:+.3f} trv={c_trv:+.3f} hr={c_hr:+.3f} day={c_day:+.3f} ac={ac:+.3f}")
        print(f"    res hist [-40,-20,-12,-6,-2,2,6,12,20,40,100]: {hist_r.tolist()}")
        # Check res conditioned on idle_pred!
        if m_dt.sum() > 50:
            sb = sub.loc[m_dt]
            g = sb.groupby(pd.cut(sb["cs_dt_next"], [0, 30, 50, 70, 90, 120, 180, 600]), observed=False)["res"].agg(n="size", m="mean", sd="std")
            print("    by dt_next: " + " | ".join(f"{str(idx)}:{int(r['n'])},{r['m']:+.1f}" for idx, r in g.iterrows()))

    # 4. CHECK EXACT lr HISTOGRAM (FINE) ON PURE RIDERS 20, 39, 90, 91, 126, 38!
    print("\n=== 4. FINE HISTOGRAM OF TRAVEL RATIO (y - non_trv)/trv FOR KEY RIDERS ===")
    edges_lr = np.linspace(-0.2, 2.8, 31)
    for rid in [20, 90, 91, 39, 33, 122, 34, 71, 126, 38]:
        sub = df[(df["true_rider_id"] == rid) & (df["trv"] > 10.0)]
        cnt, _ = np.histogram(np.clip(sub["lr"].to_numpy(), -0.2, 2.8), bins=edges_lr)
        print(f"\n  R{rid} (n={len(sub)}, trv>10): " + " ".join(f"{(a+b)/2:.1f}:{c}" for a, b, c in zip(edges_lr[:-1], edges_lr[1:], cnt) if c > 0))
        # ALSO: print lr mean/sd split by FAST (<1.0) vs SLOW (>=1.0) and compare dt_next, dist, rain, hour, rider_rating, items, order_value!
        fast_m = sub["lr"] < 1.15
        slow_m = sub["lr"] >= 1.15
        if fast_m.sum() > 20 and slow_m.sum() > 20:
            print(f"    FAST n={fast_m.sum()} (lr={sub.loc[fast_m,'lr'].mean():.2f}, trv={sub.loc[fast_m,'trv'].mean():.1f}, dt_n={sub.loc[fast_m,'cs_dt_next'].median():.0f}, dt_p={sub.loc[fast_m,'cs_dt_prev'].median():.0f}, dh_p={sub.loc[fast_m,'cs_dh_pd'].median():.2f}, hr={sub.loc[fast_m,'hour_float'].mean():.1f}, dist={sub.loc[fast_m,'dist_clean_km'].mean():.2f}, items={sub.loc[fast_m,'items_count'].mean():.2f})")
            print(f"    SLOW n={slow_m.sum()} (lr={sub.loc[slow_m,'lr'].mean():.2f}, trv={sub.loc[slow_m,'trv'].mean():.1f}, dt_n={sub.loc[slow_m,'cs_dt_next'].median():.0f}, dt_p={sub.loc[slow_m,'cs_dt_prev'].median():.0f}, dh_p={sub.loc[slow_m,'cs_dh_pd'].median():.2f}, hr={sub.loc[slow_m,'hour_float'].mean():.1f}, dist={sub.loc[slow_m,'dist_clean_km'].mean():.2f}, items={sub.loc[slow_m,'items_count'].mean():.2f})")


if __name__ == "__main__":
    main()
