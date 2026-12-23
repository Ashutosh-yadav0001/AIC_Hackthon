"""Check exact 2-mode travel law, R38/R39 w9=0/8, R20..R90 residual means, and lp_rz in v11."""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc11, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
    p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
    tr = tr.copy()
    tr["r11"] = y - p11
    tr["r10"] = y - p10
    tr["trav"] = np.asarray(oc11["travel"], np.float64)
    tr["d_eff"] = np.maximum(np.asarray(oc11["d_eff"], np.float64), 0.3)
    tr["w9"] = (tr["day_idx_int"] // 7) % 9

    # 1. Exact 2-component Gaussian mixture fit on `y - (p11 - trav)` / `trav`!
    print("=== 1. EXACT 2-MODE SPEED LAW ON 8 BIMODAL RIDERS (`trav_true / trav_pred`) ===")
    b_rids = [20, 71, 34, 91, 33, 118, 39, 90]
    for rid in b_rids:
        g = tr[(tr["rider_v5_id"] == rid) & (tr["trav"] >= 6.0)].copy()
        s = (g["trav"] + g["r10"]) / g["trav"]
        # Quick 1D 2-Gaussian EM!
        s_a = s.to_numpy()
        p, m1, m2, s1, s2 = 0.30, 0.45, 2.20, 0.30, 0.40
        for _ in range(40):
            l1 = np.log(1 - p) - 0.5 * ((s_a - m1) / s1) ** 2 - math.log(s1)
            l2 = np.log(p) - 0.5 * ((s_a - m2) / s2) ** 2 - math.log(s2)
            mx = np.maximum(l1, l2)
            w2 = np.exp(l2 - mx) / (np.exp(l1 - mx) + np.exp(l2 - mx))
            w1 = 1.0 - w2
            p = float(np.clip(w2.mean(), 0.05, 0.95))
            m1 = float(np.sum(w1 * s_a) / w1.sum()); m2 = float(np.sum(w2 * s_a) / w2.sum())
            s1 = float(np.clip(np.sqrt(np.sum(w1 * (s_a - m1)**2) / w1.sum()), 0.05, 1.5))
            s2 = float(np.clip(np.sqrt(np.sum(w2 * (s_a - m2)**2) / w2.sum()), 0.05, 1.5))
        # Also check ratio m2/m1 & mean & whether E[s] == 1.0!
        e_s = (1 - p) * m1 + p * m2
        # Check var(r10) vs trav^2 regression!
        sl_v, ic_v, _, _, _ = stats.linregress((g["trav"] ** 2).to_numpy(), (g["r10"] ** 2).to_numpy())
        print(f"  R{rid:3d} ({g['partner'].iloc[0]}, {g['vehicle'].iloc[0]:10s}, n={len(g):3d}): "
              f"p={p:.3f} | m1={m1:.3f}±{s1:.3f} | m2={m2:.3f}±{s2:.3f} | m2/m1={m2/m1:.2f}x | E[s]={e_s:.3f} | "
              f"var={ic_v:+.1f}+{sl_v:.3f}*T^2 | mean(r10)={g['r10'].mean():+.2f}")

    # Check if R20..R90 share `day_idx` / `ts_min` / `p_r` variation across `w9` or `hour` or `distance`!
    print("\n=== 1b. CHECK `Z` ON `d_eff` BINS & `rest_id` & `drop_id` & `partner` & `hour` ===")
    bs = tr[tr["rider_v5_id"].isin(b_rids) & (tr["trav"] >= 6.0)].copy()
    bs["s"] = (bs["trav"] + bs["r10"]) / bs["trav"]
    bs["Z"] = (bs["s"] > 1.30).astype(float)
    bs["br"] = np.arctan2(bs["dy_km"] - bs["ry_km"], bs["dx_km"] - bs["rx_km"])
    for col, q in [("d_eff", 5), ("trav", 5), ("hour_float", 6), ("br", 6)]:
        print(f"  By {col}:", bs.groupby(pd.qcut(bs[col], q), observed=False)["Z"].agg(["size", "mean"]).round(3)["mean"].to_dict())
    # Check Z against exact integer `items_count`, `dow`, `w9`, `rider_age`, `id % 2`!
    for col in ["items_count", "dow", "w9"]:
        print(f"  By {col}:", bs.groupby(col)["Z"].mean().round(3).to_dict())
    # Check Z autocorrelation on EXACT `trav >= 6` subset, ordered by `ts_min` within rider!
    zs = bs.sort_values(["rider_v5_id", "ts_min"])
    sm = zs["rider_v5_id"].to_numpy()[1:] == zs["rider_v5_id"].to_numpy()[:-1]
    print(f"  Exact Z ac1 (same rider): r={stats.pearsonr(zs['Z'].to_numpy()[:-1][sm], zs['Z'].to_numpy()[1:][sm])[0]:+.4f}")

    # Also check ALL 8 riders' `r10` residuals vs `rest_id` and `drop_id` — wait: are ANY other features predictive of Z via a quick check?
    print("  By rest_id (n>=15) ANOVA on Z:", end=" ")
    gr = bs.groupby("rest_id")["Z"].agg(n="size", m="mean", ss=lambda x: np.sum((x - x.mean())**2))
    gr = gr[gr["n"] >= 15]
    nt, kc = int(gr["n"].sum()), len(gr)
    msb = float(np.sum(gr["n"] * (gr["m"] - gr["m"].mean())**2) / (kc - 1)); msw = float(gr["ss"].sum() / (nt - kc))
    print(f"K={kc} F={msb/msw:.3f} (p={1-stats.f.cdf(msb/msw, kc-1, nt-kc):.3f})")

    # 2. `R38` & `R39` on `w9=0` and `w9=8`: inspect rating, std, and `r10/trav`!
    print("\n=== 2. R38 vs R39 AT w9=0 AND w9=8 ===")
    for w in [0, 8, 1, 5]:
        for rid in [38, 39]:
            g = tr[(tr["rider_v5_id"] == rid) & (tr["w9"] == w)]
            s = (g["trav"] + g["r10"]) / np.maximum(g["trav"], 1.0)
            q = np.percentile(g["r10"], [10, 25, 50, 75, 90]).round(1)
            print(f"  w9={w} R{rid} (n={len(g):2d}, rat={sorted(g['rider_rating'].unique())}): r10 mean={g['r10'].mean():+.1f} std={g['r10'].std():.1f} q={q} | ts_med_h={g['hour_float'].median():.1f} rx_m={g['rx_km'].mean():+.2f} ry_m={g['ry_km'].mean():+.2f}")

    # Check if R38 at w9=0 is bimodal (MIXED with R39!) or uniform!
    g38_0 = tr[(tr["rider_v5_id"] == 38) & (tr["w9"] == 0)].sort_values("ts_min")
    print("  R38 w9=0 by week (wk = day//7):", g38_0.groupby(g38_0["day_idx_int"] // 7)["r10"].agg(["size", "mean", "std"]).round(1).to_dict())
    print("  R38 w9=0 by day (first 12 days):", g38_0.groupby("day_idx_int")["r10"].agg(["size", "mean", "std"]).head(12).round(1).to_dict())
    g39_0 = tr[(tr["rider_v5_id"] == 39) & (tr["w9"] == 0)]
    print("  R39 w9=0 by week (wk = day//7):", g39_0.groupby(g39_0["day_idx_int"] // 7)["r10"].agg(["size", "mean", "std"]).round(1).to_dict())

    # 3. Inspect `lp_rz` on `r11` (v11_physics) directly!
    full = pd.concat([tr[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "hour_int"]],
                      te[["rider_v5_id", "rx_km", "ry_km", "dx_km", "dy_km", "rest_id", "hour_int"]]], ignore_index=True)
    n_r = int(full["rider_v5_id"].max()) + 1
    rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
    rz_c, _ = pd.factorize(rz_all)
    cnt_z = np.zeros((n_r, int(rz_c.max()) + 1))
    np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
    pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
    prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
    lp_rz = np.clip(np.log(prz / pz[None, :]), -3, 3)[tr["rider_v5_id"].to_numpy(), rz_c[:len(tr)]]
    print("\n=== 3. `lp_rz` ON `r11` DIRECTLY ===")
    print(f"  ALL: corr(lp_rz, r11) = {stats.pearsonr(lp_rz, tr['r11'])[0]:+.4f} (p={stats.pearsonr(lp_rz, tr['r11'])[1]:.2e})")
    print("  By partner:", {pt: round(float(stats.pearsonr(lp_rz[tr.partner==pt], tr.loc[tr.partner==pt, 'r11'])[0]), 4) for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]})

    # 4. Also check `rider_tod_pace` L2 shrinkage & empirical variance across ALL 138 riders!
    st = torch.load(ARTIFACTS_DIR / "state_f0_v11_physics.pt", map_location="cpu", weights_only=True)
    tp = st["rider_tod_pace"].numpy()
    tb = st["rider_tod_bias"].numpy()
    print("\n=== 4. EMPIRICAL STD OF `rider_tod_pace` & `rider_tod_bias` (f0 state) ===")
    print("  rider_tod_pace per-col std (k=1s,1c,2s,2c,3s,3c):", np.round(tp.std(0), 4))
    print("  rider_tod_bias per-col std (k=1s,1c)            :", np.round(tb.std(0), 4))
    print("  p2m_spat_bias per-col std (rx,ry,dx,dy)         :", np.round(st["p2m_spat_bias"].numpy().std(0), 4))
    print("  p2m_spat_pace per-col std (rx,ry,dx,dy)         :", np.round(st["p2m_spat_pace"].numpy().std(0), 4))
    print("  hh_log_slope std / max                          :", round(float(st["hh_log_slope"].numpy().std()), 4), round(float(st["hh_log_slope"].numpy().abs().max()), 4))
    print("  prep_hh_b_slope std / max                       :", round(float(st["prep_hh_b_slope"].numpy().std()), 4), round(float(st["prep_hh_b_slope"].numpy().abs().max()), 4))

    # 5. CHECK IF `R38` & `R39` `w9=0` HAVE DIFFERENT `cs_dt_prev`, `dist`, `rest_id`, `r_zone`, `vehicle`!
    print("\n=== 5. QUICK CHECK: `R38` & `R39` `w9=0` FAST vs SLOW BY `rx_km, ry_km, hour, d_eff, drop` ===")
    g0 = tr[(tr["rider_v5_id"].isin([38, 39])) & (tr["w9"] == 0)].copy()
    g0["slow"] = (g0["r10"] > 5.0).astype(int)
    print(g0.groupby(["rider_v5_id", "slow"])[["d_eff", "hour_float", "rx_km", "ry_km", "dx_km", "dy_km", "items_count", "cs_dt_prev", "cs_dh_pd"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
