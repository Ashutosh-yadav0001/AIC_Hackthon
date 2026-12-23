"""Surgical probe of the 5 v12 goldmines!"""
import math
import pickle
import numpy as np
import pandas as pd
from scipy import stats

from ..config import ARTIFACTS_DIR, TARGET_COL


def main():
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "comps_v11_physics.pkl", "rb") as f:
        oc11, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    p10 = np.load(ARTIFACTS_DIR / "oof_v10_physics.npy")
    p11 = np.load(ARTIFACTS_DIR / "oof_v11_physics.npy")
    ens11 = np.load(ARTIFACTS_DIR / "oof_final_v11_ensemble.npy")
    r10, r11, re = y - p10, y - p11, y - ens11
    tr = tr.copy()
    tr["w9"] = (tr["day_idx_int"] // 7) % 9
    tr["wk"] = tr["day_idx_int"] // 7
    tr["r10"], tr["r11"], tr["re"] = r10, r11, re
    tr["p11"], tr["ens11"] = p11, ens11
    tr["d_eff"] = np.maximum(np.asarray(oc11["d_eff"], np.float64), 0.3)

    # 1. BIMODAL RIDERS: r / d_eff (SPEED) vs CONSTANT OFFSET + PREDICTORS!
    print("=== 1. BIMODAL RIDERS: IS THE +25m SPIKE ACTUALLY `delta_pace * d_eff` OR `const`? ===")
    for rid in [20, 71, 34, 91, 33, 118, 39, 90]:
        g = tr[tr["rider_v5_id"] == rid].copy()
        rr = g["r10"].to_numpy()
        de = g["d_eff"].to_numpy()
        hi = rr > 8.0
        lo = rr <= 8.0
        # Check variance of residual vs d_eff!
        sl_hi, ic_hi, rc_hi, pv_hi, _ = stats.linregress(de[hi], rr[hi])
        # Bimodal ratio r / d_eff quantiles
        spd = rr / de
        # Check corr of abs(r) with d_eff, hour, is_cod, dh_next, w9, rest, day!
        c_d, p_d = stats.pearsonr(de, np.abs(rr))
        c_r, p_r = stats.pearsonr(de, rr)
        # Check correlation with vehicle rating / restaurant rating / order_value / is_cod / r_zone / d_zone
        cod = (g["payment"] == "cod").astype(float).to_numpy()
        c_cod, _ = stats.pearsonr(cod, rr)
        dhn = np.clip(g["cs_dh_next"].to_numpy(), -1, 15)
        m_dh = g["cs_dh_next"].to_numpy() >= 0
        c_dh, p_dh = stats.pearsonr(dhn[m_dh], rr[m_dh]) if m_dh.sum() > 30 else (0, 1)
        print(f"  R{rid:3d} ({g['partner'].iloc[0]}, {g['vehicle'].iloc[0]:10s}, n={len(g):3d}, hi%={hi.mean():.2f}): "
              f"std(r)={rr.std():.2f} | corr(d,|r|)={c_d:+.3f}(p={p_d:.1e}) | corr(d,r)={c_r:+.3f} | "
              f"hi_fit: r={ic_hi:+.1f}+{sl_hi:+.2f}*d | r/d p10/50/90={np.percentile(spd,[10,50,90]).round(2)} | "
              f"corr(cod,r)={c_cod:+.3f} corr(dh_next,r)={c_dh:+.3f}(p={p_dh:.1e})")
        # Check distribution of r/d_eff in 1-unit bins!
        # Also check `y` variance of hi vs lo and whether R20 is bimodal in r/d_eff OR r!
        if rid in (20, 91, 90):
            for dlo, dhi in [(0, 2), (2, 3.5), (3.5, 5), (5, 10)]:
                md = (de >= dlo) & (de < dhi)
                if md.sum() >= 20:
                    rd = rr[md]
                    sd = spd[md]
                    print(f"       d=[{dlo:.1f},{dhi:.1f}) n={md.sum():3d}: r p10/25/50/75/90={np.percentile(rd,[10,25,50,75,90]).round(1)} | mean={rd.mean():+.1f} std={rd.std():.1f} | r/d std={sd.std():.2f}")

    # 1b. CHECK IF `R20, R71, R34, R91, R33, R118, R39` EVEN HAVE A REAL `r_tod_pace` IN `r10`!
    print("\n=== 1b. DO `R20..R39` & `R25, R84` HAVE ANY REAL `hour` SIGNAL IN `r10` (ANOVA)? ===")
    for rid in [20, 71, 34, 91, 33, 118, 39, 90, 25, 84, 5, 6, 21, 65, 13]:
        g = tr[tr["rider_v5_id"] == rid]
        gh = g.groupby("hour_int")["r10"].agg(n="size", m="mean", ss=lambda s: np.sum((s - s.mean())**2))
        gh = gh[gh["n"] >= 5]
        if len(gh) >= 4:
            nt, kc = int(gh["n"].sum()), len(gh)
            msb = float(np.sum(gh["n"] * (gh["m"] - gh["m"].mean()) ** 2) / (kc - 1))
            msw = float(gh["ss"].sum() / max(1, nt - kc))
            f_s = msb / msw
            pv = 1.0 - stats.f.cdf(f_s, kc - 1, nt - kc)
            print(f"  R{rid:3d} ({g['partner'].iloc[0]}, n={len(g):3d}, std={g['r10'].std():5.2f}): hour F={f_s:.3f} (p={pv:.2e})")

    # 2. CHECK `R38` & `R39` & `R135` BY `(w9, rider_rating)`!
    print("\n=== 2. R38 / R39 / R135 BY (w9, rider_rating) ===")
    for rid in [38, 39, 135]:
        g = tr[tr["rider_v5_id"] == rid]
        print(f"  R{rid} ({g['partner'].iloc[0]}, {g['vehicle'].iloc[0]}, age={g['rider_age'].median():.0f}, n={len(g)}):")
        tbl = g.groupby(["w9", "rider_rating"]).agg(n=("r11", "size"), m_r10=("r10", "mean"), m_re=("re", "mean"), std=("re", "std"), m_sub=("rider_w9_sub_id", "nunique"))
        print(tbl.round(2).to_string())

    # 3. `lp_1h` vs `lp_hh` (half-hour) vs `lp(hour)` SEPARATELY FOR `P1, P2, P3` AND `rz`!
    print("\n=== 3. `lp(hour)` & `lp(half_hour)` & `lp(rz)` RESIDUAL CHECK ON `re` ===")
    full = pd.concat([tr[["rider_v5_id", "hour_int", "half_hour_int", "partner", "rx_km", "ry_km", "rest_id", "day_idx_int"]],
                      te[["rider_v5_id", "hour_int", "half_hour_int", "partner", "rx_km", "ry_km", "rest_id", "day_idx_int"]]], ignore_index=True)
    n_r = int(full["rider_v5_id"].max()) + 1
    rid_tr = tr["rider_v5_id"].to_numpy()
    de_tr = tr["d_eff"].to_numpy()
    for col, pn in [("hour_int", 8.0), ("half_hour_int", 8.0), ("hour_int", 2.0)]:
        codes = full[col].to_numpy()
        nc = int(codes.max()) + 1
        cnt = np.zeros((n_r, nc), dtype=np.float64)
        np.add.at(cnt, (full["rider_v5_id"].to_numpy(), codes), 1.0)
        pc = np.maximum(cnt.sum(0) / cnt.sum(), 1e-6)
        pr = (cnt + pn * pc[None, :]) / (cnt.sum(1, keepdims=True) + pn)
        lp = np.clip(np.log(pr / pc[None, :]), -3, 3)[rid_tr, codes[:len(tr)]]
        print(f"  lp({col:13s}, pn={pn:.0f}): ALL corr(lp*d,re)={stats.pearsonr(lp*de_tr, re)[0]:+.4f} (p={stats.pearsonr(lp*de_tr, re)[1]:.1e}) | " +
              " | ".join(f"{pt}={stats.pearsonr((lp*de_tr)[tr.partner==pt], re[tr.partner==pt])[0]:+.4f}" for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]))
        # Also test non-linear bin mean of re/d_eff vs lp!
        if col == "hour_int" and pn == 8.0:
            qdf = pd.DataFrame({"lp": lp, "re": re, "rd": re / de_tr, "d": de_tr})
            print(qdf.groupby(pd.qcut(lp, 10), observed=False).agg(n=("re", "size"), lp_m=("lp", "mean"), re_m=("re", "mean"), rd_m=("rd", "mean")).round(3).to_string())

    # Check if `lp_rz` is just confounding with `rider_home_zone` or `d_eff`!
    rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
    rz_c, _ = pd.factorize(rz_all)
    cnt_z = np.zeros((n_r, int(rz_c.max()) + 1))
    np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
    pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
    prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
    lp_rz = np.clip(np.log(prz / pz[None, :]), -3, 3)[rid_tr, rz_c[:len(tr)]]
    print("  lp_rz by partner: " + " | ".join(f"{pt}={stats.pearsonr(lp_rz[tr.partner==pt], re[tr.partner==pt])[0]:+.4f}(p={stats.pearsonr(lp_rz[tr.partner==pt], re[tr.partner==pt])[1]:.1e})" for pt in ["P1_YMD", "P2_DMY", "P3_ISO"]))
    print("  lp_rz corr on P2_merged vs non-merged:",
          f"mrg={stats.pearsonr(lp_rz[tr.is_p2_merged==1], re[tr.is_p2_merged==1])[0]:+.4f}",
          f"unm={stats.pearsonr(lp_rz[tr.is_p2_merged==0], re[tr.is_p2_merged==0])[0]:+.4f}")

    # 4. `P2_DMY [0, 10)m` NEGATIVE CORR (-0.1002)!
    print("\n=== 4. P2_DMY dt=0 / dt=5 NEGATIVE AUTOCORRELATION ===")
    p2 = tr[tr["partner"] == "P2_DMY"].sort_values(["rider_v5_id", "ts_min"]).reset_index(drop=True)
    sm = p2["rider_v5_id"].to_numpy()[1:] == p2["rider_v5_id"].to_numpy()[:-1]
    dtp = np.diff(p2["ts_min"].to_numpy())[sm]
    r1p, r2p = p2["re"].to_numpy()[:-1][sm], p2["re"].to_numpy()[1:][sm]
    mrg = p2["is_p2_merged"].to_numpy()[1:][sm]
    for dt_v, mlabel in [(0, "dt=0m"), (5, "dt=5m"), (10, "dt=10m"), (15, "dt=15m")]:
        for mv, ml in [(0, "pure"), (1, "merged")]:
            mk = (np.abs(dtp - dt_v) < 0.5) & (mrg == mv)
            if mk.sum() >= 30:
                c, pv = stats.pearsonr(r1p[mk], r2p[mk])
                print(f"  P2 {ml:6s} {mlabel:6s}: n={mk.sum():4d} corr={c:+.4f} p={pv:.2e} | mean(r1)={r1p[mk].mean():+.2f} mean(r2)={r2p[mk].mean():+.2f} | std1={r1p[mk].std():.2f} std2={r2p[mk].std():.2f}")

    # 5. GLOBAL CALIBRATION `y = a + b * ens11` & BY TAIL!
    print("\n=== 5. GLOBAL & PARTNER CALIBRATION SLOPE `y = a + b * ens11` ===")
    for lbl, m in [("ALL", np.ones(len(y), bool)), ("P1", tr.partner == "P1_YMD"), ("P2", tr.partner == "P2_DMY"), ("P3", tr.partner == "P3_ISO"),
                   ("p<30", ens11 < 30), ("30-60", (ens11 >= 30) & (ens11 < 60)), ("p>=60", ens11 >= 60)]:
        m = np.asarray(m, bool)
        sl, ic, _, _, se = stats.linregress(ens11[m], y[m])
        print(f"  {lbl:6s} n={m.sum():5d}: y = {ic:+.3f} + {sl:.5f}*p (se={se:.5f}) | mean_bias={re[m].mean():+.3f} | rmse={math.sqrt(np.mean(re[m]**2)):.5f}")


if __name__ == "__main__":
    main()
