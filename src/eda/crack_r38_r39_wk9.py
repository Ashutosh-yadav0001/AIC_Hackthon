"""OH MY GOD — LOOK AT R38 vs R39 ON `wk % 9 == 0, 8`!!
HOW did UNSUPERVISED `build_entities_v3` put R38's FAST (f60=0.373, -7.06 min!)
into R38 and SLOW (+4.61 min!) into R39 on EXACTLY wk%9 in {0, 8}?!

Inspect:
1. R38 and R39 exact (rider_age, rider_rating, rx, ry, dx, dy, lr, true_rider_prob) by wk % 9!
2. ALL colliding `(vehicle, age)` groups in P1_YMD! Where else did `wk % 9` collide?!
3. EXACT `w9` check on R20, R71, R33, R34, R90, R91, R122!
4. Check `P2_DMY` `cnt_w vs cnt_w+9 = +0.8468` (which riders cross 0.5-rounding boundaries every 9 weeks!)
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
    trv = oof_c["travel"].astype(np.float64)
    df = tr.copy()
    df["y"] = y; df["ens"] = ens; df["res_e"] = y - ens; df["trv"] = trv
    df["lr"] = np.where(trv > 6.0, (y - (v8 - trv)) / np.maximum(trv, 1.0), np.nan)
    df["wk"] = df["day_idx_int"] // 7
    df["w9"] = df["wk"] % 9

    # 1. R38 and R39 by w9!
    print("=== 1. R38 vs R39 (P1_YMD moto) BY wk % 9 ===")
    for rid in [38, 39]:
        s = df[df["true_rider_id"] == rid]
        g = s.groupby("w9").agg(
            n=("y", "size"), age=("rider_age", "mean"), rat_min=("rider_rating", "min"), rat_max=("rider_rating", "max"),
            m_res=("res_e", "mean"), m_lr=("lr", "mean"), f60=("lr", lambda x: (x < 0.6).mean()),
            s145=("lr", lambda x: (x > 1.45).mean()), rx=("rx_km", "mean"), ry=("ry_km", "mean"),
            prob=("true_rider_prob", "mean"), rmse=("res_e", lambda x: np.sqrt(np.mean(x**2))),
        )
        print(f"\n  R{rid} (n={len(s)}, rider_keys={s['rider_key'].nunique()}):\n" + g.round(3).to_string())

    # 2. Check ALL riders in P1_YMD sharing (vehicle='motorcycle', rider_age=22)!
    print("\n=== 2. ALL P1_YMD riders with (vehicle='motorcycle', age=22) ===")
    m22 = df[(df["partner"] == "P1_YMD") & (df["vehicle"] == "motorcycle") & (df["rider_age"] == 22)]
    print(m22.groupby(["true_rider_id", "w9"]).agg(n=("y", "size"), rat=("rider_rating", "mean"), m_lr=("lr", "mean"), f60=("lr", lambda x: (x < 0.6).mean()), s145=("lr", lambda x: (x > 1.45).mean())).round(2).to_string())

    # 3. Check EXACTLY which `R38` orders on `w9=0` have `lr < 0.60` vs `lr > 0.60` (and compare `true_rider_prob`, `rx`, `ry`, `rider_rating`, `hour`, `dt_prev`)!
    print("\n=== 3. R38 w9==0: COMPARE FAST (<0.60) vs NORMAL (>=0.60) ===")
    s38 = df[(df["true_rider_id"] == 38) & (df["w9"] == 0) & df["lr"].notna()].copy()
    s38["fast"] = s38["lr"] < 0.60
    print(s38.groupby("fast")[["rider_rating", "rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "cs_dt_prev", "cs_dt_next", "true_rider_prob", "res_e", "lr"]].agg(["count", "mean"]).round(2).to_string())
    # Print R39 w9==0 FAST vs SLOW too!
    print("\n=== 3b. R39 w9==0: COMPARE FAST (<0.60) vs SLOW (>=1.45) ===")
    s39 = df[(df["true_rider_id"] == 39) & (df["w9"] == 0) & df["lr"].notna()].copy()
    s39["grp"] = np.where(s39["lr"] < 0.6, "fast", np.where(s39["lr"] > 1.45, "slow", "mid"))
    print(s39.groupby("grp")[["rider_rating", "rx_km", "ry_km", "dx_km", "dy_km", "hour_float", "cs_dt_prev", "cs_dt_next", "true_rider_prob", "res_e", "lr"]].agg(["count", "mean"]).round(2).to_string())

    # 4. CHECK ALL P1_YMD riders: WHICH `(true_rider_id)` HAVE `max(w9_mean) - min(w9_mean) > 2.5` (AND `F-stat` ON `w9`)?!
    print("\n=== 4. ALL 142 RIDERS: ANOVA F-STAT OF `res_e` AND `lr` ACROSS `wk % 9` ===")
    rows = []
    for rid, s in df.groupby("true_rider_id"):
        if len(s) < 100:
            continue
        gw = s.groupby("w9")["res_e"].agg(["size", "mean"])
        if len(gw) < 4:
            continue
        ssb = np.sum(gw["size"] * (gw["mean"] - s["res_e"].mean()) ** 2)
        ssw = np.sum((s["res_e"] - s["res_e"].mean()) ** 2) - ssb
        f_stat = (ssb / (len(gw) - 1)) / max(ssw / (len(s) - len(gw)), 1e-6)
        if f_stat > 2.5:
            rows.append((int(rid), s["partner"].iloc[0], s["vehicle"].iloc[0], len(s), int(s["is_pure_rider"].iloc[0]), int(s["is_p2_merged"].iloc[0]), round(f_stat, 2), round(gw["mean"].min(), 2), round(gw["mean"].max(), 2), round(np.sqrt(np.mean(s["res_e"]**2)), 2)))
    rdf = pd.DataFrame(rows, columns=["rid", "partner", "veh", "n", "pure", "p2m", "F_w9", "min_m", "max_m", "rmse"]).sort_values("F_w9", ascending=False)
    print(f"  Significant riders (F_w9 > 2.5): {len(rdf)}")
    print(rdf.to_string(index=False))

    # 5. CHECK `R38` & `R39` `res_e` ON `wk=0` vs `wk=9` AND `wk=8` vs `wk=17`!
    print("\n=== 5. R38 & R39 EXACT WEEKLY `f60` (wk 0..17) ===")
    for rid in [38, 39]:
        s = df[(df["true_rider_id"] == rid) & df["lr"].notna()]
        gw = s.groupby("wk").agg(n=("lr", "size"), m_res=("res_e", "mean"), f60=("lr", lambda x: (x < 0.6).mean()), s145=("lr", lambda x: (x > 1.45).mean()))
        print(f"  R{rid}:\n" + gw.round(2).to_string())


if __name__ == "__main__":
    main()
