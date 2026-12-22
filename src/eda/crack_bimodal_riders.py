"""CRACK THE BIMODAL RIDERS: Is the left peak `travel=0`, `0.25*travel`, or a rider-swap/zone/date?"""
import pickle
import numpy as np
import pandas as pd
import torch
from scipy import stats

from ..config import ARTIFACTS_DIR, TARGET_COL
from ..structural_v5 import CUI_LIST, PART_LIST, VEH_LIST, NavapurPhysicsV5, _make_tensors


def main():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    veh_idx = tr["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b_all = _make_tensors(tr, veh_idx, cui_idx, part_idx)

    st = torch.load(ARTIFACTS_DIR / "state_f0_v5_mse_noss.pt", weights_only=True)
    m = NavapurPhysicsV5(meta["n_rest"], meta["n_drop"], meta["n_rider"], meta["n_days"], 12, use_spike_slab=False, use_hetero_var=False)
    m.load_state_dict(st); m.eval()
    with torch.no_grad():
        out = m.forward_components(b_all, soft_cross=False)
        pred = out["pred"].numpy()
        travel = out["travel"].numpy()
        rp = m.rider_log_pace.numpy()[tr["rider_id"].to_numpy()]
        rb = m.rider_bias.numpy()[tr["rider_id"].to_numpy()]
    tr = tr.copy()
    tr["pred"] = pred
    tr["travel_base"] = travel * np.exp(-rp)
    tr["prep_other"] = pred - travel - rb
    tr["y_minus_prep"] = y - tr["prep_other"]
    tr["imp_pace"] = np.log(np.clip(tr["y_minus_prep"] / np.maximum(2.0, tr["travel_base"]), 0.02, 10.0))

    # 1. Inspect ALL bimodal riders (15, 16, 40, 41, 42, 43, 49, 50, 110, 111, 147, 148, 149, 179, 183)
    bi_rids = [15, 16, 40, 41, 42, 43, 49, 50, 110, 111, 147, 148, 149, 179, 183]
    print("=== 1. LEFT PEAK (imp_pace < -0.6) vs RIGHT PEAK (imp_pace >= -0.6): EXACT y - prep = a + b * travel_base!! ===")
    for rid in [16, 40, 41, 110, 148, 50, 183]:
        s = tr[(tr["rider_id"] == rid) & (tr["travel_base"] > 8.0)]
        fast = s[s["imp_pace"] < -0.65]
        slow = s[s["imp_pace"] >= -0.55]
        if len(fast) >= 15 and len(slow) >= 15:
            sl_f, ic_f, *_ = stats.linregress(fast["travel_base"], fast["y_minus_prep"])
            sl_s, ic_s, *_ = stats.linregress(slow["travel_base"], slow["y_minus_prep"])
            print(f"  rider {rid:3d} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]:10s}): "
                  f"FAST n={len(fast):4d} int={ic_f:+5.2f} slope={sl_f:.3f} m_res={fast['y_minus_prep'].mean():5.2f} | "
                  f"SLOW n={len(slow):4d} int={ic_s:+5.2f} slope={sl_s:.3f}")

    # 2. CHECK IF FAST MODE = EXACTLY `travel = 0` OR `FIXED OFFSET` OR `0.25*travel`!!
    s_all_bi = tr[(tr["rider_id"].isin([15, 16, 40, 41, 42, 43, 49, 110, 111, 147, 148, 149, 179])) & (tr["travel_base"] > 8.0)]
    fast_all = s_all_bi[s_all_bi["imp_pace"] < -0.65]
    slow_all = s_all_bi[s_all_bi["imp_pace"] >= -0.55]
    print("\n=== 2. POOLED 13 BIMODAL RIDERS (`y - prep` vs `travel_base` binned!) ===")
    fast_all = fast_all.copy()
    fast_all["tb_bin"] = pd.qcut(fast_all["travel_base"], 6)
    print("  FAST mode (`imp_pace < -0.65`, n=", len(fast_all), "):")
    print(fast_all.groupby("tb_bin", observed=True)[["travel_base", "y_minus_prep"]].agg(["mean", "std"]).round(2).to_string())
    slow_all = slow_all.copy()
    slow_all["tb_bin"] = pd.qcut(slow_all["travel_base"], 6)
    print("  SLOW mode (`imp_pace >= -0.55`, n=", len(slow_all), "):")
    print(slow_all.groupby("tb_bin", observed=True)[["travel_base", "y_minus_prep"]].agg(["mean", "std"]).round(2).to_string())

    # 3. WAIT: CHECK EXACT SPATIAL / TEMPORAL SEPARATION OF `rider 40` AND `rider 50` (AND ALL 15!)
    print("\n=== 3. CHECK `rider 40` & `rider 50`!! (WHOA: r_lon_c = ±0.25 AND lag-1 = +0.35!!) ===")
    for rid in [40, 50, 16, 179, 147]:
        s = tr[(tr["rider_id"] == rid) & (tr["travel_base"] > 5.0)].copy()
        s["is_slow"] = (s["imp_pace"] >= -0.60).astype(int)
        # Check daily slow frac & check if `is_slow` clusters in `space` (r_lat, r_lon)!
        print(f"\n-- rider {rid} ({s['partner'].iloc[0]}|{s['vehicle'].iloc[0]}|age={s['rider_age'].iloc[0]}|rat={s['rider_rating'].iloc[0]}, n={len(s)}, slow_frac={s['is_slow'].mean():.3f}) --")
        print("  FAST mean (r_lat, r_lon, d_lat, d_lon, day):",
              s[s["is_slow"]==0][["r_lat_c","r_lon_c","d_lat_c","d_lon_c","day_idx_int"]].mean().round(4).to_dict())
        print("  SLOW mean (r_lat, r_lon, d_lat, d_lon, day):",
              s[s["is_slow"]==1][["r_lat_c","r_lon_c","d_lat_c","d_lon_c","day_idx_int"]].mean().round(4).to_dict())
        # Check `is_slow` by day_idx decile!
        print("  slow_frac by day_idx (10 bins):", s.groupby(pd.qcut(s["day_idx_int"], 6, duplicates="drop"), observed=True)["is_slow"].mean().round(2).to_dict())
        # Check `is_slow` vs river bank (r_lon_c < 75.045)!
        print("  slow_frac by WEST (r_lon<75.045) vs EAST:", s.groupby(s["r_lon_c"] < 75.045)["is_slow"].agg(["size", "mean"]).round(2).to_dict())
        # Check if ALL orders of rider 40 on the SAME day share the SAME is_slow!
        dg = s.groupby("date_str")["is_slow"].agg(["size", "mean"])
        dg = dg[dg["size"] >= 4]
        if len(dg):
            pure = ((dg["mean"] == 0) | (dg["mean"] == 1)).mean()
            print(f"  Days with n>=4: k={len(dg)}, 100%-pure days={pure:.1%}, sample mean_list={dg['mean'].round(2).head(15).tolist()}")
        # Check `P1_YMD` adjacent riders in `rider_rating`? Check ALL riders with same (partner, veh, age)!
        p, v, a = s["partner"].iloc[0], s["vehicle"].iloc[0], s["rider_age"].iloc[0]
        sibs = tr[(tr["partner"] == p) & (tr["vehicle"] == v) & (tr["rider_age"] == a)]
        if sibs["rider_id"].nunique() > 1:
            print(f"  Siblings with ({p}, {v}, age={a}):")
            sg = sibs.groupby(["rider_id", "rider_rating"]).agg(
                n=("id", "size"),
                slow_f=("imp_pace", lambda x: (x >= -0.60).mean()),
                r_lat=("r_lat_c", "mean"),
                r_lon=("r_lon_c", "mean"),
                day_m=("day_idx_int", "mean"),
            )
            print("   ", sg.round(3).to_string())

    # 4. WAIT: CHECK IF `rider 40` AND `rider 50` ARE `SHIFTING` `r_lon_c` ON `2026-11-19` OR `1`-ON-`1` IN `SPACE`!!
    s40 = tr[(tr["rider_id"] == 40) & (tr["travel_base"] > 5.0)].copy()
    s40["is_slow"] = (s40["imp_pace"] >= -0.60).astype(int)
    print("\n=== 4. RIDER 40: CHECK `date` vs `r_lon`! (IS IT *DATE* OR *ZONE* OR *BOTH*?) ===")
    print("  West (r_lon<75.045) & day<49:", s40[(s40["r_lon_c"]<75.045) & (s40["day_idx_int"]<49)]["is_slow"].agg(["size","mean"]).round(2).to_dict())
    print("  West (r_lon<75.045) & day>=49:", s40[(s40["r_lon_c"]<75.045) & (s40["day_idx_int"]>=49)]["is_slow"].agg(["size","mean"]).round(2).to_dict())
    print("  East (r_lon>=75.045) & day<49:", s40[(s40["r_lon_c"]>=75.045) & (s40["day_idx_int"]<49)]["is_slow"].agg(["size","mean"]).round(2).to_dict())
    print("  East (r_lon>=75.045) & day>=49:", s40[(s40["r_lon_c"]>=75.045) & (s40["day_idx_int"]>=49)]["is_slow"].agg(["size","mean"]).round(2).to_dict())
    # Print rider 40 ALL 20 days with >=4 orders sorted chronologically with mean r_lon & slow_f!
    print("  rider 40 day_idx>=40 (n>=3):")
    d40 = s40[s40["day_idx_int"] >= 40].groupby(["day_idx_int", "date_str"]).agg(n=("id","size"), sf=("is_slow","mean"), lon=("r_lon_c","mean"), lat=("r_lat_c","mean"))
    print(d40[d40["n"] >= 3].head(25).round(3).to_string())


if __name__ == "__main__":
    main()
