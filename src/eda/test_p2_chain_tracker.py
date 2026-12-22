"""Test unsupervised daily Markov chain decomposition (Hungarian matching!) on merged P2_DMY groups!

Goal:
  1. Verify purity on GROUND-TRUTH merged synthetic test (2-3 pure P1_YMD riders pooled together!).
  2. Test on merged P2_DMY groups (126 scoo|NaN|4.5 n=4243, 105 moto|NaN|4.5 n=2923, 137, 109, 118, 117, 113):
     - Does `med_dh60` drop from 5.0-7.4 km -> ~2.4 km?
     - Do `train` residuals correlate strongly WITHIN the same reconstructed daily chain (proving we separated slow vs fast/bimodal riders!!)?
"""
import math
import pickle
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v6 import NavapurPhysicsV6, _make_tensors


def link_day_chains(ts, rx, ry, dx, dy, max_dt=420.0, new_cost=3.8):
    """Optimal bipartite matching (prev order -> next order) inside a single day.
    Returns chain_id array [m], prev_pos array [m], dh_pd array [m], dt_prev array [m].
    """
    m = len(ts)
    if m == 0:
        return np.array([], np.int32), np.array([], np.int32), np.array([], np.float32), np.array([], np.float32)
    ord_i = np.argsort(ts, kind="mergesort")
    ts, rx, ry, dx, dy = ts[ord_i], rx[ord_i], ry[ord_i], dx[ord_i], dy[ord_i]

    # Cost matrix [m, 2*m]: left = target order i, right = prev order p (0..m-1) OR "spawn new chain" (m..2m-1)
    BIG = 1e4
    cost = np.full((m, 2 * m), BIG, dtype=np.float64)
    for i in range(m):
        cost[i, m + i] = new_cost  # spawn new chain option
        for p in range(i):
            dt = ts[i] - ts[p]
            if dt <= 0.0 or dt > max_dt:
                continue
            d = math.hypot(rx[i] - dx[p], ry[i] - dy[p])
            sig = 1.7 + 0.010 * dt
            # Slight extra penalty for overlapping dt < 10m (rare unless stacked)
            ov_pen = 0.8 if dt < 8.0 else 0.0
            cost[i, p] = 0.5 * (d / sig) ** 2 + math.log(sig) + ov_pen

    r_ind, c_ind = linear_sum_assignment(cost)
    prev_p = np.full(m, -1, dtype=np.int32)
    dh = np.full(m, -1.0, dtype=np.float32)
    dt_p = np.full(m, 2000.0, dtype=np.float32)
    for i, c in zip(r_ind, c_ind):
        if c < m:
            prev_p[i] = c
            dh[i] = float(math.hypot(rx[i] - dx[c], ry[i] - dy[c]))
            dt_p[i] = float(ts[i] - ts[c])

    # Assign chain ids
    cid = np.full(m, -1, dtype=np.int32)
    nxt_c = 0
    for i in range(m):
        if prev_p[i] == -1:
            cid[i] = nxt_c
            nxt_c += 1
        else:
            cid[i] = cid[prev_p[i]]

    # Unsort back to input order
    inv = np.empty(m, dtype=np.int32)
    inv[ord_i] = np.arange(m)
    return cid[inv], np.where(prev_p[inv] >= 0, ord_i[np.maximum(0, prev_p[inv])], -1), dh[inv], dt_p[inv]


def main():
    with open(ARTIFACTS_DIR / "entities_v3.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    with open(ARTIFACTS_DIR / "entities_v2.pkl", "rb") as f:
        tr2, _, _ = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)

    # Use v6 residuals as quick proxy to test within-chain residual correlation!
    veh_idx = tr2["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx = tr2["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx = tr2["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    b6 = _make_tensors(tr2, veh_idx, cui_idx, part_idx, rcol="true_rider_id")
    m6 = NavapurPhysicsV6(meta["n_rest"], meta["n_drop"], 139, meta["n_days"], len(QUEUE_COLS), use_rider_xy=True)
    m6.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v6_true_rider.pt", weights_only=True))
    m6.eval()
    with torch.no_grad():
        pred6 = m6.forward_components(b6, soft_cross=False)["pred"].numpy()
    tr["res6"] = y - pred6
    tr["is_tr"] = 1
    te["res6"] = np.nan
    te["is_tr"] = 0
    full = pd.concat([tr, te], ignore_index=True)

    # 1. Ground-truth purity benchmark on pooled P1 motorcycle|19 (3 true riders!)
    print("=== 1. GROUND-TRUTH BENCHMARK: POOLED P1 motorcycle|19 (3 riders, 120 days) ===")
    g19 = full[(full["partner"] == "P1_YMD") & (full["vehicle"] == "motorcycle") & (full["rider_age"] == 19)].copy().reset_index(drop=True)
    for new_c in [2.8, 3.3, 3.8, 4.3]:
        ok_links = 0
        tot_links = 0
        dhs = []
        for d, gd in g19.groupby("day_idx_int"):
            ia = gd.index.to_numpy()
            cid, pp, dh, dtp = link_day_chains(
                g19.loc[ia, "ts_min"].to_numpy(), g19.loc[ia, "rx_km"].to_numpy(), g19.loc[ia, "ry_km"].to_numpy(),
                g19.loc[ia, "dx_km"].to_numpy(), g19.loc[ia, "dy_km"].to_numpy(), new_cost=new_c,
            )
            tr_r = g19.loc[ia, "true_rider_id"].to_numpy()
            for loc_i in range(len(ia)):
                if pp[loc_i] >= 0:
                    tot_links += 1
                    dhs.append(dh[loc_i])
                    if tr_r[loc_i] == tr_r[pp[loc_i]]:
                        ok_links += 1
        print(f"  new_cost={new_c:.1f}: linked={tot_links}/{len(g19)}, precision={ok_links/max(1,tot_links):.3f}, med_dh={np.median(dhs):.2f} km")

    # 2. Test on top 7 merged P2_DMY groups!
    print("\n=== 2. MERGED P2_DMY GROUPS: LINK PRECISION SIGNALS & WITHIN-CHAIN RESIDUAL CORR (train only!) ===")
    for rid in [126, 105, 137, 109, 118, 117, 113]:
        gp = full[full["true_rider_id"] == rid].copy().reset_index(drop=True)
        pair_r1, pair_r2, dhs, dts = [], [], [], []
        n_chains = 0
        for d, gd in gp.groupby("day_idx_int"):
            ia = gd.index.to_numpy()
            cid, pp, dh, dtp = link_day_chains(
                gp.loc[ia, "ts_min"].to_numpy(), gp.loc[ia, "rx_km"].to_numpy(), gp.loc[ia, "ry_km"].to_numpy(),
                gp.loc[ia, "dx_km"].to_numpy(), gp.loc[ia, "dy_km"].to_numpy(), new_cost=3.3,
            )
            n_chains += len(np.unique(cid))
            res_d = gp.loc[ia, "res6"].to_numpy()
            for loc_i in range(len(ia)):
                if pp[loc_i] >= 0:
                    dhs.append(dh[loc_i])
                    dts.append(dtp[loc_i])
                    if np.isfinite(res_d[loc_i]) and np.isfinite(res_d[pp[loc_i]]):
                        pair_r1.append(res_d[loc_i])
                        pair_r2.append(res_d[pp[loc_i]])
        # Compare vs raw sorted time-adjacent residual correlation!
        gp_s = gp.sort_values("ts_min")
        r_raw = gp_s["res6"].corr(gp_s["res6"].shift(1))
        r_lnk = np.corrcoef(pair_r1, pair_r2)[0, 1] if len(pair_r1) > 10 else np.nan
        print(
            f"  P2 rid={rid:3d} ({gp['vehicle'].iloc[0][:4]}|{str(gp['rider_age'].iloc[0]):4s}|{gp['rider_rating'].iloc[0]:.1f}, n={len(gp):4d}): "
            f"chains/d={n_chains/120:.1f}, med_dh={np.median(dhs):.2f}km, med_dt={np.median(dts):.0f}m | "
            f"res_corr: raw_time={r_raw:+.3f} -> linked={r_lnk:+.3f} (n_pairs={len(pair_r1)})"
        )


if __name__ == "__main__":
    main()
