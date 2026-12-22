"""Build entities_v4.pkl (100% unsupervised!): adds optimal Hungarian daily chains for merged P2_DMY groups!

For every P2_DMY true_rider_id with med_dh60 > 3.5 km (merged 2-5 riders!):
  - Runs exact bipartite Hungarian matching (prev drop -> next pick, time-growing Markov Gaussian).
  - Assigns globally unique `chain_id` (for P1/P3 pure/resolved riders: `chain_id = (true_rider_id, day_idx)`!).
  - Computes chain-cleaned dispatch features `cs_*` (using true_rider_id chains for P1/P3, Hungarian chains for merged P2!).
  - Preserves original `rs_*` features too for comparison.
"""
import math
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import ARTIFACTS_DIR


def _link_day(ts, rx, ry, dx, dy, max_dt=420.0, new_cost=3.3):
    m = len(ts)
    if m == 0:
        return np.array([], np.int32), np.array([], np.int32), np.array([], np.int32)
    ord_i = np.argsort(ts, kind="mergesort")
    ts, rx, ry, dx, dy = ts[ord_i], rx[ord_i], ry[ord_i], dx[ord_i], dy[ord_i]
    BIG = 1e4
    cost = np.full((m, 2 * m), BIG, dtype=np.float64)
    for i in range(m):
        cost[i, m + i] = new_cost
        for p in range(i):
            dt = ts[i] - ts[p]
            if dt <= 0.0 or dt > max_dt:
                continue
            d = math.hypot(rx[i] - dx[p], ry[i] - dy[p])
            sig = 1.7 + 0.010 * dt
            ov = 0.8 if dt < 8.0 else 0.0
            cost[i, p] = 0.5 * (d / sig) ** 2 + math.log(sig) + ov
    r_ind, c_ind = linear_sum_assignment(cost)
    prev_p = np.full(m, -1, dtype=np.int32)
    next_p = np.full(m, -1, dtype=np.int32)
    for i, c in zip(r_ind, c_ind):
        if c < m:
            prev_p[i] = c
            next_p[c] = i
    cid = np.full(m, -1, dtype=np.int32)
    nc = 0
    for i in range(m):
        if prev_p[i] == -1:
            cid[i] = nc
            nc += 1
        else:
            cid[i] = cid[prev_p[i]]
    inv = np.empty(m, dtype=np.int32)
    inv[ord_i] = np.arange(m)
    prev_orig = np.where(prev_p[inv] >= 0, ord_i[np.maximum(0, prev_p[inv])], -1)
    next_orig = np.where(next_p[inv] >= 0, ord_i[np.maximum(0, next_p[inv])], -1)
    return cid[inv], prev_orig, next_orig


def main():
    with open(ARTIFACTS_DIR / "entities_v3.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    n_tr = len(tr)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)

    # Identify merged P2_DMY true_rider_id groups (med_dh60 > 3.5 km OR n > 1400 in P2!)
    p2_mask = full["partner"] == "P2_DMY"
    merged_p2 = set()
    for rid, g in full[p2_mask].groupby("true_rider_id"):
        m60 = g["rs_dt_prev"] < 60.0
        med_dh = float(g.loc[m60, "rs_dh_pd"].median()) if m60.sum() >= 20 else 0.0
        if med_dh > 3.5 or len(g) > 1350:
            merged_p2.add(int(rid))
    print(f"Found {len(merged_p2)} merged P2_DMY groups to Hungarian-unmix: {sorted(merged_p2)}")

    # Initialize chain_id = -1; default P1/P3/unmerged-P2 to (true_rider_id, day_idx_int)
    n = len(full)
    ts = full["ts_min"].to_numpy(np.float64)
    rx = full["rx_km"].to_numpy(np.float64)
    ry = full["ry_km"].to_numpy(np.float64)
    dx = full["dx_km"].to_numpy(np.float64)
    dy = full["dy_km"].to_numpy(np.float64)
    rest = full["rest_id"].to_numpy(np.int32)
    day = full["day_idx_int"].to_numpy(np.int32)
    rid_arr = full["true_rider_id"].to_numpy(np.int32)

    chain_id = np.full(n, -1, dtype=np.int32)
    is_p2_merged_row = np.zeros(n, dtype=np.int8)
    cs_prev_idx = full["rs_prev_idx"].to_numpy(np.int32).copy()
    cs_next_idx = full["rs_next_idx"].to_numpy(np.int32).copy()
    next_cid = 0

    for rid, grp_idx in full.groupby("true_rider_id").groups.items():
        ia_all = np.asarray(grp_idx)
        if int(rid) in merged_p2:
            is_p2_merged_row[ia_all] = 1
            # Hungarian daily chain matching!
            by_d = {}
            for i in ia_all:
                by_d.setdefault(int(day[i]), []).append(int(i))
            for d, dlist in by_d.items():
                ia = np.asarray(dlist, dtype=np.int32)
                lc, pp_loc, np_loc = _link_day(ts[ia], rx[ia], ry[ia], dx[ia], dy[ia], max_dt=420.0, new_cost=3.3)
                chain_id[ia] = next_cid + lc
                cs_prev_idx[ia] = np.where(pp_loc >= 0, ia[np.maximum(0, pp_loc)], -1)
                cs_next_idx[ia] = np.where(np_loc >= 0, ia[np.maximum(0, np_loc)], -1)
                next_cid += int(lc.max()) + 1
        else:
            # Pure / P1 Markov-resolved rider: each (rid, day) is already a clean chain!
            for d in np.unique(day[ia_all]):
                sub = ia_all[day[ia_all] == d]
                chain_id[sub] = next_cid
                next_cid += 1

    assert (chain_id >= 0).all()
    full["chain_id"] = chain_id
    full["is_p2_merged"] = is_p2_merged_row
    full["cs_prev_idx"] = cs_prev_idx
    full["cs_next_idx"] = cs_next_idx

    # Recompute chain-cleaned dispatch features `cs_*` (fallback to `rs_*` for unmerged P1/P3/P2!)
    cs_dt_prev = full["rs_dt_prev"].to_numpy(np.float32).copy()
    cs_dt_next = full["rs_dt_next"].to_numpy(np.float32).copy()
    cs_dh_pd = full["rs_dh_pd"].to_numpy(np.float32).copy()
    cs_dh_pp = full["rs_dh_pp"].to_numpy(np.float32).copy()
    cs_dh_next = full["rs_dh_next"].to_numpy(np.float32).copy()
    cs_ord_in_day = full["rs_ord_in_day"].to_numpy(np.float32).copy()
    cs_cnt_240 = full["rs_cnt_240"].to_numpy(np.float32).copy()
    cs_prev_cross = full["rs_prev_cross"].to_numpy(np.float32).copy()
    cs_is_first = full["rs_is_first_day"].to_numpy(np.float32).copy()

    # Exact learned spline river from v7 Fold 0 for unsupervised `prev_cross`
    ky_r = np.array([-15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0])
    kx_r = np.array([0.95, 1.45, 0.90, -1.15, -1.05, -0.75, -0.10, 2.25, 2.40, 2.40, -0.20, -0.60, -0.85])
    sr = rx - np.interp(ry, ky_r, kx_r)
    sd = dx - np.interp(dy, ky_r, kx_r)

    m_upd = np.where(is_p2_merged_row == 1)[0]
    for i in m_upd:
        p = cs_prev_idx[i]
        nx = cs_next_idx[i]
        if p >= 0:
            cs_dt_prev[i] = float(ts[i] - ts[p])
            cs_dh_pd[i] = float(math.hypot(rx[i] - dx[p], ry[i] - dy[p]))
            cs_dh_pp[i] = float(math.hypot(rx[i] - rx[p], ry[i] - ry[p]))
            cs_prev_cross[i] = 1.0 if (sd[p] * sr[i] < 0.0) else 0.0
            cs_is_first[i] = 0.0
        else:
            cs_dt_prev[i] = 1200.0
            cs_dh_pd[i] = -1.0
            cs_dh_pp[i] = -1.0
            cs_prev_cross[i] = 0.0
            cs_is_first[i] = 1.0
        if nx >= 0:
            cs_dt_next[i] = float(ts[nx] - ts[i])
            cs_dh_next[i] = float(math.hypot(rx[nx] - dx[i], ry[nx] - dy[i]))
        else:
            cs_dt_next[i] = 1200.0
            cs_dh_next[i] = -1.0

    # Walk chains for cs_ord_in_day & cs_cnt_240
    for cid_v, idxs in full[full["is_p2_merged"] == 1].groupby("chain_id").groups.items():
        ia = np.asarray(idxs)
        ia = ia[np.argsort(ts[ia], kind="mergesort")]
        j240 = 0
        for pos, cur in enumerate(ia):
            ti = ts[cur]
            cs_ord_in_day[cur] = float(pos)
            while ts[ia[j240]] < ti - 240.0:
                j240 += 1
            cs_cnt_240[cur] = float(pos - j240)

    # Also update `rs_prev_cross` for P1/P3 using the better river curve!
    m_non = np.where((is_p2_merged_row == 0) & (cs_prev_idx >= 0))[0]
    for i in m_non:
        p = cs_prev_idx[i]
        cs_prev_cross[i] = 1.0 if (sd[p] * sr[i] < 0.0) else 0.0

    full["cs_dt_prev"] = cs_dt_prev
    full["cs_dt_next"] = cs_dt_next
    full["cs_dh_pd"] = cs_dh_pd
    full["cs_dh_pp"] = cs_dh_pp
    full["cs_dh_next"] = cs_dh_next
    full["cs_ord_in_day"] = cs_ord_in_day
    full["cs_cnt_240"] = cs_cnt_240
    full["cs_prev_cross"] = cs_prev_cross
    full["cs_is_first_day"] = cs_is_first
    full["half_hour_int"] = np.clip((full["hour_float"].to_numpy() * 2.0).astype(np.int32), 0, 47)

    # Also compute chain size (total orders in this daily chain!)
    csz = pd.Series(chain_id).value_counts()
    full["chain_size"] = pd.Series(chain_id).map(csz).to_numpy(np.int32)

    meta_v4 = dict(meta)
    meta_v4["n_chain"] = int(next_cid)
    meta_v4["n_merged_p2"] = len(merged_p2)
    meta_v4["merged_p2_rids"] = sorted(merged_p2)

    m_chk = (full["is_p2_merged"] == 1) & (full["cs_dt_prev"] < 60.0)
    print(f"Merged P2 rows={int((full['is_p2_merged']==1).sum())}, n_chains={next_cid}")
    print(f"  Merged P2 (dt<60m): raw med_dh={full.loc[full['is_p2_merged']==1, 'rs_dh_pd'].median():.2f} -> Hungarian med_dh={full.loc[m_chk, 'cs_dh_pd'].median():.2f} km!")
    out_path = ARTIFACTS_DIR / "entities_v4.pkl"
    with open(out_path, "wb") as f:
        pickle.dump((full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True), meta_v4), f)
    print(f"Saved {out_path} | meta={meta_v4}")


if __name__ == "__main__":
    main()
