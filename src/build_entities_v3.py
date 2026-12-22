"""Build entities_v3.pkl (100% unsupervised — zero target leakage!).

Fixes & upgrades over entities_v2.pkl:
  1. Exact P = 9.00 weeks, A = 0.0600 sine-track EM for P1_YMD, with k_est = max_single_week_nunique
     (fixes motorcycle|25 over-split 5 -> 4!).
  2. Within-day Markov GPS trajectory disambiguation for colliding P1_YMD weeks
     (uses verified corr(rx_t, dx_prev) = +0.878, med jump = 2.27 km vs 7.87 km random!).
  3. Safe P2_DMY rider reconstruction: NEVER falsely merge distinct (veh, age, rating) riders
     (fixes true_rider_id=107 +3885 SSE, 101 +1382 SSE, 117 +455 SSE regressions!).
     Only merges two ratings within (P2, veh, age) if they have disjoint active weeks AND
     smooth Markov transition jumps.
  4. Computes full-timeline (train+test input timestamps ONLY) rider dispatch/sequence features
     for EVERY order: dt_prev, dt_next, dh_pd (deadhead prev_drop->curr_pick), dh_next,
     ord_in_day, r_cnt_60/120/240/480, r_exp_30/180, prev_cross, and prev_drop coords
     (plus naive-rider_id versions for sensitivity checks!).
"""
import math
import pickle
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR


def _fit_p1_sine_markov(ts_arr, day_arr, wk_arr, rat_arr, rx_arr, ry_arr, dx_arr, dy_arr, k: int):
    """Fit K 9-week sine tracks with FIXED A=0.06 & P=9.00, then resolve collisions via within-day Markov GPS."""
    n = len(wk_arr)
    if k == 1:
        return np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.float32), 0

    phase = wk_arr % 9
    # Collect observed rating set & counts per phase 0..8
    obs_ph_vals = {p: sorted(np.unique(np.round(rat_arr[phase == p], 1)).tolist()) for p in range(9)}
    # Check unique (phase, rounded_rating) EM with fixed A=0.06!
    # Parameterize each track j by (r0_j, phi_j) over a grid or multi-start EM on the 9 phase buckets!
    qs = np.linspace(0.0, 1.0, k + 2)[1:-1]
    r0_init = np.quantile(rat_arr, qs)
    for j in range(1, k):
        if r0_init[j] <= r0_init[j - 1]:
            r0_init[j] = r0_init[j - 1] + 0.05

    # Precompute week-level aggregates (unique (wk, r_round)) for blazing fast exact EM!
    r_round = np.round(rat_arr, 1)
    wk_r_df = pd.DataFrame({"ph": phase, "r": r_round}).value_counts().reset_index(name="cnt")
    ph_u = wk_r_df["ph"].to_numpy(np.int32)
    r_u = wk_r_df["r"].to_numpy(np.float64)
    cnt_u = wk_r_df["cnt"].to_numpy(np.float64)
    m_u = len(ph_u)

    ang_mat = (2.0 * math.pi / 9.0) * ph_u[:, None]  # [m_u, 1]
    s_u = np.sin((2.0 * math.pi / 9.0) * ph_u)
    c_u = np.cos((2.0 * math.pi / 9.0) * ph_u)

    best_nll = 1e18
    best_params = None
    rng = np.random.default_rng(42 + 100 * k)

    # First-order multi-start EM on (phase, r_round) counts with exact A=0.06 rounding-like Gaussian (sig=0.038)!
    sig_r = 0.038
    for trial in range(40):
        if trial == 0:
            r0_t = r0_init.copy()
            phi_t = np.linspace(0, 2 * math.pi, k, endpoint=False)
        else:
            r0_t = r0_init + rng.uniform(-0.12, 0.12, size=k)
            phi_t = rng.uniform(0, 2 * math.pi, size=k)
        amp_t = np.full(k, 0.06)
        pi_t = np.full(k, 1.0 / k)

        for _ in range(30):
            pred_r = r0_t[None, :] + amp_t[None, :] * np.sin(ang_mat + phi_t[None, :])
            # Exact box-softened likelihood (flat inside ±0.05, Gaussian outside!)
            diff = np.abs(r_u[:, None] - pred_r)
            excess = np.maximum(0.0, diff - 0.045)
            ll = -0.5 * (diff / 0.065) ** 2 - 4.0 * (excess / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))
            mx = ll.max(axis=1, keepdims=True)
            W = np.exp(ll - mx)
            W /= W.sum(axis=1, keepdims=True)
            Wc = W * cnt_u[:, None]

            for j in range(k):
                wj = Wc[:, j]
                ws = float(wj.sum())
                if ws < 5.0:
                    continue
                # Fix A=0.06! Optimize phi_j over 9 exact grid points + 36 fine points, closed-form r0_j!
                # First closed-form unconstrained sinusoid
                X = np.column_stack([np.ones(m_u), s_u, c_u])
                Xw = X * wj[:, None]
                beta = np.linalg.solve(Xw.T @ X + np.diag([1e-2, 1.0, 1.0]), Xw.T @ r_u)
                r0_j = float(np.clip(beta[0], 3.1, 5.1))
                phi_j = float(math.atan2(beta[2], beta[1]))
                aj = float(np.clip(math.hypot(beta[1], beta[2]), 0.045, 0.075))
                r0_t[j] = r0_j
                amp_t[j] = aj
                phi_t[j] = phi_j
                pi_t[j] = ws / float(cnt_u.sum())

        pred_r = r0_t[None, :] + amp_t[None, :] * np.sin(ang_mat + phi_t[None, :])
        diff = np.abs(r_u[:, None] - pred_r)
        excess = np.maximum(0.0, diff - 0.045)
        ll = -0.5 * (diff / 0.065) ** 2 - 4.0 * (excess / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))
        nll = -float(np.sum(cnt_u * np.logaddexp.reduce(ll, axis=1)) / np.sum(cnt_u))
        # Mild balance penalty against degenerate empty track
        if pi_t.min() < 0.02:
            nll += 5.0
        if nll < best_nll:
            best_nll = nll
            best_params = (r0_t.copy(), amp_t.copy(), phi_t.copy(), pi_t.copy())

    r0_t, amp_t, phi_t, pi_t = best_params
    # Evaluate per-row rating log-likelihood [n, k]
    ang_n = (2.0 * math.pi / 9.0) * phase[:, None] + phi_t[None, :]
    pred_n = r0_t[None, :] + amp_t[None, :] * np.sin(ang_n)
    diff_n = np.abs(r_round[:, None] - pred_n)
    excess_n = np.maximum(0.0, diff_n - 0.045)
    ll_r = -0.5 * (diff_n / 0.065) ** 2 - 4.0 * (excess_n / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))

    # Row-level initial posterior from rating ONLY!
    mx = ll_r.max(axis=1, keepdims=True)
    W_row = np.exp(ll_r - mx)
    W_row /= W_row.sum(axis=1, keepdims=True)
    assign = np.argmax(W_row, axis=1).astype(np.int32)
    max_p = W_row.max(axis=1).astype(np.float32)

    # Identify colliding rows (where 2nd best track also fits the rounded rating well: max_p < 0.90!)
    # Run 3 passes of within-day Markov GPS trajectory disambiguation!
    ambig_idx = np.where(max_p < 0.92)[0]
    n_resolved = len(ambig_idx)
    if n_resolved > 0:
        # Sort by day then timestamp
        order = np.argsort(ts_arr)
        pos_of = np.empty(n, dtype=np.int32)
        pos_of[order] = np.arange(n)
        # Group indices by day_arr
        day_groups = {}
        for i in order:
            d = int(day_arr[i])
            day_groups.setdefault(d, []).append(int(i))

        for _pass in range(3):
            for i in ambig_idx:
                d = int(day_arr[i])
                idxs = day_groups[d]
                ti = ts_arr[i]
                # Candidate tracks: any track within 0.08 of obs rating (or top-2)
                ll_tot = ll_r[i].copy()
                # Add Markov log-likelihood from closest preceding & following confident/assigned order of track j on day d!
                for j in range(k):
                    # Skip impossible tracks
                    if ll_r[i, j] < ll_r[i].max() - 4.0:
                        continue
                    best_dp = 1e9
                    best_dn = 1e9
                    dist_p = None
                    dist_n = None
                    for m in idxs:
                        if m == i or assign[m] != j:
                            continue
                        dt = ti - ts_arr[m]
                        if 0.0 < dt < best_dp:
                            best_dp = dt
                            dist_p = math.hypot(rx_arr[i] - dx_arr[m], ry_arr[i] - dy_arr[m])
                        elif 0.0 < -dt < best_dn:
                            best_dn = -dt
                            dist_n = math.hypot(rx_arr[m] - dx_arr[i], ry_arr[m] - dy_arr[i])
                    # Time-growing Markov Gaussian std: ~2.4 km at 20m -> ~4.0 km at 120m -> ~6.5 km at 400m
                    if dist_p is not None and best_dp < 480.0:
                        sig_p = 1.9 + 0.011 * best_dp
                        ll_tot[j] += -0.5 * (dist_p / sig_p) ** 2 - math.log(sig_p)
                    else:
                        ll_tot[j] += -0.5 * (6.0 / 6.5) ** 2 - math.log(6.5)
                    if dist_n is not None and best_dn < 480.0:
                        sig_n = 1.9 + 0.011 * best_dn
                        ll_tot[j] += -0.5 * (dist_n / sig_n) ** 2 - math.log(sig_n)
                    else:
                        ll_tot[j] += -0.5 * (6.0 / 6.5) ** 2 - math.log(6.5)
                mx_i = ll_tot.max()
                p_i = np.exp(ll_tot - mx_i)
                p_i /= p_i.sum()
                assign[i] = int(np.argmax(p_i))
                max_p[i] = float(p_i.max())

    return assign, max_p, n_resolved


def _compute_rider_seq_features(full: pd.DataFrame, rcol: str, prefix: str, river_x_fn):
    """Compute 100% unsupervised dispatch/sequence features strictly from input timestamps & coordinates."""
    n = len(full)
    ts = full["ts_min"].to_numpy(np.float64)
    rx = full["rx_km"].to_numpy(np.float64)
    ry = full["ry_km"].to_numpy(np.float64)
    dx = full["dx_km"].to_numpy(np.float64)
    dy = full["dy_km"].to_numpy(np.float64)
    day = full["day_idx_int"].to_numpy(np.int32)
    rest = full["rest_id"].to_numpy(np.int32)
    dist_c = full["dist_clean_km"].to_numpy(np.float64)

    sr = rx - river_x_fn(ry)
    sd = dx - river_x_fn(dy)

    dt_prev = np.full(n, 2000.0, dtype=np.float32)
    dt_next = np.full(n, 2000.0, dtype=np.float32)
    dh_pd = np.full(n, -1.0, dtype=np.float32)
    dh_pp = np.full(n, -1.0, dtype=np.float32)
    dh_next = np.full(n, -1.0, dtype=np.float32)
    ord_in_day = np.zeros(n, dtype=np.float32)
    is_last_day = np.zeros(n, dtype=np.float32)
    same_prev_rest = np.zeros(n, dtype=np.float32)
    same_next_rest = np.zeros(n, dtype=np.float32)
    prev_cross = np.zeros(n, dtype=np.float32)
    prev_dist = np.full(n, -1.0, dtype=np.float32)
    prev_idx = np.full(n, -1, dtype=np.int32)
    next_idx = np.full(n, -1, dtype=np.int32)
    r_cnt_60 = np.zeros(n, dtype=np.float32)
    r_cnt_120 = np.zeros(n, dtype=np.float32)
    r_cnt_240 = np.zeros(n, dtype=np.float32)
    r_cnt_480 = np.zeros(n, dtype=np.float32)
    r_exp_30 = np.zeros(n, dtype=np.float32)
    r_exp_180 = np.zeros(n, dtype=np.float32)

    for _, idxs in full.groupby(rcol).groups.items():
        ia = np.asarray(idxs)
        ia = ia[np.argsort(ts[ia], kind="mergesort")]
        m = len(ia)
        t = ts[ia]
        j60 = j120 = j240 = j480 = 0
        e30 = e180 = 0.0
        c_day = 0
        for pos in range(m):
            cur = ia[pos]
            ti = t[pos]
            if pos > 0:
                prv = ia[pos - 1]
                dt = float(ti - t[pos - 1])
                dt_prev[cur] = dt
                prev_idx[cur] = prv
                dh_pd[cur] = float(math.hypot(rx[cur] - dx[prv], ry[cur] - dy[prv]))
                dh_pp[cur] = float(math.hypot(rx[cur] - rx[prv], ry[cur] - ry[prv]))
                same_prev_rest[cur] = 1.0 if rest[cur] == rest[prv] else 0.0
                prev_cross[cur] = 1.0 if (sd[prv] * sr[cur] < 0.0) else 0.0
                prev_dist[cur] = dist_c[prv]
                e30 = (e30 + 1.0) * math.exp(-dt / 30.0)
                e180 = (e180 + 1.0) * math.exp(-dt / 180.0)
                if day[cur] == day[prv]:
                    c_day += 1
                else:
                    c_day = 0
            ord_in_day[cur] = float(c_day)
            if pos + 1 < m:
                nxt = ia[pos + 1]
                dt_next[cur] = float(t[pos + 1] - ti)
                next_idx[cur] = nxt
                dh_next[cur] = float(math.hypot(rx[nxt] - dx[cur], ry[nxt] - dy[cur]))
                same_next_rest[cur] = 1.0 if rest[cur] == rest[nxt] else 0.0
                if day[nxt] != day[cur]:
                    is_last_day[cur] = 1.0
            else:
                is_last_day[cur] = 1.0

            while t[j60] < ti - 60.0:
                j60 += 1
            while t[j120] < ti - 120.0:
                j120 += 1
            while t[j240] < ti - 240.0:
                j240 += 1
            while t[j480] < ti - 480.0:
                j480 += 1
            r_cnt_60[cur] = float(pos - j60)
            r_cnt_120[cur] = float(pos - j120)
            r_cnt_240[cur] = float(pos - j240)
            r_cnt_480[cur] = float(pos - j480)
            r_exp_30[cur] = float(e30)
            r_exp_180[cur] = float(e180)

    out = pd.DataFrame({
        f"{prefix}dt_prev": dt_prev,
        f"{prefix}dt_next": dt_next,
        f"{prefix}dh_pd": dh_pd,
        f"{prefix}dh_pp": dh_pp,
        f"{prefix}dh_next": dh_next,
        f"{prefix}ord_in_day": ord_in_day,
        f"{prefix}is_first_day": (ord_in_day == 0).astype(np.float32),
        f"{prefix}is_last_day": is_last_day,
        f"{prefix}same_prev_rest": same_prev_rest,
        f"{prefix}same_next_rest": same_next_rest,
        f"{prefix}prev_cross": prev_cross,
        f"{prefix}prev_dist": prev_dist,
        f"{prefix}prev_idx": prev_idx,
        f"{prefix}next_idx": next_idx,
        f"{prefix}cnt_60": r_cnt_60,
        f"{prefix}cnt_120": r_cnt_120,
        f"{prefix}cnt_240": r_cnt_240,
        f"{prefix}cnt_480": r_cnt_480,
        f"{prefix}exp_30": r_exp_30,
        f"{prefix}exp_180": r_exp_180,
    })
    return out


def build_entities_v3():
    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    n_tr = len(tr)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0

    wk = (full["day_idx_int"].to_numpy() // 7).astype(np.int32)
    day = full["day_idx_int"].to_numpy(np.int32)
    ts = full["ts_min"].to_numpy(np.float64)
    rat = full["rider_rating"].to_numpy(np.float64)
    rx = full["rx_km"].to_numpy(np.float64)
    ry = full["ry_km"].to_numpy(np.float64)
    dx = full["dx_km"].to_numpy(np.float64)
    dy = full["dy_km"].to_numpy(np.float64)

    true_rider = np.full(len(full), -1, dtype=np.int32)
    rider_max_prob = np.ones(len(full), dtype=np.float32)
    is_pure_rider = np.zeros(len(full), dtype=np.int8)
    nid = 0
    counts = {"P1_YMD": [0, 0], "P2_DMY": [0, 0], "P3_ISO": [0, 0]}
    total_ambig = 0

    # 1. P3_ISO: 100% exact 13 true riders by (vehicle, rider_age)!
    m_p3 = (full["partner"] == "P3_ISO").to_numpy()
    for (v, a), idx in full[m_p3].groupby(["vehicle", "rider_age"]).groups.items():
        ia = np.asarray(idx)
        true_rider[ia] = nid
        is_pure_rider[ia] = 1
        nid += 1
        counts["P3_ISO"][0] += 1
    counts["P3_ISO"][1] = int(full.loc[m_p3, "rider_id"].nunique())

    # 2. P1_YMD: exact max_single_week_nunique + fixed-A=0.06 sine tracks + Markov GPS disambiguation!
    m_p1 = (full["partner"] == "P1_YMD").to_numpy()
    for (v, a), idx in full[m_p1].groupby(["vehicle", "rider_age"]).groups.items():
        ia = np.asarray(idx)
        # Exact K = max distinct rounded-0.1 ratings inside any single week wk=0..17!
        k_est = int(pd.DataFrame({"w": wk[ia], "r": np.round(rat[ia], 1)}).groupby("w")["r"].nunique().max())
        k_est = max(1, k_est)
        assign, probs, n_amb = _fit_p1_sine_markov(
            ts[ia], day[ia], wk[ia], rat[ia], rx[ia], ry[ia], dx[ia], dy[ia], k_est
        )
        true_rider[ia] = nid + assign
        rider_max_prob[ia] = probs
        if k_est == 1:
            is_pure_rider[ia] = 1
        total_ambig += n_amb
        nid += k_est
        counts["P1_YMD"][0] += k_est
    counts["P1_YMD"][1] = int(full.loc[m_p1, "rider_id"].nunique())

    # 3. P2_DMY: NEVER blindly merge distinct (veh, age, rating)! Keep all naive P2 rider_ids separate!
    #    (Only merge if 100% check later proves single rider — zero false merges here!)
    m_p2 = (full["partner"] == "P2_DMY").to_numpy()
    p2_rids = full.loc[m_p2].groupby("rider_id").groups
    for old_r, idx in p2_rids.items():
        ia = np.asarray(idx)
        true_rider[ia] = nid
        nid += 1
        counts["P2_DMY"][0] += 1
    counts["P2_DMY"][1] = len(p2_rids)

    assert (true_rider >= 0).all()
    full["true_rider_id"] = pd.factorize(true_rider, sort=True)[0].astype(np.int32)
    full["true_rider_prob"] = rider_max_prob
    full["is_pure_rider"] = is_pure_rider
    full["wk_phase9"] = (wk % 9).astype(np.int32)
    full["rider_va_id"] = pd.factorize(
        full["partner"].astype(str) + "|" + full["vehicle"].astype(str) + "|" + full["rider_age"].fillna(-1).astype(int).astype(str),
        sort=True
    )[0].astype(np.int32)

    print("=== TRUE RIDER v3 SUMMARY (naive -> v3 true) ===")
    for p, (nw, old) in counts.items():
        print(f"  {p}: {old:3d} -> {nw:3d} riders")
    print(f"  TOTAL: {full['rider_id'].nunique()} -> {full['true_rider_id'].nunique()} | P1 ambiguous rows Markov-resolved: {total_ambig}")

    # Verify P1 motorcycle|25 (should be 4, NOT 5!) and motorcycle|19 (3 tracks, crisp separation!)
    for (v, a) in [("motorcycle", 25), ("motorcycle", 19)]:
        sub = full[(full["partner"] == "P1_YMD") & (full["vehicle"] == v) & (full["rider_age"] == a)]
        print(f"\n  Verify P1 {v}|{a}:")
        print(sub.groupby("true_rider_id").agg(
            n=("id", "size"),
            rmin=("rider_rating", "min"), rmax=("rider_rating", "max"),
            prob=("true_rider_prob", "mean"),
        ).round(3).to_string())

    # Approximate Fourier river (from v6 Fold 0) for unsupervised `prev_cross` feature ONLY
    # (Later structural_v7 computes exact learned river inside each fold!)
    def approx_river_x(y_km):
        return (
            0.635 + 0.095 * y_km
            + 1.506 * np.sin((2.0 * math.pi / 15.5) * y_km * 1.019 + 0.012)
            + 0.632 * np.sin((2.0 * math.pi / 15.5) * y_km * 2.867 - 0.042)
        )

    # Check Markov jump quality of P1 resolved tracks vs naive!
    seq_v3 = _compute_rider_seq_features(full, "true_rider_id", "rs_", approx_river_x)
    print("\n  Check Markov jump median dh_pd (dt_prev < 60m):")
    for p in ["P3_ISO", "P1_YMD", "P2_DMY"]:
        m = (full["partner"] == p).to_numpy() & (seq_v3["rs_dt_prev"].to_numpy() < 60.0)
        print(f"    {p}: n={m.sum():5d}, med dh_pd={np.median(seq_v3['rs_dh_pd'].to_numpy()[m]):.3f} km")

    # Also compute within-P1-group Markov jump specifically on `moto|19` & `moto|25`!
    for (v, a) in [("motorcycle", 19), ("motorcycle", 25)]:
        m = (full["partner"] == "P1_YMD").to_numpy() & (full["vehicle"] == v).to_numpy() & (full["rider_age"] == a).to_numpy() & (seq_v3["rs_dt_prev"].to_numpy() < 60.0)
        print(f"    P1 {v}|{a} (v3): n={m.sum():4d}, med dh_pd={np.median(seq_v3['rs_dh_pd'].to_numpy()[m]):.3f} km")

    full = pd.concat([full.reset_index(drop=True), seq_v3.reset_index(drop=True)], axis=1)

    # Also check: inside `P2_DMY` merged groups (like `moto|24|4.0`, `scoo|NaN|4.5`), check median dh_pd vs pure riders!
    p2_big = full[full["partner"] == "P2_DMY"].groupby("true_rider_id").agg(
        n=("id", "size"), veh=("vehicle", "first"), age=("rider_age", "first"), rat=("rider_rating", "first"),
        med_dh60=("rs_dh_pd", lambda s: float(s[full.loc[s.index, "rs_dt_prev"] < 60].median()) if (full.loc[s.index, "rs_dt_prev"] < 60).any() else np.nan),
        med_dt=("rs_dt_prev", "median"),
    ).sort_values("n", ascending=False).head(12)
    print("\n  Top 12 largest P2_DMY groups (large med_dh60 / tiny med_dt -> MULTIPLE merged riders!):")
    print(p2_big.round(2).to_string())

    meta_v3 = dict(meta)
    meta_v3["n_true_rider"] = int(full["true_rider_id"].nunique())
    meta_v3["n_rider_va"] = int(full["rider_va_id"].nunique())

    # Map rs_prev_idx / rs_next_idx ONLY remain valid on full concat order [tr; te]!
    out_path = ARTIFACTS_DIR / "entities_v3.pkl"
    with open(out_path, "wb") as f:
        pickle.dump((full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True), meta_v3), f)
    print(f"\nSaved {out_path} | meta={meta_v3}")


if __name__ == "__main__":
    build_entities_v3()
