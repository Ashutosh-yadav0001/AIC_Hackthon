"""Unsupervised latent entity reconstruction, de-jittered coordinates, and causal queue features.

Strictly uses INPUT columns only (no target delivery_minutes touched anywhere here).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from .utils import haversine_km


def build_entities_and_queues(train_h: pd.DataFrame, test_h: pd.DataFrame):
    """Build consistent unsupervised IDs, de-jittered coords, and queue/load features across train+test."""
    n_tr = len(train_h)
    full = pd.concat(
        [train_h.reset_index(drop=True), test_h.reset_index(drop=True)],
        ignore_index=True,
    )
    lat0, lon0 = 16.52, 75.04
    cos_lat = np.cos(np.radians(lat0))

    rmx = (full["restaurant_lon"].to_numpy() - lon0) * 111320.0 * cos_lat
    rmy = (full["restaurant_lat"].to_numpy() - lat0) * 111320.0
    rcoords = np.column_stack([rmx, rmy])

    # 1. Exact partner-specific latent Restaurant ID: (partner, cuisine, 45m DBSCAN, rrat gap > 0.10)
    rest_id = np.full(len(full), -1, dtype=np.int32)
    nid = 0
    for (_, _), idx in full.groupby(["partner", "cuisine"]).groups.items():
        idx_arr = np.asarray(idx)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[idx_arr])
        for sub_l in np.unique(lbl):
            m = idx_arr[lbl == sub_l]
            rr = full["restaurant_rating"].to_numpy()[m]
            if rr.max() - rr.min() > 0.15:
                rl = DBSCAN(eps=0.10, min_samples=1).fit_predict(rr[:, None])
                for s2 in np.unique(rl):
                    rest_id[m[rl == s2]] = nid
                    nid += 1
            else:
                rest_id[m] = nid
                nid += 1
    full["rest_id"] = rest_id

    # 2. Cross-partner physical restaurant cluster (same cuisine, 45m DBSCAN) for shared kitchen queue
    phys_rest_id = np.full(len(full), -1, dtype=np.int32)
    pnid = 0
    for _, idx in full.groupby("cuisine").groups.items():
        idx_arr = np.asarray(idx)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[idx_arr])
        phys_rest_id[idx_arr] = lbl + pnid
        pnid += int(lbl.max() + 1)
    full["phys_rest_id"] = phys_rest_id

    # 3. De-jittered restaurant centroids (eliminates ~10m Gaussian GPS jitter!)
    r_lat_c = full.groupby("rest_id")["restaurant_lat"].transform("mean").to_numpy()
    r_lon_c = full.groupby("rest_id")["restaurant_lon"].transform("mean").to_numpy()
    full["r_lat_c"] = r_lat_c
    full["r_lon_c"] = r_lon_c

    # 4. Drop-location clusters (50m DBSCAN) + de-jittered drop centroids (only for clusters >= 3 rows)
    dmx = (full["drop_lon"].to_numpy() - lon0) * 111320.0 * cos_lat
    dmy = (full["drop_lat"].to_numpy() - lat0) * 111320.0
    drop_raw = DBSCAN(eps=50.0, min_samples=1).fit_predict(np.column_stack([dmx, dmy]))
    drop_counts = pd.Series(drop_raw).map(pd.Series(drop_raw).value_counts()).to_numpy()
    # Map singleton/tiny (<2) drops to a shared -1 id? Keep raw id for >=2, else 0
    drop_id = np.where(drop_counts >= 2, drop_raw + 1, 0).astype(np.int32)
    full["drop_id"] = drop_id
    full["drop_cnt"] = drop_counts.astype(np.int32)

    d_lat_c = full.groupby("drop_id")["drop_lat"].transform("mean").to_numpy()
    d_lon_c = full.groupby("drop_id")["drop_lon"].transform("mean").to_numpy()
    use_dc = drop_id > 0
    full["d_lat_c"] = np.where(use_dc, d_lat_c, full["drop_lat"].to_numpy())
    full["d_lon_c"] = np.where(use_dc, d_lon_c, full["drop_lon"].to_numpy())

    # De-jittered great-circle distance (km)
    full["dist_clean_km"] = haversine_km(
        full["r_lat_c"].to_numpy(),
        full["r_lon_c"].to_numpy(),
        full["d_lat_c"].to_numpy(),
        full["d_lon_c"].to_numpy(),
    )

    # 5. Latent Rider key: (partner, vehicle, age_or_NA, rider_rating)
    age_s = full["rider_age"].fillna(-1).astype(int).astype(str)
    full["rider_key"] = (
        full["partner"].astype(str)
        + "|" + full["vehicle"].astype(str)
        + "|" + age_s
        + "|" + full["rider_rating"].round(2).astype(str)
    )
    # Also partner-agnostic rider rating/age/veh info
    rider_codes, rider_uniques = pd.factorize(full["rider_key"], sort=True)
    full["rider_id"] = rider_codes.astype(np.int32)

    # Entity counts (unsupervised)
    full["rest_cnt"] = full.groupby("rest_id")["id"].transform("size").astype(np.int32)
    full["phys_rest_cnt"] = full.groupby("phys_rest_id")["id"].transform("size").astype(np.int32)
    full["rider_cnt"] = full.groupby("rider_id")["id"].transform("size").astype(np.int32)

    # 6. Multi-scale CAUSAL kitchen queue features on `phys_rest_id` and `rest_id`
    ts_min = (full["dt_ist"].astype("int64") / 6e10).to_numpy()
    items = full["items_count"].to_numpy(dtype=np.float64)
    is_p2 = (full["partner"] == "P2_DMY").to_numpy()

    def compute_queues(group_col: str, prefix: str):
        # Exact counts strictly BEFORE t, AT exact same timestamp (ties from 5m rounding!), and decaying load
        windows = [5, 10, 15, 20, 30, 60]
        for w in windows:
            full[f"{prefix}_prev_{w}m"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_same_ts"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_prev_items_15m"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_exp_q5"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_exp_q10"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_exp_q20"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_exp_items_10"] = np.zeros(len(full), dtype=np.float32)
        full[f"{prefix}_gap_prev_min"] = np.full(len(full), 180.0, dtype=np.float32)
        full[f"{prefix}_next_15m"] = np.zeros(len(full), dtype=np.float32)

        arr_prev = {w: np.zeros(len(full), dtype=np.float32) for w in windows}
        arr_same = np.zeros(len(full), dtype=np.float32)
        arr_pi15 = np.zeros(len(full), dtype=np.float32)
        arr_e5 = np.zeros(len(full), dtype=np.float32)
        arr_e10 = np.zeros(len(full), dtype=np.float32)
        arr_e20 = np.zeros(len(full), dtype=np.float32)
        arr_ei10 = np.zeros(len(full), dtype=np.float32)
        arr_gap = np.full(len(full), 180.0, dtype=np.float32)
        arr_n15 = np.zeros(len(full), dtype=np.float32)

        for _, grp in full.groupby(group_col, sort=False):
            idx = grp.index.to_numpy()
            if len(idx) <= 1:
                continue
            t = ts_min[idx]
            it = items[idx]
            o = np.argsort(t, kind="mergesort")
            ts = t[o]
            its = it[o]
            idx_o = idx[o]

            # Exact same timestamp ties (crucial for P2_DMY 5-min rounding!)
            lo_self = np.searchsorted(ts, ts, side="left")
            hi_self = np.searchsorted(ts, ts, side="right")
            arr_same[idx_o] = (hi_self - lo_self - 1).astype(np.float32)

            for w in windows:
                lo_w = np.searchsorted(ts, ts - w, side="left")
                arr_prev[w][idx_o] = (lo_self - lo_w).astype(np.float32)

            hi_15 = np.searchsorted(ts, ts + 15.0, side="right")
            arr_n15[idx_o] = (hi_15 - hi_self).astype(np.float32)

            # Prefix sums of items for [t-15, t)
            cs = np.concatenate([[0.0], np.cumsum(its)])
            lo_15 = np.searchsorted(ts, ts - 15.0, side="left")
            arr_pi15[idx_o] = (cs[lo_self] - cs[lo_15]).astype(np.float32)

            # Gap to previous order
            gaps = np.diff(ts)
            arr_gap[idx_o[1:]] = np.minimum(180.0, gaps).astype(np.float32)

            # O(N) exact causal exponential decay (strictly preceding orders; exact ties added with half weight!)
            for tau, target_arr, weights in [
                (5.0, arr_e5, np.ones_like(its)),
                (10.0, arr_e10, np.ones_like(its)),
                (20.0, arr_e20, np.ones_like(its)),
                (10.0, arr_ei10, its),
            ]:
                # Group by identical timestamp so ties don't leak arbitrary sort order
                e = np.zeros(len(ts), dtype=np.float64)
                state = 0.0
                i = 0
                prev_t = ts[0]
                while i < len(ts):
                    j = i
                    cur_t = ts[i]
                    dt = cur_t - prev_t
                    if dt > 0:
                        state *= np.exp(-dt / tau)
                    sum_w = 0.0
                    while j < len(ts) and ts[j] == cur_t:
                        sum_w += weights[j]
                        j += 1
                    # Each order in tie block sees all strictly earlier orders + 0.5*(sum of other ties at same rounded min)
                    n_tie = j - i
                    for k in range(i, j):
                        e[k] = state + 0.5 * (sum_w - weights[k])
                    state += sum_w
                    prev_t = cur_t
                    i = j
                target_arr[idx_o] = e.astype(np.float32)

        for w in windows:
            full[f"{prefix}_prev_{w}m"] = arr_prev[w]
        full[f"{prefix}_same_ts"] = arr_same
        full[f"{prefix}_prev_items_15m"] = arr_pi15
        full[f"{prefix}_exp_q5"] = arr_e5
        full[f"{prefix}_exp_q10"] = arr_e10
        full[f"{prefix}_exp_q20"] = arr_e20
        full[f"{prefix}_exp_items_10"] = arr_ei10
        full[f"{prefix}_gap_prev_min"] = arr_gap
        full[f"{prefix}_next_15m"] = arr_n15

    compute_queues("phys_rest_id", "pq")
    compute_queues("rest_id", "rq")

    # 7. City-wide & daily unsupervised demand features (captures rain/festival surge cleanly!)
    ts_sorted = np.sort(ts_min)
    for w in [15, 30, 60]:
        lo = np.searchsorted(ts_sorted, ts_min - w, side="left")
        hi = np.searchsorted(ts_sorted, ts_min + w, side="right")
        full[f"city_vol_pm{w}m"] = (hi - lo - 1).astype(np.float32)

    full["date_str"] = full["dt_ist"].dt.strftime("%Y-%m-%d")
    full["day_idx_int"] = (full["dt_ist"].dt.floor("D") - pd.Timestamp("2026-10-01")).dt.days.astype(np.int32)
    full["hour_int"] = full["dt_ist"].dt.hour.astype(np.int32)
    full["hour_float"] = (full["dt_ist"].dt.hour + full["dt_ist"].dt.minute / 60.0 + full["dt_ist"].dt.second / 3600.0).astype(np.float32)
    full["dow"] = full["dt_ist"].dt.dayofweek.astype(np.int32)
    full["is_weekend"] = (full["dow"] >= 5).astype(np.int8)
    full["is_evening"] = (full["hour_float"] >= 16.5).astype(np.int8)
    full["city_day_vol"] = full.groupby("day_idx_int")["id"].transform("size").astype(np.float32)
    full["city_day_hour_vol"] = full.groupby(["day_idx_int", "hour_int"])["id"].transform("size").astype(np.float32)
    full["city_day_pm_vol"] = full.groupby(["day_idx_int", "is_evening"])["id"].transform("size").astype(np.float32)
    full["partner_day_vol"] = full.groupby(["partner", "day_idx_int"])["id"].transform("size").astype(np.float32)
    # Ratio of today's order volume to typical same-dow volume (huge unsupervised weather/festival detector!)
    dow_med = full.groupby("dow")["city_day_vol"].transform("median")
    full["city_day_vol_ratio"] = (full["city_day_vol"] / dow_med).astype(np.float32)
    # Ratio of current day×hour volume to typical same-(dow, hour) volume
    dh_med = full.groupby(["dow", "hour_int"])["city_day_hour_vol"].transform("median")
    full["city_dh_vol_ratio"] = (full["city_day_hour_vol"] / np.maximum(1.0, dh_med)).astype(np.float32)

    # 8. Simple relative geometry coordinates (km from Navapur center 16.52, 75.04)
    full["rx_km"] = ((full["r_lon_c"] - lon0) * 111.32 * cos_lat).astype(np.float32)
    full["ry_km"] = ((full["r_lat_c"] - lat0) * 111.32).astype(np.float32)
    full["dx_km"] = ((full["d_lon_c"] - lon0) * 111.32 * cos_lat).astype(np.float32)
    full["dy_km"] = ((full["d_lat_c"] - lat0) * 111.32).astype(np.float32)
    full["delta_x_km"] = (full["dx_km"] - full["rx_km"]).astype(np.float32)
    full["delta_y_km"] = (full["dy_km"] - full["ry_km"]).astype(np.float32)
    full["r_rad_km"] = np.hypot(full["rx_km"], full["ry_km"]).astype(np.float32)
    full["d_rad_km"] = np.hypot(full["dx_km"], full["dy_km"]).astype(np.float32)
    full["bearing_sin"] = (full["delta_y_km"] / np.maximum(1e-4, full["dist_clean_km"])).astype(np.float32)
    full["bearing_cos"] = (full["delta_x_km"] / np.maximum(1e-4, full["dist_clean_km"])).astype(np.float32)
    full["is_p2_missing_age"] = (is_p2 & full["rider_age"].isna().to_numpy()).astype(np.int8)

    # Re-factorize rest_id / drop_id cleanly to 0..K-1 contiguous integers
    full["rest_id"] = pd.factorize(full["rest_id"], sort=True)[0].astype(np.int32)
    full["phys_rest_id"] = pd.factorize(full["phys_rest_id"], sort=True)[0].astype(np.int32)
    full["drop_id"] = pd.factorize(full["drop_id"], sort=True)[0].astype(np.int32)

    meta = {
        "n_rest": int(full["rest_id"].nunique()),
        "n_phys_rest": int(full["phys_rest_id"].nunique()),
        "n_drop": int(full["drop_id"].nunique()),
        "n_rider": int(full["rider_id"].nunique()),
        "n_days": int(full["day_idx_int"].nunique()),
    }
    return full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True), meta
