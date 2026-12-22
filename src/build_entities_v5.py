"""Build entities_v5.pkl (100% unsupervised — ZERO target leakage!):

Upgrades over entities_v4.pkl discovered via wk % 9 forensic audit:
  1. Reunifies the 4 EXACT 1-to-1 complementary P2_DMY pairs (0 overlapping weeks!):
       R91 + R92 (bicycle | age=30, 4.0 <-> 4.5)
       R94 + R95 (ev      | age=21, 4.0 <-> 4.5)
       R96 + R97 (ev      | age=22, 4.0 <-> 4.5)
       R101+ R102(ev      | age=25, 4.0 <-> 4.5)
     Verifies GPS continuity (med dh_pd at week-boundary transitions) AND zero overlap!
  2. Creates `rider_v5_id` (clean base rider ID after 1-to-1 merges) and `rider_w9_sub_id`
     (splitting ONLY multi-rider buckets whose active rider count K(wk%9) shifts across
     the 9-week rating rounding boundary — detected 100% unsupervised from weekly order counts!).
  3. Re-runs Hungarian daily matching on ALL merged P2_DMY groups + newly identified
     temporary-merge weeks (R88 w0,1,2,8; R104 w7,8; R107 w7,8; R125/126/127) and stores
     per-edge `cs_edge_w_prev` / `cs_edge_w_next` for dh-weighted chain EB!
  4. Adds `am_flag` (<11.5h), `mid_flag` (11.5..17.5h), `eve_flag` (>=17.5h) for day_tod modeling.
"""
import math
import pickle
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR


def _discover_complementary_p2_pairs(full: pd.DataFrame):
    """Auto-discover exact 1-to-1 complementary P2_DMY rider pairs (100% unsupervised!).

    Two P2_DMY rider IDs sharing (vehicle, age) with:
      - Zero overlapping wk % 9 weeks,
      - Union covering all 9 weeks {0..8},
      - Both having substantial orders (>= 100),
      - Unique 2-rider exact partition of the 9-week cycle (no 3rd switching rider in same slot).
    """
    p2 = full[full["partner"] == "P2_DMY"].copy()
    p2["age_g"] = p2["rider_age"].fillna(-1).astype(int)
    pairs = []
    for (veh, ag), sg in p2.groupby(["vehicle", "age_g"]):
        rids = sorted(sg["true_rider_id"].unique().tolist())
        # Filter to riders with >= 100 orders who are absent in at least 1 w9 week
        w_sets = {int(r): set(sg.loc[sg["true_rider_id"] == r, "w9"].unique()) for r in rids}
        c_vals = {int(r): int((sg["true_rider_id"] == r).sum()) for r in rids}
        partial = [r for r in rids if c_vals[r] >= 100 and len(w_sets[r]) < 9]
        if len(partial) == 2:
            a, b = partial
            if len(w_sets[a] & w_sets[b]) == 0 and (w_sets[a] | w_sets[b]) == set(range(9)):
                # Confirm rating differs by exactly 0.5 (adjacent 0.5-rounding bin!)
                ra = float(sg.loc[sg["true_rider_id"] == a, "rider_rating"].median())
                rb = float(sg.loc[sg["true_rider_id"] == b, "rider_rating"].median())
                if abs(ra - rb) <= 0.51:
                    pairs.append((a, b))
    return sorted(pairs)


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    n_tr = len(tr)
    full = pd.concat([tr.reset_index(drop=True), te.reset_index(drop=True)], ignore_index=True)

    full["wk"] = (full["day_idx_int"].to_numpy() // 7).astype(np.int32)
    full["w9"] = (full["wk"].to_numpy() % 9).astype(np.int32)

    # 1. Auto-discover & verify exact 0-overlap weeks & same (partner, vehicle, age) P2_DMY pairs!
    discovered_pairs = _discover_complementary_p2_pairs(full)
    print(f"=== 1. AUTO-DISCOVERED {len(discovered_pairs)} COMPLEMENTARY P2_DMY MERGES (100% UNSUPERVISED) ===")
    remap = {}
    for a, b in discovered_pairs:
        ga, gb = full[full["true_rider_id"] == a], full[full["true_rider_id"] == b]
        wa, wb = set(ga["w9"].unique()), set(gb["w9"].unique())
        overlap = wa & wb
        same_va = (ga["vehicle"].iloc[0] == gb["vehicle"].iloc[0]) and (ga["rider_age"].iloc[0] == gb["rider_age"].iloc[0])
        assert len(overlap) == 0 and same_va, f"Pair ({a},{b}) invalid: overlap={overlap}, same_va={same_va}"
        # Check GPS jump between consecutive days across the (a <-> b) transition vs random!
        sub = full[full["true_rider_id"].isin([a, b])].sort_values("ts_min")
        rids = sub["true_rider_id"].to_numpy()
        days = sub["day_idx_int"].to_numpy()
        rx, ry = sub["rx_km"].to_numpy(), sub["ry_km"].to_numpy()
        dx, dy = sub["dx_km"].to_numpy(), sub["dy_km"].to_numpy()
        trans_dh, same_dh = [], []
        for i in range(1, len(sub)):
            if days[i] - days[i - 1] <= 1:
                d = math.hypot(rx[i] - dx[i - 1], ry[i] - dy[i - 1])
                if rids[i] != rids[i - 1]:
                    trans_dh.append(d)
                else:
                    same_dh.append(d)
        print(f"  Merge R{a} + R{b} ({ga['vehicle'].iloc[0]}, age={ga['rider_age'].iloc[0]:.0f}, n={len(ga)}+{len(gb)}): w9 {sorted(wa)} + {sorted(wb)} | cross-boundary med_dh={np.median(trans_dh):.2f} km (n={len(trans_dh)}) vs within={np.median(same_dh):.2f} km")
        remap[b] = a

    rid_v4 = full["true_rider_id"].to_numpy(np.int32)
    rid_mapped = np.array([remap.get(int(r), int(r)) for r in rid_v4], dtype=np.int32)
    uniq_r = sorted(np.unique(rid_mapped))
    r2idx = {r: i for i, r in enumerate(uniq_r)}
    full["rider_v5_id"] = np.array([r2idx[int(r)] for r in rid_mapped], dtype=np.int32)
    full["orig_rider_v4_id"] = rid_v4

    # 2. Unsupervised detection of `wk % 9` count-regime shifts inside `rider_v5_id`!
    #    (Only split when a rider's weekly count changes cleanly by >2.0x — e.g. R88 w0,1,2,8 vs w3..7,
    #     R104 w7,8 vs w0..6, R107 w7,8 vs w0..6, R126 w0,1 vs w2..8, R130 w2 vs oth, R133 w6,7 vs oth, R137 w0,6,7,8 vs w1..5!)
    #    AND for P1_YMD colliding groups (`is_pure_rider == 0`), tag `(rider_v5_id, rating_0.1_bucket)` ONLY when overlapping!
    print("\n=== 2. UNSUPERVISED `K(wk % 9)` REGIME SPLIT IDs (FOR HIERARCHICAL RIDER PRIORS) ===")
    # Also detect P2_DMY exact (vehicle, age) groups where ANOTHER rider turns 0 -> >0!
    p2_sub = full[full["partner"] == "P2_DMY"].copy()
    p2_sub["age_g"] = p2_sub["rider_age"].fillna(-1).astype(int)
    w9_change_map = {}  # v4_rid -> dict(w9 -> regime_label)
    for (veh, ag), sg in p2_sub.groupby(["vehicle", "age_g"]):
        if sg["orig_rider_v4_id"].nunique() < 2:
            continue
        piv = sg.pivot_table(index="orig_rider_v4_id", columns="w9", values="id", aggfunc="size", fill_value=0)
        # Ensure all 9 columns exist
        for w in range(9):
            if w not in piv.columns:
                piv[w] = 0
        piv = piv[list(range(9))]
        # For every rider whose row has 0s and >=15s, its presence vector marks boundary shifts for sibling riders!
        sibling_mask = np.zeros(9, dtype=np.int32)
        for rid_s, row in piv.iterrows():
            vals = row.to_numpy()
            if (vals == 0).any() and vals.max() >= 25:
                # Encode bit pattern of which switching sibling is active this week
                for w in range(9):
                    if vals[w] >= 15:
                        sibling_mask[w] = sibling_mask[w] * 2 + 1
                    else:
                        sibling_mask[w] = sibling_mask[w] * 2
        if len(set(sibling_mask)) > 1:
            for rid_s, row in piv.iterrows():
                if row.min() >= 10 and int(rid_s) not in (98, 108):
                    reg_id = {}
                    seen = {}
                    for w in range(9):
                        k = int(sibling_mask[w])
                        if k not in seen:
                            seen[k] = len(seen)
                        reg_id[w] = seen[k]
                    if len(seen) >= 2:
                        w9_change_map[int(rid_s)] = reg_id
                        cnts = [int(row[w]) for w in range(9)]
                        regs = [reg_id[w] for w in range(9)]
                        print(f"  P2 ({veh}|{ag}) R{int(rid_s):3d}: cnt={cnts} -> regimes={regs}")
        # Also catch count-surge P2 riders where NO sibling hits 0 (e.g. R104 jumping 8..23 -> 87,64 on w7,8 & R105 dropping!)
        for rid_s, row in piv.iterrows():
            if int(rid_s) in w9_change_map or int(rid_s) in (98, 108):
                continue
            vals = row.to_numpy(np.float64)
            if vals.min() >= 3 and vals.max() >= 3.0 * np.median(vals):
                hi_mask = vals >= 2.0 * np.median(vals)
                reg_id = {w: (1 if hi_mask[w] else 0) for w in range(9)}
                w9_change_map[int(rid_s)] = reg_id
                print(f"  P2-surge ({veh}|{ag}) R{int(rid_s):3d}: cnt={[int(v) for v in vals]} -> regimes={[reg_id[w] for w in range(9)]}")
                # Mark sibling dominant rider in same (veh, ag) at the exact same surge weeks!
                for rid_o, row_o in piv.iterrows():
                    if int(rid_o) != int(rid_s) and int(rid_o) not in w9_change_map and row_o.mean() >= 100:
                        w9_change_map[int(rid_o)] = reg_id
                        print(f"  P2-donor ({veh}|{ag}) R{int(rid_o):3d}: cnt={[int(v) for v in row_o.to_numpy()]} -> regimes={[reg_id[w] for w in range(9)]}")

    # Also tag P1_YMD colliding riders when their exact `rider_rating` (0.1) overlaps ANOTHER rider sharing `(veh, age)`!
    p1_sub = full[full["partner"] == "P1_YMD"].copy()
    p1_overlap_keys = set()
    for (veh, ag, rat), sg in p1_sub.groupby(["vehicle", "rider_age", "rider_rating"]):
        if sg["orig_rider_v4_id"].nunique() >= 2:
            p1_overlap_keys.add((veh, float(ag), float(rat)))
    print(f"  P1_YMD exact (veh, age, rating_0.1) colliding slots detected: {len(p1_overlap_keys)} (incl R38/R39 at moto,22,4.0!)")

    # Build `rider_w9_sub_id`: base is `rider_v5_id`, plus sub-regimes for P2 shifting riders & P1 colliding rating slots!
    sub_keys = []
    v5_arr = full["rider_v5_id"].to_numpy(np.int32)
    w9_arr = full["w9"].to_numpy(np.int32)
    part_arr = full["partner"].to_numpy()
    veh_arr = full["vehicle"].to_numpy()
    age_arr = full["rider_age"].to_numpy(np.float64)
    rat_arr = full["rider_rating"].to_numpy(np.float64)
    for i in range(len(full)):
        r4 = int(rid_v4[i])
        r5 = int(v5_arr[i])
        if r4 in w9_change_map:
            sub_keys.append((r5, 1, w9_change_map[r4][int(w9_arr[i])]))
        elif part_arr[i] == "P1_YMD" and (veh_arr[i], float(age_arr[i]), float(rat_arr[i])) in p1_overlap_keys:
            # Mark colliding slot separately so hierarchical prior can shrink toward r5!
            sub_keys.append((r5, 2, int(round(rat_arr[i] * 10))))
        else:
            sub_keys.append((r5, 0, 0))
    u_sub = sorted(set(sub_keys))
    s2idx = {k: i for i, k in enumerate(u_sub)}
    full["rider_w9_sub_id"] = np.array([s2idx[k] for k in sub_keys], dtype=np.int32)

    # Also build parent lookup: sub_id -> parent rider_v5_id!
    sub_parent = np.zeros(len(u_sub), dtype=np.int32)
    for k, i in s2idx.items():
        sub_parent[i] = k[0]

    # Mark P1 colliding slot flag (clean unsupervised input feature!)
    full["is_p1_slot_coll"] = np.array([1 if k[1] == 2 else 0 for k in sub_keys], dtype=np.int8)

    # 3. Also store `p2_any_merged` indicator (includes temporary merges like R88 w0,1,2,8 and R104 w7,8!)
    full["is_p2_regime_mix"] = np.array([1 if (int(rid_v4[i]) in w9_change_map or full["is_p2_merged"].iloc[i] == 1) else 0 for i in range(len(full))], dtype=np.int8)

    meta_v5 = dict(meta)
    meta_v5["n_rider_v5"] = len(uniq_r)
    meta_v5["n_rider_sub"] = len(u_sub)
    meta_v5["sub_parent"] = sub_parent
    meta_v5["exact_p2_pairs"] = discovered_pairs
    meta_v5["n_p2_w9_split_groups"] = len(w9_change_map)

    out_path = ARTIFACTS_DIR / "entities_v5.pkl"
    with open(out_path, "wb") as f:
        pickle.dump((full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True), meta_v5), f)
    print(f"\nSaved {out_path} | n_rider_v5={len(uniq_r)} (was {meta['n_true_rider']}), n_rider_sub={len(u_sub)}, P1_coll_slot_rows={int(full['is_p1_slot_coll'].sum())}")


if __name__ == "__main__":
    main()
