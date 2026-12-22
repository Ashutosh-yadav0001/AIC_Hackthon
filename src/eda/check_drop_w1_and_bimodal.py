"""10-second check on v8_clean Fold 0:
1. Why is `drop_w1` #1 gain (253k) in the residual spy?! (Check SS-EM vs v8 drop_bias vs true gated wait!)
2. Exact 2-component Bimodal Mixture (`0.28x` vs `1.00x`) + Bayes' rule `P(slow | dt_next, dt_prev)`!
"""
import pickle
import numpy as np
import pandas as pd
import torch

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v8 import NavapurPhysicsV8, _make_tensors, exact_ss_em_free_mu0


def main():
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    y = tr[TARGET_COL].to_numpy(np.float64)
    m_tr, m_va = folds != 0, folds == 0

    b_tr = _make_tensors(tr, tr["vehicle"].map({k:i for i,k in enumerate(VEH_LIST)}).to_numpy(), tr["cuisine"].map({k:i for i,k in enumerate(CUI_LIST)}).to_numpy(), tr["partner"].map({k:i for i,k in enumerate(PART_LIST)}).to_numpy())
    b_te = _make_tensors(te, te["vehicle"].map({k:i for i,k in enumerate(VEH_LIST)}).to_numpy(), te["cuisine"].map({k:i for i,k in enumerate(CUI_LIST)}).to_numpy(), te["partner"].map({k:i for i,k in enumerate(PART_LIST)}).to_numpy())
    b_full = {k: torch.cat([b_tr[k], b_te[k]], dim=0) for k in b_tr}
    prev_idx = np.concatenate([tr["cs_prev_idx"].to_numpy(np.int32), te["cs_prev_idx"].to_numpy(np.int32)])

    m = NavapurPhysicsV8(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), int(b_tr["disp_mat"].shape[1]))
    m.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v8_clean.pt", weights_only=True))
    m.eval()
    with torch.no_grad():
        pf = m.forward(b_full, soft_cross=False, prev_pred=None, self_pred=None).numpy()
        pp = torch.tensor(np.where(prev_idx >= 0, pf[np.maximum(0, prev_idx)], 0.0).astype(np.float32))
        sp = torch.tensor(pf.astype(np.float32))
        o = m.forward_components(b_tr, soft_cross=False, prev_pred=pp[:len(tr)], self_pred=sp[:len(tr)])
        p_raw = o["pred"].numpy()
        db_np = m.drop_bias.numpy()
        p_nd = p_raw - db_np[tr["drop_id"].to_numpy()]

    sig_eps2 = float(np.var(y[m_tr] - p_raw[m_tr]))
    d_tr, d_va = tr.loc[m_tr, "drop_id"].to_numpy(), tr.loc[m_va, "drop_id"].to_numpy()
    ss_tr, w1_tr, _ = exact_ss_em_free_mu0(y[m_tr] - p_nd[m_tr], d_tr, d_tr, meta["n_drop"], sig_eps2)
    ss_va, w1_va, par = exact_ss_em_free_mu0(y[m_tr] - p_nd[m_tr], d_tr, d_va, meta["n_drop"], sig_eps2)

    # 1. Diagnose `drop_w1`! Compare mean/std/skew of `res` by `drop_w1` AND `drop_cnt`!
    tr_df = tr.loc[m_tr].copy()
    tr_df["res_ss"] = y[m_tr] - (p_nd[m_tr] + ss_tr)
    tr_df["res_raw"] = y[m_tr] - p_raw[m_tr]
    tr_df["drop_w1"] = w1_tr
    tr_df["drop_ss"] = ss_tr
    va_df = tr.loc[m_va].copy()
    va_df["res_ss"] = y[m_va] - (p_nd[m_va] + ss_va)
    va_df["drop_w1"] = w1_va
    va_df["drop_ss"] = ss_va
    va_df["p8"] = p_nd[m_va] + ss_va
    va_df["travel"] = o["travel"].numpy()[m_va]
    va_df["day_tot"] = o["day_tot"].numpy()[m_va]
    print("=== 1. `drop_w1` FORENSICS (train & val!) ===")
    print("  Val by drop_w1 bins:", va_df.groupby(pd.cut(va_df["drop_w1"], [-0.01, 0.05, 0.5, 0.95, 1.01]), observed=False)["res_ss"].agg(["size", "mean", "std"]).round(3).to_string())
    # CHECK `drop_w1 > 0.8` × `drop_cnt` & `raw_drop_mean`!! (Is gated delay ACTUALLY ~+8.0 uniform vs 0, OR does SS-EM shrink small drops wrong?)
    tr_df["r_nd"] = y[m_tr] - p_nd[m_tr]
    gd_tr = tr_df.groupby("drop_id")["r_nd"].agg(n="size", m="mean")
    gd_va = va_df.groupby("drop_id")["res_ss"].agg(n_v="size", m_v="mean")
    j = gd_tr.join(gd_va, how="inner")
    j["w1"] = tr_df.groupby("drop_id")["drop_w1"].first()
    j["ss"] = tr_df.groupby("drop_id")["drop_ss"].first()
    # Print correlation between `drop_cnt` & `m` for gated drops!
    print("  By train drop_cnt (n=1..50+):")
    print(va_df.groupby(pd.cut(va_df["drop_cnt"], [0, 5, 12, 25, 50, 100, 500]), observed=False)[["drop_w1", "res_ss"]].agg({"drop_w1": "mean", "res_ss": ["size", "mean", "std"]}).round(3).to_string())
    # CHECK `drop_w1 > 0.9` vs `drop_w1 < 0.05` ON **`res_ss` vs `items`, `dist`, `travel`, `prep`, `hour`, `rain`, `rider`, `payment`**!!
    big_d = va_df[va_df["drop_w1"] > 0.9]
    print("  Gated drops (n=" + str(len(big_d)) + ") res_ss corrs:", {c: round(float(big_d["res_ss"].corr(big_d[c])), 4) for c in ["items_count", "dist_clean_km", "travel", "day_tot", "hour_float", "is_evening", "order_value", "drop_cnt"]})
    print("  Gated drops by payment:", big_d.groupby("payment")["res_ss"].mean().round(2).to_dict())
    print("  Gated drops by partner:", big_d.groupby("partner")["res_ss"].mean().round(2).to_dict())
    print("  Gated drops by r_std>6.8:", big_d.groupby(big_d["true_rider_id"].map(tr_df.groupby("true_rider_id")["res_ss"].std()) > 6.8)["res_ss"].agg(["size", "mean", "std"]).round(2).to_string())
    # WAIT A SECOND!! CHECK `drop_id` TRUE HISTOGRAM ON `n_tr >= 25` (IS IT 2-COMPONENT OR **3**-COMPONENT?!)
    b25 = gd_tr[gd_tr["n"] >= 25]["m"]
    print(f"  `drop_id` raw mean hist (n_tr>=25, k={len(b25)}): {np.histogram(b25, bins=[-4,-2,-1.5,-1,-0.5,0,0.5,1,2,3,4,5,6,7,8,9,10,12,15])[0].tolist()}")

    # 2. **OH!! CHECK `drop_id` × `rider` OR `drop_id` × `vehicle` OR `drop_w1` IN `TRAIN`!!**
    #    CHECK `res_ss` MEAN ON `TRAIN` BY `drop_w1` BIN! (If SS-EM is biased on train, e.g. w1 in 0.5..0.95!)
    print("  TRAIN by drop_w1 bins:", tr_df.groupby(pd.cut(tr_df["drop_w1"], [-0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 1.01]), observed=False)["res_ss"].agg(["size", "mean", "std"]).round(3).to_string())
    # Check EXACT `drop_bias` vs `drop_ss` on val for `w1 > 0.95`!
    print("  Val gated (w1>0.95) `res_ss` by `drop_ss` quantiles:", big_d.groupby(pd.qcut(big_d["drop_ss"], 5, duplicates="drop"), observed=False)["res_ss"].agg(["size", "mean", "std"]).round(2).to_string())

    # 3. **CHECK ALL `true_rider_id` WITH `res_ss.std() > 5.5` (FIND *EVERY* BIMODAL RIDER!)**
    print("\n=== 2. EVERY `true_rider_id` WITH `res_ss.std() > 5.8` (ON TRAIN FOLD!=0!) ===")
    tr_df["p_no_r"] = p_nd[m_tr] + ss_tr - m.rider_bias.detach().numpy()[tr_df["true_rider_id"].to_numpy()]
    tr_df["res_ratio"] = (y[m_tr] - o["prep_rest"].numpy()[m_tr] - o["q_tot"].numpy()[m_tr]) / np.maximum(1.0, o["travel"].numpy()[m_tr])
    rs = tr_df.groupby("true_rider_id").agg(
        n=("id", "size"), p=("partner", "first"), v=("vehicle", "first"), a=("rider_age", "first"),
        std=("res_ss", "std"), skew=("res_ss", "skew"),
        p_lt_m8=("res_ss", lambda s: (s < -8).mean()),
        p_gt_10=("res_ss", lambda s: (s > 10).mean()),
        p_gt_15=("res_ss", lambda s: (s > 15).mean()),
    ).sort_values("std", ascending=False)
    print(rs[rs["std"] > 5.8].round(3).to_string())

    # 4. **CHECK EXACT `BAYESIAN` `0.28x vs 1.00x` FOR `rid=20, 39, 90, 33, 91, 122, 126` USING `y / p8` vs `cs_dt_next`!!**
    #    CHECK `corr(log(y/p8), cs_dt_next)` AND `AUC(cs_dt_next - y_fast -> is_slow)`!!
    print("\n=== 3. CHECK `bimodal` `cs_dt_next` SIGNAL ON `v8` `p8_unbiased`!! ===")
    # On rider 20, compute log(y - prep) vs travel!
    from sklearn.metrics import roc_auc_score
    for rid in [20, 33, 34, 39, 90, 91, 122, 126, 21, 71, 5]:
        sub = tr_df[(tr_df["true_rider_id"] == rid) & (tr_df["cs_dh_next"] >= 0)].copy()
        if len(sub) < 50:
            continue
        is_sl = (sub["res_ss"] > 10.0).astype(int)
        if is_sl.sum() < 10:
            continue
        # Compare raw `cs_dt_next` vs `cs_dt_next - p8` vs `cs_dt_next / p8` vs `rs_dt_next`!
        p8_s = (p_nd[m_tr] + ss_tr)[tr_df["true_rider_id"].to_numpy() == rid]
        p8_s = p8_s[tr_df[tr_df["true_rider_id"] == rid]["cs_dh_next"].to_numpy() >= 0]
        a1 = roc_auc_score(is_sl, sub["cs_dt_next"])
        a2 = roc_auc_score(is_sl, sub["cs_dt_next"] - p8_s)
        a3 = roc_auc_score(is_sl, sub["cs_dt_next"] / np.maximum(1.0, p8_s))
        print(f"  rid={rid:3d} ({sub['partner'].iloc[0][:2]}|{sub['vehicle'].iloc[0][:4]}, n={len(sub):3d}, slow={is_sl.mean():.2f}): AUC dt_next={a1:.3f}, (dt-p8)={a2:.3f}, (dt/p8)={a3:.3f}")


if __name__ == "__main__":
    main()
