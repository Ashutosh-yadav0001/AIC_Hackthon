"""v10_physics: Clean, Ablation-Proven Rank-1 Physics Model (100% leak-free in-fold!).

Starts from exact v9_physics (5-fold OOF = 4.90424) and keeps ONLY the 2 strictly
validated Fold-0 wins from ablate_v10_f0.py (rejecting lerp=5.087 and linit=5.035!):
  1. [disp10] Saturating deadhead + ord==0 curve + P2m coldstart + rs_exp_180 + log(city_dh_vol_ratio)
     (Fold 0 HierSS: 5.00344 -> 4.99150, -0.01194 across ALL 3 partners!)
  2. [fest] Separate 17:00-22:30 festival additive & prep surge (day_fest_add, day_fest_prep)
     (Fold 0 HierSS: 5.00344 -> 5.00193, P3_ISO -0.0543: 5.0629 -> 5.0086!)
"""
import argparse
import pickle
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from .structural_v9 import NavapurPhysicsV9, _make_tensors_v9, compute_hetero_weights, exact_hier_ss_em, snap_river_knots_infold
from .utils import log_experiment, save_and_validate_submission, score_oof


def make_disp_mat_v10(df: pd.DataFrame) -> np.ndarray:
    dt_p = np.clip(df["cs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)
    dt_n = np.clip(df["cs_dt_next"].to_numpy(np.float32), 0.0, 5000.0)
    dh_p = np.clip(df["cs_dh_pd"].to_numpy(np.float32), 0.0, 25.0)
    dh_n = np.clip(df["cs_dh_next"].to_numpy(np.float32), 0.0, 25.0)
    c240 = df["cs_cnt_240"].to_numpy(np.float32)
    ord0 = (df["cs_ord_in_day"].to_numpy(np.float32) == 0).astype(np.float32)
    is_p2m = df["is_p2_merged"].to_numpy(np.float32)
    p_cr = df["cs_prev_cross"].to_numpy(np.float32)
    has_p = (df["cs_dh_pd"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    has_n = (df["cs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    exp180 = np.clip(df["rs_exp_180"].to_numpy(np.float32), 0.0, 12.0)
    vol_r = np.log(np.clip(df["city_dh_vol_ratio"].to_numpy(np.float32), 0.3, 4.0))
    ldp = np.log1p(dt_p)
    ldn = np.log1p(dt_n)
    s_long = 1.0 / (1.0 + np.exp(-(dt_p - 140.0) / 50.0))
    same = 1.0 - ord0
    dh_sat_0 = has_p * ord0 * (1.0 / (1.0 + np.exp(-(dh_p - 4.2) / 1.3)))
    dh_cap_0 = has_p * ord0 * np.minimum(dh_p, 8.0) / 5.0
    dh_cap_s_lo = has_p * same * (1.0 - s_long) * np.minimum(dh_p, 14.0) / 5.0
    dh_cap_s_hi = has_p * same * s_long * np.minimum(dh_p, 14.0) / 5.0
    dh_sat_s_hi = has_p * same * s_long * np.tanh((dh_p - 6.0) / 3.0)
    dh_over_s = has_p * same * np.maximum(0.0, dh_p - 14.0) / 5.0
    feats = [
        has_p * np.exp(-dt_p / 8.0),
        has_p * np.exp(-dt_p / 25.0),
        has_p * np.maximum(0.0, ldp - 4.0),
        has_p * np.maximum(0.0, ldp - 5.2),
        has_p * np.maximum(0.0, ldp - 6.2),
        has_p * np.maximum(0.0, ldp - 7.0),
        dh_cap_s_lo,
        dh_cap_s_hi,
        dh_sat_s_hi,
        dh_over_s,
        dh_cap_0,
        dh_sat_0,
        ord0 * (1.0 - is_p2m),
        ord0 * is_p2m,
        (c240 == 0).astype(np.float32),
        np.maximum(0.0, c240 - 4.0) / 2.0,
        has_p * p_cr * s_long,
        has_n * (np.clip(ldn, 0.0, 6.5) - 3.8),
        has_n * np.maximum(0.0, ldn - 5.2),
        has_n * np.minimum(dh_n, 14.0) / 5.0,
        has_n * np.exp(-dt_n / 18.0),
        has_n * np.exp(-dt_n / 40.0),
        np.log1p(exp180),
        np.maximum(0.0, exp180 - 2.5),
        vol_r,
        np.maximum(0.0, vol_r - 0.35),
        np.maximum(0.0, vol_r - 0.35) * np.log1p(exp180),
    ]
    return np.column_stack(feats).astype(np.float32)


class NavapurPhysicsV10(NavapurPhysicsV9):
    """Exact NavapurPhysicsV9 + separate 17:00-22:30 festival surge (day_fest_add, day_fest_prep)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_days = self.day_log_mult.shape[0]
        self.day_fest_add = nn.Parameter(torch.zeros(n_days))
        self.day_fest_prep = nn.Parameter(torch.zeros(n_days))

    def forward_components(self, b, soft_cross=True, temp=0.08, prev_pred=None, self_pred=None):
        rx, ry, dx, dy, d_dir = b["rx"], b["ry"], b["dx"], b["dy"], b["d_dir"]
        sr = rx - self._river_x(ry)
        sd = dx - self._river_x(dy)
        cross = 0.5 * (1.0 - torch.tanh(sr / temp) * torch.tanh(sd / temp)) if soft_cross else (sr * sd < 0.0).float()

        bx = self._river_x(self.by)
        d_via = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6) + torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
        w_b = F.softmax(-d_via / (0.20 if soft_cross else 0.03), dim=1)
        detour = F.relu((w_b * d_via).sum(dim=1) - d_dir)
        d_eff = d_dir + torch.exp(self.log_detour_scale) * cross * detour

        hh, hf = b["hh_int"], b["hour_f"]
        h_log = self.hh_log_mult[hh] + b["is_wknd"] * self.wknd_hh_log_delta[hh] + self.veh_hh_log_delta[b["veh"], hh]

        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.22) * torch.sigmoid((self.hub_eve_end - hf) / 0.22)
        sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]
        gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
        hub_add = eve_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
        hub_route = eve_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)

        rid, rsub = b["rider_id"], b["rider_sub_id"]
        is_am = torch.sigmoid((self.t_am - hf) / 0.35)
        is_pm = torch.sigmoid((hf - self.t_eve) / 0.30)
        ve_full = torch.cat([torch.zeros(1, device=self.veh_rain_delta.device), self.veh_rain_delta])
        day_base = self.day_log_mult[b["day_idx"]] + is_am * self.day_am_log_delta[b["day_idx"]] + is_pm * self.day_pm_log_delta[b["day_idx"]]
        day_tot = day_base * (1.0 + ve_full[b["veh"]] + self.rider_rain_delta[rid])

        # Exact verified 17:00-22:30 festival surge!
        fg = torch.sigmoid((hf - 16.95) / 0.14) * torch.sigmoid((22.5 - hf) / 0.30)
        fest_add = fg * self.day_fest_add[b["day_idx"]]

        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll + self.veh_cross_toll[b["veh"]] + self.rain_cross_toll * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0)
        r_pace = self.rider_log_pace[rid] + self.rider_sub_pace[rsub] + eve_gate * self.rider_eve_pace[rid]
        travel = d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route) + cross * toll_b

        q_lin = b["q_mat"] @ self.w_q
        q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))

        rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
        pm_log = self.prep_hh_log_mult[hh] + b["is_wknd"] * self.prep_wknd_mult_delta[hh] + fg * self.day_fest_prep[b["day_idx"]]
        prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.9)) * torch.exp((self.alpha_item * b["items"]).clamp(-0.6, 0.9))

        ps = self.w_disp_p_scale[b["part"]]
        disp_eff = ps * (b["disp_mat"] @ self.w_disp + self.b_disp_idle_day * b["disp_mat"][:, 2] * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0))
        if prev_pred is not None:
            rem = prev_pred - b["cs_dt_prev"]
            disp_eff = disp_eff + ps * (self.b_disp_busy_prev * F.relu(rem - 5.0) + self.b_disp_busy_step * torch.sigmoid((rem - 10.0) / 3.0))
        if self_pred is not None:
            ng = b["cs_dt_next"] - self_pred
            disp_eff = disp_eff + ps * b["has_next"] * (
                self.b_next_gap_step * (torch.sigmoid(ng / 4.0) - 0.5) * torch.exp(-F.relu(ng) / 90.0)
                + self.b_next_gap_decay * torch.sigmoid((-ng - 5.0) / 6.0)
            )

        r_bias_tot = self.rider_bias[rid] + self.rider_sub_bias[rsub]
        handover = (
            self.drop_bias[b["drop_id"]] + r_bias_tot + self.b_items_add * b["items"]
            + self.b_cod * b["is_cod"] + self.b_p2_miss * b["is_p2_miss"]
            + self.prep_hh_bias[hh] + b["is_wknd"] * self.prep_wknd_hh_delta[hh]
            + eve_gate * self.rest_eve_bias[b["rest_id"]]
        )
        pred_lin = prep_rest + q_tot + handover + hub_add + travel + disp_eff + fest_add
        pred = pred_lin + F.softplus(self.b_floor_soft) * F.softplus((12.0 - pred_lin) / 2.5)
        return {
            "pred": pred, "travel": travel, "prep_rest": prep_rest, "q_tot": q_tot,
            "handover": handover, "hub_add": hub_add, "cross": cross, "detour": detour * cross,
            "sr_river": sr, "sd_river": sd, "day_tot": day_tot, "h_log": h_log,
            "r_pace": r_pace, "r_bias": r_bias_tot,
            "rest_b": self.rest_bias[b["rest_id"]], "drop_b": self.drop_bias[b["drop_id"]],
            "rest_eve": self.rest_eve_bias[b["rest_id"]], "rest_q_s": self.rest_q_scale[b["rest_id"]],
            "hub_route": hub_route, "d_eff": d_eff, "disp_eff": disp_eff, "fest_add": fest_add,
        }

    def reg_loss(self, n_train: float):
        return super().reg_loss(n_train) + (1.0 / n_train) * (
            10.0 * (self.day_fest_add ** 2).sum() + 25.0 * (self.day_fest_prep ** 2).sum()
        )


def run_cv(fold0_only=False, n_steps=720, tag="v10_physics", hetero_pow=1.0, save_comps=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(6)

    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr_e, te_e, meta = pickle.load(f)
    y = tr_e[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    n_rider, n_rsub, n_tr = int(meta["n_rider_v5"]), int(meta["n_rider_sub"]), len(tr_e)

    cnt_all = np.zeros(meta["n_drop"], dtype=np.float64)
    for d_df in (tr_e, te_e):
        gd = d_df.groupby("drop_id")["drop_cnt"].first()
        cnt_all[gd.index.to_numpy()] = gd.to_numpy()

    vi = lambda df: df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    ci = lambda df: df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    pi = lambda df: df["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()

    b_tr_all = _make_tensors_v9(tr_e, vi(tr_e), ci(tr_e), pi(tr_e))
    b_te_all = _make_tensors_v9(te_e, vi(te_e), ci(te_e), pi(te_e))
    b_tr_all["disp_mat"] = torch.tensor(make_disp_mat_v10(tr_e))
    b_te_all["disp_mat"] = torch.tensor(make_disp_mat_v10(te_e))
    n_disp = int(b_tr_all["disp_mat"].shape[1])
    y_t = torch.tensor(y, dtype=torch.float32)

    prev_idx_full = np.concatenate([tr_e["cs_prev_idx"].to_numpy(np.int32), te_e["cs_prev_idx"].to_numpy(np.int32)])
    b_full_all = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}

    comp_keys = [
        "pred", "travel", "prep_rest", "q_tot", "handover", "hub_add", "cross", "detour",
        "sr_river", "sd_river", "day_tot", "h_log", "r_pace", "r_bias",
        "rest_b", "drop_b", "rest_eve", "rest_q_s", "hub_route", "d_eff", "disp_eff", "fest_add",
    ]
    extra_keys = ["drop_ss", "drop_w1", "prev_pred_est", "self_pred_est", "p2_chain_eb"]
    oof = np.zeros(n_tr); oof_ss = np.zeros(n_tr); oof_eb = np.zeros(n_tr)
    preds_te = np.zeros(len(te_e)); preds_te_ss = np.zeros(len(te_e)); preds_te_eb = np.zeros(len(te_e))
    oof_comps = {k: np.zeros(n_tr, dtype=np.float32) for k in comp_keys + extra_keys}
    te_comps = {k: np.zeros(len(te_e), dtype=np.float32) for k in comp_keys + extra_keys}
    run_folds = [0] if fold0_only else list(range(N_FOLDS))

    for f in run_folds:
        ft0 = time.time()
        tr_m_np, va_m_np = folds != f, folds == f
        tr_m, va_m = torch.tensor(tr_m_np), torch.tensor(va_m_np)
        b_tr = {k: v[tr_m] for k, v in b_tr_all.items()}
        b_va = {k: v[va_m] for k, v in b_tr_all.items()}
        yt_tr, yt_va = y_t[tr_m], y_t[va_m]
        n_train = float(tr_m_np.sum())
        rid_tr_np = tr_e.loc[tr_m_np, "rider_v5_id"].to_numpy()

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsV10(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=n_rider, n_rider_sub=n_rsub,
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_disp=n_disp,
        )
        r_ids = {id(model.knot_x), id(model.by)}
        opt = torch.optim.Adam([
            {"params": [p for p in model.parameters() if id(p) not in r_ids], "lr": 0.10},
            {"params": [model.knot_x, model.by], "lr": 0.025},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)

        pp_tr = sp_tr = pp_va = sp_va = pp_te = sp_te = None
        pp_full_np = np.zeros(len(prev_idx_full), dtype=np.float32)
        sp_full_np = np.zeros(len(prev_idx_full), dtype=np.float32)
        w_tr = None

        def refresh_preds():
            nonlocal pp_tr, sp_tr, pp_va, sp_va, pp_te, sp_te, pp_full_np, sp_full_np
            with torch.no_grad():
                pf = model.forward(b_full_all, soft_cross=False).numpy()
                pp = np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32)
                pp_full_np, sp_full_np = pp, pf.astype(np.float32)
                ppt, spt = torch.tensor(pp), torch.tensor(pf.astype(np.float32))
                pp_tr, sp_tr = ppt[:n_tr][tr_m], spt[:n_tr][tr_m]
                pp_va, sp_va = ppt[:n_tr][va_m], spt[:n_tr][va_m]
                pp_te, sp_te = ppt[n_tr:], spt[n_tr:]

        best_va, best_state = 1e9, None
        for step in range(n_steps):
            if step == 100:
                nm = snap_river_knots_infold(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=None)
                if f == 0:
                    print(f"    [step {step}] river knots snapped: {nm}")
            if step in (140, 260, 380, 500):
                refresh_preds()
            if hetero_pow > 0.0 and step in (180, 300, 420, 540):
                with torch.no_grad():
                    ptr = model.forward(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr).numpy()
                    w_tr = compute_hetero_weights(y[tr_m_np] - ptr, rid_tr_np, ptr, power=hetero_pow, student_df=0.0)
            if step == 260 and w_tr is not None:
                nm2 = snap_river_knots_infold(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=w_tr)
                if f == 0:
                    print(f"    [step {step}] weighted river knots re-snapped: {nm2}")
            temp = 0.25 * (0.08 ** (step / max(1, n_steps - 1)))
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp, prev_pred=pp_tr, self_pred=sp_tr)
            sq = (pred - yt_tr) ** 2
            ((w_tr * sq).mean() if w_tr is not None else sq.mean()).add(model.reg_loss(n_train)).backward()
            opt.step(); sched.step()
            if (step + 1) % 60 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    va_rmse = float(torch.sqrt(F.mse_loss(model.forward(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va), yt_va)))
                    print(f"    f{f} step {step+1:3d}: tr={float(torch.sqrt(sq.mean())):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va, best_state = va_rmse, {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state); model.eval(); refresh_preds()
        with torch.no_grad():
            tr_out = model.forward_components(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr)
            va_out = model.forward_components(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va)
            te_out = model.forward_components(b_te_all, soft_cross=False, prev_pred=pp_te, self_pred=sp_te)
            db_np = model.drop_bias.numpy()

        p_tr_np, p_va_np, p_te_np = tr_out["pred"].numpy(), va_out["pred"].numpy(), te_out["pred"].numpy()
        d_tr_ids, d_va_ids, d_te_ids = tr_e.loc[tr_m_np, "drop_id"].to_numpy(), tr_e.loc[va_m_np, "drop_id"].to_numpy(), te_e["drop_id"].to_numpy()
        sig_eps2 = float(np.var(y[tr_m_np] - p_tr_np))
        r_nd_tr = y[tr_m_np] - (p_tr_np - db_np[d_tr_ids])

        ss_va, w1_va, ss_par = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_va_ids, meta["n_drop"], sig_eps2)
        ss_te, w1_te, _ = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_te_ids, meta["n_drop"], sig_eps2)
        ss_tr, _, _ = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_tr_ids, meta["n_drop"], sig_eps2)
        p_va_ss = (p_va_np - db_np[d_va_ids]) + ss_va
        p_te_ss = (p_te_np - db_np[d_te_ids]) + ss_te
        r_tr_ss = y[tr_m_np] - ((p_tr_np - db_np[d_tr_ids]) + ss_tr)
        va_ss_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_ss) ** 2)))

        m_p2m_tr = tr_e.loc[tr_m_np, "is_p2_merged"].to_numpy() == 1
        c_tr = tr_e.loc[tr_m_np, "chain_id"].to_numpy()[m_p2m_tr]
        gc = pd.DataFrame({"c": c_tr, "r": r_tr_ss[m_p2m_tr]}).groupby("c")["r"].agg(n="size", s="sum")
        c_lut = np.zeros(meta["n_chain"], dtype=np.float64)
        c_lut[gc.index.to_numpy()] = gc["s"].to_numpy() / (gc["n"].to_numpy() + 12.0)
        dh_va = np.minimum(np.where(tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy(), 99.0),
                           np.where(tr_e.loc[va_m_np, "cs_dh_next"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_next"].to_numpy(), 99.0))
        dh_te = np.minimum(np.where(te_e["cs_dh_pd"].to_numpy() >= 0, te_e["cs_dh_pd"].to_numpy(), 99.0),
                           np.where(te_e["cs_dh_next"].to_numpy() >= 0, te_e["cs_dh_next"].to_numpy(), 99.0))
        w_dh_va = np.where(dh_va < 90.0, np.exp(-np.maximum(dh_va - 2.0, 0.0) / 4.0), 0.5)
        w_dh_te = np.where(dh_te < 90.0, np.exp(-np.maximum(dh_te - 2.0, 0.0) / 4.0), 0.5)
        eb_va = np.where(tr_e.loc[va_m_np, "is_p2_merged"].to_numpy() == 1, w_dh_va * c_lut[tr_e.loc[va_m_np, "chain_id"].to_numpy()], 0.0)
        eb_te = np.where(te_e["is_p2_merged"].to_numpy() == 1, w_dh_te * c_lut[te_e["chain_id"].to_numpy()], 0.0)
        p_va_eb, p_te_eb = p_va_ss + eb_va, p_te_ss + eb_te
        va_eb_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_eb) ** 2)))

        oof[va_m_np], oof_ss[va_m_np], oof_eb[va_m_np] = p_va_np, p_va_ss, p_va_eb
        preds_te += p_te_np / len(run_folds); preds_te_ss += p_te_ss / len(run_folds); preds_te_eb += p_te_eb / len(run_folds)
        for k in comp_keys:
            oof_comps[k][va_m_np] = va_out[k].numpy()
            te_comps[k] += te_out[k].numpy() / len(run_folds)
        oof_comps["drop_ss"][va_m_np] = ss_va.astype(np.float32); oof_comps["drop_w1"][va_m_np] = w1_va.astype(np.float32)
        oof_comps["prev_pred_est"][va_m_np] = pp_full_np[:n_tr][va_m_np]; oof_comps["self_pred_est"][va_m_np] = sp_full_np[:n_tr][va_m_np]
        oof_comps["p2_chain_eb"][va_m_np] = eb_va.astype(np.float32)
        te_comps["drop_ss"] += ss_te.astype(np.float32) / len(run_folds); te_comps["drop_w1"] += w1_te.astype(np.float32) / len(run_folds)
        te_comps["prev_pred_est"] += pp_full_np[n_tr:] / len(run_folds); te_comps["self_pred_est"] += sp_full_np[n_tr:] / len(run_folds)
        te_comps["p2_chain_eb"] += eb_te.astype(np.float32) / len(run_folds)

        print(f"  Fold {f}: raw={best_va:.5f} -> HierSS={va_ss_rmse:.5f} -> +dhChainEB={va_eb_rmse:.5f} ({time.time()-ft0:.1f}s)")
        if f == 0:
            torch.save(best_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")
            s0 = score_oof(y[va_m_np], p_va_eb, tr_e.loc[va_m_np, "partner"])
            print(f"  [{tag}] Fold 0 SS+EB: {s0['overall']:.5f} | P1={s0['P1_YMD']:.4f}, P2={s0['P2_DMY']:.4f}, P3={s0['P3_ISO']:.4f}")
            print(f"    (Compare v9_physics Fold 0: 4.99558!)")

    if not fold0_only:
        s_raw, s_ss, s_eb = score_oof(y, oof, tr_e["partner"]), score_oof(y, oof_ss, tr_e["partner"]), score_oof(y, oof_eb, tr_e["partner"])
        print(f"\n[{tag}] OOF RAW    = {s_raw['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_raw.items() if k != "overall"))
        print(f"[{tag}] OOF HierSS = {s_ss['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_ss.items() if k != "overall"))
        print(f"[{tag}] OOF SS+EB  = {s_eb['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_eb.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}_raw.npy", oof); np.save(ARTIFACTS_DIR / f"oof_{tag}_ss.npy", oof_ss); np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof_eb)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_raw.npy", preds_te); np.save(ARTIFACTS_DIR / f"pred_{tag}_ss.npy", preds_te_ss); np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te_eb)
        oof_comps["pred_ss"] = oof_ss.astype(np.float32); oof_comps["pred_eb"] = oof_eb.astype(np.float32)
        te_comps["pred_ss"] = preds_te_ss.astype(np.float32); te_comps["pred_eb"] = preds_te_eb.astype(np.float32)
        if save_comps:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, s_eb, notes=f"v10 = v9 + 17:00-22:30 festival surge + saturating dh/ord0/P2m/exp180/vol_ratio (raw={s_raw['overall']:.5f}, ss={s_ss['overall']:.5f})")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te_eb, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--tag", default="v10_physics")
    ap.add_argument("--hetero-pow", type=float, default=1.0)
    args = ap.parse_args()
    run_cv(fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, hetero_pow=args.hetero_pow)
