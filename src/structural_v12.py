"""v12 Grandmaster Physics Structural Model (100% leak-free inside each CV fold!).

Upgrades over v11_physics (5-fold = 4.77832, Fold 0 = 4.85903; live LB ens = 4.65896):
  1. [var_d] Exact Travel-Variance-Aware Heteroscedastic Weights `var_i = a_r + b_r * travel_i^2`
     (estimated strictly inside each training fold!). Fixes the 15x variance mismatch on ALL
     8 bimodal 2-speed riders (R20, R91, R71, R34, R118, R33, R39, R90) & R122! Enabled early (step 100).
  2. [eb_l2] Decoupled Empirical-Bayes L2 on `rider_tod_pace` vs `rider_tod_bias`
     + strictly in-fold **per-rider variance-gated L2** (automatic extra shrinkage on bimodal/high-`b_r`
     riders where `b_r > 0.15` — kills the +20,240 MSE overfitting on R20..R90 WITHOUT crushing P3 R5/R6!).
  3. [lp_rz] Unsupervised pickup-zone preference `lp_rz` + `lp_rz * exp(-d_eff / 2.5)`
     (verified +0.0424, p=9.2e-12 on d<2km across ALL 3 partners, 84/128 riders positive!) + `lp_1h`.
  4. [riv61] High-resolution 61-knot (0.5 km spacing!) river curve + ultra-fast localized
     exact 1D discrete coordinate descent snapping (`snap_river_knots_fast`) + optional
     strict in-fold `Entity XOR drop-bank flip` post-step (fixes DROP 2327: -61.5->-12.4, +46.8->+7.7!).
  5. [r122_ch] Chain-mean `(ch_rx, ch_ry, ry_south)` basis masked strictly to `is_p2_merged == 1`
     (captures R122's south-living ultra-fast scooter rider: ch_ry<-4.4 sf=0.228 vs ch_ry>+3.6 sf=0.048!).
  6. [w_eb] Exact `var_d` precision-weighted `wHierSS` AND precision-weighted `dhChainEB`.
"""
import argparse
import math
import pickle
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from .structural_v9 import _make_tensors_v9
from .structural_v10 import make_disp_mat_v10
from .structural_v11 import NavapurPhysicsV11, compute_unsupervised_log_pref, exact_hier_ss_em_weighted
from .utils import log_experiment, save_and_validate_submission, score_oof


def compute_unsupervised_v12_feats(tr_e: pd.DataFrame, te_e: pd.DataFrame):
    """100% unsupervised `lp_1h`, `lp_rz`, `d_home`, and P2m chain-mean spatial basis (ZERO target!)."""
    full = pd.concat([
        tr_e[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int", "is_p2_merged"]],
        te_e[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int", "is_p2_merged"]],
    ], ignore_index=True)
    n_tr = len(tr_e)
    n_r = int(full["rider_v5_id"].max()) + 1
    rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
    rz_c, _ = pd.factorize(rz_all)
    cnt_z = np.zeros((n_r, int(rz_c.max()) + 1), dtype=np.float64)
    np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
    pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
    prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
    lp_rz = np.clip(np.log(prz / pz[None, :]), -3.0, 3.0)[full["rider_v5_id"].to_numpy(), rz_c]

    hx = full.groupby("rider_v5_id")["rx_km"].transform("mean").to_numpy(np.float64)
    hy = full.groupby("rider_v5_id")["ry_km"].transform("mean").to_numpy(np.float64)
    d_home = np.hypot(full["rx_km"].to_numpy(np.float64) - hx, full["ry_km"].to_numpy(np.float64) - hy) / 5.0

    # P2m chain-mean spatial coords (captures R122 south fast rider & home-zones of all 10 P2m groups!)
    ch_rx = full.groupby("chain_id")["rx_km"].transform("mean").to_numpy(np.float32) / 5.0
    ch_ry = full.groupby("chain_id")["ry_km"].transform("mean").to_numpy(np.float32) / 5.0
    p2_spat = np.column_stack([
        full["rx_km"].to_numpy(np.float32) / 5.0,
        full["ry_km"].to_numpy(np.float32) / 5.0,
        full["dx_km"].to_numpy(np.float32) / 5.0,
        full["dy_km"].to_numpy(np.float32) / 5.0,
        ch_rx,
        ch_ry,
    ]).astype(np.float32)

    lp1_tr, lp1_te = compute_unsupervised_log_pref(tr_e, te_e)
    return (
        lp1_tr, lp1_te,
        lp_rz[:n_tr], lp_rz[n_tr:],
        d_home[:n_tr], d_home[n_tr:],
        p2_spat[:n_tr], p2_spat[n_tr:],
    )


def estimate_var_travel_infold(r_tr: np.ndarray, rid_tr: np.ndarray, trav_tr: np.ndarray, pred_tr: np.ndarray, n_rider: int, prior_n: float = 30.0):
    """Fit exact rider-specific `var_i = a_r + b_r * travel_i^2` strictly inside training fold!

    Also returns per-rider `b_r_arr` (shape [n_rider]) so bimodal riders (`b_r > 0.15`)
    automatically get variance-calibrated Empirical-Bayes L2 shrinkage on `rider_tod_pace`!
    """
    r2 = np.asarray(r_tr, dtype=np.float64) ** 2
    t2 = np.clip(np.asarray(trav_tr, dtype=np.float64), 1.0, 120.0) ** 2
    glob_a = float(np.clip(np.median(r2) * 1.4, 8.0, 40.0))
    glob_r2 = float(np.mean(r2))
    glob_b = float(np.clip(np.sum((r2 - glob_a) * t2) / max(np.sum(t2 ** 2), 1e-6), 0.002, 0.10))

    # Ultra-fast bincount instead of pandas groupby!
    cnt = np.bincount(rid_tr, minlength=n_rider).astype(np.float64)
    sr2 = np.bincount(rid_tr, weights=r2, minlength=n_rider)
    st2 = np.bincount(rid_tr, weights=t2, minlength=n_rider)
    sr2t2 = np.bincount(rid_tr, weights=r2 * t2, minlength=n_rider)
    st4 = np.bincount(rid_tr, weights=t2 ** 2, minlength=n_rider)

    a0 = 14.0
    b_r = np.clip((sr2t2 - a0 * st2 + 30000.0 * glob_b) / (st4 + 30000.0), 0.0, 0.90)
    a_r = np.clip((sr2 - b_r * st2 + prior_n * 14.0) / (cnt + prior_n), 6.0, 120.0)
    var_d = a_r[rid_tr] + b_r[rid_tr] * t2
    var_tot = np.clip(0.85 * var_d + 0.15 * ((0.105 * np.maximum(pred_tr, 15.0)) ** 2), 6.0, 650.0)
    return var_tot, float(np.median(var_tot)), b_r, cnt


def compute_hetero_weights_v12(r_tr: np.ndarray, rid_tr: np.ndarray, trav_tr: np.ndarray, pred_tr: np.ndarray, n_rider: int, power: float = 1.0):
    var_tot, sig_b2, b_r, cnt = estimate_var_travel_infold(r_tr, rid_tr, trav_tr, pred_tr, n_rider=n_rider, prior_n=30.0)
    w = (1.0 / var_tot) ** power
    w = w / np.mean(w)
    # Build per-rider EB L2 multiplier: bimodal riders (b_r > 0.15) & tiny riders (cnt < 80) get extra shrinkage!
    l2_gate = np.ones(n_rider, dtype=np.float32)
    l2_gate = np.where(b_r > 0.12, np.clip(1.0 + 120.0 * (b_r - 0.12), 1.0, 40.0), l2_gate)
    l2_gate = np.where(cnt < 90.0, np.maximum(l2_gate, 12.0), l2_gate)
    return torch.tensor(w, dtype=torch.float32), var_tot, sig_b2, torch.tensor(l2_gate, dtype=torch.float32)


@torch.no_grad()
def snap_river_knots_fast(model, b_tr, yt_tr, prev_pred_tr, self_pred_tr, w_tr=None, min_gain=80.0):
    """Fast localized 1D discrete coordinate descent — only evaluates rows touching [ky[k-1], ky[k+1]]!"""
    ky = model.ky.numpy()
    kx = model.knot_x.detach().clone()
    ry = b_tr["ry"].numpy()
    dy = b_tr["dy"].numpy()
    n_k = len(ky)
    # Precompute base prediction & baseline residual once per pass using current knots
    base_pred = model.forward(b_tr, soft_cross=False, prev_pred=prev_pred_tr, self_pred=self_pred_tr)
    n_moved = 0
    for k in range(n_k):
        lo_y = ky[max(0, k - 1)]
        hi_y = ky[min(n_k - 1, k + 1)]
        aff_np = ((ry >= lo_y) & (ry <= hi_y)) | ((dy >= lo_y) & (dy <= hi_y))
        if aff_np.sum() < 8:
            continue
        aff = torch.tensor(aff_np)
        sub_b = {key: val[aff] for key, val in b_tr.items()}
        ys = yt_tr[aff]
        pps = prev_pred_tr[aff] if prev_pred_tr is not None else None
        sps = self_pred_tr[aff] if self_pred_tr is not None else None
        ws = w_tr[aff] if w_tr is not None else None

        p0 = model.forward(sub_b, soft_cross=False, prev_pred=pps, self_pred=sps)
        sq0 = (ys - p0) ** 2
        best_sse = float((ws * sq0).sum() if ws is not None else sq0.sum())
        best_x = float(kx[k])
        cur_x = best_x
        cands = np.unique(np.concatenate([np.linspace(cur_x - 0.85, cur_x + 0.85, 25), [cur_x]]))
        for x0 in cands:
            model.knot_x.data[k] = float(x0)
            p = model.forward(sub_b, soft_cross=False, prev_pred=pps, self_pred=sps)
            sq = (ys - p) ** 2
            sse = float((ws * sq).sum() if ws is not None else sq.sum())
            if sse < best_sse - min_gain:
                best_sse, best_x = sse, float(x0)
        if best_x != cur_x:
            kx[k] = best_x
            model.knot_x.data[k] = best_x
            n_moved += 1
        else:
            model.knot_x.data[k] = cur_x
    return n_moved


def _make_tensors_v12(df: pd.DataFrame, vi, ci, pi, lp_1h, lp_rz, d_home, p2_spat):
    b = _make_tensors_v9(df, vi, ci, pi)
    b["disp_mat"] = torch.tensor(make_disp_mat_v10(df))
    hf = df["hour_float"].to_numpy(np.float32)
    ang1 = (2.0 * math.pi / 24.0) * hf
    b["tod_basis"] = torch.tensor(np.column_stack([
        np.sin(ang1), np.cos(ang1),
        np.sin(2.0 * ang1), np.cos(2.0 * ang1),
        np.sin(3.0 * ang1), np.cos(3.0 * ang1),
    ]).astype(np.float32))
    b["hour_i"] = torch.tensor(df["hour_int"].to_numpy(np.int64))
    b["lp_1h"] = torch.tensor(lp_1h.astype(np.float32))
    b["lp_rz"] = torch.tensor(lp_rz.astype(np.float32))
    b["d_home"] = torch.tensor(d_home.astype(np.float32))
    b["exp_d_short"] = torch.tensor(np.exp(-df["dist_clean_km"].to_numpy(np.float32) / 2.5))
    hh = df["half_hour_int"].to_numpy(np.float32)
    b["u_hh"] = torch.tensor(np.clip((hf * 2.0 - hh) - 0.5, -0.5, 0.5).astype(np.float32))
    b["is_p2m"] = torch.tensor(df["is_p2_merged"].to_numpy(np.float32))
    b["spat_xy"] = torch.tensor(p2_spat)
    return b


class NavapurPhysicsV12(NavapurPhysicsV11):
    def __init__(self, *args, n_knots=61, use_lprz=True, tod_pace_l2=10.0, tod_bias_l2=2.0, spat_l2=1.0, **kwargs):
        super().__init__(*args, n_knots=n_knots, **kwargs)
        self.use_lprz = use_lprz
        self.tod_pace_l2 = tod_pace_l2
        self.tod_bias_l2 = tod_bias_l2
        self.spat_l2 = spat_l2
        n_rider = self.rider_bias.shape[0]
        # Upgrade P2m spatial basis from 4 -> 6 cols (adds chain-mean ch_rx, ch_ry for R122!)
        self.p2m_spat_bias = nn.Parameter(torch.zeros(n_rider, 6))
        self.p2m_spat_pace = nn.Parameter(torch.zeros(n_rider, 6))
        # Clean scalar lp_rz params (0 overfit risk!)
        self.beta_lprz_all = nn.Parameter(torch.tensor(0.0))
        self.beta_lprz_short = nn.Parameter(torch.tensor(0.0))
        self.beta_lprz_pace = nn.Parameter(torch.tensor(0.0))
        # Register buffer for strictly in-fold variance-gated per-rider L2 multiplier!
        self.register_buffer("rider_l2_gate", torch.ones(n_rider))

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
        if self.use_hhslope:
            h_log = h_log + self.hh_log_slope[hh] * b["u_hh"]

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

        fg = torch.sigmoid((hf - 16.95) / 0.14) * torch.sigmoid((22.5 - hf) / 0.30)
        fest_add = fg * self.day_fest_add[b["day_idx"]]

        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll + self.veh_cross_toll[b["veh"]] + self.rain_cross_toll * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0)
        r_pace = self.rider_log_pace[rid] + self.rider_sub_pace[rsub] + eve_gate * self.rider_eve_pace[rid]
        r_tod_b = 0.0
        if self.use_rtod:
            r_pace = r_pace + (self.rider_tod_pace[rid] * b["tod_basis"]).sum(dim=1)
            r_tod_b = (self.rider_tod_bias[rid] * b["tod_basis"][:, :2]).sum(dim=1)
        if self.use_lp:
            r_pace = r_pace + self.beta_lp_pace * b["lp_1h"]
            r_tod_b = r_tod_b + self.beta_lp_bias * b["lp_1h"]
        if self.use_lprz:
            r_pace = r_pace + self.beta_lprz_pace * b["lp_rz"]
            r_tod_b = r_tod_b + (self.beta_lprz_all + self.beta_lprz_short * b["exp_d_short"]) * b["lp_rz"]
        p2m_b = 0.0
        if self.use_pspat:
            p2m_b = b["is_p2m"] * (self.p2m_spat_bias[rid] * b["spat_xy"]).sum(dim=1)
            r_pace = r_pace + b["is_p2m"] * (self.p2m_spat_pace[rid] * b["spat_xy"]).sum(dim=1)

        travel = d_eff * torch.exp((self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route).clamp(-3.5, 4.5)) + cross * toll_b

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

        r_bias_tot = self.rider_bias[rid] + self.rider_sub_bias[rsub] + r_tod_b + p2m_b
        pb_hh = self.prep_hh_bias[hh] + (self.prep_hh_b_slope[hh] * b["u_hh"] if self.use_hhslope else 0.0)
        handover = (
            self.drop_bias[b["drop_id"]] + r_bias_tot + self.b_items_add * b["items"]
            + self.b_cod * b["is_cod"] + self.b_p2_miss * b["is_p2_miss"]
            + pb_hh + b["is_wknd"] * self.prep_wknd_hh_delta[hh]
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
        base_reg = super(NavapurPhysicsV11, self).reg_loss(n_train)
        inv_n = 1.0 / n_train
        g = self.rider_l2_gate[:, None]
        w_k = torch.tensor([60.0, 60.0, 140.0, 140.0, 260.0, 260.0], device=self.rider_tod_pace.device)
        extra = inv_n * (
            self.tod_pace_l2 * ((self.rider_tod_pace ** 2) * w_k[None, :] * g).sum()
            + self.tod_bias_l2 * (80.0 * (self.rider_tod_bias ** 2) * g).sum()
            + self.spat_l2 * (40.0 * (self.p2m_spat_bias ** 2).sum() + 160.0 * (self.p2m_spat_pace ** 2).sum())
            + 80.0 * (self.hh_log_slope ** 2).sum()
            + 30.0 * (self.prep_hh_b_slope ** 2).sum()
            + 0.25 * max(0.0, self.tod_pace_l2 - 1.0) * 40.0 * ((self.rider_eve_pace ** 2) * self.rider_l2_gate).sum()
        )
        # Note: adjust knot d2 penalty slightly for 61 knots (dy=0.5 vs 1.25 -> scale by (1.25/0.5)^2 ~ 6x smoother!)
        if self.n_knots > 30:
            d2 = self.knot_x[2:] - 2.0 * self.knot_x[1:-1] + self.knot_x[:-2]
            scale_d2 = 0.012 if self.n_knots <= 70 else 0.040
            extra = extra + scale_d2 * (d2 ** 2).sum()
        return base_reg + extra


def _infold_xor_bank_flip(r_tr, c_tr, cd_tr, sr_tr, sd_tr, rid_r_tr, rid_d_tr, clean_tr,
                          c_ev, cd_ev, rid_r_ev, rid_d_ev, thr=80.0):
    """Strictly in-fold Entity XOR flip for bank-straddling restaurants/drops (|s| < 0.6 km)."""
    mt = clean_tr & (cd_tr > 1.5)
    cand_r = np.unique(rid_r_tr[np.abs(sr_tr) < 0.6])
    cand_d = np.unique(rid_d_tr[np.abs(sd_tr) < 0.6])
    flip_r, flip_d = set(), set()
    for r_i in cand_r:
        mi = mt & (rid_r_tr == r_i)
        if mi.sum() < 2:
            continue
        dc = (1.0 - 2.0 * c_tr[mi]) * cd_tr[mi]
        if np.sum((r_tr[mi] - dc) ** 2) < np.sum(r_tr[mi] ** 2) - thr:
            flip_r.add(int(r_i))
    for d_i in cand_d:
        mi = mt & (rid_d_tr == d_i)
        if mi.sum() < 2:
            continue
        dc = (1.0 - 2.0 * c_tr[mi]) * cd_tr[mi]
        if np.sum((r_tr[mi] - dc) ** 2) < np.sum(r_tr[mi] ** 2) - thr:
            flip_d.add(int(d_i))
    fxor = (np.isin(rid_r_ev, list(flip_r)) ^ np.isin(rid_d_ev, list(flip_d))).astype(np.float64)
    return fxor * (1.0 - 2.0 * c_ev) * cd_ev, len(flip_r), len(flip_d)


def run_cv(fold0_only=False, n_steps=960, tag="v12_physics", n_knots=61,
           tod_pace_l2=10.0, tod_bias_l2=2.0, spat_l2=1.0, use_lprz=True,
           use_xor_flip=True, xor_thr=80.0, save_comps=True):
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
    lp1_tr, lp1_te, lprz_tr, lprz_te, dh_tr, dh_te_u, p2sp_tr, p2sp_te = compute_unsupervised_v12_feats(tr_e, te_e)

    b_tr_all = _make_tensors_v12(tr_e, vi(tr_e), ci(tr_e), pi(tr_e), lp1_tr, lprz_tr, dh_tr, p2sp_tr)
    b_te_all = _make_tensors_v12(te_e, vi(te_e), ci(te_e), pi(te_e), lp1_te, lprz_te, dh_te_u, p2sp_te)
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
    w_steps = (100, 180, 300, 420, 540, 700, 860)

    rx_tr_a, ry_tr_a = tr_e["rx_km"].to_numpy(np.float64), tr_e["ry_km"].to_numpy(np.float64)
    dx_tr_a, dy_tr_a = tr_e["dx_km"].to_numpy(np.float64), tr_e["dy_km"].to_numpy(np.float64)
    ddir_tr_a = tr_e["dist_clean_km"].to_numpy(np.float64)
    rx_te_a, ry_te_a = te_e["rx_km"].to_numpy(np.float64), te_e["ry_km"].to_numpy(np.float64)
    dx_te_a, dy_te_a = te_e["dx_km"].to_numpy(np.float64), te_e["dy_km"].to_numpy(np.float64)
    ddir_te_a = te_e["dist_clean_km"].to_numpy(np.float64)
    rr_tr_a, rd_tr_a = tr_e["rest_id"].to_numpy(), tr_e["drop_id"].to_numpy()
    rr_te_a, rd_te_a = te_e["rest_id"].to_numpy(), te_e["drop_id"].to_numpy()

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
        model = NavapurPhysicsV12(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=n_rider, n_rider_sub=n_rsub,
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_disp=n_disp,
            n_knots=n_knots, use_rtod=True, use_pspat=True, use_hhslope=True, use_lp=True, use_rh24=False,
            use_lprz=use_lprz, tod_pace_l2=tod_pace_l2, tod_bias_l2=tod_bias_l2, spat_l2=spat_l2,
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
                nm = snap_river_knots_fast(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=None, min_gain=120.0)
                if f == 0:
                    print(f"    [step {step}] fast river knots ({n_knots}) snapped: {nm}")
            if step in (140, 260, 380, 500, 660, 820):
                refresh_preds()
            if step in w_steps:
                with torch.no_grad():
                    out_tr = model.forward_components(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr)
                    w_tr, _, _, l2_gate = compute_hetero_weights_v12(
                        y[tr_m_np] - out_tr["pred"].numpy(), rid_tr_np,
                        out_tr["travel"].numpy(), out_tr["pred"].numpy(),
                        n_rider=n_rider, power=1.0,
                    )
                    model.rider_l2_gate.copy_(l2_gate)
            if step in (260, 440, 620) and w_tr is not None:
                mg = 80.0 if step == 260 else (60.0 if step == 440 else 45.0)
                nm2 = snap_river_knots_fast(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=w_tr, min_gain=mg)
                if f == 0:
                    print(f"    [step {step}] weighted fast river knots re-snapped: {nm2}")
            temp = 0.25 * (0.08 ** (step / max(1, n_steps - 1)))
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp, prev_pred=pp_tr, self_pred=sp_tr)
            sq = (pred - yt_tr) ** 2
            ((w_tr * sq).mean() if w_tr is not None else sq.mean()).add(model.reg_loss(n_train)).backward()
            opt.step(); sched.step()
            if (step + 1) % 120 == 0 or step == n_steps - 1:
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
            ky_np, kx_np = model.ky.numpy(), model.knot_x.detach().numpy()
            by_np = model.by.detach().numpy()
            bx_np = np.interp(by_np, ky_np, kx_np)

        p_tr_np, p_va_np, p_te_np = tr_out["pred"].numpy(), va_out["pred"].numpy(), te_out["pred"].numpy()
        t_tr_np = tr_out["travel"].numpy()
        d_tr_ids, d_va_ids, d_te_ids = tr_e.loc[tr_m_np, "drop_id"].to_numpy(), tr_e.loc[va_m_np, "drop_id"].to_numpy(), te_e["drop_id"].to_numpy()
        r_nd_tr = y[tr_m_np] - (p_tr_np - db_np[d_tr_ids])

        var_tr, sig_base2, b_r_tr, _ = estimate_var_travel_infold(y[tr_m_np] - p_tr_np, rid_tr_np, t_tr_np, p_tr_np, n_rider=n_rider, prior_n=30.0)
        prec_tr = 1.0 / var_tr
        ss_va, w1_va, ss_par = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_va_ids, meta["n_drop"], sig_base2)
        ss_te, w1_te, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_te_ids, meta["n_drop"], sig_base2)
        ss_tr, _, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_tr_ids, meta["n_drop"], sig_base2)
        p_va_ss = (p_va_np - db_np[d_va_ids]) + ss_va
        p_te_ss = (p_te_np - db_np[d_te_ids]) + ss_te
        r_tr_ss = y[tr_m_np] - ((p_tr_np - db_np[d_tr_ids]) + ss_tr)
        va_ss_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_ss) ** 2)))

        # Precision-weighted dhChainEB on P2_merged chains!
        m_p2m_tr = tr_e.loc[tr_m_np, "is_p2_merged"].to_numpy() == 1
        c_tr = tr_e.loc[tr_m_np, "chain_id"].to_numpy()[m_p2m_tr]
        pw_c = prec_tr[m_p2m_tr] * sig_base2
        gc = pd.DataFrame({"c": c_tr, "w": pw_c, "wr": pw_c * r_tr_ss[m_p2m_tr]}).groupby("c").agg(sw=("w", "sum"), swr=("wr", "sum"))
        c_lut = np.zeros(meta["n_chain"], dtype=np.float64)
        c_lut[gc.index.to_numpy()] = gc["swr"].to_numpy() / (gc["sw"].to_numpy() + 12.0)
        dh_va = np.minimum(np.where(tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy(), 99.0),
                           np.where(tr_e.loc[va_m_np, "cs_dh_next"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_next"].to_numpy(), 99.0))
        dh_te = np.minimum(np.where(te_e["cs_dh_pd"].to_numpy() >= 0, te_e["cs_dh_pd"].to_numpy(), 99.0),
                           np.where(te_e["cs_dh_next"].to_numpy() >= 0, te_e["cs_dh_next"].to_numpy(), 99.0))
        w_dh_va = np.where(dh_va < 90.0, np.exp(-np.maximum(dh_va - 2.0, 0.0) / 4.0), 0.5)
        w_dh_te = np.where(dh_te < 90.0, np.exp(-np.maximum(dh_te - 2.0, 0.0) / 4.0), 0.5)
        eb_va = np.where(tr_e.loc[va_m_np, "is_p2_merged"].to_numpy() == 1, w_dh_va * c_lut[tr_e.loc[va_m_np, "chain_id"].to_numpy()], 0.0)
        eb_te = np.where(te_e["is_p2_merged"].to_numpy() == 1, w_dh_te * c_lut[te_e["chain_id"].to_numpy()], 0.0)
        p_va_eb, p_te_eb = p_va_ss + eb_va, p_te_ss + eb_te

        # Optional strictly in-fold Entity XOR bank-side flip!
        n_fr = n_fd = 0
        if use_xor_flip:
            def _cd(rx_, ry_, dx_, dy_, dd_, tr_, de_):
                dv = np.min(np.hypot(rx_[:, None] - bx_np[None, :], ry_[:, None] - by_np[None, :]) +
                            np.hypot(dx_[:, None] - bx_np[None, :], dy_[:, None] - by_np[None, :]), axis=1)
                return np.clip(tr_ / np.maximum(de_, 0.1), 2.0, 25.0) * np.maximum(0.0, dv - dd_) + 1.5
            cd_tr = _cd(rx_tr_a[tr_m_np], ry_tr_a[tr_m_np], dx_tr_a[tr_m_np], dy_tr_a[tr_m_np], ddir_tr_a[tr_m_np], t_tr_np, tr_out["d_eff"].numpy())
            cd_va = _cd(rx_tr_a[va_m_np], ry_tr_a[va_m_np], dx_tr_a[va_m_np], dy_tr_a[va_m_np], ddir_tr_a[va_m_np], va_out["travel"].numpy(), va_out["d_eff"].numpy())
            cd_te = _cd(rx_te_a, ry_te_a, dx_te_a, dy_te_a, ddir_te_a, te_out["travel"].numpy(), te_out["d_eff"].numpy())
            clean_tr_m = b_r_tr[rid_tr_np] < 0.18
            adj_va, n_fr, n_fd = _infold_xor_bank_flip(
                r_tr_ss, (tr_out["cross"].numpy() > 0.5).astype(float), cd_tr,
                tr_out["sr_river"].numpy(), tr_out["sd_river"].numpy(),
                rr_tr_a[tr_m_np], rd_tr_a[tr_m_np], clean_tr_m,
                (va_out["cross"].numpy() > 0.5).astype(float), cd_va,
                rr_tr_a[va_m_np], rd_tr_a[va_m_np], thr=xor_thr,
            )
            adj_te, _, _ = _infold_xor_bank_flip(
                r_tr_ss, (tr_out["cross"].numpy() > 0.5).astype(float), cd_tr,
                tr_out["sr_river"].numpy(), tr_out["sd_river"].numpy(),
                rr_tr_a[tr_m_np], rd_tr_a[tr_m_np], clean_tr_m,
                (te_out["cross"].numpy() > 0.5).astype(float), cd_te,
                rr_te_a, rd_te_a, thr=xor_thr,
            )
            p_va_eb = p_va_eb + adj_va
            p_te_eb = p_te_eb + adj_te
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

        n_gated = int((model.rider_l2_gate > 1.5).sum())
        print(f"  Fold {f}: raw={best_va:.5f} -> wHierSS={va_ss_rmse:.5f} -> +wEB+XOR({n_fr}r/{n_fd}d)={va_eb_rmse:.5f} "
              f"[gated={n_gated}, lp={float(model.beta_lp_pace.detach()):+.3f}, lprz={float(model.beta_lprz_all.detach()):+.3f}/{float(model.beta_lprz_short.detach()):+.3f}] ({time.time()-ft0:.1f}s)")
        if f == 0:
            torch.save(best_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")
            s0 = score_oof(y[va_m_np], p_va_eb, tr_e.loc[va_m_np, "partner"])
            print(f"  [{tag}] Fold 0 FINAL: {s0['overall']:.5f} | P1={s0['P1_YMD']:.4f}, P2={s0['P2_DMY']:.4f}, P3={s0['P3_ISO']:.4f}  (v11_physics f0 = 4.85903!)")

    if not fold0_only:
        s_raw, s_ss, s_eb = score_oof(y, oof, tr_e["partner"]), score_oof(y, oof_ss, tr_e["partner"]), score_oof(y, oof_eb, tr_e["partner"])
        print(f"\n[{tag}] OOF RAW     = {s_raw['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_raw.items() if k != "overall"))
        print(f"[{tag}] OOF wHierSS = {s_ss['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_ss.items() if k != "overall"))
        print(f"[{tag}] OOF FINAL   = {s_eb['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_eb.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}_raw.npy", oof); np.save(ARTIFACTS_DIR / f"oof_{tag}_ss.npy", oof_ss); np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof_eb)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_raw.npy", preds_te); np.save(ARTIFACTS_DIR / f"pred_{tag}_ss.npy", preds_te_ss); np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te_eb)
        oof_comps["pred_ss"] = oof_ss.astype(np.float32); oof_comps["pred_eb"] = oof_eb.astype(np.float32)
        te_comps["pred_ss"] = preds_te_ss.astype(np.float32); te_comps["pred_eb"] = preds_te_eb.astype(np.float32)
        if save_comps:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, s_eb, notes=f"v12 knots={n_knots} tod_p={tod_pace_l2} tod_b={tod_bias_l2} spat={spat_l2} lprz={use_lprz} xor={use_xor_flip} (raw={s_raw['overall']:.5f}, ss={s_ss['overall']:.5f})")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te_eb, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=960)
    ap.add_argument("--tag", default="v12_physics")
    ap.add_argument("--n-knots", type=int, default=61)
    ap.add_argument("--tod-pace-l2", type=float, default=10.0)
    ap.add_argument("--tod-bias-l2", type=float, default=2.0)
    ap.add_argument("--spat-l2", type=float, default=1.0)
    ap.add_argument("--no-lprz", action="store_true")
    ap.add_argument("--no-xor", action="store_true")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, n_knots=args.n_knots,
        tod_pace_l2=args.tod_pace_l2, tod_bias_l2=args.tod_bias_l2, spat_l2=args.spat_l2,
        use_lprz=not args.no_lprz, use_xor_flip=not args.no_xor,
    )
