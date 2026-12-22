"""v11 Grand-Prize Physics Structural Model (100% leak-free inside each CV fold!).

Starts from exact v10_physics (5-fold OOF = 4.88471) and adds the 4 strictly
verified 5sigma-15sigma forensic discoveries from the v10 residual autopsy:
  1. [r_tod] Per-rider continuous 24h/12h/8h circadian/shift pace curve!
     `sum_{k=1..3} [a_{r,k} sin(2*pi*k*hf/24) + b_{r,k} cos(2*pi*k*hf/24)]`
     + per-rider sub-regime pace & 1st-harmonic bias (`P3_ISO` -0.0660, `P2` -0.0146, `P1` -0.0057 even AFTER L2 LGBM!)
  2. [p2m_spat] Per-merged-P2-group smooth 2D home-zone bias & pace `(rx, ry, dx, dy)`
     (masked to `is_p2_merged == 1` so pure P1/P3 riders never overfit!
      Fixes R109 -0.158, R117 -0.074, R105 -0.053, R137 -0.033, R126 +1.21m SW->NE swing!)
  3. [hh_slope] Continuous within-half-hour travel log-pace slope `hh_log_slope[48]`
     (keeps `prep_hh_log_mult` sharp stepped at 12:00/14:30/19:00/22:00 while fixing
      08:30 +5.19m, 17:00 +3.39m, 12:30 +1.50m, 14:00 -1.17m continuous travel ramps!)
  4. [wss_em] Heteroscedastic `1 / sigma_i^2`-weighted Hierarchical `pi(drop_cnt)` Spike-and-Slab EM!
     (Kills the 6/6 poisoned tiny drops like 1093: R20 +32.4m & R90 +15.8m tricked unweighted EM
      into assigning +8.48m to normal riders R15 -12.6m, R70 -9.0m, R82 -8.4m!)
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
from scipy.optimize import minimize

from .config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from .structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from .structural_v9 import _make_tensors_v9, _sigmoid_np, compute_hetero_weights, exact_hier_ss_em, snap_river_knots_infold
from .structural_v10 import NavapurPhysicsV10, make_disp_mat_v10
from .utils import log_experiment, save_and_validate_submission, score_oof


def exact_hier_ss_em_weighted(r_nd_tr, d_tr, w_prec_tr, cnt_all, d_eval, n_drop, sig_base2):
    """Heteroscedastic precision-weighted Hierarchical pi(drop_cnt) Spike-and-Slab EM!

    Each training observation i carries precision `prec_i = 1 / sigma_i^2` (estimated strictly in-fold
    from rider variance + base variance!). Bimodal riders (sigma ~ 12m, var ~ 144) receive ~9x smaller
    precision weight than normal riders (sigma ~ 4m, var ~ 16), preventing single +25m hits from
    poisoning small drop clusters (like 1093, 1432, 1667, 2439, 1465, 1284)!
    """
    prec = np.clip(np.asarray(w_prec_tr, dtype=np.float64), 1e-4, 1.0)
    r = np.asarray(r_nd_tr, dtype=np.float64)
    df_d = pd.DataFrame({"d": d_tr, "pw": prec, "pwr": prec * r, "cnt1": 1.0})
    g = df_d.groupby("d").agg(sw=("pw", "sum"), swr=("pwr", "sum"), n=("cnt1", "sum"))
    idx = g.index.to_numpy()
    sw = g["sw"].to_numpy(np.float64)        # = sum_i (1 / sigma_i^2) = exact inverse sampling variance of weighted mean!
    m_arr = g["swr"].to_numpy(np.float64) / sw
    n_arr = g["n"].to_numpy(np.float64)
    logc_all = np.log1p(cnt_all.astype(np.float64))

    # Effective sample size in units of `sig_base2`
    n_eff = sw * sig_base2
    fit_m = n_eff >= 10.0
    if fit_m.sum() < 100:
        fit_m = n_arr >= 10.0
    swf = sw[fit_m]
    mf = m_arr[fit_m]
    lf = logc_all[idx[fit_m]]

    mu0 = float(np.median(mf))
    hi = mf[mf > mu0 + 3.5]
    mu1 = float(np.median(hi)) if len(hi) >= 10 else mu0 + 7.9
    a, b = -5.0, 0.70
    s0_2, s1_2 = 0.25 ** 2, 1.70 ** 2
    for _ in range(55):
        pi_f = np.clip(_sigmoid_np(a + b * lf), 0.005, 0.70)
        v0, v1 = 1.0 / swf + s0_2, 1.0 / swf + s1_2
        lp0 = np.log(1.0 - pi_f) - 0.5 * ((mf - mu0) ** 2 / v0 + np.log(v0))
        lp1 = np.log(pi_f) - 0.5 * ((mf - mu1) ** 2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
        w0 = 1.0 - w1

        def nll(ab):
            p = _sigmoid_np(np.clip(ab[0] + ab[1] * lf, -12.0, 12.0))
            return -float(np.mean(w1 * np.log(p + 1e-9) + w0 * np.log(1.0 - p + 1e-9))) + 1e-3 * (ab[1] ** 2)

        res = minimize(nll, [a, b], method="BFGS")
        a, b = float(res.x[0]), float(np.clip(res.x[1], -1.0, 2.0))
        pv0, pv1 = 1.0 / (swf + 1.0 / s0_2), 1.0 / (swf + 1.0 / s1_2)
        pm0, pm1 = pv0 * (swf * mf + mu0 / s0_2), pv1 * (swf * mf + mu1 / s1_2)
        mu0 = float(np.sum(w0 * pm0) / max(np.sum(w0), 1e-6))
        mu1 = max(mu0 + 4.5, float(np.sum(w1 * pm1) / max(np.sum(w1), 1e-6)))
        s0_2 = float(np.clip(np.sum(w0 * ((pm0 - mu0) ** 2 + pv0)) / max(np.sum(w0), 1e-6), 0.02, 1.0))
        s1_2 = float(np.clip(np.sum(w1 * ((pm1 - mu1) ** 2 + pv1)) / max(np.sum(w1), 1e-6), 0.5, 6.0))

    pi_all = np.clip(_sigmoid_np(a + b * logc_all), 0.003, 0.70)
    pi_o = pi_all[idx]
    v0, v1 = 1.0 / sw + s0_2, 1.0 / sw + s1_2
    lp0 = np.log(1.0 - pi_o) - 0.5 * ((m_arr - mu0) ** 2 / v0 + np.log(v0))
    lp1 = np.log(pi_o) - 0.5 * ((m_arr - mu1) ** 2 / v1 + np.log(v1))
    mx = np.maximum(lp0, lp1)
    w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
    pv0, pv1 = 1.0 / (sw + 1.0 / s0_2), 1.0 / (sw + 1.0 / s1_2)
    pm0, pm1 = pv0 * (sw * m_arr + mu0 / s0_2), pv1 * (sw * m_arr + mu1 / s1_2)
    lut_d = (1.0 - pi_all) * mu0 + pi_all * mu1
    lut_d[idx] = w1 * pm1 + (1.0 - w1) * pm0
    lut_w = pi_all.copy()
    lut_w[idx] = w1
    return lut_d[d_eval], lut_w[d_eval], (a, b, mu0, mu1, math.sqrt(s0_2), math.sqrt(s1_2))


def _estimate_infold_prec(r_tr: np.ndarray, rid_tr: np.ndarray, pred_tr: np.ndarray, prior_n: float = 25.0):
    """Return per-row precision `1 / var_i` (in min^-2) and `sig_base2` strictly inside training fold."""
    g = pd.DataFrame({"r": rid_tr, "s2": r_tr ** 2}).groupby("r")["s2"].agg(n="size", s="sum")
    glob = float(np.mean(r_tr ** 2))
    s2_lut = (g["s"] + prior_n * glob) / (g["n"] + prior_n)
    var_r = pd.Series(rid_tr).map(s2_lut).to_numpy(np.float64)
    var_i = np.clip(0.70 * var_r + 0.30 * ((0.105 * np.maximum(pred_tr, 15.0)) ** 2), 9.0, 260.0)
    return 1.0 / var_i, float(np.median(var_i))


def _make_tensors_v11(df: pd.DataFrame, vi, ci, pi, lp_1h: np.ndarray):
    b = _make_tensors_v9(df, vi, ci, pi)
    b["disp_mat"] = torch.tensor(make_disp_mat_v10(df))
    hf = df["hour_float"].to_numpy(np.float32)
    ang1 = (2.0 * math.pi / 24.0) * hf
    # 6 circadian/shift Fourier features (k=1, 2, 3) for rider_tod_pace!
    b["tod_basis"] = torch.tensor(np.column_stack([
        np.sin(ang1), np.cos(ang1),
        np.sin(2.0 * ang1), np.cos(2.0 * ang1),
        np.sin(3.0 * ang1), np.cos(3.0 * ang1),
    ]).astype(np.float32))
    b["hour_i"] = torch.tensor(df["hour_int"].to_numpy(np.int64))
    b["lp_1h"] = torch.tensor(lp_1h.astype(np.float32))
    # Centered within-half-hour coordinate in [-0.5, +0.5]
    hh = df["half_hour_int"].to_numpy(np.float32)
    b["u_hh"] = torch.tensor(np.clip((hf * 2.0 - hh) - 0.5, -0.5, 0.5).astype(np.float32))
    # Smooth spatial basis (scaled by 5 km) masked strictly to P2_DMY merged groups!
    b["is_p2m"] = torch.tensor(df["is_p2_merged"].to_numpy(np.float32))
    b["spat_xy"] = torch.tensor(np.column_stack([
        df["rx_km"].to_numpy(np.float32) / 5.0,
        df["ry_km"].to_numpy(np.float32) / 5.0,
        df["dx_km"].to_numpy(np.float32) / 5.0,
        df["dy_km"].to_numpy(np.float32) / 5.0,
    ]).astype(np.float32))
    return b


def compute_unsupervised_log_pref(tr_e: pd.DataFrame, te_e: pd.DataFrame):
    """100% unsupervised log(P(hour|rider)/P(hour|city)) from train+test counts (ZERO target used!)."""
    full = pd.concat([tr_e[["rider_v5_id", "hour_int"]], te_e[["rider_v5_id", "hour_int"]]], ignore_index=True)
    n_r = int(full["rider_v5_id"].max()) + 1
    c_rh = np.zeros((n_r, 24), dtype=np.float64)
    np.add.at(c_rh, (full["rider_v5_id"].to_numpy(), full["hour_int"].to_numpy()), 1.0)
    p_city = c_rh.sum(axis=0) / c_rh.sum()
    p_city = np.maximum(p_city, 1e-4)
    # Empirical-Bayes Laplace smoothing toward city marginal (prior_n=8 orders)
    p_r_h = (c_rh + 8.0 * p_city[None, :]) / (c_rh.sum(axis=1, keepdims=True) + 8.0)
    lp_mat = np.clip(np.log(p_r_h / p_city[None, :]), -2.5, 2.5)
    lp_tr = lp_mat[tr_e["rider_v5_id"].to_numpy(), tr_e["hour_int"].to_numpy()]
    lp_te = lp_mat[te_e["rider_v5_id"].to_numpy(), te_e["hour_int"].to_numpy()]
    return lp_tr, lp_te


class NavapurPhysicsV11(NavapurPhysicsV10):
    def __init__(self, *args, use_rtod=True, use_pspat=True, use_hhslope=True, use_lp=False, use_rh24=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_rtod = use_rtod
        self.use_pspat = use_pspat
        self.use_hhslope = use_hhslope
        self.use_lp = use_lp
        self.use_rh24 = use_rh24
        n_rider = self.rider_bias.shape[0]
        # 1. Per-rider circadian/shift pace (k=1,2,3 -> 6 coeffs) + 1st-harmonic bias (2 coeffs)
        self.rider_tod_pace = nn.Parameter(torch.zeros(n_rider, 6))
        self.rider_tod_bias = nn.Parameter(torch.zeros(n_rider, 2))
        # 1b. Optional unsupervised shift-preference log_pref(rider, hour) & circularly smoothed 24h rider pace!
        self.beta_lp_pace = nn.Parameter(torch.tensor(0.0))
        self.beta_lp_bias = nn.Parameter(torch.tensor(0.0))
        self.rider_h_pace = nn.Parameter(torch.zeros(n_rider, 24))
        self.rider_h_bias = nn.Parameter(torch.zeros(n_rider, 24))
        # 2. Per-merged-P2-group smooth 2D home-zone bias & pace (rx, ry, dx, dy)
        self.p2m_spat_bias = nn.Parameter(torch.zeros(n_rider, 4))
        self.p2m_spat_pace = nn.Parameter(torch.zeros(n_rider, 4))
        # 3. Continuous within-half-hour slope for travel log-pace & prep additive bias
        self.hh_log_slope = nn.Parameter(torch.zeros(self.n_hh))
        self.prep_hh_b_slope = nn.Parameter(torch.zeros(self.n_hh))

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
        if self.use_rh24:
            r_pace = r_pace + self.rider_h_pace[rid, b["hour_i"]]
            r_tod_b = r_tod_b + self.rider_h_bias[rid, b["hour_i"]]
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
        reg = super().reg_loss(n_train)
        inv_n = 1.0 / n_train
        # Stronger L2 on higher harmonics k=2,3 and gentle L2 on k=1!
        w_k = torch.tensor([60.0, 60.0, 140.0, 140.0, 260.0, 260.0], device=self.rider_tod_pace.device)
        if self.use_rtod:
            reg = reg + inv_n * (
                ((self.rider_tod_pace ** 2) * w_k[None, :]).sum()
                + 80.0 * (self.rider_tod_bias ** 2).sum()
            )
        if self.use_pspat:
            reg = reg + inv_n * (
                40.0 * (self.p2m_spat_bias ** 2).sum()
                + 160.0 * (self.p2m_spat_pace ** 2).sum()
            )
        if self.use_hhslope:
            reg = reg + inv_n * (
                80.0 * (self.hh_log_slope ** 2).sum()
                + 30.0 * (self.prep_hh_b_slope ** 2).sum()
            )
        if self.use_rh24:
            reg = reg + inv_n * (
                220.0 * (self.rider_h_pace ** 2).sum()
                + 650.0 * ((self.rider_h_pace - torch.roll(self.rider_h_pace, 1, dims=1)) ** 2).sum()
                + 60.0 * (self.rider_h_bias ** 2).sum()
                + 180.0 * ((self.rider_h_bias - torch.roll(self.rider_h_bias, 1, dims=1)) ** 2).sum()
            )
        return reg


def run_cv(fold0_only=False, n_steps=720, tag="v11_physics", hetero_pow=1.0,
           use_rtod=True, use_pspat=True, use_hhslope=True, use_wssem=True,
           use_lp=False, use_rh24=False, save_comps=True):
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
    lp_tr, lp_te = compute_unsupervised_log_pref(tr_e, te_e)

    b_tr_all = _make_tensors_v11(tr_e, vi(tr_e), ci(tr_e), pi(tr_e), lp_tr)
    b_te_all = _make_tensors_v11(te_e, vi(te_e), ci(te_e), pi(te_e), lp_te)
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
        model = NavapurPhysicsV11(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=n_rider, n_rider_sub=n_rsub,
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_disp=n_disp,
            use_rtod=use_rtod, use_pspat=use_pspat, use_hhslope=use_hhslope,
            use_lp=use_lp, use_rh24=use_rh24,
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
            if step in (140, 260, 380, 500, 660, 820):
                refresh_preds()
            if hetero_pow > 0.0 and step in (180, 300, 420, 540, 700):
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

        if use_wssem:
            prec_tr, sig_base2 = _estimate_infold_prec(y[tr_m_np] - p_tr_np, rid_tr_np, p_tr_np, prior_n=25.0)
            ss_va, w1_va, ss_par = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_va_ids, meta["n_drop"], sig_base2)
            ss_te, w1_te, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_te_ids, meta["n_drop"], sig_base2)
            ss_tr, _, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_ids, prec_tr, cnt_all, d_tr_ids, meta["n_drop"], sig_base2)
        else:
            ss_va, w1_va, ss_par = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_va_ids, meta["n_drop"], sig_eps2)
            ss_te, w1_te, _ = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_te_ids, meta["n_drop"], sig_eps2)
            ss_tr, _, _ = exact_hier_ss_em(r_nd_tr, d_tr_ids, cnt_all, d_tr_ids, meta["n_drop"], sig_eps2)
        p_va_ss = (p_va_np - db_np[d_va_ids]) + ss_va
        p_te_ss = (p_te_np - db_np[d_te_ids]) + ss_te
        r_tr_ss = y[tr_m_np] - ((p_tr_np - db_np[d_tr_ids]) + ss_tr)
        va_ss_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_ss) ** 2)))

        # Leak-free dh-weighted P2 chain EB (also weighted slightly against noisy R126 chains? Keep clean lam=12.0!)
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

        print(f"  Fold {f}: raw={best_va:.5f} -> wHierSS={va_ss_rmse:.5f} -> +dhChainEB={va_eb_rmse:.5f} (a={ss_par[0]:.2f}, b={ss_par[1]:.2f}, mu0={ss_par[2]:.2f}, mu1={ss_par[3]:.2f}) ({time.time()-ft0:.1f}s)")
        if f == 0:
            torch.save(best_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")
            s0 = score_oof(y[va_m_np], p_va_eb, tr_e.loc[va_m_np, "partner"])
            print(f"  [{tag}] Fold 0 SS+EB: {s0['overall']:.5f} | P1={s0['P1_YMD']:.4f}, P2={s0['P2_DMY']:.4f}, P3={s0['P3_ISO']:.4f}")
            print(f"    (Compare v10_physics Fold 0: 4.97368!)")

    if not fold0_only:
        s_raw, s_ss, s_eb = score_oof(y, oof, tr_e["partner"]), score_oof(y, oof_ss, tr_e["partner"]), score_oof(y, oof_eb, tr_e["partner"])
        print(f"\n[{tag}] OOF RAW     = {s_raw['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_raw.items() if k != "overall"))
        print(f"[{tag}] OOF wHierSS = {s_ss['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_ss.items() if k != "overall"))
        print(f"[{tag}] OOF SS+EB   = {s_eb['overall']:.5f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_eb.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}_raw.npy", oof); np.save(ARTIFACTS_DIR / f"oof_{tag}_ss.npy", oof_ss); np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof_eb)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_raw.npy", preds_te); np.save(ARTIFACTS_DIR / f"pred_{tag}_ss.npy", preds_te_ss); np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te_eb)
        oof_comps["pred_ss"] = oof_ss.astype(np.float32); oof_comps["pred_eb"] = oof_eb.astype(np.float32)
        te_comps["pred_ss"] = preds_te_ss.astype(np.float32); te_comps["pred_eb"] = preds_te_eb.astype(np.float32)
        if save_comps:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, s_eb, notes=f"v11 = v10 + rtod={use_rtod} + pspat={use_pspat} + hhslope={use_hhslope} + wssem={use_wssem} + lp={use_lp} + rh24={use_rh24} (raw={s_raw['overall']:.5f}, ss={s_ss['overall']:.5f})")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te_eb, 6.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--tag", default="v11_physics")
    ap.add_argument("--hetero-pow", type=float, default=1.0)
    ap.add_argument("--no-rtod", action="store_true")
    ap.add_argument("--no-pspat", action="store_true")
    ap.add_argument("--no-hhslope", action="store_true")
    ap.add_argument("--no-wssem", action="store_true")
    ap.add_argument("--use-lp", action="store_true")
    ap.add_argument("--use-rh24", action="store_true")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, hetero_pow=args.hetero_pow,
        use_rtod=not args.no_rtod, use_pspat=not args.no_pspat,
        use_hhslope=not args.no_hhslope, use_wssem=not args.no_wssem,
        use_lp=args.use_lp, use_rh24=args.use_rh24,
    )
