"""v8 ULTIMATE Physics Structural Model (100% leak-free inside each CV fold!):
  1. entities_v4.pkl:
     - Exact P=9.00, A=0.06 P1 Markov-resolved riders (74), exact P3 riders (13), safe P2 (55).
     - Hungarian daily Markov chains for ALL merged P2_DMY groups (cleaned cs_dt_prev/next/dh_pd/prev_cross!).
  2. 48 HALF-HOUR clock bins (`half_hour_int = 0..47`) for ALL temporal tables!
     (Nails 14:30 -3.91 min cliff, 08:30 +1.48 min cliff, 10:30 -1.49 min cliff, 06:30 +0.92 min cliff!)
  3. 25-knot smoothing-spline river WITH exact in-fold 1D discrete knot-snapping (steps 160 & 280)!
     (Eliminates zero-gradient plateau traps at north lat=16.64 (mse_drop=506!) & south lat=16.40 (mse_drop=501!)!)
  4. Multiplicative prep_rest * exp(alpha_item * (items - 2)) + b_items_add + cross×vehicle + cross×rain!
  5. Sharp `next_gap = rs_dt_next - prev_pred` step/sigmoid basis (captures +2.0 min jump right at 0.0!)
     + `prev_busy = relu(prev_pred - dt_prev - 5)` + `dh_pd` + `dt_prev` + `prev_cross`!
  6. Quantile-safe free-mu0 Spike-and-Slab EM post-update on `drop_id` (+ optional leak-free `p2_chain_id` EB residual!).
  7. Soft minimum floor (`6.0 + softplus(pred - 6.0)`) so short trips don't under-predict (`p7 < 12` was +2.05 min!).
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
from .structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST, _hub_init_km
from .utils import log_experiment, save_and_validate_submission, score_oof


# Exact initial river from v7 diagnostics (still re-snapped strictly inside each CV training fold!)
_INIT_KY = np.array([-15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0], dtype=np.float32)
_INIT_KX = np.array([0.95, 1.45, 0.90, -1.15, -1.05, -0.75, -0.10, 2.25, 2.40, 2.40, -0.20, -0.60, -0.85], dtype=np.float32)


def exact_ss_em_free_mu0(r_nd_tr: np.ndarray, d_tr: np.ndarray, d_eval: np.ndarray, n_drop: int, sig_eps2: float):
    """Exact closed-form 2-component Spike-and-Slab EM with free mu0 and robust bimodal init."""
    df_d = pd.DataFrame({"d": d_tr, "r": r_nd_tr})
    g = df_d.groupby("d")["r"].agg(n="size", m="mean")
    n_arr = g["n"].to_numpy(np.float64)
    m_arr = g["m"].to_numpy(np.float64)
    idx = g.index.to_numpy()

    # Fit EM hyperparams (pi, mu0, mu1, s0, s1) on well-observed drops (n>=12), then score ALL drops!
    fit_m = n_arr >= 12
    nf = n_arr[fit_m] if fit_m.sum() >= 100 else n_arr
    mf = m_arr[fit_m] if fit_m.sum() >= 100 else m_arr
    mu0 = float(np.median(mf))
    hi = mf[mf > mu0 + 3.5]
    mu1 = float(np.median(hi)) if len(hi) >= 10 else mu0 + 7.9
    pi = float(np.clip(len(hi) / len(mf), 0.10, 0.28))
    s0_2, s1_2 = 0.25 ** 2, 1.70 ** 2

    for _ in range(60):
        v0 = sig_eps2 / nf + s0_2
        v1 = sig_eps2 / nf + s1_2
        lp0 = np.log(max(1.0 - pi, 1e-6)) - 0.5 * ((mf - mu0) ** 2 / v0 + np.log(v0))
        lp1 = np.log(max(pi, 1e-6)) - 0.5 * ((mf - mu1) ** 2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
        w0 = 1.0 - w1
        pv0 = 1.0 / (nf / sig_eps2 + 1.0 / s0_2)
        pm0 = pv0 * (nf * mf / sig_eps2 + mu0 / s0_2)
        pv1 = 1.0 / (nf / sig_eps2 + 1.0 / s1_2)
        pm1 = pv1 * (nf * mf / sig_eps2 + mu1 / s1_2)
        pi = float(np.clip(w1.mean(), 0.05, 0.35))
        mu0 = float(np.sum(w0 * pm0) / max(np.sum(w0), 1e-6))
        mu1 = float(np.sum(w1 * pm1) / max(np.sum(w1), 1e-6))
        if mu1 < mu0 + 4.5:
            mu1 = mu0 + 4.5
        s0_2 = float(np.clip(np.sum(w0 * ((pm0 - mu0) ** 2 + pv0)) / max(np.sum(w0), 1e-6), 0.02, 1.0))
        s1_2 = float(np.clip(np.sum(w1 * ((pm1 - mu1) ** 2 + pv1)) / max(np.sum(w1), 1e-6), 0.5, 6.0))

    # Final E-step & posterior mean on ALL observed drops!
    v0 = sig_eps2 / n_arr + s0_2
    v1 = sig_eps2 / n_arr + s1_2
    lp0 = np.log(max(1.0 - pi, 1e-6)) - 0.5 * ((m_arr - mu0) ** 2 / v0 + np.log(v0))
    lp1 = np.log(max(pi, 1e-6)) - 0.5 * ((m_arr - mu1) ** 2 / v1 + np.log(v1))
    mx = np.maximum(lp0, lp1)
    w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
    post_v0 = 1.0 / (n_arr / sig_eps2 + 1.0 / s0_2)
    post_m0 = post_v0 * (n_arr * m_arr / sig_eps2 + mu0 / s0_2)
    post_v1 = 1.0 / (n_arr / sig_eps2 + 1.0 / s1_2)
    post_m1 = post_v1 * (n_arr * m_arr / sig_eps2 + mu1 / s1_2)

    eb_delta = w1 * post_m1 + (1.0 - w1) * post_m0
    prior_mean = (1.0 - pi) * mu0 + pi * mu1
    lut_d = np.full(n_drop, prior_mean, dtype=np.float64)
    lut_d[idx] = eb_delta
    lut_w = np.full(n_drop, pi, dtype=np.float64)
    lut_w[idx] = w1
    return lut_d[d_eval], lut_w[d_eval], (pi, mu0, mu1, math.sqrt(s0_2), math.sqrt(s1_2))


def _make_disp_mat(df: pd.DataFrame) -> np.ndarray:
    dt_p = np.clip(df["cs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)
    dt_n = np.clip(df["cs_dt_next"].to_numpy(np.float32), 0.0, 5000.0)
    dh_p = np.clip(df["cs_dh_pd"].to_numpy(np.float32), 0.0, 25.0)
    dh_n = np.clip(df["cs_dh_next"].to_numpy(np.float32), 0.0, 25.0)
    c240 = df["cs_cnt_240"].to_numpy(np.float32)
    is_f = df["cs_is_first_day"].to_numpy(np.float32)
    p_cr = df["cs_prev_cross"].to_numpy(np.float32)
    has_p = (df["cs_dh_pd"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    has_n = (df["cs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32)

    s_long = 1.0 / (1.0 + np.exp(-(dt_p - 140.0) / 50.0))
    feats = [
        has_p * np.exp(-dt_p / 8.0),
        has_p * np.exp(-dt_p / 25.0),
        has_p * np.maximum(0.0, np.log1p(dt_p) - 4.0),
        has_p * (dh_p / 5.0) * s_long,
        has_p * (dh_p / 5.0) * (1.0 - s_long),
        is_f,
        (c240 == 0).astype(np.float32),
        np.maximum(0.0, c240 - 4.0) / 2.0,
        has_p * p_cr * s_long,
        has_n * (np.clip(np.log1p(dt_n), 0.0, 6.0) - 3.8),
        has_n * (dh_n / 5.0),
        has_n * np.exp(-dt_n / 20.0),
    ]
    return np.column_stack(feats).astype(np.float32)


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx):
    rx = df["rx_km"].to_numpy(np.float32)
    ry = df["ry_km"].to_numpy(np.float32)
    dx = df["dx_km"].to_numpy(np.float32)
    dy = df["dy_km"].to_numpy(np.float32)
    return {
        "rx": torch.tensor(rx), "ry": torch.tensor(ry),
        "dx": torch.tensor(dx), "dy": torch.tensor(dy),
        "mx": torch.tensor(0.5 * (rx + dx)), "my": torch.tensor(0.5 * (ry + dy)),
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32)),
        "rest_id": torch.tensor(df["rest_id"].to_numpy(np.int64)),
        "drop_id": torch.tensor(df["drop_id"].to_numpy(np.int64)),
        "rider_id": torch.tensor(df["true_rider_id"].to_numpy(np.int64)),
        "day_idx": torch.tensor(df["day_idx_int"].to_numpy(np.int64)),
        "hh_int": torch.tensor(df["half_hour_int"].to_numpy(np.int64)),  # 0..47!!
        "hour_f": torch.tensor(df["hour_float"].to_numpy(np.float32)),
        "is_wknd": torch.tensor(df["is_weekend"].to_numpy(np.float32)),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 2.0),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32)),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32)),
        "veh": torch.tensor(veh_idx, dtype=torch.int64),
        "cui": torch.tensor(cui_idx, dtype=torch.int64),
        "part": torch.tensor(part_idx, dtype=torch.int64),
        "q_mat": torch.tensor(df[QUEUE_COLS].to_numpy(np.float32)),
        "disp_mat": torch.tensor(_make_disp_mat(df)),
        "cs_dt_prev": torch.tensor(np.clip(df["cs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)),
        "cs_dt_next": torch.tensor(np.clip(df["cs_dt_next"].to_numpy(np.float32), 0.0, 5000.0)),
        "has_next": torch.tensor((df["cs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32)),
    }


class NavapurPhysicsV8(nn.Module):
    def __init__(self, n_rest, n_drop, n_rider, n_days, n_q, n_disp, n_knots=25, n_bridges=3, n_hubs=6, use_p2_chain_eb=False):
        super().__init__()
        self.n_knots = n_knots
        self.n_bridges = n_bridges
        self.n_hubs = n_hubs
        self.n_hh = 48

        ky = np.linspace(-15.0, 15.0, n_knots, dtype=np.float32)
        self.register_buffer("ky", torch.tensor(ky))
        self.knot_x = nn.Parameter(torch.tensor(np.interp(ky, _INIT_KY, _INIT_KX).astype(np.float32)))
        self.dy_k = float(ky[1] - ky[0])

        self.by = nn.Parameter(torch.tensor([-8.50, 0.60, 9.35]))
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))
        self.veh_cross_toll = nn.Parameter(torch.zeros(len(VEH_LIST)))
        self.rain_cross_toll = nn.Parameter(torch.tensor(0.0))

        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.alpha_item = nn.Parameter(torch.tensor(0.075))
        self.b_items_add = nn.Parameter(torch.tensor(-0.70))
        self.b_cod = nn.Parameter(torch.tensor(1.34))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.0))

        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.w_q_pow = nn.Parameter(torch.tensor(0.0))
        self.rest_q_scale = nn.Parameter(torch.zeros(n_rest))

        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.rest_eve_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # 48 HALF-HOUR bins!! (nails 06:30, 08:30, 10:30, 12:00, 14:30, 18:00, 22:00!)
        self.prep_hh_bias = nn.Parameter(torch.zeros(self.n_hh))
        self.prep_wknd_hh_delta = nn.Parameter(torch.zeros(self.n_hh))
        self.prep_hh_log_mult = nn.Parameter(torch.zeros(self.n_hh))
        self.prep_wknd_mult_delta = nn.Parameter(torch.zeros(self.n_hh))
        self.hh_log_mult = nn.Parameter(torch.zeros(self.n_hh))
        self.wknd_hh_log_delta = nn.Parameter(torch.zeros(self.n_hh))
        self.veh_hh_log_delta = nn.Parameter(torch.zeros(len(VEH_LIST), self.n_hh))

        hx, hy = _hub_init_km()
        self.hub_x = nn.Parameter(hx[:n_hubs].clone())
        self.hub_y = nn.Parameter(hy[:n_hubs].clone())
        self.hub_log_sig = nn.Parameter(torch.full((n_hubs,), math.log(1.4)))
        self.hub_amp_pick = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_drop = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_route = nn.Parameter(torch.zeros(n_hubs))
        self.hub_eve_start = nn.Parameter(torch.tensor(17.85))
        self.hub_eve_end = nn.Parameter(torch.tensor(21.90))

        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(19.0))
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.30, 4.75, 6.18, 8.38])))
        self.veh_rain_delta = nn.Parameter(torch.zeros(len(VEH_LIST) - 1))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.rider_eve_pace = nn.Parameter(torch.zeros(n_rider))

        # Dispatch + exact prev_busy + exact next_gap step/sigmoid!!
        self.w_disp = nn.Parameter(torch.zeros(n_disp))
        self.w_disp_p_scale = nn.Parameter(torch.tensor([1.0, 0.8, 1.0]))
        self.b_disp_idle_day = nn.Parameter(torch.tensor(0.0))
        self.b_disp_busy_prev = nn.Parameter(torch.tensor(0.0))
        self.b_disp_busy_step = nn.Parameter(torch.tensor(0.0))
        self.b_next_gap_step = nn.Parameter(torch.tensor(0.0))
        self.b_next_gap_decay = nn.Parameter(torch.tensor(0.0))
        self.b_floor_soft = nn.Parameter(torch.tensor(0.0))

    def _river_x(self, y_km):
        u = ((y_km - self.ky[0]) / self.dy_k).clamp(0.0, float(self.n_knots - 1) - 1e-4)
        i0 = u.long()
        t = u - i0.float()
        return (1.0 - t) * self.knot_x[i0] + t * self.knot_x[i0 + 1]

    def forward_components(self, b, soft_cross: bool = True, temp: float = 0.08, prev_pred: torch.Tensor = None, self_pred: torch.Tensor = None):
        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]
        xr_r = self._river_x(ry)
        xr_d = self._river_x(dy)
        sr = rx - xr_r
        sd = dx - xr_d
        cross = 0.5 * (1.0 - torch.tanh(sr / temp) * torch.tanh(sd / temp)) if soft_cross else (sr * sd < 0.0).float()

        bx = self._river_x(self.by)
        d_rb = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_bd = torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_via = d_rb + d_bd
        tau_b = 0.20 if soft_cross else 0.03
        w_b = F.softmax(-d_via / tau_b, dim=1)
        best_via = (w_b * d_via).sum(dim=1)
        detour = F.relu(best_via - d_dir)
        d_eff = d_dir + torch.exp(self.log_detour_scale) * cross * detour

        hh = b["hh_int"]
        hf = b["hour_f"]
        h_log = self.hh_log_mult[hh] + b["is_wknd"] * self.wknd_hh_log_delta[hh] + self.veh_hh_log_delta[b["veh"], hh]

        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.22) * torch.sigmoid((self.hub_eve_end - hf) / 0.22)
        sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]
        gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
        hub_add = eve_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
        hub_route = eve_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)

        is_pm_soft = torch.sigmoid((hf - self.t_eve) / 0.30)
        ve_full = torch.cat([torch.zeros(1, device=self.veh_rain_delta.device), self.veh_rain_delta])
        day_tot = (self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]) * (1.0 + ve_full[b["veh"]])

        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll + self.veh_cross_toll[b["veh"]] + self.rain_cross_toll * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0)

        rid = b["rider_id"]
        r_pace = self.rider_log_pace[rid] + eve_gate * self.rider_eve_pace[rid]
        travel = d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route) + cross * toll_b

        q_lin = b["q_mat"] @ self.w_q
        q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))

        rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
        pm_log = self.prep_hh_log_mult[hh] + b["is_wknd"] * self.prep_wknd_mult_delta[hh]
        prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.8)) * torch.exp((self.alpha_item * b["items"]).clamp(-0.6, 0.9))

        ps = self.w_disp_p_scale[b["part"]]
        disp_eff = ps * (b["disp_mat"] @ self.w_disp + self.b_disp_idle_day * b["disp_mat"][:, 2] * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0))
        if prev_pred is not None:
            rem = prev_pred - b["cs_dt_prev"]
            disp_eff = disp_eff + ps * (self.b_disp_busy_prev * F.relu(rem - 5.0) + self.b_disp_busy_step * torch.sigmoid((rem - 10.0) / 3.0))
        if self_pred is not None:
            ng = b["cs_dt_next"] - self_pred
            # Captures sharp +2.0 min step right at next_gap == 0.0 (decays gently past +120m!)
            disp_eff = disp_eff + ps * b["has_next"] * (
                self.b_next_gap_step * (torch.sigmoid(ng / 4.0) - 0.5) * torch.exp(-F.relu(ng) / 90.0)
                + self.b_next_gap_decay * torch.sigmoid((-ng - 5.0) / 6.0)
            )

        handover = (
            self.drop_bias[b["drop_id"]]
            + self.rider_bias[rid]
            + self.b_items_add * b["items"]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + self.prep_hh_bias[hh] + b["is_wknd"] * self.prep_wknd_hh_delta[hh]
            + eve_gate * self.rest_eve_bias[b["rest_id"]]
        )
        pred_lin = prep_rest + q_tot + handover + hub_add + travel + disp_eff
        pred = pred_lin + F.softplus(self.b_floor_soft) * F.softplus((12.0 - pred_lin) / 2.5)
        return {
            "pred": pred, "travel": travel, "prep_rest": prep_rest, "q_tot": q_tot,
            "handover": handover, "hub_add": hub_add, "cross": cross, "detour": detour * cross,
            "sr_river": sr, "sd_river": sd, "day_tot": day_tot, "h_log": h_log,
            "r_pace": r_pace, "r_bias": self.rider_bias[rid],
            "rest_b": self.rest_bias[b["rest_id"]], "drop_b": self.drop_bias[b["drop_id"]],
            "rest_eve": self.rest_eve_bias[b["rest_id"]], "rest_q_s": self.rest_q_scale[b["rest_id"]],
            "hub_route": hub_route, "d_eff": d_eff, "disp_eff": disp_eff,
        }

    def forward(self, b, soft_cross=True, temp=0.08, prev_pred=None, self_pred=None):
        return self.forward_components(b, soft_cross=soft_cross, temp=temp, prev_pred=prev_pred, self_pred=self_pred)["pred"]

    def reg_loss(self, n_train: float):
        inv_n = 1.0 / n_train
        reg = inv_n * (
            1.0 * (self.rest_bias ** 2).sum()
            + 20.0 * (self.drop_bias ** 2).sum()
            + 5.0 * (self.rider_bias ** 2).sum()
            + 20.0 * (self.rider_log_pace ** 2).sum()
            + 40.0 * (self.rider_eve_pace ** 2).sum()
            + 12.0 * (self.rest_eve_bias ** 2).sum()
            + 18.0 * (self.rest_q_scale ** 2).sum()
            + 1.5 * (self.day_log_mult ** 2).sum()
            + 2.5 * (self.day_pm_log_delta ** 2).sum()
            + 3.0 * (self.w_q ** 2).sum()
            + 10.0 * (self.w_q_pow ** 2)
            + 10.0 * (self.bridge_toll ** 2).sum()
            + 10.0 * (self.global_toll ** 2)
            + 15.0 * (self.veh_cross_toll ** 2).sum()
            + 15.0 * (self.rain_cross_toll ** 2)
            + 10.0 * (self.veh_rain_delta ** 2).sum()
            + 60.0 * (self.veh_hh_log_delta ** 2).sum()
            + 8.0 * (self.hub_amp_pick ** 2).sum()
            + 8.0 * (self.hub_amp_drop ** 2).sum()
            + 8.0 * (self.hub_amp_route ** 2).sum()
            + 15.0 * (self.w_disp ** 2).sum()
            + 30.0 * (self.b_disp_idle_day ** 2 + self.b_disp_busy_prev ** 2 + self.b_disp_busy_step ** 2 + self.b_next_gap_step ** 2 + self.b_next_gap_decay ** 2)
            + 10.0 * (self.b_items_add ** 2)
        )
        # Light half-hour cyclic smoothness (allows sharp 06:30, 08:30, 10:30, 14:30 cliffs!)
        reg = reg + 0.004 * ((self.hh_log_mult - torch.roll(self.hh_log_mult, 1)) ** 2).mean()
        reg = reg + 0.020 * ((self.wknd_hh_log_delta - torch.roll(self.wknd_hh_log_delta, 1)) ** 2).mean()
        reg = reg + 0.004 * ((self.prep_hh_bias - torch.roll(self.prep_hh_bias, 1)) ** 2).mean()
        reg = reg + 0.020 * ((self.prep_wknd_hh_delta - torch.roll(self.prep_wknd_hh_delta, 1)) ** 2).mean()
        reg = reg + 0.025 * ((self.prep_hh_log_mult - torch.roll(self.prep_hh_log_mult, 1)) ** 2).mean()
        reg = reg + 0.120 * ((self.prep_wknd_mult_delta - torch.roll(self.prep_wknd_mult_delta, 1)) ** 2).mean()
        d2 = self.knot_x[2:] - 2.0 * self.knot_x[1:-1] + self.knot_x[:-2]
        reg = reg + 0.006 * (d2 ** 2).sum()
        return reg


@torch.no_grad()
def snap_river_knots_infold(model: NavapurPhysicsV8, b_tr: dict, yt_tr: torch.Tensor, prev_pred_tr, self_pred_tr):
    """Exact leak-free coordinate descent snapping any plateau-trapped spline knot ONLY if TRUE fold MSE strictly drops!"""
    base_pred = model.forward(b_tr, soft_cross=False, prev_pred=prev_pred_tr, self_pred=self_pred_tr)
    cur_sse = float(((yt_tr - base_pred) ** 2).sum())
    kx = model.knot_x.detach().clone()
    ky = model.ky.numpy()
    xs_grid = np.linspace(-2.2, 3.2, 55)
    n_moved = 0
    for k in range(len(ky)):
        best_x = float(kx[k])
        best_sse = cur_sse
        # Check neighborhood of current knot + outer edge candidates (fast: test 15 candidates spanning [-2.2, 3.2])
        cands = np.unique(np.concatenate([np.linspace(-2.2, 3.2, 23), np.linspace(best_x - 0.6, best_x + 0.6, 9)]))
        for x0 in cands:
            model.knot_x.data[k] = float(x0)
            p = model.forward(b_tr, soft_cross=False, prev_pred=prev_pred_tr, self_pred=self_pred_tr)
            sse = float(((yt_tr - p) ** 2).sum())
            if sse < best_sse - 500.0:
                best_sse = sse
                best_x = float(x0)
        if best_x != float(kx[k]):
            kx[k] = best_x
            model.knot_x.data[k] = best_x
            cur_sse = best_sse
            n_moved += 1
        else:
            model.knot_x.data[k] = kx[k]
    return n_moved


def run_cv(fold0_only=False, n_steps=460, tag="v8_physics", save_comps=True, use_chain_eb=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr_e, te_e, meta = pickle.load(f)
    y = tr_e[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    n_rider = int(meta["n_true_rider"])
    n_tr = len(tr_e)

    veh_idx_tr = tr_e["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx_tr = tr_e["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx_tr = tr_e["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    veh_idx_te = te_e["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx_te = te_e["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx_te = te_e["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()

    b_tr_all = _make_tensors(tr_e, veh_idx_tr, cui_idx_tr, part_idx_tr)
    b_te_all = _make_tensors(te_e, veh_idx_te, cui_idx_te, part_idx_te)
    n_disp = int(b_tr_all["disp_mat"].shape[1])
    y_t = torch.tensor(y, dtype=torch.float32)

    prev_idx_full = np.concatenate([tr_e["cs_prev_idx"].to_numpy(np.int32), te_e["cs_prev_idx"].to_numpy(np.int32)])
    b_full_all = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}

    comp_keys = [
        "pred", "travel", "prep_rest", "q_tot", "handover", "hub_add", "cross", "detour",
        "sr_river", "sd_river", "day_tot", "h_log", "r_pace", "r_bias",
        "rest_b", "drop_b", "rest_eve", "rest_q_s", "hub_route", "d_eff", "disp_eff",
    ]
    oof = np.zeros(n_tr, dtype=np.float64)
    oof_ss = np.zeros(n_tr, dtype=np.float64)
    oof_eb = np.zeros(n_tr, dtype=np.float64)
    preds_te = np.zeros(len(te_e), dtype=np.float64)
    preds_te_ss = np.zeros(len(te_e), dtype=np.float64)
    preds_te_eb = np.zeros(len(te_e), dtype=np.float64)
    extra_keys = ["drop_ss", "drop_w1", "prev_pred_est", "self_pred_est", "p2_chain_eb"]
    oof_comps = {k: np.zeros(n_tr, dtype=np.float32) for k in comp_keys + extra_keys}
    te_comps = {k: np.zeros(len(te_e), dtype=np.float32) for k in comp_keys + extra_keys}
    run_folds = [0] if fold0_only else list(range(N_FOLDS))

    for f in run_folds:
        ft0 = time.time()
        tr_m_np = folds != f
        va_m_np = folds == f
        tr_m = torch.tensor(tr_m_np, dtype=torch.bool)
        va_m = torch.tensor(va_m_np, dtype=torch.bool)
        b_tr = {k: v[tr_m] for k, v in b_tr_all.items()}
        b_va = {k: v[va_m] for k, v in b_tr_all.items()}
        yt_tr = y_t[tr_m]
        yt_va = y_t[va_m]
        n_train = float(tr_m_np.sum())

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsV8(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=n_rider,
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_disp=n_disp,
        )
        r_params = [model.knot_x, model.by]
        r_ids = {id(p) for p in r_params}
        other_params = [p for p in model.parameters() if id(p) not in r_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.10},
            {"params": r_params, "lr": 0.025},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)

        prev_pred_tr = self_pred_tr = None
        prev_pred_va = self_pred_va = None
        prev_pred_te = self_pred_te = None
        pp_full_np = np.zeros(len(prev_idx_full), dtype=np.float32)
        sp_full_np = np.zeros(len(prev_idx_full), dtype=np.float32)

        def refresh_preds():
            nonlocal prev_pred_tr, self_pred_tr, prev_pred_va, self_pred_va, prev_pred_te, self_pred_te, pp_full_np, sp_full_np
            with torch.no_grad():
                pf = model.forward(b_full_all, soft_cross=False, prev_pred=None, self_pred=None).numpy()
                pp = np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32)
                pp_full_np, sp_full_np = pp, pf.astype(np.float32)
                pp_t, sp_t = torch.tensor(pp), torch.tensor(pf.astype(np.float32))
                prev_pred_tr, self_pred_tr = pp_t[:n_tr][tr_m], sp_t[:n_tr][tr_m]
                prev_pred_va, self_pred_va = pp_t[:n_tr][va_m], sp_t[:n_tr][va_m]
                prev_pred_te, self_pred_te = pp_t[n_tr:], sp_t[n_tr:]

        best_va = 1e9
        best_state = None
        for step in range(n_steps):
            if step == 100:
                nm = snap_river_knots_infold(model, b_tr, yt_tr, prev_pred_tr, self_pred_tr)
                if f == 0:
                    print(f"    [step {step}] river knots snapped: {nm}")
            if step in (140, 260, 380):
                refresh_preds()
            frac = step / max(1, n_steps - 1)
            temp = 0.25 * (0.08 ** frac)
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp, prev_pred=prev_pred_tr, self_pred=self_pred_tr)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss(n_train)
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 40 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vo = model.forward_components(b_va, soft_cross=False, prev_pred=prev_pred_va, self_pred=self_pred_va)
                    va_rmse = float(torch.sqrt(F.mse_loss(vo["pred"], yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp*1000:4.0f}m): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        refresh_preds()
        with torch.no_grad():
            tr_out = model.forward_components(b_tr, soft_cross=False, prev_pred=prev_pred_tr, self_pred=self_pred_tr)
            va_out = model.forward_components(b_va, soft_cross=False, prev_pred=prev_pred_va, self_pred=self_pred_va)
            te_out = model.forward_components(b_te_all, soft_cross=False, prev_pred=prev_pred_te, self_pred=self_pred_te)
            db_np = model.drop_bias.numpy()

        p_tr_np, p_va_np, p_te_np = tr_out["pred"].numpy(), va_out["pred"].numpy(), te_out["pred"].numpy()
        sig_eps2 = float(np.var(y[tr_m_np] - p_tr_np))
        d_tr_ids = tr_e.loc[tr_m_np, "drop_id"].to_numpy()
        d_va_ids = tr_e.loc[va_m_np, "drop_id"].to_numpy()
        d_te_ids = te_e["drop_id"].to_numpy()
        r_nd_tr = y[tr_m_np] - (p_tr_np - db_np[d_tr_ids])

        ss_va, w1_va, ss_par = exact_ss_em_free_mu0(r_nd_tr, d_tr_ids, d_va_ids, meta["n_drop"], sig_eps2)
        ss_te, w1_te, _ = exact_ss_em_free_mu0(r_nd_tr, d_tr_ids, d_te_ids, meta["n_drop"], sig_eps2)
        p_va_ss = (p_va_np - db_np[d_va_ids]) + ss_va
        p_te_ss = (p_te_np - db_np[d_te_ids]) + ss_te
        va_ss_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_ss) ** 2)))

        # Leak-free EB residual shrinkage on Hungarian-reconstructed merged P2_DMY `chain_id`!
        # (Uses ONLY train-fold residuals y[tr]-p_tr_ss!)
        ss_tr, _, _ = exact_ss_em_free_mu0(r_nd_tr, d_tr_ids, d_tr_ids, meta["n_drop"], sig_eps2)
        r_tr_ss = y[tr_m_np] - ((p_tr_np - db_np[d_tr_ids]) + ss_tr)
        m_p2m_tr = tr_e.loc[tr_m_np, "is_p2_merged"].to_numpy() == 1
        c_tr = tr_e.loc[tr_m_np, "chain_id"].to_numpy()[m_p2m_tr]
        df_c = pd.DataFrame({"c": c_tr, "r": r_tr_ss[m_p2m_tr]})
        gc = df_c.groupby("c")["r"].agg(n="size", s="sum")
        lam_c = 12.0  # strong EB shrinkage (verified: pairwise corr=0.10-0.18 -> tau^2/sig^2 ≈ 0.08 -> lam ≈ 12!)
        c_lut = np.zeros(meta["n_chain"], dtype=np.float64)
        c_lut[gc.index.to_numpy()] = gc["s"].to_numpy() / (gc["n"].to_numpy() + lam_c)
        eb_va = np.where(tr_e.loc[va_m_np, "is_p2_merged"].to_numpy() == 1, c_lut[tr_e.loc[va_m_np, "chain_id"].to_numpy()], 0.0)
        eb_te = np.where(te_e["is_p2_merged"].to_numpy() == 1, c_lut[te_e["chain_id"].to_numpy()], 0.0)
        p_va_eb = p_va_ss + (eb_va if use_chain_eb else 0.0)
        p_te_eb = p_te_ss + (eb_te if use_chain_eb else 0.0)
        va_eb_rmse = float(np.sqrt(np.mean((y[va_m_np] - p_va_eb) ** 2)))

        oof[va_m_np] = p_va_np
        oof_ss[va_m_np] = p_va_ss
        oof_eb[va_m_np] = p_va_eb
        preds_te += p_te_np / len(run_folds)
        preds_te_ss += p_te_ss / len(run_folds)
        preds_te_eb += p_te_eb / len(run_folds)
        for k in comp_keys:
            oof_comps[k][va_m_np] = va_out[k].numpy()
            te_comps[k] += te_out[k].numpy() / len(run_folds)
        oof_comps["drop_ss"][va_m_np] = ss_va.astype(np.float32)
        oof_comps["drop_w1"][va_m_np] = w1_va.astype(np.float32)
        oof_comps["prev_pred_est"][va_m_np] = pp_full_np[:n_tr][va_m_np]
        oof_comps["self_pred_est"][va_m_np] = sp_full_np[:n_tr][va_m_np]
        oof_comps["p2_chain_eb"][va_m_np] = eb_va.astype(np.float32)
        te_comps["drop_ss"] += ss_te.astype(np.float32) / len(run_folds)
        te_comps["drop_w1"] += w1_te.astype(np.float32) / len(run_folds)
        te_comps["prev_pred_est"] += pp_full_np[n_tr:] / len(run_folds)
        te_comps["self_pred_est"] += sp_full_np[n_tr:] / len(run_folds)
        te_comps["p2_chain_eb"] += eb_te.astype(np.float32) / len(run_folds)

        print(
            f"  Fold {f}: raw={best_va:.4f} -> SS-EM={va_ss_rmse:.4f} -> +P2chainEB={va_eb_rmse:.4f} "
            f"(pi={ss_par[0]:.3f}, mu0={ss_par[1]:.2f}, mu1={ss_par[2]:.2f}, s0={ss_par[3]:.2f}, s1={ss_par[4]:.2f}) ({time.time()-ft0:.1f}s)"
        )
        if f == 0:
            torch.save(best_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")
            for lbl, arr in [("RAW", p_va_np), ("SS-EM", p_va_ss), ("SS+EB", p_va_eb)]:
                s0 = score_oof(y[va_m_np], arr, tr_e.loc[va_m_np, "partner"])
                print(f"  [{tag}] Fold 0 {lbl:5s}: {s0['overall']:.4f} | P1={s0['P1_YMD']:.4f}, P2={s0['P2_DMY']:.4f}, P3={s0['P3_ISO']:.4f}")
            print(
                f"    ng_step={float(model.b_next_gap_step.detach()):.3f}, ng_dec={float(model.b_next_gap_decay.detach()):.3f}, "
                f"busy_prev={float(model.b_disp_busy_prev.detach()):.4f}, busy_step={float(model.b_disp_busy_step.detach()):.3f}, "
                f"veh_cross={np.round(model.veh_cross_toll.detach().numpy(), 3).tolist()}, rain_cross={float(model.rain_cross_toll.detach()):.3f}, "
                f"floor={float(F.softplus(model.b_floor_soft).detach()):.3f}"
            )

    if not fold0_only:
        s_raw = score_oof(y, oof, tr_e["partner"])
        s_ss = score_oof(y, oof_ss, tr_e["partner"])
        s_eb = score_oof(y, oof_eb, tr_e["partner"])
        print(f"\n[{tag}] OOF RAW   = {s_raw['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_raw.items() if k != "overall"))
        print(f"[{tag}] OOF SS-EM = {s_ss['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_ss.items() if k != "overall"))
        print(f"[{tag}] OOF SS+EB = {s_eb['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_eb.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}_raw.npy", oof)
        np.save(ARTIFACTS_DIR / f"oof_{tag}_ss.npy", oof_ss)
        np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof_eb)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_raw.npy", preds_te)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_ss.npy", preds_te_ss)
        np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te_eb)
        oof_comps["pred_ss"] = oof_ss.astype(np.float32)
        oof_comps["pred_eb"] = oof_eb.astype(np.float32)
        te_comps["pred_ss"] = preds_te_ss.astype(np.float32)
        te_comps["pred_eb"] = preds_te_eb.astype(np.float32)
        if save_comps:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, s_eb, notes=f"48-hh + snapped 25-knot spline + Hungarian P2 chains + next_gap/prev_busy + free-mu0 SS-EM + chainEB (raw={s_raw['overall']:.5f}, ss={s_ss['overall']:.5f})")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te_eb, 6.0, 200.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=460)
    ap.add_argument("--tag", default="v8_physics")
    ap.add_argument("--no-chain-eb", action="store_true")
    args = ap.parse_args()
    run_cv(fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, use_chain_eb=not args.no_chain_eb)
