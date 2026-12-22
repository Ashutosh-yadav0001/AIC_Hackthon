"""v7 Physics Structural Model:
  - entities_v3.pkl (exact P=9, A=0.06 P1 Markov-resolved true riders + safe P2 non-merged riders!)
  - Spline (25-knot smoothing polyline) OR 3-harmonic Fourier river (fixes north/south tip extrapolation!)
  - Multiplicative prep_rest * exp(alpha_item * (items - 2)) (Bomb 1: explains P3 +1.53 vs P1 +0.82 vs Desserts +0.17!)
  - Identifiable veh_rain_elast (motorcycle anchored = 0.0) + tuned day_pm_log_delta L2 (Bomb 3!) + optional partner_rain
  - Optional dispatch/deadhead/idle/dt_next/prev_cross module (Bomb 4: +4.33 min dt_prev swing + +0.25 min/km dh_pd!)
  - Free-mu0 exact closed-form Spike-and-Slab EM post-update on drop_id (Bomb 2: textbook bimodal 0 vs +7.9 min!)
  - Saves rich component dict (oof + test) strictly out-of-fold for Level-2 GBDTs & PyTorch ResNet!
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

from ..config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST, _hub_init_km
from ..utils import log_experiment, save_and_validate_submission, score_oof


def _fourier_init_x(y_np: np.ndarray) -> np.ndarray:
    return (
        0.635 + 0.095 * y_np
        + 1.506 * np.sin((2.0 * math.pi / 15.5) * y_np * 1.019 + 0.012)
        + 0.632 * np.sin((2.0 * math.pi / 15.5) * y_np * 2.867 - 0.042)
    ).astype(np.float32)


def exact_ss_em_free_mu0(r_nd_tr: np.ndarray, d_tr: np.ndarray, d_eval: np.ndarray, n_drop: int, sig_eps2: float):
    """Exact closed-form 2-component Spike-and-Slab EM with FREE mu0 (handles global_bias offset!)."""
    df_d = pd.DataFrame({"d": d_tr, "r": r_nd_tr})
    g = df_d.groupby("d")["r"].agg(n="size", m="mean")
    n_arr = g["n"].to_numpy(np.float64)
    m_arr = g["m"].to_numpy(np.float64)
    idx = g.index.to_numpy()

    # Robust init from quantiles (zero bias assumption!)
    q50 = float(np.median(m_arr))
    pi, mu0, mu1, s0_2, s1_2 = 0.17, q50, q50 + 7.8, 0.35 ** 2, 1.7 ** 2
    for _ in range(60):
        v0 = sig_eps2 / n_arr + s0_2
        v1 = sig_eps2 / n_arr + s1_2
        lp0 = np.log(max(1.0 - pi, 1e-6)) - 0.5 * ((m_arr - mu0) ** 2 / v0 + np.log(v0))
        lp1 = np.log(max(pi, 1e-6)) - 0.5 * ((m_arr - mu1) ** 2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - mx)
        e1 = np.exp(lp1 - mx)
        w1 = e1 / (e0 + e1)
        w0 = 1.0 - w1

        post_v0 = 1.0 / (n_arr / sig_eps2 + 1.0 / s0_2)
        post_m0 = post_v0 * (n_arr * m_arr / sig_eps2 + mu0 / s0_2)
        post_v1 = 1.0 / (n_arr / sig_eps2 + 1.0 / s1_2)
        post_m1 = post_v1 * (n_arr * m_arr / sig_eps2 + mu1 / s1_2)

        pi = float(np.clip(w1.mean(), 0.02, 0.45))
        mu0 = float(np.sum(w0 * post_m0) / max(np.sum(w0), 1e-6))
        mu1 = float(np.sum(w1 * post_m1) / max(np.sum(w1), 1e-6))
        # Ensure component ordering mu1 > mu0
        if mu1 < mu0 + 2.0:
            mu1 = mu0 + 2.0
        s0_2 = float(np.clip(np.sum(w0 * ((post_m0 - mu0) ** 2 + post_v0)) / max(np.sum(w0), 1e-6), 0.04, 2.5))
        s1_2 = float(np.clip(np.sum(w1 * ((post_m1 - mu1) ** 2 + post_v1)) / max(np.sum(w1), 1e-6), 0.25, 16.0))

    eb_delta = w1 * post_m1 + (1.0 - w1) * post_m0
    prior_mean = (1.0 - pi) * mu0 + pi * mu1
    lut_d = np.full(n_drop, prior_mean, dtype=np.float64)
    lut_d[idx] = eb_delta
    lut_w = np.full(n_drop, pi, dtype=np.float64)
    lut_w[idx] = w1
    return lut_d[d_eval], lut_w[d_eval], (pi, mu0, mu1, math.sqrt(s0_2), math.sqrt(s1_2))


def _make_disp_mat(df: pd.DataFrame) -> np.ndarray:
    dt_p = np.clip(df["rs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)
    dt_n = np.clip(df["rs_dt_next"].to_numpy(np.float32), 0.0, 5000.0)
    dh_p = np.clip(df["rs_dh_pd"].to_numpy(np.float32), 0.0, 25.0)
    dh_n = np.clip(df["rs_dh_next"].to_numpy(np.float32), 0.0, 25.0)
    c240 = df["rs_cnt_240"].to_numpy(np.float32)
    is_f = df["rs_is_first_day"].to_numpy(np.float32)
    p_cr = df["rs_prev_cross"].to_numpy(np.float32)
    has_p = (df["rs_dh_pd"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    has_n = (df["rs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32)

    s_long = 1.0 / (1.0 + np.exp(-(dt_p - 140.0) / 50.0))
    feats = [
        has_p * np.exp(-dt_p / 8.0),                          # 0: tight busy overlap (0-15m)
        has_p * np.exp(-dt_p / 25.0),                         # 1: warm recent order
        has_p * np.maximum(0.0, np.log1p(dt_p) - 4.0),        # 2: long idle gap (>55m)
        has_p * (dh_p / 5.0) * s_long,                        # 3: deadhead after long idle
        has_p * (dh_p / 5.0) * (1.0 - s_long),                # 4: deadhead during active shift
        is_f,                                                 # 5: first order of calendar day
        (c240 == 0).astype(np.float32),                       # 6: cold rider (0 orders in 4h)
        np.maximum(0.0, c240 - 4.0) / 2.0,                    # 7: overloaded rider (5+ in 4h)
        has_p * p_cr * s_long,                                # 8: deadhead crossed river after idle
        has_n * (np.clip(np.log1p(dt_n), 0.0, 6.0) - 3.8),    # 9: dt_next censoring observation
        has_n * (dh_n / 5.0),                                 # 10: dh_next
    ]
    return np.column_stack(feats).astype(np.float32)


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx, rcol="true_rider_id"):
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
        "rider_id": torch.tensor(df[rcol].to_numpy(np.int64)),
        "day_idx": torch.tensor(df["day_idx_int"].to_numpy(np.int64)),
        "hour_int": torch.tensor(df["hour_int"].to_numpy(np.int64)),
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
        "rs_dt_prev": torch.tensor(np.clip(df["rs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)),
    }


class NavapurPhysicsV7(nn.Module):
    def __init__(
        self, n_rest, n_drop, n_rider, n_days, n_q, n_disp,
        river="spline", n_knots=25, n_bridges=3, n_hubs=6,
        use_rider_xy=False, use_dispatch=True, use_partner_rain=False,
    ):
        super().__init__()
        self.river = river
        self.n_knots = n_knots
        self.n_bridges = n_bridges
        self.n_hubs = n_hubs
        self.use_rider_xy = use_rider_xy
        self.use_dispatch = use_dispatch
        self.use_partner_rain = use_partner_rain

        # River curve: 25-knot smoothing polyline on [-15, +15] km OR 3-harmonic Fourier
        if river == "spline":
            ky = np.linspace(-15.0, 15.0, n_knots, dtype=np.float32)
            self.register_buffer("ky", torch.tensor(ky))
            self.knot_x = nn.Parameter(torch.tensor(_fourier_init_x(ky)))
            self.dy_k = float(ky[1] - ky[0])
        else:
            self.r_c0 = nn.Parameter(torch.tensor(0.635))
            self.r_c1 = nn.Parameter(torch.tensor(0.095))
            self.r_amp = nn.Parameter(torch.tensor([1.51, 0.01, 0.63]))
            self.r_freq = nn.Parameter(torch.tensor([1.02, 2.00, 2.87]))
            self.r_phase = nn.Parameter(torch.tensor([0.01, 0.00, -0.04]))

        self.by = nn.Parameter(torch.tensor([-8.50, 0.60, 9.35]))
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        self.global_bias = nn.Parameter(torch.tensor(22.0))
        # Multiplicative items inside prep_rest (Bomb 1!) + tiny additive residual!
        self.alpha_item = nn.Parameter(torch.tensor(0.045))
        self.b_items_add = nn.Parameter(torch.tensor(0.0))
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

        if use_rider_xy:
            self.rider_xy_w = nn.Parameter(torch.zeros(n_rider, 2))
            self.rider_xy_p = nn.Parameter(torch.zeros(n_rider, 2))

        self.prep_hour_bias = nn.Parameter(torch.zeros(24))
        self.prep_wknd_hour_delta = nn.Parameter(torch.zeros(24))
        self.prep_hour_log_mult = nn.Parameter(torch.zeros(24))
        self.prep_wknd_mult_delta = nn.Parameter(torch.zeros(24))

        self.hour_log_mult = nn.Parameter(torch.zeros(24))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(24))
        self.veh_hour_log_delta = nn.Parameter(torch.zeros(len(VEH_LIST), 24))

        hx, hy = _hub_init_km()
        self.hub_x = nn.Parameter(hx[:n_hubs].clone())
        self.hub_y = nn.Parameter(hy[:n_hubs].clone())
        self.hub_log_sig = nn.Parameter(torch.full((n_hubs,), math.log(1.4)))
        self.hub_amp_pick = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_drop = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_route = nn.Parameter(torch.zeros(n_hubs))
        self.hub_eve_start = nn.Parameter(torch.tensor(17.85))
        self.hub_eve_end = nn.Parameter(torch.tensor(21.90))

        # Identifiable vehicle × rain elasticity (motorcycle anchored at 0.0!)
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(19.0))
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.30, 4.75, 6.18, 8.38])))
        self.veh_rain_delta = nn.Parameter(torch.zeros(len(VEH_LIST) - 1))  # scooter, ev, bicycle vs moto!
        self.part_rain_delta = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.rider_eve_pace = nn.Parameter(torch.zeros(n_rider))

        # Dispatch / deadhead / idle / dt_next module (Bomb 4!)
        self.w_disp = nn.Parameter(torch.zeros(n_disp))
        self.w_disp_p_scale = nn.Parameter(torch.tensor([1.0, 0.35, 1.0]))  # P1, P2, P3
        self.b_disp_idle_day = nn.Parameter(torch.tensor(0.0))  # idle * exp(day_tot)
        self.b_disp_busy_prev = nn.Parameter(torch.tensor(0.0))  # relu(prev_pred - dt_prev - 5)

    def _river_x(self, y_km):
        if self.river == "spline":
            # Vectorized piecewise-linear smoothing spline on [-15, +15] km!
            u = ((y_km - self.ky[0]) / self.dy_k).clamp(0.0, float(self.n_knots - 1) - 1e-4)
            i0 = u.long()
            t = u - i0.float()
            return (1.0 - t) * self.knot_x[i0] + t * self.knot_x[i0 + 1]
        z = (2.0 * math.pi / 15.5) * y_km[:, None] * self.r_freq[None, :] + self.r_phase[None, :]
        return self.r_c0 + self.r_c1 * y_km + (self.r_amp[None, :] * torch.sin(z)).sum(dim=1)

    def forward_components(self, b, soft_cross: bool = True, temp: float = 0.08, prev_pred: torch.Tensor = None):
        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]

        xr_r = self._river_x(ry)
        xr_d = self._river_x(dy)
        sr = rx - xr_r
        sd = dx - xr_d
        if soft_cross:
            cross = 0.5 * (1.0 - torch.tanh(sr / temp) * torch.tanh(sd / temp))
        else:
            cross = (sr * sd < 0.0).float()

        bx = self._river_x(self.by)
        d_rb = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_bd = torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_via = d_rb + d_bd
        tau_b = 0.20 if soft_cross else 0.03
        w_b = F.softmax(-d_via / tau_b, dim=1)
        best_via = (w_b * d_via).sum(dim=1)
        detour = F.relu(best_via - d_dir)
        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll
        d_eff = d_dir + torch.exp(self.log_detour_scale) * cross * detour

        hi = b["hour_int"]
        hf = b["hour_f"]
        h_log = self.hour_log_mult[hi] + b["is_wknd"] * self.wknd_hour_log_delta[hi] + self.veh_hour_log_delta[b["veh"], hi]

        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.22) * torch.sigmoid((self.hub_eve_end - hf) / 0.22)
        sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]
        gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
        hub_add = eve_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
        hub_route = eve_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)

        is_pm_soft = torch.sigmoid((hf - self.t_eve) / 0.30)
        ve_full = torch.cat([torch.zeros(1, device=self.veh_rain_delta.device), self.veh_rain_delta])
        pr_mult = 1.0 + self.part_rain_delta[b["part"]] if self.use_partner_rain else 1.0
        day_tot = (self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]) * (1.0 + ve_full[b["veh"]]) * pr_mult

        rid = b["rider_id"]
        r_pace = self.rider_log_pace[rid] + eve_gate * self.rider_eve_pace[rid]
        r_bias = self.rider_bias[rid]
        if self.use_rider_xy:
            rxy = torch.stack([rx, ry], dim=1) / 5.0
            r_bias = r_bias + (rxy * self.rider_xy_w[rid]).sum(dim=1)
            r_pace = r_pace + (rxy * self.rider_xy_p[rid]).sum(dim=1)

        travel = d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route) + cross * toll_b

        q_lin = b["q_mat"] @ self.w_q
        q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))

        rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
        pm_log = self.prep_hour_log_mult[hi] + b["is_wknd"] * self.prep_wknd_mult_delta[hi]
        # Multiplicative items inside prep_rest (Bomb 1!)
        item_mult = torch.exp((self.alpha_item * b["items"]).clamp(-0.6, 0.9))
        prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.8)) * item_mult

        if self.use_dispatch:
            ps = self.w_disp_p_scale[b["part"]]
            disp_eff = ps * (b["disp_mat"] @ self.w_disp + self.b_disp_idle_day * b["disp_mat"][:, 2] * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0))
            if prev_pred is not None:
                rem = F.relu(prev_pred - b["rs_dt_prev"] - 5.0)
                disp_eff = disp_eff + ps * self.b_disp_busy_prev * rem
        else:
            disp_eff = torch.zeros_like(travel)

        handover = (
            self.drop_bias[b["drop_id"]]
            + r_bias
            + self.b_items_add * b["items"]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + self.prep_hour_bias[hi] + b["is_wknd"] * self.prep_wknd_hour_delta[hi]
            + eve_gate * self.rest_eve_bias[b["rest_id"]]
        )
        pred = prep_rest + q_tot + handover + hub_add + travel + disp_eff
        return {
            "pred": pred, "travel": travel, "prep_rest": prep_rest, "q_tot": q_tot,
            "handover": handover, "hub_add": hub_add, "cross": cross, "detour": detour * cross,
            "sr_river": sr, "sd_river": sd, "day_tot": day_tot, "h_log": h_log,
            "r_pace": r_pace, "r_bias": r_bias,
            "rest_b": self.rest_bias[b["rest_id"]], "drop_b": self.drop_bias[b["drop_id"]],
            "rest_eve": self.rest_eve_bias[b["rest_id"]], "rest_q_s": self.rest_q_scale[b["rest_id"]],
            "hub_route": hub_route, "d_eff": d_eff, "disp_eff": disp_eff,
        }

    def forward(self, b, soft_cross: bool = True, temp: float = 0.08, prev_pred: torch.Tensor = None):
        return self.forward_components(b, soft_cross=soft_cross, temp=temp, prev_pred=prev_pred)["pred"]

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
            + 10.0 * (self.veh_rain_delta ** 2).sum()
            + 20.0 * (self.part_rain_delta ** 2).sum()
            + 40.0 * (self.veh_hour_log_delta ** 2).sum()
            + 8.0 * (self.hub_amp_pick ** 2).sum()
            + 8.0 * (self.hub_amp_drop ** 2).sum()
            + 8.0 * (self.hub_amp_route ** 2).sum()
            + 15.0 * (self.w_disp ** 2).sum()
            + 30.0 * (self.b_disp_idle_day ** 2 + self.b_disp_busy_prev ** 2)
            + 10.0 * (self.b_items_add ** 2)
        )
        if self.use_rider_xy:
            reg = reg + inv_n * (60.0 * (self.rider_xy_w ** 2).sum() + 180.0 * (self.rider_xy_p ** 2).sum())
        reg = reg + 0.005 * ((self.hour_log_mult - torch.roll(self.hour_log_mult, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)) ** 2).mean()
        reg = reg + 0.005 * ((self.prep_hour_bias - torch.roll(self.prep_hour_bias, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.prep_wknd_hour_delta - torch.roll(self.prep_wknd_hour_delta, 1)) ** 2).mean()
        reg = reg + 0.05 * ((self.prep_hour_log_mult - torch.roll(self.prep_hour_log_mult, 1)) ** 2).mean()
        reg = reg + 0.15 * ((self.prep_wknd_mult_delta - torch.roll(self.prep_wknd_mult_delta, 1)) ** 2).mean()
        if self.river == "spline":
            # Strong 2nd-difference curvature smoothness (keeps north/south tips rock solid!)
            d2 = self.knot_x[2:] - 2.0 * self.knot_x[1:-1] + self.knot_x[:-2]
            reg = reg + 0.04 * (d2 ** 2).sum()
        else:
            reg = reg + 0.005 * (self.r_amp ** 2).sum()
        return reg


def run_cv(
    fold0_only=False, n_steps=460, tag="v7_physics", river="spline",
    use_rider_xy=False, use_dispatch=True, use_partner_rain=False, save_comps=True,
):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    with open(ARTIFACTS_DIR / "entities_v3.pkl", "rb") as f:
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

    # Full-timeline prev_idx array (valid on concat [tr; te]!) for zero-leakage predicted prev_pred!
    prev_idx_full = np.concatenate([tr_e["rs_prev_idx"].to_numpy(np.int32), te_e["rs_prev_idx"].to_numpy(np.int32)])
    b_full_all = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}

    comp_keys = [
        "pred", "travel", "prep_rest", "q_tot", "handover", "hub_add", "cross", "detour",
        "sr_river", "sd_river", "day_tot", "h_log", "r_pace", "r_bias",
        "rest_b", "drop_b", "rest_eve", "rest_q_s", "hub_route", "d_eff", "disp_eff",
    ]
    oof = np.zeros(n_tr, dtype=np.float64)
    oof_ss = np.zeros(n_tr, dtype=np.float64)
    preds_te = np.zeros(len(te_e), dtype=np.float64)
    preds_te_ss = np.zeros(len(te_e), dtype=np.float64)
    oof_comps = {k: np.zeros(n_tr, dtype=np.float32) for k in comp_keys + ["drop_ss", "drop_w1", "prev_pred_est"]}
    te_comps = {k: np.zeros(len(te_e), dtype=np.float32) for k in comp_keys + ["drop_ss", "drop_w1", "prev_pred_est"]}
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
        model = NavapurPhysicsV7(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=n_rider,
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_disp=n_disp,
            river=river, use_rider_xy=use_rider_xy, use_dispatch=use_dispatch, use_partner_rain=use_partner_rain,
        )
        r_params = [model.knot_x, model.by] if river == "spline" else [model.r_c0, model.r_c1, model.r_amp, model.r_phase, model.r_freq, model.by]
        r_ids = {id(p) for p in r_params}
        other_params = [p for p in model.parameters() if id(p) not in r_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.10},
            {"params": r_params, "lr": 0.030},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)

        best_va = 1e9
        best_state = None
        prev_pred_tr = torch.zeros(int(tr_m_np.sum()))
        prev_pred_va = torch.zeros(int(va_m_np.sum()))
        prev_pred_te = torch.zeros(len(te_e))
        prev_pred_full_np = np.zeros(len(prev_idx_full), dtype=np.float32)

        def refresh_prev_preds():
            nonlocal prev_pred_tr, prev_pred_va, prev_pred_te, prev_pred_full_np
            with torch.no_grad():
                pf = model.forward(b_full_all, soft_cross=False, prev_pred=None).numpy()
                pp = np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32)
                prev_pred_full_np = pp
                pp_t = torch.tensor(pp)
                prev_pred_tr = pp_t[:n_tr][tr_m]
                prev_pred_va = pp_t[:n_tr][va_m]
                prev_pred_te = pp_t[n_tr:]

        for step in range(n_steps):
            # Pass 2 refresh: after initial convergence (steps 160 & 300), plug in pure model prev_pred!
            if use_dispatch and step in (160, 300):
                refresh_prev_preds()
            frac = step / max(1, n_steps - 1)
            temp = 0.25 * (0.08 ** frac)
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp, prev_pred=prev_pred_tr if (use_dispatch and step >= 160) else None)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss(n_train)
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 40 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    pp_v = prev_pred_va if (use_dispatch and step >= 160) else None
                    vo = model.forward_components(b_va, soft_cross=False, prev_pred=pp_v)
                    va_rmse = float(torch.sqrt(F.mse_loss(vo["pred"], yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp*1000:4.0f}m): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Reload best state & run exact inference + FREE-mu0 Spike-and-Slab EM post-update on drop_id!
        model.load_state_dict(best_state)
        model.eval()
        if use_dispatch:
            refresh_prev_preds()
        with torch.no_grad():
            tr_out = model.forward_components(b_tr, soft_cross=False, prev_pred=prev_pred_tr if use_dispatch else None)
            va_out = model.forward_components(b_va, soft_cross=False, prev_pred=prev_pred_va if use_dispatch else None)
            te_out = model.forward_components(b_te_all, soft_cross=False, prev_pred=prev_pred_te if use_dispatch else None)
            db_np = model.drop_bias.numpy()

        p_tr_np = tr_out["pred"].numpy()
        p_va_np = va_out["pred"].numpy()
        p_te_np = te_out["pred"].numpy()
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

        oof[va_m_np] = p_va_np
        oof_ss[va_m_np] = p_va_ss
        preds_te += p_te_np / len(run_folds)
        preds_te_ss += p_te_ss / len(run_folds)
        for k in comp_keys:
            oof_comps[k][va_m_np] = va_out[k].numpy()
            te_comps[k] += te_out[k].numpy() / len(run_folds)
        oof_comps["drop_ss"][va_m_np] = ss_va.astype(np.float32)
        oof_comps["drop_w1"][va_m_np] = w1_va.astype(np.float32)
        oof_comps["prev_pred_est"][va_m_np] = prev_pred_full_np[:n_tr][va_m_np]
        te_comps["drop_ss"] += ss_te.astype(np.float32) / len(run_folds)
        te_comps["drop_w1"] += w1_te.astype(np.float32) / len(run_folds)
        te_comps["prev_pred_est"] += prev_pred_full_np[n_tr:] / len(run_folds)

        print(
            f"  Fold {f}: raw={best_va:.4f} -> SS-EM={va_ss_rmse:.4f} "
            f"(pi={ss_par[0]:.3f}, mu0={ss_par[1]:.2f}, mu1={ss_par[2]:.2f}, s0={ss_par[3]:.2f}, s1={ss_par[4]:.2f}) "
            f"({time.time()-ft0:.1f}s)"
        )
        if f == 0:
            torch.save(best_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")
            s0_r = score_oof(y[va_m_np], p_va_np, tr_e.loc[va_m_np, "partner"])
            s0_s = score_oof(y[va_m_np], p_va_ss, tr_e.loc[va_m_np, "partner"])
            print(f"  [{tag}] Fold 0 RAW  : {s0_r['overall']:.4f} | P1={s0_r['P1_YMD']:.4f}, P2={s0_r['P2_DMY']:.4f}, P3={s0_r['P3_ISO']:.4f}")
            print(f"  [{tag}] Fold 0 SS-EM: {s0_s['overall']:.4f} | P1={s0_s['P1_YMD']:.4f}, P2={s0_s['P2_DMY']:.4f}, P3={s0_s['P3_ISO']:.4f}")
            print(
                f"    alpha_item={float(model.alpha_item.detach()):.4f}, b_items_add={float(model.b_items_add.detach()):.3f}, "
                f"detour_sc={float(torch.exp(model.log_detour_scale.detach())):.4f}, "
                f"b_disp_busy={float(model.b_disp_busy_prev.detach()):.4f}, b_disp_idle_day={float(model.b_disp_idle_day.detach()):.4f}, "
                f"disp_p_scale={np.round(model.w_disp_p_scale.detach().numpy(), 3).tolist()}"
            )
            print(f"    veh_rain_delta={np.round(model.veh_rain_delta.detach().numpy(), 3).tolist()}, w_disp={np.round(model.w_disp.detach().numpy(), 3).tolist()}")

    if not fold0_only:
        s_raw = score_oof(y, oof, tr_e["partner"])
        s_ss = score_oof(y, oof_ss, tr_e["partner"])
        print(f"\n[{tag}] OOF RAW  = {s_raw['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_raw.items() if k != "overall"))
        print(f"[{tag}] OOF SS-EM= {s_ss['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in s_ss.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}_raw.npy", oof)
        np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof_ss)
        np.save(ARTIFACTS_DIR / f"pred_{tag}_raw.npy", preds_te)
        np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te_ss)
        oof_comps["pred_ss"] = oof_ss.astype(np.float32)
        te_comps["pred_ss"] = preds_te_ss.astype(np.float32)
        if save_comps:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, s_ss, notes=f"river={river}, xy={use_rider_xy}, disp={use_dispatch}, p_rain={use_partner_rain}, steps={n_steps}, raw={s_raw['overall']:.5f}")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te_ss, 6.0, 200.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=460)
    ap.add_argument("--tag", default="v7_physics")
    ap.add_argument("--river", default="spline", choices=["spline", "fourier"])
    ap.add_argument("--rider-xy", action="store_true")
    ap.add_argument("--no-dispatch", action="store_true")
    ap.add_argument("--partner-rain", action="store_true")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, river=args.river,
        use_rider_xy=args.rider_xy, use_dispatch=not args.no_dispatch, use_partner_rain=args.partner_rain,
    )
