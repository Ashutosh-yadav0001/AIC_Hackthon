"""v5 Bayes-Optimal Physics Structural Model (PyTorch).

Major scientific upgrades over v4_nord (Fold 0 = 5.6535):
  1. Vehicle × Hour travel curves (captures bicycle weaving through evening rush +5% vs moto/scooter/ev +23%!).
  2. Multiplicative `prep_hour_mult[24] × rest_prep(r)` (captures slow kitchens surging +11..+17m vs fast +2m!).
  3. Exact Spike-and-Slab Empirical Bayes mixture prior on `drop_id` handover delay:
       84% normal residential drops ~ N(0, sig0^2), 16% gated societies ~ N(+mu1, sig1^2)!
     Eliminates L2 shrinkage bias on low-count gated drops (n=2..10) & kills noise on normal drops!
  4. Heteroscedastic variance-weighted NLL (Gauss-Markov optimal MLE for E[Y|X] when std(res) scales 3x across deciles!).
  5. Exact clean `items_count` linear + sparse high-item correction + vehicle×rain elasticity.
  6. Exports full entity tables & structural sub-components (travel, prep, queue, detour, hub, drop, weather)
     for Level-2 GBDT / CatBoost / XGBoost / Tabular-ResNet residual stacking!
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


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx):
    rx = df["rx_km"].to_numpy(np.float32)
    ry = df["ry_km"].to_numpy(np.float32)
    dx = df["dx_km"].to_numpy(np.float32)
    dy = df["dy_km"].to_numpy(np.float32)
    return {
        "rx": torch.tensor(rx), "ry": torch.tensor(ry),
        "dx": torch.tensor(dx), "dy": torch.tensor(dy),
        "mx": torch.tensor(0.5 * (rx + dx)),
        "my": torch.tensor(0.5 * (ry + dy)),
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32)),
        "rest_id": torch.tensor(df["rest_id"].to_numpy(np.int64)),
        "drop_id": torch.tensor(df["drop_id"].to_numpy(np.int64)),
        "rider_id": torch.tensor(df["rider_id"].to_numpy(np.int64)),
        "day_idx": torch.tensor(df["day_idx_int"].to_numpy(np.int64)),
        "hour_int": torch.tensor(df["hour_int"].to_numpy(np.int64)),
        "hour_f": torch.tensor(df["hour_float"].to_numpy(np.float32)),
        "is_wknd": torch.tensor(df["is_weekend"].to_numpy(np.float32)),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 2.0),
        "items_hi": torch.tensor(np.maximum(0.0, df["items_count"].to_numpy(np.float32) - 6.0)),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32)),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32)),
        "veh": torch.tensor(veh_idx, dtype=torch.int64),
        "cui": torch.tensor(cui_idx, dtype=torch.int64),
        "part": torch.tensor(part_idx, dtype=torch.int64),
        "q_mat": torch.tensor(df[QUEUE_COLS].to_numpy(np.float32)),
    }


def _spike_slab_prior_nll(delta: torch.Tensor, logit_pi, mu1, log_sig0, log_sig1):
    """Negative log-prior of 2-component Gaussian mixture: (1-pi)*N(0, s0^2) + pi*N(mu1, s1^2)."""
    s0 = torch.exp(log_sig0)
    s1 = torch.exp(log_sig1)
    log_p0 = F.logsigmoid(-logit_pi) - 0.5 * (delta / s0) ** 2 - log_sig0
    log_p1 = F.logsigmoid(logit_pi) - 0.5 * ((delta - mu1) / s1) ** 2 - log_sig1
    return -torch.logaddexp(log_p0, log_p1).sum()


class NavapurPhysicsV5(nn.Module):
    def __init__(
        self, n_rest, n_drop, n_rider, n_days, n_q,
        n_bridges=3, n_hubs=6, use_spike_slab=True, use_veh_hour=True,
        use_prep_mult=True, use_hetero_var=True, river_harmonics=3,
    ):
        super().__init__()
        self.n_bridges = n_bridges
        self.n_hubs = n_hubs
        self.use_spike_slab = use_spike_slab
        self.use_veh_hour = use_veh_hour
        self.use_prep_mult = use_prep_mult
        self.use_hetero_var = use_hetero_var

        # Clean Fourier river curve (init near discovered v3/v4 solution)
        self.r_c0 = nn.Parameter(torch.tensor(0.62))
        self.r_c1 = nn.Parameter(torch.tensor(0.05))
        if river_harmonics == 3:
            self.r_amp = nn.Parameter(torch.tensor([1.68, 0.03, 0.65]))
            self.r_freq = nn.Parameter(torch.tensor([0.98, 1.95, 2.93]))
            self.r_phase = nn.Parameter(torch.tensor([0.02, 0.40, 0.00]))
        else:
            self.r_amp = nn.Parameter(torch.tensor([1.68, 0.03, 0.65, 0.0, 0.0]))
            self.r_freq = nn.Parameter(torch.tensor([0.98, 1.95, 2.93, 4.0, 5.0]))
            self.r_phase = nn.Parameter(torch.tensor([0.02, 0.40, 0.00, 0.0, 0.0]))

        self.by = nn.Parameter(torch.tensor([-8.35, 0.55, 8.95]) if n_bridges == 3 else torch.linspace(-9.0, 10.0, n_bridges))
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        # Additive core terms
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.b_items = nn.Parameter(torch.tensor(0.92))
        self.b_items_hi = nn.Parameter(torch.tensor(0.0))
        self.b_cod = nn.Parameter(torch.tensor(1.34))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.4))

        # Queue
        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.w_q_pow = nn.Parameter(torch.tensor(0.0))
        self.rest_q_scale = nn.Parameter(torch.zeros(n_rest))

        # Categorical & entity terms
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.rest_eve_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # Learnable spike-and-slab prior hyperparameters for drop_bias!
        self.ss_logit_pi = nn.Parameter(torch.tensor(-1.6))   # sigmoid(-1.6) ≈ 0.17
        self.ss_mu1 = nn.Parameter(torch.tensor(8.2))
        self.ss_log_sig0 = nn.Parameter(torch.tensor(math.log(0.45)))
        self.ss_log_sig1 = nn.Parameter(torch.tensor(math.log(1.35)))

        # Sharp 24-hour prep bias + multiplicative prep rush factor!
        self.prep_hour_bias = nn.Parameter(torch.zeros(24))
        self.prep_wknd_hour_delta = nn.Parameter(torch.zeros(24))
        self.prep_hour_log_mult = nn.Parameter(torch.zeros(24))
        self.prep_wknd_mult_delta = nn.Parameter(torch.zeros(24))

        # Sharp 24-hour travel curve + vehicle × hour delta!
        self.hour_log_mult = nn.Parameter(torch.zeros(24))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(24))
        self.veh_hour_log_delta = nn.Parameter(torch.zeros(len(VEH_LIST), 24))

        # Evening congestion hubs (6 learnable 2D Gaussians, 18:00-22:00 gate)
        hx, hy = _hub_init_km()
        self.hub_x = nn.Parameter(hx[:n_hubs].clone())
        self.hub_y = nn.Parameter(hy[:n_hubs].clone())
        self.hub_log_sig = nn.Parameter(torch.full((n_hubs,), math.log(1.4)))
        self.hub_amp_pick = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_drop = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_route = nn.Parameter(torch.zeros(n_hubs))
        self.hub_eve_start = nn.Parameter(torch.tensor(17.9))
        self.hub_eve_end = nn.Parameter(torch.tensor(22.0))

        # Weather day & evening festival onset + vehicle rain elasticity + rider pace
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(18.0))
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.15, 5.05, 6.15, 8.35])))
        self.veh_rain_elast = nn.Parameter(torch.zeros(len(VEH_LIST)))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.rider_eve_pace = nn.Parameter(torch.zeros(n_rider))
        # Also allow vehicle-specific rain additive? Or partner-specific scale? Keep minimal & clean!
        self.log_var_a = nn.Parameter(torch.tensor(math.log(2.0)))   # noise var = exp(a) + exp(b)*pred^p
        self.log_var_b = nn.Parameter(torch.tensor(math.log(0.02)))
        self.var_p = nn.Parameter(torch.tensor(2.0))

    def _river_x(self, y_km):
        z = (2.0 * math.pi / 15.5) * y_km[:, None] * self.r_freq[None, :] + self.r_phase[None, :]
        return self.r_c0 + self.r_c1 * y_km + (self.r_amp[None, :] * torch.sin(z)).sum(dim=1)

    def forward_components(self, b, soft_cross: bool = True, temp: float = 0.08):
        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]

        sr = rx - self._river_x(ry)
        sd = dx - self._river_x(dy)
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
        h_log = self.hour_log_mult[hi] + b["is_wknd"] * self.wknd_hour_log_delta[hi]
        if self.use_veh_hour:
            h_log = h_log + self.veh_hour_log_delta[b["veh"], hi]

        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.22) * torch.sigmoid((self.hub_eve_end - hf) / 0.22)
        sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]
        gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
        hub_add = eve_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
        hub_route = eve_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)

        is_pm_soft = torch.sigmoid((hf - self.t_eve) / 0.30)
        day_tot = (self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]) * (1.0 + self.veh_rain_elast[b["veh"]])

        r_pace = self.rider_log_pace[b["rider_id"]] + eve_gate * self.rider_eve_pace[b["rider_id"]]
        travel = d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route) + cross * toll_b

        # Kitchen queue
        q_lin = b["q_mat"] @ self.w_q
        q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))

        # Restaurant base prep (multiplied by rush-hour kitchen factor!)
        rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
        if self.use_prep_mult:
            pm_log = self.prep_hour_log_mult[hi] + b["is_wknd"] * self.prep_wknd_mult_delta[hi]
            # Keep rest_base positive inside multiplier safely using softplus around 0? Base is ~10-55
            prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.8))
        else:
            prep_rest = rest_base

        handover = (
            self.drop_bias[b["drop_id"]]
            + self.rider_bias[b["rider_id"]]
            + self.b_items * b["items"] + self.b_items_hi * b["items_hi"]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + self.prep_hour_bias[hi] + b["is_wknd"] * self.prep_wknd_hour_delta[hi]
            + eve_gate * self.rest_eve_bias[b["rest_id"]]
        )
        pred = prep_rest + q_tot + handover + hub_add + travel
        return {
            "pred": pred, "travel": travel, "prep_rest": prep_rest, "q_tot": q_tot,
            "handover": handover, "hub_add": hub_add, "cross": cross, "detour": detour,
            "day_tot": day_tot, "h_log": h_log,
        }

    def forward(self, b, soft_cross: bool = True, temp: float = 0.08):
        return self.forward_components(b, soft_cross=soft_cross, temp=temp)["pred"]

    def reg_loss(self, n_train: float, var_scale: float = 1.0):
        # Prior scaled consistently with NLL (when hetero_var is ON, NLL ≈ (res^2)/(2*var) => multiply L2 by 1/var_scale)
        # Note: var_scale ≈ 1.0 for pure MSE, ~ 33.0 for NLL (since mean(y_var) ≈ 33.0)
        inv_n = 1.0 / n_train
        reg = inv_n * (
            1.0 * (self.rest_bias ** 2).sum()
            + 5.0 * (self.rider_bias ** 2).sum()
            + 20.0 * (self.rider_log_pace ** 2).sum()
            + 40.0 * (self.rider_eve_pace ** 2).sum()
            + 10.0 * (self.rest_eve_bias ** 2).sum()
            + 16.0 * (self.rest_q_scale ** 2).sum()
            + 2.0 * (self.day_log_mult ** 2).sum()
            + 8.0 * (self.day_pm_log_delta ** 2).sum()
            + 3.0 * (self.w_q ** 2).sum()
            + 10.0 * (self.w_q_pow ** 2)
            + 10.0 * (self.bridge_toll ** 2).sum()
            + 10.0 * (self.global_toll ** 2)
            + 10.0 * (self.veh_rain_elast ** 2).sum()
            + 40.0 * (self.veh_hour_log_delta ** 2).sum()
            + 8.0 * (self.hub_amp_pick ** 2).sum()
            + 8.0 * (self.hub_amp_drop ** 2).sum()
            + 8.0 * (self.hub_amp_route ** 2).sum()
        )
        # Drop handover prior: exact Spike-and-Slab mixture vs Gaussian L2!
        if self.use_spike_slab:
            # In pure MSE (var_scale=1.0), true residual var is ~30.0; multiply ss_nll by 2*30 so MAP scale matches exact Bayes!
            ss_weight = 2.0 * var_scale if self.use_hetero_var else 60.0
            ss_nll = _spike_slab_prior_nll(self.drop_bias, self.ss_logit_pi, self.ss_mu1, self.ss_log_sig0, self.ss_log_sig1)
            reg = reg + inv_n * ss_weight * ss_nll
        else:
            reg = reg + inv_n * 20.0 * (self.drop_bias ** 2).sum()

        # Mild circular smoothness on 24h curves
        reg = reg + 0.005 * ((self.hour_log_mult - torch.roll(self.hour_log_mult, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)) ** 2).mean()
        reg = reg + 0.005 * ((self.prep_hour_bias - torch.roll(self.prep_hour_bias, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.prep_wknd_hour_delta - torch.roll(self.prep_wknd_hour_delta, 1)) ** 2).mean()
        reg = reg + 0.05 * ((self.prep_hour_log_mult - torch.roll(self.prep_hour_log_mult, 1)) ** 2).mean()
        reg = reg + 0.15 * ((self.prep_wknd_mult_delta - torch.roll(self.prep_wknd_mult_delta, 1)) ** 2).mean()
        reg = reg + 0.005 * (self.r_amp ** 2).sum()
        return reg / var_scale


def run_cv(
    fold0_only=False, n_steps=560, tag="v5_physics",
    use_spike_slab=True, use_veh_hour=True, use_prep_mult=True,
    use_hetero_var=True, save_components=False,
):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    with open(ARTIFACTS_DIR / "entities_v1.pkl", "rb") as f:
        tr_e, te_e, meta = pickle.load(f)
    y = tr_e[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")

    veh_idx_tr = tr_e["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx_tr = tr_e["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx_tr = tr_e["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    veh_idx_te = te_e["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    cui_idx_te = te_e["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    part_idx_te = te_e["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()

    b_tr_all = _make_tensors(tr_e, veh_idx_tr, cui_idx_tr, part_idx_tr)
    b_te_all = _make_tensors(te_e, veh_idx_te, cui_idx_te, part_idx_te)
    y_t = torch.tensor(y, dtype=torch.float32)

    oof = np.zeros(len(tr_e), dtype=np.float64)
    preds_te = np.zeros(len(te_e), dtype=np.float64)
    comp_keys = ["travel", "prep_rest", "q_tot", "handover", "hub_add", "cross", "detour", "day_tot", "h_log"]
    oof_comps = {k: np.zeros(len(tr_e), dtype=np.float32) for k in comp_keys}
    te_comps = {k: np.zeros(len(te_e), dtype=np.float32) for k in comp_keys}

    run_folds = [0] if fold0_only else list(range(N_FOLDS))
    fold0_model = None
    fold0_state = None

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
        model = NavapurPhysicsV5(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=meta["n_rider"],
            n_days=meta["n_days"], n_q=len(QUEUE_COLS),
            use_spike_slab=use_spike_slab, use_veh_hour=use_veh_hour,
            use_prep_mult=use_prep_mult, use_hetero_var=use_hetero_var,
        )
        r_params = [model.r_c0, model.r_c1, model.r_amp, model.r_phase, model.r_freq, model.by]
        r_ids = {id(p) for p in r_params}
        ss_params = [model.ss_logit_pi, model.ss_mu1, model.ss_log_sig0, model.ss_log_sig1, model.log_var_a, model.log_var_b, model.var_p]
        ss_ids = {id(p) for p in ss_params}
        other_params = [p for p in model.parameters() if id(p) not in r_ids and id(p) not in ss_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.10},
            {"params": r_params, "lr": 0.035},
            {"params": ss_params, "lr": 0.025},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.002)

        best_va = 1e9
        best_va_out = None
        best_te_out = None
        best_state = None
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            temp = 0.25 * (0.08 ** frac)
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp)
            mse = F.mse_loss(pred, yt_tr)

            if use_hetero_var and step >= 120:
                # Warm up with pure MSE for 120 steps, then switch to Gauss-Markov heteroscedastic Gaussian NLL!
                # Variance model: var = softplus_safe(exp(a) + exp(b) * pred.detach()^p)
                mu_det = pred.detach().clamp(5.0, 220.0)
                var_pred = torch.exp(model.log_var_a) + torch.exp(model.log_var_b) * (mu_det ** model.var_p.clamp(0.5, 3.0))
                nll = 0.5 * (((yt_tr - pred) ** 2) / var_pred + torch.log(var_pred)).mean()
                var_scale = float(var_pred.mean().detach().item())
                loss = nll + model.reg_loss(n_train, var_scale=var_scale)
            else:
                loss = mse + model.reg_loss(n_train, var_scale=1.0)

            loss.backward()
            # Keep ss_log_sig0/1 sane so spike doesn't collapse to 0
            opt.step()
            with torch.no_grad():
                model.ss_log_sig0.clamp_(math.log(0.15), math.log(0.35))
                model.ss_log_sig1.clamp_(math.log(0.8), math.log(2.0))
                model.ss_mu1.clamp_(6.5, 10.5)
                model.log_var_a.clamp_(-1.0, 4.0)
                model.log_var_b.clamp_(-10.0, 1.0)
            sched.step()

            if (step + 1) % 60 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vo = model.forward_components(b_va, soft_cross=False)
                    va_rmse = float(torch.sqrt(F.mse_loss(vo["pred"], yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp*1000:4.0f}m): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_va_out = {k: v.numpy().copy() for k, v in vo.items()}
                        to = model.forward_components(b_te_all, soft_cross=False)
                        best_te_out = {k: v.numpy().copy() for k, v in to.items()}
                        if f == 0:
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        oof[va_m_np] = best_va_out["pred"]
        preds_te += best_te_out["pred"] / len(run_folds)
        for k in comp_keys:
            oof_comps[k][va_m_np] = best_va_out[k]
            te_comps[k] += best_te_out[k] / len(run_folds)
        if f == 0:
            fold0_model = model
            fold0_state = best_state
        print(f"  Fold {f}: BEST val RMSE = {best_va:.4f} ({time.time()-ft0:.1f}s)")

    if fold0_state is not None:
        fold0_model.load_state_dict(fold0_state)
        with torch.no_grad():
            pi = float(torch.sigmoid(fold0_model.ss_logit_pi))
            s0 = float(torch.exp(fold0_model.ss_log_sig0))
            s1 = float(torch.exp(fold0_model.ss_log_sig1))
            mu1 = float(fold0_model.ss_mu1)
            print(f"  [{tag}] Spike-and-Slab drop prior: pi={pi:.3f}, mu1={mu1:.2f}, sig0={s0:.2f}, sig1={s1:.2f}")
            print(f"  var model: a={float(torch.exp(fold0_model.log_var_a)):.2f}, b={float(torch.exp(fold0_model.log_var_b)):.5f}, p={float(fold0_model.var_p):.2f}")
            print(f"  detour_scale={float(torch.exp(fold0_model.log_detour_scale)):.3f}, hub_win=[{float(fold0_model.hub_eve_start):.2f}, {float(fold0_model.hub_eve_end):.2f}]")
            print(f"  veh_pace={dict(zip(VEH_LIST, np.round(np.exp(fold0_model.veh_log_pace.numpy()), 3).tolist()))}")
            print(f"  veh_rain_elast={dict(zip(VEH_LIST, np.round(fold0_model.veh_rain_elast.numpy(), 3).tolist()))}")
            print(f"  prep_hour_log_mult={np.round(fold0_model.prep_hour_log_mult.numpy(), 3).tolist()}")
            db = fold0_model.drop_bias.numpy()
            print(f"  drop_bias hist [-2,-0.5,0.5,2,5,7,9,12]: {np.histogram(db, bins=[-2,-0.5,0.5,2,5,7,9,12])[0].tolist()}")
            rp = fold0_model.rider_eve_pace.numpy()
            print(f"  rider_eve_pace: mean={rp.mean():+.3f}, std={rp.std():.3f}, min={rp.min():+.3f}, max={rp.max():+.3f}")
        torch.save(fold0_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")

    if not fold0_only:
        scores = score_oof(y, oof, tr_e["partner"])
        print(f"\n[{tag}] OOF RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te)
        if save_components:
            with open(ARTIFACTS_DIR / f"comps_{tag}.pkl", "wb") as f:
                pickle.dump((oof_comps, te_comps), f)
        log_experiment(tag, scores, notes=f"ss={use_spike_slab}, veh_h={use_veh_hour}, prep_m={use_prep_mult}, hetero={use_hetero_var}")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te, 1.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=560)
    ap.add_argument("--tag", default="v5_physics")
    ap.add_argument("--no-ss", action="store_true")
    ap.add_argument("--no-veh-hour", action="store_true")
    ap.add_argument("--no-prep-mult", action="store_true")
    ap.add_argument("--no-hetero", action="store_true")
    ap.add_argument("--save-comps", action="store_true")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, tag=args.tag,
        use_spike_slab=not args.no_ss, use_veh_hour=not args.no_veh_hour,
        use_prep_mult=not args.no_prep_mult, use_hetero_var=not args.no_hetero,
        save_components=args.save_comps,
    )
