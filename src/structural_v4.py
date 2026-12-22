"""v4 Complete Physics Structural Model — incorporates ALL 5 autopsy_v3/crack_last_secrets discoveries!

Exact upgrades over v3_fourier (5.9053 5-fold / 5.8795 Fold 0):
  A. Sharp 24-hour ADDITIVE `prep_hour_bias[h]` + sharp `travel_hour_mult[h]` (fixes ±5.4 min short-trip step!)
  B. Evening (18:00-21:59) 2D Spatial Congestion Hotspots (K=6 learnable Gaussian hubs for pickup/drop/route!)
     + regularized `rest_eve_bias` and `drop_eve_bias` (fixes +12.9 min hub swing at (16.53,75.01), (16.50,74.99), (16.565,75.03)!)
  C. Per-restaurant nonlinear causal kitchen queue `rest_q_scale[rest_id] * q_load` + `q_load^1.5` check
     (fixes +13.1 min rest_id=695 queue vs 0.0 min rest_id=487!)
  D. Empirical-Bayes `rider_day_log_pace[rider_id, day_idx]` (captures daily rider shift/speed swaps like rider 40 & 50!)
  E. `vehicle × day_log_mult` sensitivity (captures bicycle -1.27 rain residual!) + non-linear `items_emb[1..10]`
  F. Clean 2-harmonic river + damped edge + extra free bridge check (optional 3/4 bridges).
  G. Also supports saving `oof/pred` residuals for downstream GBDT/CatBoost/XGBoost/MLP stacking!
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
from .utils import log_experiment, save_and_validate_submission, score_oof

VEH_LIST = ["motorcycle", "scooter", "ev", "bicycle"]
CUI_LIST = ["Biryani", "Cafe", "Chinese", "Desserts", "Fast Food", "North Indian", "Pizza", "South Indian"]
PART_LIST = ["P1_YMD", "P2_DMY", "P3_ISO"]
QUEUE_COLS = [
    "pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_30m",
    "pq_same_ts", "pq_exp_q5", "pq_exp_q10", "pq_exp_q20",
    "pq_exp_items_10", "rq_exp_q10", "rq_prev_15m", "rq_prev_10m",
]


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx, n_days=120):
    rx = df["rx_km"].to_numpy(np.float32)
    ry = df["ry_km"].to_numpy(np.float32)
    dx = df["dx_km"].to_numpy(np.float32)
    dy = df["dy_km"].to_numpy(np.float32)
    rider_id = df["rider_id"].to_numpy(np.int64)
    day_idx = df["day_idx_int"].to_numpy(np.int64)
    rd_pair = rider_id * n_days + day_idx
    items_idx = np.clip(df["items_count"].to_numpy(np.int64) - 1, 0, 9)
    return {
        "rx": torch.tensor(rx), "ry": torch.tensor(ry),
        "dx": torch.tensor(dx), "dy": torch.tensor(dy),
        "mx": torch.tensor(0.5 * (rx + dx)),
        "my": torch.tensor(0.5 * (ry + dy)),
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32)),
        "rest_id": torch.tensor(df["rest_id"].to_numpy(np.int64)),
        "drop_id": torch.tensor(df["drop_id"].to_numpy(np.int64)),
        "rider_id": torch.tensor(rider_id),
        "day_idx": torch.tensor(day_idx),
        "rd_pair": torch.tensor(rd_pair),
        "hour_int": torch.tensor(df["hour_int"].to_numpy(np.int64)),
        "hour_f": torch.tensor(df["hour_float"].to_numpy(np.float32)),
        "is_wknd": torch.tensor(df["is_weekend"].to_numpy(np.float32)),
        "items_idx": torch.tensor(items_idx),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 1.0),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32)),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32)),
        "veh": torch.tensor(veh_idx, dtype=torch.int64),
        "cui": torch.tensor(cui_idx, dtype=torch.int64),
        "part": torch.tensor(part_idx, dtype=torch.int64),
        "q_mat": torch.tensor(df[QUEUE_COLS].to_numpy(np.float32)),
    }


def _hub_init_km():
    """Convert discovered hub lat/lon centers into local km coords relative to (16.52, 75.04)."""
    cos_lat = math.cos(math.radians(16.52))
    hubs_ll = [
        (16.530, 75.010),   # Hub 1: Downtown West-Central (+12.9m eve)
        (16.500, 74.992),   # Hub 2: SW Market (+11.5m eve)
        (16.565, 75.030),   # Hub 3: NW Tech/Campus (+6.7m eve)
        (16.530, 75.070),   # Hub 4: East-Central free
        (16.490, 75.070),   # Hub 5: SE free
        (16.570, 75.070),   # Hub 6: NE free
    ]
    xs = [(lo - 75.04) * 111.32 * cos_lat for _, lo in hubs_ll]
    ys = [(la - 16.52) * 111.32 for la, _ in hubs_ll]
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


class NavapurPhysicsV4(nn.Module):
    def __init__(
        self, n_rest, n_drop, n_rider, n_days, n_q,
        n_bridges=3, n_hubs=6, use_prep_hour=True, use_hubs=True,
        use_rest_q=True, use_rider_day=True, use_veh_rain=True,
        use_entity_eve=True, river_harmonics=3, rd_lambda=120.0,
        use_rd_map=None, n_rd=1,
    ):
        super().__init__()
        self.n_bridges = n_bridges
        self.n_hubs = n_hubs
        self.use_prep_hour = use_prep_hour
        self.use_hubs = use_hubs
        self.use_rest_q = use_rest_q
        self.use_rider_day = use_rider_day
        self.use_veh_rain = use_veh_rain
        self.use_entity_eve = use_entity_eve
        self.rd_lambda = rd_lambda
        self.river_harmonics = river_harmonics

        # Clean Fourier river curve (init near discovered v3_fourier solution!)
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

        # Bridges along river
        by_init = torch.tensor([-8.35, 0.55, 8.95]) if n_bridges == 3 else torch.linspace(-9.0, 10.0, n_bridges)
        self.by = nn.Parameter(by_init)
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        # Global & linear additive terms
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.b_items = nn.Parameter(torch.tensor(0.91))
        self.items_delta = nn.Parameter(torch.zeros(10))  # tiny nonlinear correction for items=1..10
        self.b_cod = nn.Parameter(torch.tensor(1.35))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.5))

        # Multi-scale queue + per-restaurant queue sensitivity!
        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.w_q_pow = nn.Parameter(torch.tensor(0.0))  # nonlinear q^1.5/q^2 term
        self.rest_q_scale = nn.Parameter(torch.zeros(n_rest))  # multiplier in exp() on restaurant queue!

        # Categorical & entity biases
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # Sharp 24-hour additive prep bias (weekday + weekend!) & multiplicative travel hour
        self.prep_hour_bias = nn.Parameter(torch.zeros(24))
        self.prep_wknd_hour_delta = nn.Parameter(torch.zeros(24))
        self.hour_log_mult = nn.Parameter(torch.zeros(24))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(24))

        # Evening congestion Gaussian hotspots (sharp 18:00-21:59 window with learnable soft edges!)
        hx, hy = _hub_init_km()
        self.hub_x = nn.Parameter(hx[:n_hubs].clone())
        self.hub_y = nn.Parameter(hy[:n_hubs].clone())
        self.hub_log_sig = nn.Parameter(torch.full((n_hubs,), math.log(1.6)))
        self.hub_amp_pick = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_drop = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_route = nn.Parameter(torch.zeros(n_hubs))
        self.hub_eve_start = nn.Parameter(torch.tensor(17.9))
        self.hub_eve_end = nn.Parameter(torch.tensor(22.0))
        # Also allow hub effects to be slightly active during lunch (12-14)
        self.hub_lunch_scale = nn.Parameter(torch.tensor(0.0))

        # Entity × evening residuals (strongly shrunk)
        self.rest_eve_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_eve_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_eve_pace = nn.Parameter(torch.zeros(n_rider))

        # Day weather / festival multipliers + vehicle × weather elasticity!
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(17.65))
        self.veh_rain_elast = nn.Parameter(torch.zeros(len(VEH_LIST)))  # (1 + elast) * day_log_mult
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.25, 5.05, 6.10, 7.85])))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))

        # Compact active rider×day pace embedding (only for pairs appearing in training!)
        self.rd_log_pace = nn.Parameter(torch.zeros(n_rd))

    def _river_x(self, y_km):
        z = (2.0 * math.pi / 15.5) * y_km[:, None] * self.r_freq[None, :] + self.r_phase[None, :]
        return self.r_c0 + self.r_c1 * y_km + (self.r_amp[None, :] * torch.sin(z)).sum(dim=1)

    def forward(self, b, soft_cross: bool = True, temp: float = 0.08):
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

        # Sharp step-capable 24-hour bins! (Smooth linear only inside 0.1h? No, exact hour_int!)
        hi = b["hour_int"]
        h_log = self.hour_log_mult[hi] + b["is_wknd"] * self.wknd_hour_log_delta[hi]

        # Evening hub window (smooth boxcar around [17.9, 22.0] + optional lunch)
        hf = b["hour_f"]
        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.25) * torch.sigmoid((self.hub_eve_end - hf) / 0.25)
        lunch_gate = torch.sigmoid((hf - 12.0) / 0.25) * torch.sigmoid((14.0 - hf) / 0.25)
        hub_gate = eve_gate + F.relu(self.hub_lunch_scale) * lunch_gate

        hub_route = 0.0
        hub_add = 0.0
        if self.use_hubs:
            sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]  # [1, H]
            gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
            gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
            gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
            hub_add = hub_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
            hub_route = hub_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)

        # Weather day & smooth PM festival onset
        is_pm_soft = torch.sigmoid((hf - self.t_eve) / 0.30)
        day_tot = self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]
        if self.use_veh_rain:
            day_tot = day_tot * (1.0 + self.veh_rain_elast[b["veh"]])

        r_pace = self.rider_log_pace[b["rider_id"]]
        if self.use_entity_eve:
            r_pace = r_pace + eve_gate * self.rider_eve_pace[b["rider_id"]]
        if self.use_rider_day:
            r_pace = r_pace + self.rd_log_pace[b["rd_local"]]

        travel = (
            d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route)
            + cross * toll_b
        )

        # Kitchen queue (linear multi-scale + optional nonlinear + per-restaurant sensitivity!)
        q_lin = b["q_mat"] @ self.w_q
        q_pos = F.relu(q_lin)
        q_tot = q_lin + self.w_q_pow * (q_pos ** 1.5)
        if self.use_rest_q:
            q_tot = q_tot * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.0))

        prep = (
            self.global_bias
            + self.cui_bias[b["cui"]]
            + self.part_bias[b["part"]]
            + self.rest_bias[b["rest_id"]]
            + self.drop_bias[b["drop_id"]]
            + self.rider_bias[b["rider_id"]]
            + self.b_items * b["items"] + self.items_delta[b["items_idx"]]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + q_tot
            + hub_add
        )
        if self.use_prep_hour:
            prep = prep + self.prep_hour_bias[hi] + b["is_wknd"] * self.prep_wknd_hour_delta[hi]
        if self.use_entity_eve:
            prep = prep + eve_gate * (self.rest_eve_bias[b["rest_id"]] + self.drop_eve_bias[b["drop_id"]])
        return prep + travel

    def reg_loss(self, n_train: float):
        inv_n = 1.0 / n_train
        reg = inv_n * (
            1.0 * (self.rest_bias ** 2).sum()
            + 20.0 * (self.drop_bias ** 2).sum()
            + 5.0 * (self.rider_bias ** 2).sum()
            + 20.0 * (self.rider_log_pace ** 2).sum()
            + 2.0 * (self.day_log_mult ** 2).sum()
            + 8.0 * (self.day_pm_log_delta ** 2).sum()
            + 3.0 * (self.w_q ** 2).sum()
            + 10.0 * (self.w_q_pow ** 2)
            + 10.0 * (self.bridge_toll ** 2).sum()
            + 10.0 * (self.global_toll ** 2)
            + 5.0 * (self.items_delta ** 2).sum()
            + 15.0 * (self.veh_rain_elast ** 2).sum()
            + 10.0 * (self.hub_amp_pick ** 2).sum()
            + 10.0 * (self.hub_amp_drop ** 2).sum()
            + 10.0 * (self.hub_amp_route ** 2).sum()
        )
        if self.use_rest_q:
            reg = reg + inv_n * 18.0 * (self.rest_q_scale ** 2).sum()
        if self.use_entity_eve:
            reg = reg + inv_n * (
                12.0 * (self.rest_eve_bias ** 2).sum()
                + 40.0 * (self.drop_eve_bias ** 2).sum()
                + 60.0 * (self.rider_eve_pace ** 2).sum()
            )
        if self.use_rider_day:
            reg = reg + inv_n * self.rd_lambda * (self.rd_log_pace ** 2).sum()
        # Mild hour smoothing (much lighter than v3 so sharp steps stay razor-sharp!)
        reg = reg + 0.005 * ((self.hour_log_mult - torch.roll(self.hour_log_mult, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)) ** 2).mean()
        reg = reg + 0.005 * ((self.prep_hour_bias - torch.roll(self.prep_hour_bias, 1)) ** 2).mean()
        reg = reg + 0.015 * ((self.prep_wknd_hour_delta - torch.roll(self.prep_wknd_hour_delta, 1)) ** 2).mean()
        reg = reg + 0.005 * (self.r_amp ** 2).sum()
        return reg


def run_cv(
    fold0_only=False, n_steps=500, tag="v4_physics", rd_lambda=120.0,
    use_prep_hour=True, use_hubs=True, use_rest_q=True, use_rider_day=True,
    use_veh_rain=True, use_entity_eve=True, n_bridges=3, river_harmonics=3,
    save_state_fold0=False,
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

    b_tr_all = _make_tensors(tr_e, veh_idx_tr, cui_idx_tr, part_idx_tr, meta["n_days"])
    b_te_all = _make_tensors(te_e, veh_idx_te, cui_idx_te, part_idx_te, meta["n_days"])
    y_t = torch.tensor(y, dtype=torch.float32)

    oof = np.zeros(len(tr_e), dtype=np.float64)
    preds_te = np.zeros(len(te_e), dtype=np.float64)
    run_folds = [0] if fold0_only else list(range(N_FOLDS))
    fold0_model = None
    fold0_state = None

    for f in run_folds:
        ft0 = time.time()
        tr_m_np = folds != f
        va_m_np = folds == f
        tr_m = torch.tensor(tr_m_np, dtype=torch.bool)
        va_m = torch.tensor(va_m_np, dtype=torch.bool)

        # Build fold-safe compact mapping for active rider×day pairs (index 0 = unseen/fallback = 0.0!)
        tr_rd = b_tr_all["rd_pair"][tr_m].numpy()
        uniq_rd = np.unique(tr_rd)
        max_rd = int(meta["n_rider"] * meta["n_days"]) + 1
        rd_lut = np.zeros(max_rd, dtype=np.int64)
        rd_lut[uniq_rd] = np.arange(1, len(uniq_rd) + 1, dtype=np.int64)
        n_rd_local = len(uniq_rd) + 1

        b_tr = {k: v[tr_m] for k, v in b_tr_all.items()}
        b_va = {k: v[va_m] for k, v in b_tr_all.items()}
        b_te = dict(b_te_all)
        b_tr["rd_local"] = torch.tensor(rd_lut[b_tr["rd_pair"].numpy()], dtype=torch.int64)
        b_va["rd_local"] = torch.tensor(rd_lut[b_va["rd_pair"].numpy()], dtype=torch.int64)
        b_te["rd_local"] = torch.tensor(rd_lut[b_te["rd_pair"].numpy()], dtype=torch.int64)

        yt_tr = y_t[tr_m]
        yt_va = y_t[va_m]
        n_train = float(tr_m_np.sum())

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsV4(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=meta["n_rider"],
            n_days=meta["n_days"], n_q=len(QUEUE_COLS), n_bridges=n_bridges,
            use_prep_hour=use_prep_hour, use_hubs=use_hubs, use_rest_q=use_rest_q,
            use_rider_day=use_rider_day, use_veh_rain=use_veh_rain,
            use_entity_eve=use_entity_eve, river_harmonics=river_harmonics,
            rd_lambda=rd_lambda, n_rd=n_rd_local,
        )
        r_params = [model.r_c0, model.r_c1, model.r_amp, model.r_phase, model.r_freq, model.by]
        r_ids = {id(p) for p in r_params}
        other_params = [p for p in model.parameters() if id(p) not in r_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.11},
            {"params": r_params, "lr": 0.04},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)

        best_va = 1e9
        best_va_pred = None
        best_te_pred = None
        best_state = None
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            temp = 0.25 * (0.10 ** frac)  # 250m -> 25m
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss(n_train)
            loss.backward()
            opt.step()
            # Keep index 0 of rd_log_pace strictly 0 (unseen rider×day fallback!)
            with torch.no_grad():
                model.rd_log_pace[0] = 0.0
            sched.step()

            if (step + 1) % 50 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vp = model(b_va, soft_cross=False)
                    va_rmse = float(torch.sqrt(F.mse_loss(vp, yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp*1000:4.0f}m): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_va_pred = vp.numpy().copy()
                        best_te_pred = model(b_te, soft_cross=False).numpy().copy()
                        if f == 0:
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        oof[va_m_np] = best_va_pred
        preds_te += best_te_pred / len(run_folds)
        if f == 0:
            fold0_model = model
            fold0_state = best_state
        print(f"  Fold {f}: BEST val RMSE = {best_va:.4f} ({time.time()-ft0:.1f}s)")

    if fold0_state is not None:
        fold0_model.load_state_dict(fold0_state)
        with torch.no_grad():
            cos_lat = math.cos(math.radians(16.52))
            blats = fold0_model.by.numpy() / 111.32 + 16.52
            blons = fold0_model._river_x(fold0_model.by).numpy() / (111.32 * cos_lat) + 75.04
            print(f"  [{tag}] Bridges (lat, lon): {sorted([(round(float(a),4), round(float(b),4)) for a,b in zip(blats, blons)])}")
            print(f"  detour_scale={float(torch.exp(fold0_model.log_detour_scale)):.3f}, t_eve={float(fold0_model.t_eve):.2f}, hub_win=[{float(fold0_model.hub_eve_start):.2f}, {float(fold0_model.hub_eve_end):.2f}], lunch_sc={float(fold0_model.hub_lunch_scale):.3f}")
            print(f"  veh_pace={dict(zip(VEH_LIST, np.round(np.exp(fold0_model.veh_log_pace.numpy()), 3).tolist()))}")
            print(f"  veh_rain_elast={dict(zip(VEH_LIST, np.round(fold0_model.veh_rain_elast.numpy(), 3).tolist()))}")
            print(f"  b_items={float(fold0_model.b_items):.3f}, items_delta={np.round(fold0_model.items_delta.numpy(), 2).tolist()}, b_cod={float(fold0_model.b_cod):.3f}")
            print(f"  prep_hour_bias={np.round(fold0_model.prep_hour_bias.numpy(), 2).tolist()}")
            if use_hubs:
                hlats = fold0_model.hub_y.numpy() / 111.32 + 16.52
                hlons = fold0_model.hub_x.numpy() / (111.32 * cos_lat) + 75.04
                hsig = np.exp(fold0_model.hub_log_sig.numpy())
                print("  Learned Hubs (lat, lon, sig_km, amp_pick, amp_drop, amp_route):")
                for i in range(fold0_model.n_hubs):
                    print(f"    H{i}: ({hlats[i]:.4f}, {hlons[i]:.4f}) sig={hsig[i]:.2f} km | pick={fold0_model.hub_amp_pick[i]:+.2f} drop={fold0_model.hub_amp_drop[i]:+.2f} route={fold0_model.hub_amp_route[i]:+.3f}")
            print(f"  queue w_q={dict(zip(QUEUE_COLS, np.round(fold0_model.w_q.numpy(), 3).tolist()))} | w_q_pow={float(fold0_model.w_q_pow):.3f}")
            print(f"  rest_q_scale range: [{float(fold0_model.rest_q_scale.min()):+.2f}, {float(fold0_model.rest_q_scale.max()):+.2f}]")
            if use_rider_day:
                rdp = fold0_model.rd_log_pace.numpy()
                print(f"  rd_log_pace: std={rdp.std():.4f}, min={rdp.min():+.3f}, max={rdp.max():+.3f}, |val|>0.1: {(np.abs(rdp)>0.1).sum()}")
        if save_state_fold0:
            torch.save(fold0_state, ARTIFACTS_DIR / f"state_f0_{tag}.pt")

    if not fold0_only:
        scores = score_oof(y, oof, tr_e["partner"])
        print(f"\n[{tag}] OOF RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te)
        log_experiment(tag, scores, notes=f"prep_h={use_prep_hour}, hubs={use_hubs}, rest_q={use_rest_q}, rd={use_rider_day}(l={rd_lambda}), veh_rain={use_veh_rain}, ent_eve={use_entity_eve}, bridges={n_bridges}, H={river_harmonics}")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te, 1.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--tag", default="v4_physics")
    ap.add_argument("--rd-lambda", type=float, default=120.0)
    ap.add_argument("--bridges", type=int, default=3)
    ap.add_argument("--harmonics", type=int, default=3)
    ap.add_argument("--no-prep-hour", action="store_true")
    ap.add_argument("--no-hubs", action="store_true")
    ap.add_argument("--no-rest-q", action="store_true")
    ap.add_argument("--no-rider-day", action="store_true")
    ap.add_argument("--no-veh-rain", action="store_true")
    ap.add_argument("--no-entity-eve", action="store_true")
    ap.add_argument("--save-f0", action="store_true")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, tag=args.tag, rd_lambda=args.rd_lambda,
        use_prep_hour=not args.no_prep_hour, use_hubs=not args.no_hubs,
        use_rest_q=not args.no_rest_q, use_rider_day=not args.no_rider_day,
        use_veh_rain=not args.no_veh_rain, use_entity_eve=not args.no_entity_eve,
        n_bridges=args.bridges, river_harmonics=args.harmonics,
        save_state_fold0=args.save_f0,
    )
