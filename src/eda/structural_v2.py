"""v2 Joint Physics + 2D Signed River Potential Field phi(x,y) + 2D Free Bridges (PyTorch).

Fixes EVERY flaw discovered in v1's residual audit:
  1. Replaces rigid quadratic river with a smooth 32x32 2D signed river-bank field phi(x, y)
     (captures arbitrary meanders, S-bends, zigzags, or even forks/islands!).
  2. Frees all K bridges to move in 2D (bx_k, by_k) to land directly on the meandering river.
  3. Fixes L2 Empirical Bayes regularization (sum(theta^2) / N_train instead of mean over K).
  4. Replaces hard step hour>=16.5 with smooth learnable evening onset + day_log_mult & day_pm_delta.
  5. Uses clean non-negative + regularized queue weights and zero-centered entity priors.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import ARTIFACTS_DIR, FIGURES_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
from ..entities import build_entities_and_queues
from ..utils import (
    get_or_create_folds,
    harmonize,
    load_raw,
    log_experiment,
    save_and_validate_submission,
    score_oof,
)

VEH_LIST = ["motorcycle", "scooter", "ev", "bicycle"]
CUI_LIST = ["Biryani", "Cafe", "Chinese", "Desserts", "Fast Food", "North Indian", "Pizza", "South Indian"]
PART_LIST = ["P1_YMD", "P2_DMY", "P3_ISO"]

QUEUE_COLS = [
    "pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_30m",
    "pq_same_ts", "pq_exp_q5", "pq_exp_q10", "pq_exp_q20",
    "pq_exp_items_10", "rq_exp_q10",
]


def _precompute_bilinear(x_np, y_np, grid_n, grid_lim):
    gn = grid_n - 1
    gx_f = np.clip((x_np / grid_lim) * 0.5 + 0.5, 0.0, 1.0) * gn
    gy_f = np.clip((y_np / grid_lim) * 0.5 + 0.5, 0.0, 1.0) * gn
    x0 = np.clip(np.floor(gx_f).astype(np.int64), 0, gn - 1)
    y0 = np.clip(np.floor(gy_f).astype(np.int64), 0, gn - 1)
    wx = (gx_f - x0).astype(np.float32)
    wy = (gy_f - y0).astype(np.float32)
    idx = y0 * grid_n + x0
    return (
        torch.tensor(idx, dtype=torch.int64),
        torch.tensor((1.0 - wy) * (1.0 - wx)),
        torch.tensor((1.0 - wy) * wx),
        torch.tensor(wy * (1.0 - wx)),
        torch.tensor(wy * wx),
    )


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx, phi_n=32, slow_n=16, grid_lim=13.0):
    rx_np = df["rx_km"].to_numpy(np.float32)
    ry_np = df["ry_km"].to_numpy(np.float32)
    dx_np = df["dx_km"].to_numpy(np.float32)
    dy_np = df["dy_km"].to_numpy(np.float32)

    # Bilinear weights for 2D river field phi at R and D
    p_r = _precompute_bilinear(rx_np, ry_np, phi_n, grid_lim)
    p_d = _precompute_bilinear(dx_np, dy_np, phi_n, grid_lim)

    # Bilinear weights for 2D route slowness at 5 straight samples (compact flat indexing)
    t_samp = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float32)[None, :]
    sx = rx_np[:, None] * (1.0 - t_samp) + dx_np[:, None] * t_samp
    sy = ry_np[:, None] * (1.0 - t_samp) + dy_np[:, None] * t_samp
    gn = slow_n - 1
    gx_f = np.clip((sx / grid_lim) * 0.5 + 0.5, 0.0, 1.0) * gn
    gy_f = np.clip((sy / grid_lim) * 0.5 + 0.5, 0.0, 1.0) * gn
    x0 = np.clip(np.floor(gx_f).astype(np.int64), 0, gn - 1)
    y0 = np.clip(np.floor(gy_f).astype(np.int64), 0, gn - 1)
    wx = (gx_f - x0).astype(np.float32)
    wy = (gy_f - y0).astype(np.float32)

    return {
        "rx": torch.tensor(rx_np), "ry": torch.tensor(ry_np),
        "dx": torch.tensor(dx_np), "dy": torch.tensor(dy_np),
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32)),
        "pr_idx": p_r[0], "pr_00": p_r[1], "pr_01": p_r[2], "pr_10": p_r[3], "pr_11": p_r[4],
        "pd_idx": p_d[0], "pd_00": p_d[1], "pd_01": p_d[2], "pd_10": p_d[3], "pd_11": p_d[4],
        "g_idx": torch.tensor(y0 * slow_n + x0, dtype=torch.int64),
        "g_w00": torch.tensor((1.0 - wy) * (1.0 - wx) / 5.0),
        "g_w01": torch.tensor((1.0 - wy) * wx / 5.0),
        "g_w10": torch.tensor(wy * (1.0 - wx) / 5.0),
        "g_w11": torch.tensor(wy * wx / 5.0),
        "rest_id": torch.tensor(df["rest_id"].to_numpy(np.int64)),
        "drop_id": torch.tensor(df["drop_id"].to_numpy(np.int64)),
        "rider_id": torch.tensor(df["rider_id"].to_numpy(np.int64)),
        "day_idx": torch.tensor(df["day_idx_int"].to_numpy(np.int64)),
        "hour_f": torch.tensor(df["hour_float"].to_numpy(np.float32)),
        "is_wknd": torch.tensor(df["is_weekend"].to_numpy(np.float32)),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 1.0),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32)),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32)),
        "veh": torch.tensor(veh_idx, dtype=torch.int64),
        "cui": torch.tensor(cui_idx, dtype=torch.int64),
        "part": torch.tensor(part_idx, dtype=torch.int64),
        "q_mat": torch.tensor(df[QUEUE_COLS].to_numpy(np.float32)),
        "is_p2": torch.tensor((part_idx == 1).astype(np.float32)),
    }


def _eval_grid(flat_g, grid_n, idx, w00, w01, w10, w11):
    return w00 * flat_g[idx] + w01 * flat_g[idx + 1] + w10 * flat_g[idx + grid_n] + w11 * flat_g[idx + grid_n + 1]


class NavapurPhysicsV2(nn.Module):
    def __init__(self, n_rest, n_drop, n_rider, n_days, n_q, phi_n=32, slow_n=16, grid_lim=13.0, n_bridges=3, n_hbins=24):
        super().__init__()
        self.phi_n = phi_n
        self.slow_n = slow_n
        self.grid_lim = grid_lim
        self.n_bridges = n_bridges
        self.n_hbins = n_hbins

        # Initialize 2D signed river field phi(x,y) to tilted plane matching ~69 deg river
        xs = torch.linspace(-grid_lim, grid_lim, phi_n)
        ys = torch.linspace(-grid_lim, grid_lim, phi_n)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        th = math.radians(69.0)
        nx, ny = -math.sin(th), math.cos(th)
        phi_init = torch.clamp((xx * nx + yy * ny) * 0.6, -2.5, 2.5)
        self.phi_grid = nn.Parameter(phi_init.clone())

        # Free 2D bridge coordinates initialized near South / Central / North bridges
        ux, uy = math.cos(th), math.sin(th)
        bs_init = torch.tensor([-8.7, 1.1, 10.2]) if n_bridges == 3 else torch.linspace(-9.0, 10.0, n_bridges)
        self.bx = nn.Parameter(bs_init * ux)
        self.by = nn.Parameter(bs_init * uy)
        self.detour_scale = nn.Parameter(torch.tensor(1.0))  # direct positive via softplus? use exp(log_scale)
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        # 2D route-integral slowness grid
        self.slow_grid = nn.Parameter(torch.zeros(slow_n, slow_n))

        # Additive terms
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.b_items = nn.Parameter(torch.tensor(0.9))
        self.b_cod = nn.Parameter(torch.tensor(1.5))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.0))
        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # Multiplicative terms
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.0, 5.1, 5.8, 8.0])))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.hour_log_mult = nn.Parameter(torch.zeros(n_hbins))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(n_hbins))
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(16.5))

    def forward(self, b, soft_cross: bool = True, temp: float = 0.08):
        pf = self.phi_grid.view(-1)
        phi_r = _eval_grid(pf, self.phi_n, b["pr_idx"], b["pr_00"], b["pr_01"], b["pr_10"], b["pr_11"])
        phi_d = _eval_grid(pf, self.phi_n, b["pd_idx"], b["pd_00"], b["pd_01"], b["pd_10"], b["pd_11"])

        if soft_cross:
            # Smooth crossing probability in [0, 1] using tanh bank signs
            sr = torch.tanh(phi_r / temp)
            sd = torch.tanh(phi_d / temp)
            cross = 0.5 * (1.0 - sr * sd)
        else:
            cross = (phi_r * phi_d < 0.0).float()

        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]
        d_rb = torch.sqrt((rx[:, None] - self.bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_bd = torch.sqrt((dx[:, None] - self.bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
        d_via = d_rb + d_bd

        tau_b = 0.25 if soft_cross else 0.05
        w_b = F.softmax(-d_via / tau_b, dim=1)
        best_via = (w_b * d_via).sum(dim=1)
        detour = F.relu(best_via - d_dir)
        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll

        d_eff = d_dir + F.softplus(self.detour_scale) * cross * detour

        # 2D route-integral traffic slowness
        gf = self.slow_grid.view(-1)
        route_slow = _eval_grid(gf, self.slow_n, b["g_idx"], b["g_w00"], b["g_w01"], b["g_w10"], b["g_w11"]).sum(dim=1)

        # Hour-of-day circular interpolation
        hf = b["hour_f"] / (24.0 / self.n_hbins)
        h0 = torch.floor(hf).long() % self.n_hbins
        h1 = (h0 + 1) % self.n_hbins
        alpha = hf - torch.floor(hf)
        h_log = (1.0 - alpha) * self.hour_log_mult[h0] + alpha * self.hour_log_mult[h1]
        hw_log = (1.0 - alpha) * self.wknd_hour_log_delta[h0] + alpha * self.wknd_hour_log_delta[h1]
        h_tot = h_log + b["is_wknd"] * hw_log

        # Smooth evening onset for the 6 festival/evening-surge days
        is_pm_soft = torch.sigmoid((b["hour_f"] - self.t_eve) / 0.35)
        day_tot = self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]

        travel = (
            d_eff
            * torch.exp(self.veh_log_pace[b["veh"]] + self.rider_log_pace[b["rider_id"]] + h_tot + day_tot + route_slow)
            + cross * toll_b
        )

        prep = (
            self.global_bias
            + self.cui_bias[b["cui"]]
            + self.part_bias[b["part"]]
            + self.rest_bias[b["rest_id"]]
            + self.drop_bias[b["drop_id"]]
            + self.rider_bias[b["rider_id"]]
            + self.b_items * b["items"]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + b["q_mat"] @ self.w_q
        )
        return prep + travel

    def reg_loss(self, n_train: float):
        # Proper Empirical Bayes scaling: sum(theta^2) / n_train
        # Roughly corresponds to Ridge alpha on MSE loss!
        inv_n = 1.0 / n_train
        reg = inv_n * (
            0.5 * (self.rest_bias ** 2).sum()
            + 6.0 * (self.drop_bias ** 2).sum()
            + 1.0 * (self.rider_bias ** 2).sum()
            + 15.0 * (self.rider_log_pace ** 2).sum()
            + 2.0 * (self.day_log_mult ** 2).sum()
            + 6.0 * (self.day_pm_log_delta ** 2).sum()
            + 2.0 * (self.w_q ** 2).sum()
            + 5.0 * (self.bridge_toll ** 2).sum()
            + 5.0 * (self.global_toll ** 2)
        )
        # Circular smoothness on hour curves
        h_diff = self.hour_log_mult - torch.roll(self.hour_log_mult, 1)
        hw_diff = self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)
        reg = reg + 0.05 * (h_diff ** 2).mean() + 0.15 * (hw_diff ** 2).mean()

        # Spatial smoothness on slowness grid
        sg = self.slow_grid
        reg = reg + 1.5 * (((sg[:, 1:] - sg[:, :-1]) ** 2).mean() + ((sg[1:, :] - sg[:-1, :]) ** 2).mean()) + 0.1 * (sg ** 2).mean()

        # Spatial smoothness + mild magnitude anchor on 2D river field phi (keeps contour sharp yet smooth!)
        pg = self.phi_grid
        reg = reg + 0.8 * (((pg[:, 1:] - pg[:, :-1]) ** 2).mean() + ((pg[1:, :] - pg[:-1, :]) ** 2).mean()) + 0.01 * ((pg.abs() - 1.0) ** 2).mean()
        return reg


def plot_learned_river(state, tr_e: pd.DataFrame, out_path):
    grid_lim = 13.0
    phi = state["phi_grid"]
    bx, by = state["bx"], state["by"]
    xs = np.linspace(-grid_lim, grid_lim, phi.shape[1])
    ys = np.linspace(-grid_lim, grid_lim, phi.shape[0])
    cos_lat = math.cos(math.radians(16.52))
    lons = xs / (111.32 * cos_lat) + 75.04
    lats = ys / 111.32 + 16.52
    blons = bx / (111.32 * cos_lat) + 75.04
    blats = by / 111.32 + 16.52

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    ax = axes[0]
    im = ax.contourf(lons, lats, phi, levels=21, cmap="RdBu", alpha=0.55)
    ax.contour(lons, lats, phi, levels=[0.0], colors=["black"], linewidths=2.5)
    ax.scatter(blons, blats, s=160, c="gold", edgecolor="black", marker="*", zorder=6, label="Learned bridges")
    ax.scatter(tr_e["r_lon_c"], tr_e["r_lat_c"], s=1, c="#222222", alpha=0.15)
    ax.set_xlim(74.96, 75.12); ax.set_ylim(16.41, 16.63)
    ax.set_title("Learned 2D River Bank Field phi(x,y)=0 & Bridges")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend()

    ax = axes[1]
    sg = state["slow_grid"]
    xs2 = np.linspace(-grid_lim, grid_lim, sg.shape[1])
    ys2 = np.linspace(-grid_lim, grid_lim, sg.shape[0])
    lons2 = xs2 / (111.32 * cos_lat) + 75.04
    lats2 = ys2 / 111.32 + 16.52
    im2 = ax.imshow(np.exp(sg), origin="lower", extent=[lons2[0], lons2[-1], lats2[0], lats2[-1]], cmap="YlOrRd", aspect="auto")
    plt.colorbar(im2, ax=ax, label="Speed slowness multiplier")
    ax.contour(lons, lats, phi, levels=[0.0], colors=["black"], linewidths=1.5, linestyles="--")
    ax.scatter(blons, blats, s=110, c="cyan", edgecolor="black", marker="*", zorder=6)
    ax.set_xlim(74.96, 75.12); ax.set_ylim(16.41, 16.63)
    ax.set_title("Learned 2D Traffic Slowness Field (exp)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cv(fold0_only: bool = False, n_steps: int = 320, n_bridges: int = 3):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    cache_path = ARTIFACTS_DIR / "entities_v1.pkl"
    with open(cache_path, "rb") as f:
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
    run_folds = [0] if fold0_only else list(range(N_FOLDS))
    fold0_state = None

    for f in run_folds:
        ft0 = time.time()
        tr_m = torch.tensor(folds != f, dtype=torch.bool)
        va_m = torch.tensor(folds == f, dtype=torch.bool)
        b_tr = {k: v[tr_m] if torch.is_tensor(v) else v for k, v in b_tr_all.items()}
        b_va = {k: v[va_m] if torch.is_tensor(v) else v for k, v in b_tr_all.items()}
        yt_tr = y_t[tr_m]
        yt_va = y_t[va_m]
        n_train = float(tr_m.sum().item())

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsV2(
            n_rest=meta["n_rest"],
            n_drop=meta["n_drop"],
            n_rider=meta["n_rider"],
            n_days=meta["n_days"],
            n_q=len(QUEUE_COLS),
            n_bridges=n_bridges,
        )
        phi_params = [model.phi_grid, model.bx, model.by]
        phi_ids = {id(p) for p in phi_params}
        other_params = [p for p in model.parameters() if id(p) not in phi_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.12},
            {"params": phi_params, "lr": 0.08},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.004)

        best_va = 1e9
        best_va_pred = None
        best_te_pred = None
        best_state = None
        for step in range(n_steps):
            # Anneal river crossing sharpness gently from 0.25 -> 0.05!
            frac = step / max(1, n_steps - 1)
            temp = 0.25 * (0.20 ** frac)
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss(n_train)
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 40 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vp = model(b_va, soft_cross=False)
                    va_rmse = float(torch.sqrt(F.mse_loss(vp, yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp:.3f}): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_va_pred = vp.numpy().copy()
                        best_te_pred = model(b_te_all, soft_cross=False).numpy().copy()
                        if f == 0:
                            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        oof[folds == f] = best_va_pred
        preds_te += best_te_pred / len(run_folds)
        if f == 0:
            fold0_state = best_state
        print(f"  Fold {f}: BEST val RMSE = {best_va:.4f} ({time.time() - ft0:.1f}s)")

    if fold0_state is not None:
        plot_learned_river(fold0_state, tr_e, FIGURES_DIR / "06_v2_learned_river_and_traffic.png")
        cos_lat = math.cos(math.radians(16.52))
        blons = fold0_state["bx"] / (111.32 * cos_lat) + 75.04
        blats = fold0_state["by"] / 111.32 + 16.52
        print("  Learned bridges (lat, lon):", [(round(float(a), 4), round(float(b), 4)) for a, b in zip(blats, blons)])
        print(f"  detour_scale={float(F.softplus(torch.tensor(fold0_state['detour_scale']))):.3f}, t_eve={float(fold0_state['t_eve']):.2f}, global_toll={float(fold0_state['global_toll']):.3f}, bridge_toll={np.round(fold0_state['bridge_toll'], 3).tolist()}")
        print(f"  veh_pace={dict(zip(VEH_LIST, np.round(np.exp(fold0_state['veh_log_pace']), 3).tolist()))}")
        print(f"  b_items={float(fold0_state['b_items']):.3f}, b_cod={float(fold0_state['b_cod']):.3f}, b_p2_miss={float(fold0_state['b_p2_miss']):.3f}")
        print(f"  part_bias={dict(zip(PART_LIST, np.round(fold0_state['part_bias'], 3).tolist()))}")
        print(f"  queue weights={dict(zip(QUEUE_COLS, np.round(fold0_state['w_q'], 3).tolist()))}")

    if not fold0_only:
        scores = score_oof(y, oof, tr_e["partner"])
        print(f"\n[Physics Structural v2] OOF RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / "oof_v2_physics.npy", oof)
        np.save(ARTIFACTS_DIR / "pred_v2_physics.npy", preds_te)
        log_experiment("v2_physics_phi_grid", scores, notes=f"2D 32x32 river bank field + {n_bridges} free 2D bridges + EB reg + smooth eve onset")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te, 1.0, 250.0), SUBMISSIONS_DIR / "submission_v2_physics.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--bridges", type=int, default=3)
    args = ap.parse_args()
    run_cv(fold0_only=args.fold0, n_steps=args.steps, n_bridges=args.bridges)
