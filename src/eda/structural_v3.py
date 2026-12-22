"""v3 Exact Zero-Island 1D Meandering River Curve + 3 Bridges + Regularization Audit (PyTorch).

Key upgrades over v2 (Fold 0 = 6.3401):
  1. Replaces coarse 840m 32x32 2D phi_grid (which created noise islands & 840m bank error)
     with a razor-sharp 1D meandering river curve x_river(y) (64 knots ~450m or parametric Fourier!)
     so ANY restaurant within 50m of the river lands on the EXACT right bank!
  2. Also supports testing parametric sine-river vs smooth spline-river, and slow_grid ON/OFF.
  3. Proper bridge positioning: bridges slide along the river curve (bx = x_river(by), by free!).
  4. Also checks whether drop_bias is real post-river, and adds exact residual audit + river plot!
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
from ..utils import log_experiment, save_and_validate_submission, score_oof

VEH_LIST = ["motorcycle", "scooter", "ev", "bicycle"]
CUI_LIST = ["Biryani", "Cafe", "Chinese", "Desserts", "Fast Food", "North Indian", "Pizza", "South Indian"]
PART_LIST = ["P1_YMD", "P2_DMY", "P3_ISO"]
QUEUE_COLS = [
    "pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_30m",
    "pq_same_ts", "pq_exp_q5", "pq_exp_q10", "pq_exp_q20",
    "pq_exp_items_10", "rq_exp_q10",
]


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx, n_knots=65, y_lim=15.0):
    rx = df["rx_km"].to_numpy(np.float32)
    ry = df["ry_km"].to_numpy(np.float32)
    dx = df["dx_km"].to_numpy(np.float32)
    dy = df["dy_km"].to_numpy(np.float32)

    # Precompute 1D linear interpolation indices & fractions for y in [-y_lim, +y_lim]
    def knot_idx(y_arr):
        f = np.clip((y_arr / y_lim) * 0.5 + 0.5, 0.0, 1.0) * (n_knots - 1)
        i0 = np.clip(np.floor(f).astype(np.int64), 0, n_knots - 2)
        a = (f - i0).astype(np.float32)
        return torch.tensor(i0), torch.tensor(a)

    ry_i, ry_a = knot_idx(ry)
    dy_i, dy_a = knot_idx(dy)

    return {
        "rx": torch.tensor(rx), "ry": torch.tensor(ry),
        "dx": torch.tensor(dx), "dy": torch.tensor(dy),
        "ry_i": ry_i, "ry_a": ry_a, "dy_i": dy_i, "dy_a": dy_a,
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32)),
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
    }


class NavapurPhysicsV3(nn.Module):
    def __init__(self, n_rest, n_drop, n_rider, n_days, n_q, n_knots=65, y_lim=15.0, n_bridges=3, n_hbins=24, river_mode="spline", use_drop=True, use_rider_bias=True):
        super().__init__()
        self.n_knots = n_knots
        self.y_lim = y_lim
        self.n_bridges = n_bridges
        self.n_hbins = n_hbins
        self.river_mode = river_mode
        self.use_drop = use_drop
        self.use_rider_bias = use_rider_bias

        # Initialize 1D river x(y) near discovered meandering S-curve!
        # In km relative to (16.52, 75.04): 0.017 deg lon ≈ 1.81 km; 0.14 deg lat ≈ 15.6 km
        ys = torch.linspace(-y_lim, y_lim, n_knots)
        x_init = 0.6 + 0.16 * ys + 1.5 * torch.sin(2.0 * math.pi * ys / 15.5)
        self.river_knots = nn.Parameter(x_init.clone())

        # Parametric Fourier alternative (ultra-compact: only 12 params, infinite spatial sharpness!)
        self.r_c0 = nn.Parameter(torch.tensor(0.6))
        self.r_c1 = nn.Parameter(torch.tensor(0.16))
        self.r_amp = nn.Parameter(torch.tensor([1.5, 0.0, 0.0, 0.0, 0.0]))
        self.r_phase = nn.Parameter(torch.zeros(5))
        self.r_freq = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))  # cycles per 15.5 km

        # Bridges slide directly along the river curve (parameterized by y_km coordinate!)
        by_init = torch.tensor([-8.3, 0.45, 9.6]) if n_bridges == 3 else torch.linspace(-9.0, 10.0, n_bridges)
        self.by = nn.Parameter(by_init)
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))  # exp(0)=1.0
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        # Additive terms
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.b_items = nn.Parameter(torch.tensor(0.9))
        self.b_cod = nn.Parameter(torch.tensor(1.4))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.3))
        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # Multiplicative terms
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.0, 5.0, 6.2, 8.5])))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.hour_log_mult = nn.Parameter(torch.zeros(n_hbins))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(n_hbins))
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.t_eve = nn.Parameter(torch.tensor(17.5))

    def _river_x(self, y_km, y_i=None, y_a=None):
        if self.river_mode == "fourier":
            z = (2.0 * math.pi / 15.5) * y_km[:, None] * self.r_freq[None, :] + self.r_phase[None, :]
            return self.r_c0 + self.r_c1 * y_km + (self.r_amp[None, :] * torch.sin(z)).sum(dim=1)
        if y_i is None:
            f = ((y_km / self.y_lim) * 0.5 + 0.5).clamp(0.0, 1.0) * (self.n_knots - 1)
            y_i = torch.floor(f).long().clamp(0, self.n_knots - 2)
            y_a = f - y_i.float()
        return (1.0 - y_a) * self.river_knots[y_i] + y_a * self.river_knots[y_i + 1]

    def forward(self, b, soft_cross: bool = True, temp: float = 0.08):
        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]

        xr_r = self._river_x(ry, b["ry_i"], b["ry_a"])
        xr_d = self._river_x(dy, b["dy_i"], b["dy_a"])
        signed_r = rx - xr_r
        signed_d = dx - xr_d

        if soft_cross:
            cross = 0.5 * (1.0 - torch.tanh(signed_r / temp) * torch.tanh(signed_d / temp))
        else:
            cross = (signed_r * signed_d < 0.0).float()

        # Bridges lie strictly ON the river curve: (bx, by)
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

        hf = b["hour_f"] / (24.0 / self.n_hbins)
        h0 = torch.floor(hf).long() % self.n_hbins
        h1 = (h0 + 1) % self.n_hbins
        alpha = hf - torch.floor(hf)
        h_log = (1.0 - alpha) * self.hour_log_mult[h0] + alpha * self.hour_log_mult[h1]
        hw_log = (1.0 - alpha) * self.wknd_hour_log_delta[h0] + alpha * self.wknd_hour_log_delta[h1]
        h_tot = h_log + b["is_wknd"] * hw_log

        is_pm_soft = torch.sigmoid((b["hour_f"] - self.t_eve) / 0.35)
        day_tot = self.day_log_mult[b["day_idx"]] + is_pm_soft * self.day_pm_log_delta[b["day_idx"]]

        travel = (
            d_eff * torch.exp(self.veh_log_pace[b["veh"]] + self.rider_log_pace[b["rider_id"]] + h_tot + day_tot)
            + cross * toll_b
        )

        prep = (
            self.global_bias
            + self.cui_bias[b["cui"]]
            + self.part_bias[b["part"]]
            + self.rest_bias[b["rest_id"]]
            + self.b_items * b["items"]
            + self.b_cod * b["is_cod"]
            + self.b_p2_miss * b["is_p2_miss"]
            + b["q_mat"] @ self.w_q
        )
        if self.use_drop:
            prep = prep + self.drop_bias[b["drop_id"]]
        if self.use_rider_bias:
            prep = prep + self.rider_bias[b["rider_id"]]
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
            + 10.0 * (self.bridge_toll ** 2).sum()
            + 10.0 * (self.global_toll ** 2)
        )
        h_diff = self.hour_log_mult - torch.roll(self.hour_log_mult, 1)
        hw_diff = self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)
        reg = reg + 0.05 * (h_diff ** 2).mean() + 0.15 * (hw_diff ** 2).mean()
        if self.river_mode == "spline":
            # 2nd-difference curvature penalty (smooth river with sharp bank position!)
            d2 = self.river_knots[2:] - 2.0 * self.river_knots[1:-1] + self.river_knots[:-2]
            reg = reg + 0.5 * (d2 ** 2).mean()
        else:
            reg = reg + 0.005 * (self.r_amp ** 2).sum()
        return reg


def run_cv(fold0_only=False, n_steps=450, river_mode="spline", n_bridges=3, use_drop=True, use_rider_bias=True, tag="v3"):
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
    run_folds = [0] if fold0_only else list(range(N_FOLDS))
    fold0_state = None
    fold0_model = None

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
        model = NavapurPhysicsV3(
            n_rest=meta["n_rest"], n_drop=meta["n_drop"], n_rider=meta["n_rider"],
            n_days=meta["n_days"], n_q=len(QUEUE_COLS),
            river_mode=river_mode, n_bridges=n_bridges,
            use_drop=use_drop, use_rider_bias=use_rider_bias,
        )
        r_params = [model.river_knots, model.r_c0, model.r_c1, model.r_amp, model.r_phase, model.r_freq, model.by]
        r_ids = {id(p) for p in r_params}
        other_params = [p for p in model.parameters() if id(p) not in r_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 0.12},
            {"params": r_params, "lr": 0.05},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)

        best_va = 1e9
        best_va_pred = None
        best_te_pred = None
        best_state = None
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            temp = 0.30 * (0.08 ** frac)  # 0.30 km -> 0.024 km (24m!)
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss(n_train)
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 50 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vp = model(b_va, soft_cross=False)
                    va_rmse = float(torch.sqrt(F.mse_loss(vp, yt_va)))
                    print(f"    f{f} step {step+1:3d} (T={temp*1000:5.0f}m): tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_va_pred = vp.numpy().copy()
                        best_te_pred = model(b_te_all, soft_cross=False).numpy().copy()
                        if f == 0:
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        oof[folds == f] = best_va_pred
        preds_te += best_te_pred / len(run_folds)
        if f == 0:
            fold0_state = best_state
            fold0_model = model
        print(f"  Fold {f}: BEST val RMSE = {best_va:.4f} ({time.time()-ft0:.1f}s)")

    if fold0_state is not None:
        fold0_model.load_state_dict(fold0_state)
        fold0_model.eval()
        cos_lat = math.cos(math.radians(16.52))
        with torch.no_grad():
            ys = torch.linspace(-13.0, 13.0, 300)
            xs = fold0_model._river_x(ys)
            lats = ys.numpy() / 111.32 + 16.52
            lons = xs.numpy() / (111.32 * cos_lat) + 75.04
            blats = fold0_model.by.numpy() / 111.32 + 16.52
            blons = fold0_model._river_x(fold0_model.by).numpy() / (111.32 * cos_lat) + 75.04
        print("  Bridges (lat, lon):", sorted([(round(float(a), 4), round(float(b), 4)) for a, b in zip(blats, blons)]))
        print(f"  detour_scale={float(torch.exp(fold0_model.log_detour_scale).detach()):.3f}, t_eve={float(fold0_model.t_eve.detach()):.2f}, global_toll={float(fold0_model.global_toll.detach()):.3f}, bridge_toll={np.round(fold0_model.bridge_toll.detach().numpy(), 3).tolist()}")
        print(f"  veh_pace={dict(zip(VEH_LIST, np.round(np.exp(fold0_model.veh_log_pace.detach().numpy()), 3).tolist()))}")
        print(f"  b_items={float(fold0_model.b_items):.3f}, b_cod={float(fold0_model.b_cod):.3f}, b_p2_miss={float(fold0_model.b_p2_miss):.3f}")
        print(f"  part_bias={dict(zip(PART_LIST, np.round(fold0_model.part_bias.detach().numpy(), 3).tolist()))}")
        print(f"  queue={dict(zip(QUEUE_COLS, np.round(fold0_model.w_q.detach().numpy(), 3).tolist()))}")
        if river_mode == "fourier":
            print(f"  fourier c0={float(fold0_model.r_c0):.3f}, c1={float(fold0_model.r_c1):.3f}, amp={np.round(fold0_model.r_amp.detach().numpy(), 3).tolist()}, freq={np.round(fold0_model.r_freq.detach().numpy(), 3).tolist()}, phase={np.round(fold0_model.r_phase.detach().numpy(), 3).tolist()}")

        # Plot exact river curve + residual audit on fold 0!
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(tr_e["r_lon_c"], tr_e["r_lat_c"], s=1.5, c="#666666", alpha=0.25, label="Restaurants")
        ax.plot(lons, lats, color="#1f77b4", lw=2.5, label=f"Learned {river_mode} river")
        ax.scatter(blons, blats, s=180, c="gold", edgecolor="black", marker="*", zorder=6, label="Learned bridges")
        ax.set_xlim(74.96, 75.12); ax.set_ylim(16.41, 16.63)
        ax.set_title(f"v3 {river_mode} River ({n_bridges} bridges) — Fold 0 RMSE={np.sqrt(np.mean((y[folds==0]-oof[folds==0])**2)):.4f}")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"07_{tag}_river.png", dpi=150)
        plt.close(fig)

        # Fold 0 error breakdown
        m0 = folds == 0
        r0 = y[m0] - oof[m0]
        print(f"  Fold 0 audit: abs>15={(np.abs(r0)>15).sum()}, abs>25={(np.abs(r0)>25).sum()}, abs>40={(np.abs(r0)>40).sum()}, max_abs={np.abs(r0).max():.1f}")
        s0 = tr_e.loc[m0, ["id", "partner", "date_str", "hour_int", "vehicle", "cuisine", "dist_clean_km", "rest_id", "drop_id", "rider_id", "delivery_minutes"]].copy()
        s0["pred"] = oof[m0]; s0["res"] = r0
        print("  Partner RMSE:", {p: round(float(np.sqrt(np.mean(g**2))), 4) for p, g in s0.groupby("partner")["res"]})
        print("  Vehicle RMSE:", {v: round(float(np.sqrt(np.mean(g**2))), 4) for v, g in s0.groupby("vehicle")["res"]})
        print("  Top 8 worst Fold-0 rows:")
        print(s0.reindex(s0["res"].abs().sort_values(ascending=False).index).head(8).round(2).to_string())

    if not fold0_only:
        scores = score_oof(y, oof, tr_e["partner"])
        print(f"\n[{tag}] OOF RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
        np.save(ARTIFACTS_DIR / f"oof_{tag}.npy", oof)
        np.save(ARTIFACTS_DIR / f"pred_{tag}.npy", preds_te)
        log_experiment(tag, scores, notes=f"river={river_mode}, bridges={n_bridges}, drop={use_drop}, rider_bias={use_rider_bias}")
        sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te, 1.0, 250.0), SUBMISSIONS_DIR / f"submission_{tag}.csv")
        print("[Submission Validated]", sub_info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--river", choices=["spline", "fourier"], default="spline")
    ap.add_argument("--bridges", type=int, default=3)
    ap.add_argument("--no-drop", action="store_true")
    ap.add_argument("--no-rider-bias", action="store_true")
    ap.add_argument("--tag", default="v3_physics")
    args = ap.parse_args()
    run_cv(
        fold0_only=args.fold0, n_steps=args.steps, river_mode=args.river,
        n_bridges=args.bridges, use_drop=not args.no_drop,
        use_rider_bias=not args.no_rider_bias, tag=args.tag,
    )
