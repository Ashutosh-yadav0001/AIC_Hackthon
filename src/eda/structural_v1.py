"""v1 Joint Differentiable Physics + Latent-Factor Structural Model (PyTorch).

Learns ALL structural components jointly inside each CV fold (zero target leakage):
  - River line (angle, offset, quadratic curvature) + 3 differentiable bridges (locations + toll + detour scale)
  - 2D Laplacian-smoothed route-integral traffic slowness grid
  - Multiplicative travel time: dist_eff * veh_pace * rider_pace * hour_curve * day_AM/PM_weather * route_slowness
  - Additive prep & handover: restaurant_bias + drop_hub_bias + rider_bias + causal kitchen queue + items + COD
"""
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ARTIFACTS_DIR, ID_COL, N_FOLDS, SEED, SUBMISSIONS_DIR, TARGET_COL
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
    "pq_prev_5m",
    "pq_prev_10m",
    "pq_prev_15m",
    "pq_prev_30m",
    "pq_same_ts",
    "pq_exp_q5",
    "pq_exp_q10",
    "pq_exp_q20",
    "pq_exp_items_10",
    "rq_exp_q10",
]


def _make_tensors(df: pd.DataFrame, veh_idx, cui_idx, part_idx, grid_lim=13.0, grid_n=16):
    rx_np = df["rx_km"].to_numpy(np.float32)
    ry_np = df["ry_km"].to_numpy(np.float32)
    dx_np = df["dx_km"].to_numpy(np.float32)
    dy_np = df["dy_km"].to_numpy(np.float32)
    t_samp = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float32)[None, :]
    gn = grid_n - 1
    gx_f = np.clip((rx_np[:, None] * (1.0 - t_samp) + dx_np[:, None] * t_samp) / grid_lim * 0.5 + 0.5, 0.0, 1.0) * gn
    gy_f = np.clip((ry_np[:, None] * (1.0 - t_samp) + dy_np[:, None] * t_samp) / grid_lim * 0.5 + 0.5, 0.0, 1.0) * gn
    x0 = np.clip(np.floor(gx_f).astype(np.int64), 0, gn - 1)
    y0 = np.clip(np.floor(gy_f).astype(np.int64), 0, gn - 1)
    wx = (gx_f - x0).astype(np.float32)
    wy = (gy_f - y0).astype(np.float32)

    rx = torch.tensor(rx_np)
    ry = torch.tensor(ry_np)
    dx = torch.tensor(dx_np)
    dy = torch.tensor(dy_np)
    d_dir = torch.tensor(df["dist_clean_km"].to_numpy(np.float32))
    q_mat = torch.tensor(df[QUEUE_COLS].to_numpy(np.float32))
    return {
        "rx": rx, "ry": ry, "dx": dx, "dy": dy, "d_dir": d_dir,
        "g_idx": torch.tensor(y0 * grid_n + x0, dtype=torch.int64),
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
        "is_pm": torch.tensor((df["hour_float"].to_numpy(np.float32) >= 16.5).astype(np.float32)),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 1.0),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32)),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32)),
        "veh": torch.tensor(veh_idx, dtype=torch.int64),
        "cui": torch.tensor(cui_idx, dtype=torch.int64),
        "part": torch.tensor(part_idx, dtype=torch.int64),
        "q_mat": q_mat,
        "grid_lim": grid_lim,
    }


class NavapurPhysicsModel(nn.Module):
    def __init__(self, n_rest, n_drop, n_rider, n_days, n_q, grid_n=16, n_bridges=3, n_hbins=24):
        super().__init__()
        self.n_bridges = n_bridges
        self.n_hbins = n_hbins
        self.grid_n = grid_n

        # Global scalar bias & linear additive terms
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.b_items = nn.Parameter(torch.tensor(0.9))
        self.b_cod = nn.Parameter(torch.tensor(1.5))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.0))
        self.w_q = nn.Parameter(torch.zeros(n_q))

        # Categorical & entity additive biases
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))

        # Multiplicative travel factors
        # Initialize vehicle paces near [4.2, 5.5, 6.2, 8.8] min/km
        init_vp = torch.tensor([4.2, 5.5, 6.2, 8.8])
        self.veh_log_pace = nn.Parameter(torch.log(init_vp))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.hour_log_mult = nn.Parameter(torch.zeros(n_hbins))
        self.wknd_hour_log_delta = nn.Parameter(torch.zeros(n_hbins))
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))

        # Differentiable river curve + K bridges
        self.river_angle = nn.Parameter(torch.tensor(math.radians(68.7)))
        self.river_c0 = nn.Parameter(torch.tensor(0.0))
        self.river_c1 = nn.Parameter(torch.tensor(0.0))  # linear tilt correction
        self.river_c2 = nn.Parameter(torch.tensor(0.0))  # gentle quadratic bend
        self.bridge_s = nn.Parameter(torch.tensor([-8.7, 1.1, 10.2]))
        self.detour_scale = nn.Parameter(torch.tensor(1.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))

        # 2D route-integral slowness grid (shape [1, 1, H, W])
        self.slow_grid = nn.Parameter(torch.zeros(1, 1, grid_n, grid_n))

        # Route sampling fractions along segment
        self.register_buffer("t_samp", torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9]))

    def _river_u(self, x, y):
        th = self.river_angle
        ux, uy = torch.cos(th), torch.sin(th)
        nx, ny = -uy, ux
        s = x * ux + y * uy
        u_raw = x * nx + y * ny
        curve = self.river_c0 + self.river_c1 * s + self.river_c2 * (s / 10.0) ** 2
        return s, u_raw - curve, ux, uy, nx, ny

    def forward(self, b, soft_cross: bool = True):
        rx, ry, dx, dy = b["rx"], b["ry"], b["dx"], b["dy"]
        d_dir = b["d_dir"]

        # River crossing & differentiable 3-bridge detour
        sr, ur, ux, uy, nx, ny = self._river_u(rx, ry)
        sd, ud, _, _, _, _ = self._river_u(dx, dy)
        prod = ur * ud
        if soft_cross:
            cross = torch.sigmoid(-prod / 0.04)
        else:
            cross = (prod < 0.0).float()

        # Bridge coordinates along the river curve
        bs = self.bridge_s
        bc = self.river_c0 + self.river_c1 * bs + self.river_c2 * (bs / 10.0) ** 2
        bx = bs * ux + bc * nx  # [K]
        by = bs * uy + bc * ny  # [K]

        d_rb = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - by[None, :]) ** 2 + 1e-6)
        d_bd = torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - by[None, :]) ** 2 + 1e-6)
        d_via = d_rb + d_bd  # [N, K]

        # Soft-min across bridges
        tau = 0.25 if soft_cross else 0.08
        w_b = F.softmax(-d_via / tau, dim=1)
        best_via = (w_b * d_via).sum(dim=1)
        detour = F.relu(best_via - d_dir)
        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll

        d_eff = d_dir + F.softplus(self.detour_scale) * cross * detour

        # Route-integral 2D traffic slowness (precomputed bilinear indices + weights)
        gf = self.slow_grid.view(-1)
        idx = b["g_idx"]
        route_slow = (
            b["g_w00"] * gf[idx]
            + b["g_w01"] * gf[idx + 1]
            + b["g_w10"] * gf[idx + self.grid_n]
            + b["g_w11"] * gf[idx + self.grid_n + 1]
        ).sum(dim=1)

        # Smooth circular interpolation over hour-of-day bins
        hf = b["hour_f"] / (24.0 / self.n_hbins)  # [0, n_hbins)
        h0 = torch.floor(hf).long() % self.n_hbins
        h1 = (h0 + 1) % self.n_hbins
        alpha = hf - torch.floor(hf)
        h_log = (1.0 - alpha) * self.hour_log_mult[h0] + alpha * self.hour_log_mult[h1]
        hw_log = (1.0 - alpha) * self.wknd_hour_log_delta[h0] + alpha * self.wknd_hour_log_delta[h1]
        h_tot = h_log + b["is_wknd"] * hw_log

        day_tot = self.day_log_mult[b["day_idx"]] + b["is_pm"] * self.day_pm_log_delta[b["day_idx"]]

        veh_pace = torch.exp(self.veh_log_pace[b["veh"]])
        rider_mult = torch.exp(self.rider_log_pace[b["rider_id"]])
        travel = d_eff * veh_pace * rider_mult * torch.exp(h_tot + day_tot + route_slow) + cross * toll_b

        # Additive prep + queue + handover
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

    def reg_loss(self):
        # Mild L2 priors + smoothness on circular hour curve, 2D slowness grid, and day PM delta
        reg = (
            2e-4 * (self.rest_bias ** 2).mean()
            + 5e-3 * (self.drop_bias ** 2).mean()
            + 2e-3 * (self.rider_bias ** 2).mean()
            + 5e-3 * (self.rider_log_pace ** 2).mean()
            + 2e-3 * (self.day_log_mult ** 2).mean()
            + 5e-3 * (self.day_pm_log_delta ** 2).mean()
            + 1e-3 * (self.w_q ** 2).sum()
            + 1e-3 * (self.river_c1 ** 2 + self.river_c2 ** 2)
            + 5e-3 * (self.bridge_toll ** 2).sum()
        )
        # Circular smoothness on hour curve
        h_diff = self.hour_log_mult - torch.roll(self.hour_log_mult, 1)
        hw_diff = self.wknd_hour_log_delta - torch.roll(self.wknd_hour_log_delta, 1)
        reg = reg + 1e-2 * (h_diff ** 2).mean() + 2e-2 * (hw_diff ** 2).mean()
        # 2D spatial smoothness on slowness grid
        g = self.slow_grid
        gx = g[:, :, :, 1:] - g[:, :, :, :-1]
        gy = g[:, :, 1:, :] - g[:, :, :-1, :]
        reg = reg + 5e-1 * ((gx ** 2).mean() + (gy ** 2).mean()) + 5e-2 * (g ** 2).mean()
        return reg


def run_cv():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    t0 = time.time()
    train_raw, test_raw, _ = load_raw()
    train_h = harmonize(train_raw)
    test_h = harmonize(test_raw)
    y = train_h[TARGET_COL].to_numpy(np.float64)
    folds = get_or_create_folds(train_h)

    cache_path = ARTIFACTS_DIR / "entities_v1.pkl"
    if cache_path.exists():
        import pickle
        with open(cache_path, "rb") as f:
            tr_e, te_e, meta = pickle.load(f)
        print(f"Loaded cached entities in {time.time() - t0:.1f}s: {meta}")
    else:
        import pickle
        print("Building unsupervised latent entities & causal kitchen queues...")
        tr_e, te_e, meta = build_entities_and_queues(train_h, test_h)
        with open(cache_path, "wb") as f:
            pickle.dump((tr_e, te_e, meta), f)
        print(f"Entities ready & cached in {time.time() - t0:.1f}s: {meta}")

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

    fold0_state = None
    for f in range(N_FOLDS):
        ft0 = time.time()
        tr_m = torch.tensor(folds != f, dtype=torch.bool)
        va_m = torch.tensor(folds == f, dtype=torch.bool)
        b_tr = {k: v[tr_m] if torch.is_tensor(v) else v for k, v in b_tr_all.items()}
        b_va = {k: v[va_m] if torch.is_tensor(v) else v for k, v in b_tr_all.items()}
        yt_tr = y_t[tr_m]
        yt_va = y_t[va_m]

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsModel(
            n_rest=meta["n_rest"],
            n_drop=meta["n_drop"],
            n_rider=meta["n_rider"],
            n_days=meta["n_days"],
            n_q=len(QUEUE_COLS),
        )
        # Fast Stage 1: AdamW with separate LR for geometry (river/bridges) vs entities
        geom_params = [model.river_angle, model.river_c0, model.river_c1, model.river_c2, model.bridge_s, model.detour_scale]
        geom_ids = {id(p) for p in geom_params}
        other_params = [p for p in model.parameters() if id(p) not in geom_ids]
        opt = torch.optim.Adam(
            [
                {"params": other_params, "lr": 0.12},
                {"params": geom_params, "lr": 0.06},
            ]
        )
        n_steps = 240
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.005)

        best_va = 1e9
        best_va_pred = None
        best_te_pred = None
        best_state = None
        for step in range(n_steps):
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True)
            mse = F.mse_loss(pred, yt_tr)
            loss = mse + model.reg_loss()
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 25 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vp = model(b_va, soft_cross=False)
                    va_rmse = float(torch.sqrt(F.mse_loss(vp, yt_va)))
                    print(f"    f{f} step {step+1:3d}: tr={float(torch.sqrt(mse)):.4f} va={va_rmse:.4f} ({time.time()-ft0:.1f}s)")
                    if va_rmse < best_va:
                        best_va = va_rmse
                        best_va_pred = vp.numpy().copy()
                        best_te_pred = model(b_te_all, soft_cross=False).numpy().copy()
                        if f == 0:
                            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        oof[folds == f] = best_va_pred
        preds_te += best_te_pred / N_FOLDS
        if f == 0:
            fold0_state = best_state
        print(f"  Fold {f}: val RMSE = {best_va:.4f} ({time.time() - ft0:.1f}s)")

    scores = score_oof(y, oof, tr_e["partner"])
    print(f"\n[Physics Structural v1] OOF RMSE = {scores['overall']:.4f} | " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items() if k != "overall"))
    np.save(ARTIFACTS_DIR / "oof_v1_physics.npy", oof)
    np.save(ARTIFACTS_DIR / "pred_v1_physics.npy", preds_te)
    log_experiment("v1_physics_structural", scores, notes="Joint PyTorch physics + 3-bridge curved river + 2D route grid + rest/drop/rider + day AM/PM + hour + causal queue")

    sub_info = save_and_validate_submission(te_e[ID_COL], np.clip(preds_te, 1.0, 250.0), SUBMISSIONS_DIR / "submission_v1_physics.csv")
    print("[Submission Validated]", sub_info)

    # Print learned physical parameters from fold 0!
    print("\n=== LEARNED PHYSICAL PARAMETERS (Fold 0) ===")
    ang = float(fold0_state["river_angle"])
    c0, c1, c2 = float(fold0_state["river_c0"]), float(fold0_state["river_c1"]), float(fold0_state["river_c2"])
    bs = fold0_state["bridge_s"]
    cos_lat = math.cos(math.radians(16.52))
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    b_ll = []
    for s in sorted(bs):
        c = c0 + c1 * s + c2 * (s / 10.0) ** 2
        bx, by = s * ux + c * nx, s * uy + c * ny
        b_ll.append((round(by / 111.32 + 16.52, 4), round(bx / (111.32 * cos_lat) + 75.04, 4), round(float(s), 2)))
    det_sc = float(F.softplus(torch.tensor(fold0_state["detour_scale"])))
    print(f"  river_angle={math.degrees(ang):.2f} deg, c0={c0:.3f}, c1={c1:.3f}, c2={c2:.3f}, detour_scale={det_sc:.3f}")
    print(f"  bridges (lat, lon, s_km): {b_ll}")
    print(f"  bridge_toll: {np.round(fold0_state['bridge_toll'], 3).tolist()}, global_toll={float(fold0_state['global_toll']):.3f}")
    vp = np.exp(fold0_state["veh_log_pace"])
    print(f"  veh_pace (min/km): {dict(zip(VEH_LIST, np.round(vp, 3).tolist()))}")
    print(f"  b_items={float(fold0_state['b_items']):.3f}, b_cod={float(fold0_state['b_cod']):.3f}, b_p2_miss={float(fold0_state['b_p2_miss']):.3f}")
    print(f"  part_bias: {dict(zip(PART_LIST, np.round(fold0_state['part_bias'], 3).tolist()))}")
    print(f"  queue weights: {dict(zip(QUEUE_COLS, np.round(fold0_state['w_q'], 3).tolist()))}")

    # Residual forensic audit!
    res = y - oof
    print("\n=== RESIDUAL AUDIT (y - v1_physics_oof) ===")
    print(f"  mean={res.mean():+.4f}, std={res.std():.4f}, abs_err>15: {(np.abs(res)>15).sum()}, abs_err>25: {(np.abs(res)>25).sum()}, abs_err>40: {(np.abs(res)>40).sum()}")
    tr_e["res"] = res
    tr_e["pred"] = oof
    print("  Partner residual std:", tr_e.groupby("partner")["res"].agg(["mean", "std"]).round(3).to_dict())
    print("  Vehicle residual std:", tr_e.groupby("vehicle")["res"].agg(["mean", "std"]).round(3).to_dict())
    print("  Cuisine residual std:", tr_e.groupby("cuisine")["res"].agg(["mean", "std"]).round(3).to_dict())
    print("  P2 missing age res:", tr_e[tr_e["partner"] == "P2_DMY"].groupby("is_p2_missing_age")["res"].agg(["mean", "std"]).round(3).to_dict())
    print("  Top 10 numeric corrs with residual:")
    num_chk = ["dist_clean_km", "items_count", "order_value", "restaurant_rating", "rider_rating", "rider_age",
               "hour_float", "dow", "day_idx_int", "city_day_vol_ratio", "city_dh_vol_ratio",
               "pq_prev_5m", "pq_prev_15m", "pq_same_ts", "pq_next_15m", "pq_exp_q5", "pq_exp_q10", "pq_gap_prev_min",
               "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos", "drop_cnt", "rest_cnt", "rider_cnt"]
    corrs = {c: round(float(tr_e[c].corr(tr_e["res"])), 4) for c in num_chk if tr_e[c].notna().sum() > 0}
    for k, v in sorted(corrs.items(), key=lambda kv: -abs(kv[1]))[:12]:
        print(f"    {k:20s}: {v:+.4f}")

    # Residual std vs prediction decile!
    bins = pd.qcut(oof, 10)
    cal = pd.DataFrame({"pred": oof, "y": y, "res": res, "bin": bins}).groupby("bin", observed=True).agg(
        mp=("pred", "mean"), my=("y", "mean"), std=("res", "std"), rmse=("res", lambda s: np.sqrt(np.mean(s**2)))
    )
    print("\n  Calibration & Heteroscedasticity by Decile:")
    print(cal.round(3).to_string())

    # Top residual date×hour / restaurant / rider variance check!
    dh_r = tr_e.groupby(["day_idx_int", "hour_int"])["res"].agg(["count", "mean"])
    dh_big = dh_r[dh_r["count"] >= 20]
    print(f"\n  date×hour res mean std (n>=20): {dh_big['mean'].std():.3f} (iid ~ {res.std()/np.sqrt(dh_big['count'].median()):.3f})")
    print("  Top 8 worst date×hour residual means (n>=20):")
    print(dh_big.reindex(dh_big["mean"].abs().sort_values(ascending=False).index).head(8).round(2).to_string())
    rd_r = tr_e.groupby("rest_id")["res"].agg(["count", "mean", "std"])
    print(f"  rest_id res mean std (n>=30): {rd_r[rd_r['count']>=30]['mean'].std():.3f} | std(res) range: [{rd_r[rd_r['count']>=30]['std'].min():.2f}, {rd_r[rd_r['count']>=30]['std'].max():.2f}]")
    rk_r = tr_e.groupby("rider_id")["res"].agg(["count", "mean", "std"])
    print(f"  rider_id res mean std (n>=30): {rk_r[rk_r['count']>=30]['mean'].std():.3f}")
    dp_r = tr_e.groupby("drop_id")["res"].agg(["count", "mean"])
    print(f"  drop_id res mean std (n>=30): {dp_r[dp_r['count']>=30]['mean'].std():.3f} (iid ~ {res.std()/np.sqrt(dp_r[dp_r['count']>=30]['count'].median()):.3f})")


if __name__ == "__main__":
    run_cv()
