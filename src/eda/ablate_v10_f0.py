"""Fast Fold-0 ablation: isolate EXACT RMSE effect of each of the 4 v10 changes
on top of exact v9_physics (Fold 0 = 4.99558: P1=4.8959, P2=5.0923, P3=5.0629)!"""
import pickle, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ARTIFACTS_DIR, N_FOLDS, SEED, TARGET_COL
from ..structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from ..structural_v9 import NavapurPhysicsV9, _make_tensors_v9, compute_hetero_weights, exact_hier_ss_em, snap_river_knots_infold
from ..structural_v10 import _make_disp_mat_v10
from ..utils import score_oof


def run_one(mode: str, n_steps: int = 560):
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr_e, te_e, meta = pickle.load(f)
    y = tr_e[TARGET_COL].to_numpy(np.float64)
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    n_tr = len(tr_e)
    cnt_all = np.zeros(meta["n_drop"], dtype=np.float64)
    for d_df in (tr_e, te_e):
        gd = d_df.groupby("drop_id")["drop_cnt"].first()
        cnt_all[gd.index.to_numpy()] = gd.to_numpy()
    vi = lambda df: df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    ci = lambda df: df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    pi = lambda df: df["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()

    b_tr_all = _make_tensors_v9(tr_e, vi(tr_e), ci(tr_e), pi(tr_e))
    b_te_all = _make_tensors_v9(te_e, vi(te_e), ci(te_e), pi(te_e))
    if mode in ("disp10", "all_safe"):
        b_tr_all["disp_mat"] = torch.tensor(_make_disp_mat_v10(tr_e))
        b_te_all["disp_mat"] = torch.tensor(_make_disp_mat_v10(te_e))
    n_disp = int(b_tr_all["disp_mat"].shape[1])
    prev_idx_full = np.concatenate([tr_e["cs_prev_idx"].to_numpy(np.int32), te_e["cs_prev_idx"].to_numpy(np.int32)])
    b_full_all = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}

    y_t = torch.tensor(y, dtype=torch.float32)
    tr_m_np, va_m_np = folds != 0, folds == 0
    tr_m, va_m = torch.tensor(tr_m_np), torch.tensor(va_m_np)
    b_tr = {k: v[tr_m] for k, v in b_tr_all.items()}
    b_va = {k: v[va_m] for k, v in b_tr_all.items()}
    yt_tr, yt_va = y_t[tr_m], y_t[va_m]
    rid_tr = tr_e.loc[tr_m_np, "rider_v5_id"].to_numpy()

    class V9Plus(NavapurPhysicsV9):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.use_lerp = mode in ("lerp", "all_safe")
            self.use_lin_it = mode in ("linit", "all_safe")
            self.use_fest = mode in ("fest", "all_safe")
            if self.use_fest:
                self.day_fest_add = nn.Parameter(torch.zeros(meta["n_days"]))
                self.day_fest_prep = nn.Parameter(torch.zeros(meta["n_days"]))
            if self.use_lerp:
                self.cliff_t = nn.Parameter(torch.tensor([6.5, 8.5, 10.5, 12.0, 14.5, 18.0, 22.0]), requires_grad=False)
                self.cliff_trv = nn.Parameter(torch.zeros(7))
                self.cliff_prep = nn.Parameter(torch.zeros(7))

        @staticmethod
        def _lerp(tab, hf):
            u = (hf * 2.0 - 0.5) % 48.0
            i0 = u.long() % 48
            i1 = (i0 + 1) % 48
            t = u - i0.float()
            return (1.0 - t) * tab[i0] + t * tab[i1]

        @staticmethod
        def _lerp_v(tab, veh, hf):
            u = (hf * 2.0 - 0.5) % 48.0
            i0 = u.long() % 48
            i1 = (i0 + 1) % 48
            t = u - i0.float()
            return (1.0 - t) * tab[veh, i0] + t * tab[veh, i1]

        def forward_components(self, b, soft_cross=True, temp=0.08, prev_pred=None, self_pred=None):
            if not (self.use_lerp or self.use_lin_it or self.use_fest):
                return super().forward_components(b, soft_cross, temp, prev_pred, self_pred)
            rx, ry, dx, dy, d_dir = b["rx"], b["ry"], b["dx"], b["dy"], b["d_dir"]
            sr = rx - self._river_x(ry); sd = dx - self._river_x(dy)
            cross = 0.5 * (1.0 - torch.tanh(sr / temp) * torch.tanh(sd / temp)) if soft_cross else (sr * sd < 0.0).float()
            bx = self._river_x(self.by)
            d_via = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6) + torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
            w_b = F.softmax(-d_via / (0.20 if soft_cross else 0.03), dim=1)
            detour = F.relu((w_b * d_via).sum(dim=1) - d_dir)
            d_eff = d_dir + torch.exp(self.log_detour_scale) * cross * detour
            hh, hf = b["hh_int"], b["hour_f"]
            if self.use_lerp:
                cg = torch.sigmoid((hf[:, None] - self.cliff_t[None, :]) / 0.05)
                h_log = self._lerp(self.hh_log_mult, hf) + b["is_wknd"] * self._lerp(self.wknd_hh_log_delta, hf) + self._lerp_v(self.veh_hh_log_delta, b["veh"], hf) + cg @ self.cliff_trv
            else:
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
            ve_full = torch.cat([torch.zeros(1), self.veh_rain_delta])
            day_tot = (self.day_log_mult[b["day_idx"]] + is_am * self.day_am_log_delta[b["day_idx"]] + is_pm * self.day_pm_log_delta[b["day_idx"]]) * (1.0 + ve_full[b["veh"]] + self.rider_rain_delta[rid])
            toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll + self.veh_cross_toll[b["veh"]] + self.rain_cross_toll * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0)
            r_pace = self.rider_log_pace[rid] + self.rider_sub_pace[rsub] + eve_gate * self.rider_eve_pace[rid]
            travel = d_eff * torch.exp(self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route) + cross * toll_b
            q_lin = b["q_mat"] @ self.w_q
            q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))
            rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
            pm_log = (self._lerp(self.prep_hh_log_mult, hf) + b["is_wknd"] * self._lerp(self.prep_wknd_mult_delta, hf)) if self.use_lerp else (self.prep_hh_log_mult[hh] + b["is_wknd"] * self.prep_wknd_mult_delta[hh])
            f_add = 0.0
            if self.use_fest:
                fg = torch.sigmoid((hf - 16.95) / 0.14) * torch.sigmoid((22.5 - hf) / 0.30)
                pm_log = pm_log + fg * self.day_fest_prep[b["day_idx"]]
                f_add = fg * self.day_fest_add[b["day_idx"]]
            if self.use_lin_it:
                it_c = b["items"].clamp(-1.0, 5.0)  # cap at items=7!
                it_fac = (1.0 + self.alpha_item * it_c).clamp(0.5, 1.8)
            else:
                it_fac = torch.exp((self.alpha_item * b["items"]).clamp(-0.6, 0.9))
            prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.9)) * it_fac
            ps = self.w_disp_p_scale[b["part"]]
            disp_eff = ps * (b["disp_mat"] @ self.w_disp + self.b_disp_idle_day * b["disp_mat"][:, 2] * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0))
            if prev_pred is not None:
                rem = prev_pred - b["cs_dt_prev"]
                disp_eff = disp_eff + ps * (self.b_disp_busy_prev * F.relu(rem - 5.0) + self.b_disp_busy_step * torch.sigmoid((rem - 10.0) / 3.0))
            if self_pred is not None:
                ng = b["cs_dt_next"] - self_pred
                disp_eff = disp_eff + ps * b["has_next"] * (self.b_next_gap_step * (torch.sigmoid(ng / 4.0) - 0.5) * torch.exp(-F.relu(ng) / 90.0) + self.b_next_gap_decay * torch.sigmoid((-ng - 5.0) / 6.0))
            phb = (self._lerp(self.prep_hh_bias, hf) + b["is_wknd"] * self._lerp(self.prep_wknd_hh_delta, hf) + cg @ self.cliff_prep) if self.use_lerp else (self.prep_hh_bias[hh] + b["is_wknd"] * self.prep_wknd_hh_delta[hh])
            handover = self.drop_bias[b["drop_id"]] + self.rider_bias[rid] + self.rider_sub_bias[rsub] + self.b_items_add * b["items"] + self.b_cod * b["is_cod"] + self.b_p2_miss * b["is_p2_miss"] + phb + eve_gate * self.rest_eve_bias[b["rest_id"]]
            pred_lin = prep_rest + q_tot + handover + hub_add + travel + disp_eff + f_add
            pred = pred_lin + F.softplus(self.b_floor_soft) * F.softplus((12.0 - pred_lin) / 2.5)
            return {"pred": pred}

        def reg_loss(self, n_train):
            r = super().reg_loss(n_train)
            if self.use_fest:
                r = r + (1.0 / n_train) * (10.0 * (self.day_fest_add ** 2).sum() + 25.0 * (self.day_fest_prep ** 2).sum())
            if self.use_lerp:
                r = r + (1.0 / n_train) * (15.0 * (self.cliff_trv ** 2).sum() + 15.0 * (self.cliff_prep ** 2).sum())
            return r

    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    t0 = time.time()
    m = V9Plus(meta["n_rest"], meta["n_drop"], int(meta["n_rider_v5"]), int(meta["n_rider_sub"]), meta["n_days"], len(QUEUE_COLS), n_disp)
    r_ids = {id(m.knot_x), id(m.by)}
    opt = torch.optim.Adam([{"params": [p for p in m.parameters() if id(p) not in r_ids], "lr": 0.10}, {"params": [m.knot_x, m.by], "lr": 0.025}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)
    pp_tr = sp_tr = pp_va = sp_va = None; w_tr = None

    def ref():
        nonlocal pp_tr, sp_tr, pp_va, sp_va
        with torch.no_grad():
            pf = m.forward(b_full_all, soft_cross=False).numpy()
            pp = np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32)
            ppt, spt = torch.tensor(pp), torch.tensor(pf.astype(np.float32))
            pp_tr, sp_tr = ppt[:n_tr][tr_m], spt[:n_tr][tr_m]
            pp_va, sp_va = ppt[:n_tr][va_m], spt[:n_tr][va_m]

    best_va, best_st = 1e9, None
    for step in range(n_steps):
        if step == 100: snap_river_knots_infold(m, b_tr, yt_tr, pp_tr, sp_tr)
        if step in (140, 260, 380): ref()
        if step in (180, 300, 420):
            with torch.no_grad():
                ptr = m.forward(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr).numpy()
                w_tr = compute_hetero_weights(y[tr_m_np] - ptr, rid_tr, ptr, power=1.0, student_df=0.0)
        if step == 260 and w_tr is not None: snap_river_knots_infold(m, b_tr, yt_tr, pp_tr, sp_tr, w_tr=w_tr)
        temp = 0.25 * (0.08 ** (step / (n_steps - 1)))
        opt.zero_grad()
        pred = m(b_tr, soft_cross=True, temp=temp, prev_pred=pp_tr, self_pred=sp_tr)
        sq = (pred - yt_tr) ** 2
        ((w_tr * sq).mean() if w_tr is not None else sq.mean()).add(m.reg_loss(float(tr_m_np.sum()))).backward()
        opt.step(); sched.step()
        if (step + 1) % 80 == 0 or step == n_steps - 1:
            with torch.no_grad():
                vr = float(torch.sqrt(F.mse_loss(m.forward(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va), yt_va)))
                if vr < best_va: best_va, best_st = vr, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_st); m.eval(); ref()
    with torch.no_grad():
        p_tr = m.forward(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr).numpy()
        p_va = m.forward(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va).numpy()
        db = m.drop_bias.numpy()
    d_tr, d_va = tr_e.loc[tr_m_np, "drop_id"].to_numpy(), tr_e.loc[va_m_np, "drop_id"].to_numpy()
    ss_va, _, _ = exact_hier_ss_em(y[tr_m_np] - (p_tr - db[d_tr]), d_tr, cnt_all, d_va, meta["n_drop"], float(np.var(y[tr_m_np] - p_tr)))
    p_va_ss = (p_va - db[d_va]) + ss_va
    sc = score_oof(y[va_m_np], p_va_ss, tr_e.loc[va_m_np, "partner"])
    print(f"  [{mode:8s}] f0 HierSS={sc['overall']:.5f} | P1={sc['P1_YMD']:.4f}, P2={sc['P2_DMY']:.4f}, P3={sc['P3_ISO']:.4f} ({time.time()-t0:.1f}s)")


def main():
    print("Benchmark v9_physics f0 HierSS = 5.00344 | P1=4.8959, P2=5.1111, P3=5.0629")
    for mode in ("lerp", "linit", "fest", "disp10"):
        run_one(mode, n_steps=560)


if __name__ == "__main__":
    main()
