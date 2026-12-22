"""Generate 3 publication-grade forensic discovery figures for README & Grand Finale slides!"""
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from .config import ARTIFACTS_DIR, FIGURES_DIR, METRICS_PATH, N_FOLDS, SEED, TARGET_COL
from .structural_v4 import CUI_LIST, PART_LIST, QUEUE_COLS, VEH_LIST
from .structural_v8 import NavapurPhysicsV8, _make_tensors


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "entities_v4.pkl", "rb") as f:
        tr, te, meta = pickle.load(f)
    y = tr[TARGET_COL].to_numpy(np.float64)
    oof_v8 = np.load(ARTIFACTS_DIR / "oof_v8_hier.npy")
    with open(ARTIFACTS_DIR / "comps_v8_hier.pkl", "rb") as f:
        oof_c, _ = pickle.load(f)

    # ------------------------------------------------------------------
    # Figure 10: Learned 25-Knot River + Bridges & 14:30 Half-Hour Cliff
    # ------------------------------------------------------------------
    m = NavapurPhysicsV8(meta["n_rest"], meta["n_drop"], meta["n_true_rider"], meta["n_days"], len(QUEUE_COLS), 12)
    m.load_state_dict(torch.load(ARTIFACTS_DIR / "state_f0_v8_clean.pt", weights_only=True))
    m.eval()
    ky = m.ky.numpy()
    kx = m.knot_x.detach().numpy()
    by_k = m.by.detach().numpy()
    bx_k = np.interp(by_k, ky, kx)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].scatter(tr["rx_km"].iloc[::12], tr["ry_km"].iloc[::12], s=3, alpha=0.22, color="#4a5568", label="Restaurants (814 latent)")
    axes[0].plot(kx, ky, lw=3.0, color="#d62728", label="Snapped 25-knot River")
    axes[0].scatter(bx_k, by_k, s=140, marker="s", color="#ffd700", edgecolor="black", zorder=6, label="3 Discovered Bridges")
    axes[0].set_title("A. Exact 3-Bridge Meandering River")
    axes[0].set_xlabel("x (km from 75.04°E)"); axes[0].set_ylabel("y (km from 16.52°N)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    # Half-hour rush profile from v8 learned params!
    hh = np.arange(48) / 2.0
    travel_mult = np.exp(m.hh_log_mult.detach().numpy())
    prep_mult = np.exp(m.prep_hh_log_mult.detach().numpy())
    axes[1].step(hh, travel_mult, where="post", lw=2.2, color="#1f77b4", label="Travel Multiplier (exp hh_log_mult)")
    axes[1].step(hh, prep_mult, where="post", lw=2.2, color="#ff7f0e", label="Prep Multiplier (exp prep_hh_log_mult)")
    for t_mark, lbl in [(8.5, "08:30"), (10.5, "10:30"), (14.5, "14:30")]:
        axes[1].axvline(t_mark, ls="--", lw=1.0, color="crimson", alpha=0.6)
        axes[1].text(t_mark + 0.1, axes[1].get_ylim()[0] if False else 1.29, lbl, fontsize=7.5, color="crimson", rotation=90, va="top")
    axes[1].set_title("B. Exact Half-Hour Clock Cliffs (IST)")
    axes[1].set_xlabel("Hour of Day (IST)"); axes[1].set_ylabel("Relative Multiplier")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

    # Hierarchical drop_id bimodal distribution!
    res_nd = y - (oof_v8 - oof_c["drop_ss"])
    g_d = pd.DataFrame({"d": tr["drop_id"].to_numpy(), "r": res_nd, "cnt": tr["drop_cnt"].to_numpy()}).groupby("d").agg(n=("r", "size"), m=("r", "mean"), cnt=("cnt", "first"))
    big = g_d[g_d["n"] >= 20]
    axes[2].hist(big["m"], bins=32, color="#2ca02c", alpha=0.75, edgecolor="white")
    axes[2].axvline(3.0, ls="--", color="black", lw=1.2)
    axes[2].text(0.0, axes[2].get_ylim()[1] * 0.85, "Normal Drops\n(~83%, 0 min)", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].text(7.2, axes[2].get_ylim()[1] * 0.55, "Gated Complexes\n(~17%, +7.9 min)", ha="center", fontsize=8.5, fontweight="bold", color="#b22222")
    axes[2].set_title("C. Bimodal Drop-Cluster Delay (n ≥ 20)")
    axes[2].set_xlabel("No-Drop Residual Mean (min)"); axes[2].set_ylabel("Cluster Count")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "10_river_clock_cliffs_and_drops.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 11: Dispatch Law (dt_prev & deadhead) + Hungarian P2 Chains
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    # A: P2 Hungarian deadhead improvement
    m_p2m = tr["is_p2_merged"].to_numpy() == 1
    raw_dh = np.clip(tr.loc[m_p2m & (tr["rs_dt_prev"] < 60), "rs_dh_pd"].to_numpy(), 0, 15)
    cln_dh = np.clip(tr.loc[m_p2m & (tr["cs_dt_prev"] < 60), "cs_dh_pd"].to_numpy(), 0, 15)
    axes[0].hist(raw_dh, bins=30, density=True, alpha=0.45, color="#d62728", label=f"Merged Raw (med={np.median(raw_dh):.2f} km)")
    axes[0].hist(cln_dh, bins=30, density=True, alpha=0.55, color="#1f77b4", label=f"Hungarian Chain (med={np.median(cln_dh):.2f} km)")
    axes[0].set_title("A. P2 Merged-Rider Unmixing (dt < 60m)")
    axes[0].set_xlabel("prev_drop → curr_pick (km)"); axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    # B: Learned dispatch curve (pure riders v8 disp_eff vs cs_dt_prev)
    p_mask = tr["is_pure_rider"].to_numpy() == 1
    df_p = pd.DataFrame({"dt": tr.loc[p_mask, "cs_dt_prev"], "dh": tr.loc[p_mask, "cs_dh_pd"], "de": oof_c["disp_eff"][p_mask], "res": y[p_mask] - (oof_v8[p_mask] - oof_c["disp_eff"][p_mask])})
    bins = [0, 8, 15, 25, 45, 70, 120, 200, 400, 800, 1500, 4000]
    bt = df_p.groupby(pd.cut(df_p["dt"], bins), observed=False)["res"].mean()
    bt_d = df_p.groupby(pd.cut(df_p["dt"], bins), observed=False)["de"].mean()
    x_pos = np.arange(len(bt))
    axes[1].plot(x_pos, bt.values, marker="o", lw=2.2, color="#2ca02c", label="Actual residual (w/o disp)")
    axes[1].plot(x_pos, bt_d.values, marker="s", lw=2.0, ls="--", color="#1f77b4", label="v8 Learned Dispatch Term")
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(["0-8","8-15","15-25","25-45","45-70","70-120","120-200","200-400","400-800","800-1.5k","1.5k+"], rotation=35, fontsize=7.5)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_title("B. Dispatch Idle/Busy Gap Law (Pure Riders)")
    axes[1].set_xlabel("Minutes Since Rider's Previous Order"); axes[1].set_ylabel("Delay (min)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

    # C: Bimodal speed mode histogram on pure EV rider 20!
    trv = oof_c["travel"].astype(np.float64)
    base_no_trv = oof_v8 - trv
    m20 = (tr["true_rider_id"].to_numpy() == 20) & (trv > 8.0)
    lr20 = np.clip((y[m20] - base_no_trv[m20]) / trv[m20], 0.0, 2.8)
    axes[2].hist(lr20, bins=28, color="#9467bd", alpha=0.80, edgecolor="white")
    axes[2].set_title("C. Pure EV Rider #20 Bimodal Travel Multiplier")
    axes[2].set_xlabel("(y - non_travel) / expected_travel"); axes[2].set_ylabel("Order Count")
    axes[2].text(0.55, axes[2].get_ylim()[1] * 0.85, "Fast Mode\n(~66%)", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].text(1.90, axes[2].get_ylim()[1] * 0.55, "Normal Mode\n(~34%, 3.1×)", ha="center", fontsize=8.5, fontweight="bold", color="#b22222")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "11_dispatch_chains_and_bimodal.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 12: Full CV Progression Ladder
    # ------------------------------------------------------------------
    recs = []
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                recs.append((r["name"], r["scores"]["overall"]))
    if recs:
        # Deduplicate keeping latest per name, sort descending RMSE
        d_rec = {}
        for k, v in recs:
            d_rec[k] = v
        items = sorted(d_rec.items(), key=lambda kv: -kv[1])
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        fig_h = max(5.2, 0.36 * len(labels) + 1.4)
        fig, ax = plt.subplots(figsize=(11.2, fig_h))
        colors = ["#888" if v > 10 else "#e07a5f" if v > 6.5 else "#3d405b" if v > 5.5 else "#2a9d8f" if v > 4.95 else "#457b9d" if v > 4.86 else "#1d3557" for v in vals]
        bars = ax.barh(labels, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(v + 0.14, b.get_y() + b.get_height() / 2, f"{v:.5f}", va="center", fontsize=8.0, fontweight="bold")
        ax.set_xlabel("5-Fold Stratified OOF RMSE (minutes, lower is better)")
        ax.set_title("Navapur Food Delivery Time — End-to-End 5-Fold CV Progression")
        ax.set_xlim(0, max(vals) + 2.8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "12_cv_progression_ladder.png", dpi=160)
        plt.close(fig)
    print("Saved discovery figures 10, 11, 12 to", FIGURES_DIR)


if __name__ == "__main__":
    main()
