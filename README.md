# IIT Guwahati — AI Confluence 2026: Navapur Food Delivery Time

**Task:** Tabular regression predicting `delivery_minutes` | **Metric:** RMSE (lower is better)  
**Validation:** Fixed 5-Fold `StratifiedKFold` (`partner × target decile`, `SEED=42`) | **External Data:** None (100% fair-play compliant)

---

## Key Forensic Discoveries (12 Hidden Structural Mechanisms of Navapur)

Adversarial validation confirmed `train.csv` (77,382 rows) and `test.csv` (33,061 rows) are a **uniform random 70/30 order split** across all 120 days (`2026-10-01` → `2027-01-28`, feature AUC = `0.5020`, ID AUC = `0.5027`).

1. **Three merged partner systems (100% separable via `order_time` regex):**
   - `P1_YMD` (48.1%): `YYYY-MM-DD HH:MM:SS` (IST), 6dp coords, 0.1 ratings, integer `order_value`, 100% `rider_age`.
   - `P2_DMY` (40.9%): `DD-MM-YYYY HH:MM` (IST, rounded to 5-min), 5dp coords, 0.5-step ratings, **25.4% missing `rider_age` (tied to specific riders, not random row masking — `rating=3.5` is 100% missing while `5.0` is 8.9%)**.
   - `P3_ISO` (11.0%): `YYYY-MM-DDTHH:MM:SSZ` (**UTC → shifted +05:30 IST**; aligns breakfast/lunch/dinner demand peaks and yields `+0.800` daily cross-partner weather correlation with `P1_YMD`).
   - Vehicle (`Bike`, `Scooty`, `EV`, `E-SCOOTER`, `electric_scooter`, `Cycle`) and payment (`CASH`, `CASH_ON_DELIVERY`, `COD`) aliases harmonized cleanly.
2. **Latent restaurant & kitchen entities:** ~10 m isotropic GPS jitter hides **814 pure partner restaurants** (45 m DBSCAN + rating gap > 0.15; 100% test coverage) and **545 physical shared kitchens**.
3. **Exact 3-bridge meandering river:** A **25-knot smoothing-spline river** (snapped strictly inside each training fold via exact 1D discrete coordinate descent to escape plateau traps) locates 3 bridges ~9 km apart (`detour_scale ≈ 0.995`). Bicycles pay extra bridge-crossing toll (`+1.52 min`) and rain adds crossing delay (`+2.44 min`).
4. **Trimodal unobserved weather/event days:** **19 full-day rain days** (~1.50× travel slowdown; `bicycle` is **32% less rain-sensitive** than moto/scooter/EV), **6 evening festival days** (`2026-10-20`, `10-25`, `11-07`, `11-22`, `12-25`, `12-31`), and **95 clear days**.
5. **Exact half-hour clock cliffs (48 half-hour bins across all 3 partners):** Sharp transitions at **`06:30` (`+0.92 min`), `08:30` (`+1.48 min`), `10:30` (`-1.49 min`), and `14:30 IST` (`-3.91 min` cliff; up to `-5.93 min` on `P3_ISO`)** — lunch prep rush runs `12:00–14:30`, dinner prep rush `19:00–22:00`.
6. **Six evening congestion Gaussian hubs (17:50–21:55 IST)** covering pickup, drop, and route delays on the West bank.
7. **Multiplicative `items_count` in cooking prep:** `+0.31` / `+0.76` / `+1.69 min/item` across low/mid/high prep terciles — explains why `P3_ISO` (`+1.53`) and `Biryani`/`Chinese` have much steeper item slopes than `Desserts` (`+0.17`).
8. **Causal per-restaurant nonlinear kitchen queues:** Strictly preceding orders `[t-15m, t)` matter (future orders = `~0` effect), with restaurant-specific scaling (`rest_q_scale`).
9. **Bimodal gated-complex `drop_id` delays:** 2,756 drop clusters (50 m DBSCAN) split cleanly into normal (`~83%`, `0 min`) vs gated complexes (`~17%`, **`+7.9 min`**) with a near-empty gap at `+3.5 min`. Gated probability scales sharply with `log(drop_cnt)` (`~1–4%` on small drops vs **`24.4%`** on dense complexes), modeled via a **free-`mu0` Hierarchical Spike-and-Slab EM** (`a ≈ -5.59, b ≈ +0.76`).
10. **Exact 9-week periodic `rider_rating` cycle:** `rating(week) = r0 + 0.06 · sin(2π · wk / 9 + φ)`, period **`P = 9.00 weeks`**, amplitude **`A = 0.0600`**, stepping strictly on `day_idx % 7 == 0`. Naive `(vehicle, age, rating)` keys fragmented 13 `P3_ISO` riders into 101 pseudo-riders!
11. **Within-day Markov GPS dispatch & Hungarian `P2` unmixing:** Consecutive same-rider orders exhibit **`corr(rx_t, dx_prev) = +0.878`** (median jump `2.27 km` vs `11.87 km` across days). This resolves **6,197 colliding `P1_YMD` orders** (`144 → 74` riders) and enables **unsupervised daily Hungarian bipartite matching** across 10 merged `P2_DMY` groups (`19,472` rows, cutting median jump `dt < 60m` from **`5.53 km → 1.93 km`**).
12. **Live dispatch idle/busy gap & bimodal speed mode:** Tight busy gaps (`dt_prev ≤ 5m`: `+2.25 min`), warm optimal window (`45–60m`: `-0.73 min`), long idle gaps (`> 1,500m`: `+3.60 min`), deadhead distance (`+0.25 min/km`), and `next_gap` censoring (`+2.0 min` step at `0.0`) interact with **10–13 riders** exhibiting a bimodal `0.28×` vs `1.00×` speed mode (zero-gap between `1.1×` and `1.5×`).

![Learned River, Half-Hour Clock Cliffs & Bimodal Drop Delays](reports/figures/10_river_clock_cliffs_and_drops.png)
![Hungarian P2 Unmixing, Dispatch Law & Bimodal Speed Mode](reports/figures/11_dispatch_chains_and_bimodal.png)

---

## Critical Anti-Leakage Safeguard

During Level-2 residual stacking on K-fold out-of-fold predictions (`oof_v8_hier`), a paranoid leakage audit caught a subtle cross-fold negative-echo artifact: high-cardinality entity IDs and in-fold residual target encodings (`eb_*`) showed `corr(r_va, eb_rest_res) = -0.1863` (caused by folds `k ≠ f` fitting `v8` using fold `f`), falsely inflating CV while degrading private LB generalization.

**Fix:** All Level-2 models strictly exclude entity IDs, `eb_*` residual target encodings, entity-identifying counts/ages/ratings, and individual entity parameter vectors (`ph_rest_b`, `ph_r_bias`, etc.) — retaining **93 pure unsupervised features** whose CV delta (`-0.0467`) matched single-fold zero-echo validation (`-0.0468`) to `0.00014` RMSE.

---

## 5-Fold Stratified CV Progression (`RMSE`, lower is better)

| Model | Overall | P1_YMD | P2_DMY | P3_ISO | Notes |
|---|---:|---:|---:|---:|---|
| Constant Mean | `18.5123` | — | — | — | Training fold mean |
| `v0_starter_lr` | `17.9026` | `17.0503` | `16.8186` | `24.2891` | 9 raw numeric columns |
| `v0_harmonized_lgbm` | `6.8239` | `6.7496` | `6.7229` | `7.4856` | Harmonized partner/IST/veh/pay + haversine |
| `v3_fourier` | `5.9053` | `5.7456` | `5.8826` | `6.6315` | Fourier 3-bridge river + entities + weather |
| `v8_physics` | `5.0063` | `4.8195` | `5.1674` | `5.1947` | 25-knot snapped spline + 48-hh + Markov `P1` + Hungarian `P2` + dispatch + SS-EM |
| `v8_hier_em` | `5.0011` | `4.8115` | `5.1648` | `5.1911` | + Hierarchical `pi(drop_cnt)` Spike-and-Slab EM |
| `l2_lgbm_clean` | `4.9479` | `4.7526` | `5.1113` | `5.1618` | ZERO-ECHO 3-seed LightGBM residual (93 feats) |
| `l2_catboost_clean` | `4.9451` | `4.7494` | `5.1089` | `5.1591` | ZERO-ECHO 2-seed CatBoost residual (low-card cats) |
| `l2_xgb_clean` | `4.9501` | `4.7561` | `5.1129` | `5.1612` | ZERO-ECHO 2-seed XGBoost `hist` residual |
| `l2_resnet_clean` | `4.9595` | `4.7663` | `5.1218` | `5.1689` | ZERO-ECHO 3-seed PyTorch Tabular ResNet residual |
| **Final SLSQP Ensemble** | **`4.9424`** | **`4.7477`** | **`5.1057`** | **`5.1542`** | Nested-CV simplex (`0.542` CB + `0.261` ResNet + `0.197` LGBM; safe `[6, 250]` bounds) |

![CV Progression Ladder](reports/figures/12_cv_progression_ladder.png)

---

## Repository Structure

```text
├── requirements.txt
├── notebooks/
│   └── Navapur_Winning_Solution_AIC2026.ipynb   # Standalone Colab/Kaggle/local notebook (Run All)
├── src/
│   ├── config.py, utils.py, baseline.py
│   ├── entities.py, build_entities_v3.py, build_entities_v4.py
│   ├── structural_v1.py .. structural_v8.py
│   ├── post_em_v8.py
│   ├── level2_features.py, train_level2_clean.py
│   ├── ensemble_and_submit.py
│   ├── make_final_figures.py, build_notebook.py, verify_notebook.py
│   └── (forensic EDA & diagnostic scripts)
└── reports/
    ├── cv_log.jsonl                             # Clean chronological CV audit log
    └── figures/                                 # Discovery plots 01–12
```

*(Raw competition CSVs, organizer PDFs, `.venv/`, `submissions/*.csv`, and heavy `artifacts/*` binaries are excluded via `.gitignore`.)*

---

## Exact Reproduction Instructions

### Option A — Single Notebook (Google Colab / Kaggle / Local)
1. Open [`notebooks/Navapur_Winning_Solution_AIC2026.ipynb`](notebooks/Navapur_Winning_Solution_AIC2026.ipynb).
2. On Colab, select **Runtime → Change runtime type → T4 GPU** (recommended: ~7–10 min end-to-end).
3. Attach or upload `train.csv`, `test.csv`, `sample_submission.csv` (auto-detected across `/kaggle/input/`, `/content/dataset/`, and `./dataset/`).
4. Click **Run All** → writes validated `submission_FINAL_ensemble.csv` and `submission_BACKUP_v8_hier.csv` (`33,061` rows, exact ID order, `~0.47 MB`).

### Option B — Local Modular CLI
```bash
pip install -r requirements.txt
# Place train.csv, test.csv, sample_submission.csv in dataset/
python -u -m src.entities
python -u -m src.build_entities_v3
python -u -m src.build_entities_v4
python -u -m src.structural_v8 --steps 520 --tag v8_physics
python -u -m src.post_em_v8
python -u -m src.train_level2_clean --comp v8_hier --models lgbm,catboost,xgb,resnet
python -u -m src.ensemble_and_submit
python -u -m src.make_final_figures
```
