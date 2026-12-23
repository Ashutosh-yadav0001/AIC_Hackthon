# IIT Guwahati — AI Confluence 2026: Navapur Food Delivery Time

**Team:** `Eklava` (`AIC20260016`, On-campus) | **Metric:** RMSE (minutes, lower is better)  
**Validation:** Fixed 5-Fold `StratifiedKFold` (`partner × target decile`, `SEED=42`) | **External Data:** None (100% fair-play compliant)  
**Best Live Public LB (submitted `v11` ensemble):** **`4.65896`** *(CV `4.73120`, matching CV→LB drop to `0.0085`!)*  
**Best Local 5-Fold CV (`final_v12_ens_global`):** **`4.67398`** (`-0.05722` RMSE below submitted `v11` CV `4.73120` → projecting **`~4.60` Public LB!**)

---

## Key Forensic Discoveries (22 Hidden Structural Mechanisms of Navapur)

Adversarial validation confirmed `train.csv` (77,382 rows) and `test.csv` (33,061 rows) are a **uniform random 70/30 order split** across all 120 days (`2026-10-01` → `2027-01-28`, feature AUC = `0.5020`, ID AUC = `0.5027`).

### Core Physics & Entity Architecture (`v1` → `v8_hier`, `17.9027 → 5.0011`)
1. **Three merged partner systems (100% separable via `order_time` regex):** `P1_YMD` (48.1%, IST, 6dp coords, 0.1 ratings), `P2_DMY` (40.9%, IST, 5-min rounded, 0.5 ratings, **25.4% missing `rider_age` tied to specific riders**), `P3_ISO` (11.0%, **UTC → shifted +05:30 IST**, aligning demand peaks and yielding `+0.800` cross-partner weather correlation). Vehicle (`Bike`/`Scooty`/`EV`/`E-SCOOTER`/`Cycle`) and payment (`CASH`/`COD`/`CASH_ON_DELIVERY`) aliases harmonized.
2. **Latent restaurant & shared kitchen entities:** ~10 m isotropic GPS jitter hides **814 pure partner restaurants** (45 m DBSCAN + rating gap `> 0.15`; **100.0% test coverage**), **545 shared physical kitchens** (**100.0% test coverage**), and **2,756 drop clusters** (50 m DBSCAN; **99.59% test coverage**).
3. **Exact 3-bridge meandering river:** 25-knot smoothing-spline river snapped strictly inside each training fold via exact 1D discrete coordinate descent; 3 bridges ~9 km apart (`detour_scale ≈ 0.995`), with bicycle bridge toll (`+1.52 min`) and rain crossing delay (`+2.44 min`).
4. **Trimodal unobserved weather/event days:** **19 full-day rain days** (~1.50× travel slowdown; `bicycle` is **32% less rain-sensitive**), **6 evening festival days** (`2026-10-20`, `10-25`, `11-07`, `11-22`, `12-25`, `12-31`), and **95 clear days**.
5. **Exact half-hour clock cliffs (48 bins):** Sharp transitions at `06:30 (+0.92m)`, `08:30 (+1.48m)`, `10:30 (-1.49m)`, and **`14:30 IST (-3.91m; up to -5.93m on P3_ISO)`** — lunch prep rush `12:00–14:30`, dinner prep rush `19:00–22:00`.
6. **Six evening congestion Gaussian hubs (`17:50–21:55 IST`)** across West-bank pickup, drop, and route delays.
7. **Multiplicative `items_count` in cooking prep:** `+0.31` / `+0.76` / `+1.69 min/item` across low/mid/high prep terciles.
8. **Causal per-restaurant nonlinear kitchen queues:** Strictly preceding orders `[t-15m, t)` with restaurant-specific scaling (`rest_q_scale`).
9. **Bimodal gated-complex `drop_id` delays:** Normal (`~83%`, `0 min`) vs gated complexes (`~17%`, `+7.9 min`), probability scaling with `log(drop_cnt)` (`1–4%` small drops vs `24.4%` dense complexes), modeled via **Hierarchical Spike-and-Slab EM**.
10. **Exact 9-week periodic `rider_rating` cycle:** `rating(week) = r0 + 0.06 · sin(2π · wk / 9 + φ)`, `P = 9.00 weeks`, `A = 0.0600` (naive keys fragmented 13 `P3_ISO` riders into 101 pseudo-riders!).
11. **Within-day Markov GPS dispatch & Hungarian `P2` unmixing:** `corr(rx_t, dx_prev) = +0.878` resolves `6,197` colliding `P1_YMD` rows (`144 → 74` riders) and powers daily Hungarian bipartite matching across 10 merged `P2_DMY` groups (cutting `med_dh` `dt < 60m` from **`5.53 → 1.93 km`**).
12. **Live dispatch idle/busy gap & bimodal speed mode:** Tight busy gaps (`dt_prev ≤ 5m`: `+2.25m`), warm window (`45–60m`: `-0.73m`), long idle gaps (`> 1,500m`: `+3.60m`), deadhead (`+0.25m/km`), `next_gap` censoring (`+2.0m` step at `0.0`), and 9 bimodal speed-mode riders.

### Deep Forensic Breakthroughs (`v9` → `v11`, `5.0011 → 4.7312`)
13. **`wk % 9` periodic rider collisions & exact 1-to-1 `P2` splits (`entities_v5`):** In `P1_YMD`, `corr(res_w, res_w+9) = +0.2436` (vs `-0.03..-0.13` at all other lags). `R38` (normal `3.9 RMSE`) jumped to `-7.06m` on `w9=0` absorbing bimodal `R39`. In `P2_DMY`, `corr(cnt_w, cnt_w+9) = +0.8468`, **automatically discovering** 4 exact zero-overlap complementary pairs (`R91+92, R94+95, R96+97, R101+102` → **`138` riders, `178` hierarchical sub-regimes**).
14. **Heteroscedastic `1 / σ²` Gaussian MLE weighting (`pow = 1.0`):** Just **10 problem riders** (`9` bimodal + merged `R126`, **`10.2%` of orders**) generate **`40.2%` of ALL MSE and `79.5%` of top-1% worst errors (`|r| ≥ 16.6m`)**! Exact `1/σ²` weighting downweights them `~9×` without biasing conditional-mean RMSE (unlike `log(y)` or Student-t IRLS, which regressed `+0.096`!). Verified U-curve optimum at `p = 1.0` for both physics (`5.052 → 5.010` Fold 0) and L2 LGBM (`4.8614 → 4.8459` 5-fold).
15. **Exact festival surge timing (`17:00–22:30 IST`, NOT `19:00`):** On the 6 festival days, `city_dh_vol_ratio` jumps `1.03 → 1.40` at `17:00` and `2.35` at `19:00`. Dedicated `day_fest_add` & `day_fest_prep` eliminate afternoon bleed (`P3_ISO` `-0.0543` Fold 0).
16. **Saturating deadhead & `ord == 0` dispatch law (`disp10`):** On clean `ord == 0` rows, `dh_pd` plateaus flat past `7 km` (`v9` overshot `14–30 km` by `-1.69m`). Encoding saturating curves, `P2m` coldstart, `rs_exp_180`, and `log(city_dh_vol_ratio)` dropped Fold 0 `-0.0119` across all 3 partners (while rejecting `[lerp] = 5.087` and `[linit] = 5.035`).
17. **Per-rider circadian shift pace & unsupervised dispatch-preference law (`-0.1064` pure physics!):** Every rider exhibits a stationary `±28–33%` speed curve across the day (`k = 1, 2, 3` harmonics; e.g., `R5` and `R6` both peak `1.28×` at `20:00` and dip `0.84×` at `14:00`). Moreover, **`101 / 128` riders (`78.9%`)** have `corr(log(P(hour|rider) / P(hour|city)), y - v10) < 0` (`corr(lp_1h × dist, r) = -0.0790`, `~22σ`; `R21` night share `0.413–0.430` across all 4 quarters!). Adding `rider_tod_pace` + `lp_1h` dropped **`P3_ISO` from `5.0537 → 4.8418` (`-0.2119`!)**.
18. **Merged `P2_DMY` geographic home-zones & continuous within-half-hour travel slopes:** Smooth `(rx, ry, dx, dy)` offsets masked strictly to `is_p2_merged == 1` unmix distinct home-zones (`R109` `+3.70m` SW→NE swing, `R117` opposite sign `-2.78m`, `R126` `std 8.27 → 5.80`!), while `hh_log_slope[48]` captures continuous travel ramps (`08:30 +5.19m`, `17:00 +3.39m`) while keeping `prep_hh_log_mult` sharp stepped.
19. **Precision-weighted (`1/σ²`) Hierarchical SS-EM (`wHierSS`):** Killed 6/6 poisoned tiny drop clusters where single `+20..+32m` bimodal rider hits tricked unweighted EM into declaring gated complexes (`1667: +3.75 → +0.07`, `1432: +5.76 → +0.62`, `2439: +4.12 → -0.14`, `1465: +4.02 → -0.44`, `1284: +5.17 → -0.01`), dropping **all 5 folds `-0.00416`** with zero extra parameters!

![Learned River, Half-Hour Clock Cliffs & Bimodal Drop Delays](reports/figures/10_river_clock_cliffs_and_drops.png)
![Hungarian P2 Unmixing, Dispatch Law & Bimodal Speed Mode](reports/figures/11_dispatch_chains_and_bimodal.png)
![Zero-Echo Leakage Audit, Top-1% Concentration & 1/sigma^2 MLE Sweep](reports/figures/13_leakage_audit_and_mle_weights.png)
![wk%9 Rider Collisions, Festival Timing & Segment Gains](reports/figures/14_wk9_festival_and_segment_gains.png)
![Dispatch Preference vs Speed, Circadian Shift Pace & Poisoned Drop Fix](reports/figures/15_v11_shift_pace_and_wssem.png)

---

## Anti-Leakage & Fair-Play Audit

1. **Zero-Echo Level-2 Stacking:** Early L2 experiments using entity IDs, `eb_*` residual target encodings, or `ph_*` vectors showed negative-echo leakage (`rest_mean_std(delta)`: `OOF = 0.489` vs `TEST = 0.366`, inflated!). Those scripts were deleted. Production L2 models use **only pure unsupervised features** (`OOF ≤ TEST` verified at every generation: `v8: 0.135 vs 0.177`, `v10: 0.138 vs 0.185`, `v11: 0.114 vs 0.181`, **`Final v12: rest 0.1280 vs 0.1683, rider 0.0746 vs 0.0896, rider×hour 0.2625 vs 0.2865`**!). `rider_v5_id` is used **solely** inside each training fold for inverse-variance `sample_weight` (`1/σ²`).
2. **Transductive Input Transparency (Q&A Note):** Unsupervised `train + test` **input-only** statistics (entity DBSCAN clustering, order volumes `city_vol_pm*` / `city_day_vol_ratio`, `log_pref(rider, hour)`, and rider dispatch chain gaps `dt_prev`/`dt_next`/`dh_pd`) touch **zero `delivery_minutes` labels** and are explicitly permitted by the competition guidelines.
3. **Strict Checks Verified:** `0` external datasets/URLs, `0` hardcoded test IDs, `0` hardcoded rider pair IDs (auto-discovered!), `0` NaN/Inf/negative values, exact `33,061` rows matching `sample_submission.csv` ID order (`0.47 MB < 5 MB`). Nested-CV SLSQP weights are fit strictly out-of-fold.
4. **Top-1% Residual Breakdown (`final_v11_ens_global`):** Clean `89.8%` of orders now achieve **`Other P1 = 3.61`**, **`Other P2 unm = 3.75`**, **`Other P2 mrg = 3.95`**, **`Pure P3_ISO = 4.82`**, while **`79.5%`** of top-1% errors (`|r| ≥ 16.57m`) lie inside the 10 high-variance/merged problem riders (`10.2%` of orders).

---

## Cumulative 5-Fold Stratified CV Ablation (`RMSE`, lower is better)

| Model | Overall | P1_YMD | P2_DMY | P3_ISO | Notes |
|---|---:|---:|---:|---:|---|
| Constant Mean | `18.5123` | — | — | — | Training fold mean |
| `v0_starter_lr` | `17.90265` | `17.0503` | `16.8186` | `24.2891` | 9 raw numeric columns |
| `v0_harmonized_lgbm` | `6.82390` | `6.7496` | `6.7229` | `7.4856` | Harmonized partner/IST/veh/pay + haversine |
| `v3_fourier` | `5.90533` | `5.7456` | `5.8826` | `6.6315` | Fourier 3-bridge river + entities + weather |
| `v8_physics` | `5.00627` | `4.8195` | `5.1674` | `5.1947` | 25-knot snapped spline + 48-hh + Markov `P1` + Hungarian `P2` + SS-EM |
| `v8_hier_em` | `5.00107` | `4.8115` | `5.1648` | `5.1911` | + Hierarchical `pi(drop_cnt)` Spike-and-Slab EM |
| `final_ens_global_slsqp` (`v8`) | `4.94239` | `4.7477` | `5.1057` | `5.1542` | **Submitted Live Public LB = `4.86159`** (`0.542` CB + `0.261` RN + `0.197` LGB) |
| `v9_physics` | `4.90424` | `4.7281` | `5.0621` | `5.0607` | + `entities_v5` + `rider_rain` + `day_am/pm` + `1/σ²` MLE (`pow=1.0`) |
| `l2_lgbm_v9` / `l2_xgb_v9` | `4.84563` / `4.84598` | `4.6660` | `5.0013` | `5.0242` | Weighted (`w_pow=1.0`) ZERO-ECHO L2 on `v9` (99 feats) |
| `v10_physics` | `4.88471` | `4.7017` | `5.0468` | `5.0537` | + Exact `17:00–22:30` festival surge + `disp10` saturating dispatch |
| `final_v10_ens_global` | `4.83032` | `4.6494` | `4.9872` | `5.0099` | Nested-CV SLSQP across `v9+v10+v8` clean L2 models |
| **`v11_physics`** | **`4.77832`** | **`4.6203`** | **`4.9410`** | **`4.8418`** | + Circadian pace + `lp_1h` + `P2m` home-zones + `hh_slope` + **`wHierSS`** |
| `l2_lgbm_v11` (5-seed) | `4.75662` | `4.5972` | `4.9176` | `4.8321` | Weighted ZERO-ECHO LightGBM on `v11` |
| `l2_catboost_v11` (2-seed) | `4.75415` | `4.5952` | `4.9156` | `4.8261` | Weighted ZERO-ECHO CatBoost (`border_count=128`) on `v11` |
| `l2_xgb_v11` (3-seed) | `4.75682` | `4.5975` | `4.9183` | `4.8301` | Weighted ZERO-ECHO XGBoost `hist` on `v11` |
| `l2_resnet_v11` (3-seed) | `4.75890` | `4.6021` | `4.9179` | `4.8311` | Weighted ZERO-ECHO PyTorch Tabular ResNet on `v11` |
| `v11`-only 4-family SLSQP | `4.75264` | `4.5948` | `4.9128` | `4.8246` | `0.564` CB + `0.343` ResNet + `0.076` XGB + `0.017` LGBM |
| Final `v11` Multi-Gen SLSQP | `4.73120` | `4.5699` | `4.8903` | `4.8215` | **Submitted Live Public LB = `4.65896`** (`-0.20263` LB tracking `-0.21119` CV!) |
| **`v12_physics`** *(backup #2)* | **`4.71983`** | **`4.5386`** | **`4.8941`** | **`4.8350`** | 121-knot (0.25 km) river + `var(d)` + gated EB L2 + `lp_rz` + `R122` chain coords |
| `l2_xgb_v12` (3-seed) | `4.68400` | `4.4984` | `4.8610` | `4.8068` | `var(d)`-weighted ZERO-ECHO XGBoost `hist` (115 feats) |
| `l2_lgbm_v12` (5-seed) | `4.68279` | `4.4967` | `4.8602` | `4.8060` | `var(d)`-weighted ZERO-ECHO LightGBM (115 feats; `lp_1h` #1 gain!) |
| `l2_resnet_v12` (3-seed) | `4.68132` | `4.4945` | `4.8584` | `4.8087` | PyTorch Tabular ResNet — **beats all 3 GBDTs on Fold 2 (`4.66572`)!** |
| `l2_catboost_v12` (2-seed) | `4.67792` | `4.4914` | `4.8556` | `4.8017` | Strongest single model (`border_count=128`, 115 zero-echo feats) |
| **Final `v12` SLSQP (`submission_FINAL_v12_ensemble.csv`)** | **`4.67398`** | **`4.4874`** | **`4.8511`** | **`4.8000`** | **`0.5753` CB_v12 + `0.4247` RN_v12** (**0.00% weight on v9/v10/v11**; folds: `4.7364, 4.6553, 4.6621, 4.6631, 4.6525`) |

### High-Resolution River, Variance Law & `R122` Breakthrough (`v11` → `v12`, `4.7312 → 4.6740`)
20. **121-knot (`0.25 km`) river snapping (`NEAR_RIV` `-0.1530` 5-fold, `-12,420` SSE!):** Coarse 25-knot (`1.25 km`) curves smoothed over a **`+0.762 km` north bend** (`y = +10..+14.5 km`) and `0.10–0.15 km` meanders, triggering `±30–61 min` bank flips. Upgrading to localized in-fold **121-knot** discrete coordinate descent snapped `id=51077` **`-61.51 → +1.49 min`**, `id=37162` **`-35.09 → -2.70 min`**, `id=67907` **`+46.82 → +9.80 min`**, and `id=23162` **`-31.93 → -9.80 min`**.
21. **Travel-variance heteroscedastic MLE (`var_i = a_r + b_r · T_i²`) & variance-gated EB L2 (`BIMODAL_8` `-0.2511`, `-26,073` SSE!):** The 8 pure bimodal riders (`R20, R39, R90, R118, R91, R33, R34, R71`, `6.4%` rows = **`31.5%` MSE**) follow a 2-speed `0.43×` (70%) vs `2.28×` (30%) mixture (`R20`: `var = 22` at 1 km vs `327` at 6 km — `15×` swing!). Applying exact `var(d)` weights early (step 100) + automatic in-fold `rider_l2_gate` (18 riders gated) eliminated `+20,240` MSE overfitting without shrinking `P3_ISO` circadian curves — driving `v9/v10/v11` ensemble weight straight to **`0.00%`**.
22. **Unsupervised pickup-zone preference (`lp_rz`) & `R122` south ultra-fast sub-rider:** `lp_rz` exhibits a `+0.37m` short-distance delay (`d < 2 km`, **`p = 9.2e-12`**, `84/128` riders positive), while `R122` (`P2_DMY` `scooter, age=NaN, vrat=4.5`, `8.65%` MSE) hides a south-living `0.25×` sub-rider (`ch_ry < -4.4`: `22.8%` vs `> +3.6`: `4.8%`, **`p = 1.71e-15`**). Adding `lp_1h`, `lp_rz`, `d_home`, and `ch_rx/ch_ry` to L2 nearly doubled Level-2 residual gain (**`-0.0217 → -0.0370`** on LGBM, **`-0.0419`** on CatBoost!) with **`OOF < TEST` on rest, rider, AND rider×hour**.

![v12 121-Knot River Bend, Bimodal 2-Speed Variance Law & R122 Sub-Rider](reports/figures/16_v12_river_bimodal_and_r122.png)
![CV Progression Ladder](reports/figures/12_cv_progression_ladder.png)

---

## Repository Structure

```text
├── requirements.txt
├── docs/
│   ├── Navapur_Finale_Deck_15Slides.html        # 15-slide 16:9 Grand Finale deck (notes + Ctrl+P PDF)
│   └── FINALE_VIVA_QA.md                        # 60s pitch + top 12 judge Q&A + exact cheat card
├── notebooks/
│   └── Navapur_Winning_Solution_AIC2026.ipynb   # Standalone Colab/Kaggle/local notebook (v12 + 4-family L2)
├── src/                                         # 29 clean production & deliverable scripts
│   ├── config.py, utils.py, baseline.py
│   ├── entities.py, build_entities_v3.py, build_entities_v4.py, build_entities_v5.py
│   ├── structural_v4.py, structural_v8.py, structural_v9.py, structural_v10.py, structural_v11.py, structural_v12.py
│   ├── post_em_v8.py, level2_features.py, train_level2_clean.py, train_level2_v9.py, train_level2_v12.py
│   ├── ensemble_and_submit.py, ensemble_v10.py, ensemble_v12.py
│   ├── audit_grandmaster.py, make_final_figures.py, make_audit_figures.py, make_v11_figure.py, make_v12_figure.py
│   ├── build_notebook.py, verify_notebook.py
│   └── eda/                                     # Forensic EDA, ablation & diagnostic scripts
└── reports/
    ├── cv_log.jsonl                             # Full chronological CV audit log
    └── figures/                                 # Publication-grade discovery figures 01–16
```

*(Raw competition CSVs, organizer PDFs, `.venv/`, `submissions/*.csv`, and heavy `artifacts/*` binaries are excluded via `.gitignore`.)*

---

## Exact Reproduction Instructions

*(CPU vs T4 GPU floating-point differences typically stay within `±0.002–0.008` RMSE.)*

### Option A — Single Notebook (Google Colab + Drive / Kaggle / Local)
1. Open [`notebooks/Navapur_Winning_Solution_AIC2026.ipynb`](notebooks/Navapur_Winning_Solution_AIC2026.ipynb).
2. On Colab, choose **Runtime → Change runtime type → T4 GPU** (~12–18 min end-to-end).
3. Put `train.csv`, `test.csv`, `sample_submission.csv` in Google Drive `My Drive/AIC2026_Colab/dataset/` (auto-mounted & auto-detected!), `/content/dataset/`, `./dataset/`, or attach on Kaggle.
4. Click **Run All** → reproduces `v12_physics` (`4.71983`), 4-family `var(d)`-weighted ZERO-ECHO L2 (`115` feats), **final `v12` SLSQP (`4.67398`)**, zero-echo checks, and validated `submission_FINAL_v12_ensemble.csv` & `submission_BACKUP_v12_physics.csv`.

### Option B — Full Modular CLI (Exact `4.67398` `v12` Ensemble)
```bash
pip install -r requirements.txt
# Place train.csv, test.csv, sample_submission.csv in dataset/
python -u -m src.entities
python -u -m src.build_entities_v3
python -u -m src.build_entities_v4
python -u -m src.build_entities_v5
# Winning v12 physics (121-knot 0.25km river + var(d) MLE + gated EB L2 + lp_rz + R122 chain coords)
python -u -m src.structural_v12 --steps 960 --n-knots 121 --tod-pace-l2 10.0 --tod-bias-l2 2.0 --spat-l2 1.0 --tag v12_physics
# Optional prior generations audited inside ensemble_v12.py (received 0.00% weight!)
# python -u -m src.structural_v9  --steps 640 --tag v9_physics
# python -u -m src.structural_v10 --steps 720 --tag v10_physics
# python -u -m src.structural_v11 --steps 960 --use-lp --tag v11_physics
# var(d)-weighted ZERO-ECHO Level-2 stack (115 pure features, w_pow=1.0, 5/2/3/3 seeds)
python -u -m src.train_level2_v12 --comp v12_physics --models lgbm,catboost,xgb,resnet --w-pow 1.0 --tag-suf _v12
# Nested-CV SLSQP Ensemble + Zero-Echo Check + Validated CSVs + Figures 12–16
python -u -m src.ensemble_v12
python -u -m src.make_final_figures
python -u -m src.make_audit_figures
python -u -m src.make_v11_figure
python -u -m src.make_v12_figure
python -u -m src.audit_grandmaster
```
