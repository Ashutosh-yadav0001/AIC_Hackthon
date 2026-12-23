# Grand Finale Viva / Q&A Defense Guide — Team `Eklava` (`AIC20260016`)

> **Why this matters:** For **On-campus IITG**, **55% of your final score** is judged: `25%` Discoveries & Evidence + `15%` Presentation (≤15 slides) + `15%` Live Q&A. You do NOT need to memorize formulas — understand the *story* and the *why* behind each design choice below!

---

## 1. 60-Second Elevator Pitch
> "A naive linear model scores **17.90 min** RMSE because Navapur looks like noisy, inconsistent tabular data. We discovered **three merged delivery platforms** (one stuck in UTC!), **hidden entity IDs** obscured by GPS jitter and a **9-week periodic rating cycle**, a **meandering river with 3 bridges**, **19 rain + 6 festival days**, **48 half-hour clock cliffs** (like a `-3.9 min` drop right at `14:30 IST`), **bimodal gated drop complexes**, **circadian rider shift-speed curves**, and **9 bimodal 2-speed riders**. We built a **differentiable PyTorch physics model** that solves all of these jointly inside 5-fold CV, stacked **4 diverse ZERO-ECHO model families** (CatBoost, LightGBM, XGBoost, Tabular ResNet), and proved zero leakage with tight CV-to-LB tracking."

---

## 2. Top 12 Likely Judge Questions & Crisp Answers

### Q1. How do you know there is NO data leakage in your CV?
- **3 proofs:**
  1. **Fold isolation:** Every target-dependent step — river knot snapping, restaurant/rider/drop biases, `day_tot` weather, `1/σ²` sample weights, `wHierSS` drop EM, `dhChainEB`, and L2 models — is fit **strictly inside the 4 training folds** (`folds_5_seed42.npy`).
  2. **Zero-Echo L2 Audit:** Early L2 stacking fed entity IDs / `eb_*` / `ph_*` parameters and leaked a **negative K-fold echo** (`rest_mean_std(delta)`: `OOF = 0.489` vs `TEST = 0.366`!). We **deleted those scripts** and restricted L2 strictly to **unsupervised, non-identifying features**. Now `OOF ≤ TEST` holds at every generation (`v8: 0.135 vs 0.177`, `v11: 0.114 vs 0.181`).
  3. **Live CV ↔ LB tracking:** Going from `v8` → `v11`, CV dropped **`-0.21119`** (`4.94239 → 4.73120`) and live Public LB dropped **`-0.20263`** (`4.86159 → 4.65896`) — matching to **`0.0085` RMSE**! And on **`v12`** (`4.67398`), zero-echo passed on **restaurant** (`0.1280 < 0.1683`), **rider** (`0.0746 < 0.0896`), AND **rider × hour** (`0.2625 < 0.2865`)!

### Q2. Isn't using `test.csv` for order counts, clustering, or `lp_1h` cheating?
- **No — explicitly allowed.** Competition rules prohibit external datasets, manual labeling, and private sharing; unsupervised `train + test` **input-only** statistics (zero `delivery_minutes` labels touched!) are explicitly permitted. Adversarial validation confirmed `train` and `test` are a **uniform random 70/30 order split** across all 120 days (feature AUC `0.5020`, ID AUC `0.5027`).
- Specifically, we use `test.csv` **inputs only** for: (a) 45 m/50 m DBSCAN entity centroids (`rest_id`, `drop_id`), (b) concurrent order volumes (`city_vol_pm*`, `q_rest_pm*`), (c) unsupervised rider schedule preference `lp_1h = log(P(hour|rider)/P(hour|city))` and pickup-zone preference `lp_rz`, and (d) unsupervised Markov/Hungarian rider chain gaps (`dt_prev`, `dt_next`, `dh_pd`).

### Q3. Why did you shift `ISO_Z` timestamps by `+05:30`? How did you prove it?
- `ISO_Z` (`YYYY-MM-DDTHH:MM:SSZ`, 11.0% of rows) ends in `Z` (UTC). Shifting by `+05:30` to IST:
  1. Aligns breakfast (`08–09h`), lunch (`13h`), and dinner (`19–20h`) order peaks across all 3 partners.
  2. Produces **`+0.800` daily** and **`+0.491` `date×hour`** cross-partner residual correlation with `YMD_HMS` (`+0.947` between `P1` and `P2`).

### Q4. How did you discover the 3-bridge river and why did `121` knots beat `25` knots?
- Straight-line crossing residuals spiked `+5 to +6 min` near `lon ≈ 75.03–75.04`, tracing an S-shaped meandering river with **3 bridges ~9 km apart** (`y ≈ -8.4, +0.6, +9.0 km`; learned `detour_scale ≈ 1.004`, exact road physics!).
- In `v11`, `25` knots (`1.25 km` spacing) smoothed over sharp bends — causing `±30–61 min` flip errors (`DROP 2327` alone caused `-61.5m` and `+46.8m`!). Upgrading to **`121` knots (`0.25 km`)** with localized in-fold discrete coordinate-descent snapping uncovered a **`+0.762 km` bend at `y = +10..+14.5 km`** and cut **`NEAR_RIV` RMSE by `-0.2925`** (`4.3785 → 4.0860` on Fold 0!).

### Q5. How did you recover hidden rider IDs without a `rider_id` column?
- We discovered every rider's rating follows a **9-week sine cycle**: `rating(wk) = r0 + 0.06 · sin(2π·wk/9 + φ)`. Naive `(vehicle, age, rating)` fragmented 13 `P3_ISO` riders into 101 fake IDs!
- Fitting `P = 9.00 weeks, A = 0.06` tracks + **within-day Markov GPS chaining** (`corr(rx_t, dx_prev) = +0.878`) resolved `6,197` colliding `P1_YMD` rows (`144 → 74` riders).
- For `P2_DMY` (rounded `0.5` ratings & `25.4%` missing `rider_age`), **daily Hungarian bipartite matching** cut consecutive deadhead jumps from **`5.53 → 1.93 km`**, and `wk % 9` count correlation (`+0.8468`) auto-discovered 4 exact zero-overlap 1-to-1 splits (`138` riders, `178` sub-regimes).

### Q6. Why did you use `1 / σ²` weighted loss instead of `log(y)` or Huber/Student-t loss?
- The competition metric is **RMSE**, whose Bayes-optimal predictor is the **conditional mean** `E[Y | X]`.
- `log(y)` and Student-t IRLS bias the conditional mean on skewed tails (Student-t regressed **`+0.096`** on Fold 0!).
- By contrast, **inverse-variance Gaussian MLE weighting** (`1 / σ_i²`) keeps the **conditional mean unbiased** while downweighting noisy bimodal riders (`~9–15×` higher variance) so they cannot corrupt shared physics parameters like `rest_id`, `day_tot`, `river_knots`, or `drop_id`! In `v12`, refining `var_i = a_r + b_r · travel_i²` captures the exact `15×` variance swing from `d = 1 km` (`var = 22`) to `d = 6 km` (`var = 327`).

### Q7. What are the 8 bimodal riders and why didn't you eliminate their error completely?
- Eight pure riders (`R20, R39, R90, R118, R91, R33, R34, R71`, `6.4%` of rows) carry **`31.5%` of ALL MSE** — plus a 9th hidden inside `R122` (`P2_DMY` `scooter, age=NaN, vrat=4.5`, `8.65%` of MSE).
- Their actual/predicted travel-time ratio splits cleanly into **70% fast (`0.43×`)** and **30% slow (`2.28×`)** with an empty gap at `1.0×`!
- We tested **94** raw, timestamp-second, GPS-jitter, ID-modulo, and neighbor features via 5-fold LightGBM (`AUC = 0.4915`), same-rider lag 1–5 (`+0.036..-0.002`), and `chi2` tests across day/rest/drop/bridge/rain/COD — confirming the flip behaves like an unobservable `Bernoulli(0.30)` random event. *(In `R122`, however, the fast sub-rider lives in the South — `ch_ry < -4.4`: `22.8%` vs `> +3.6`: `4.8%`, `p = 1.71e-15`!)*

### Q8. What is `wHierSS` (Precision-Weighted Hierarchical Spike-and-Slab EM)?
- Drop-location handover delays are **bimodal**: `~83%` normal (`0 min`) vs `~17%` gated complexes (`+7.4–7.9 min`), with probability increasing with `log(drop_cnt)`.
- Unweighted EM got fooled on tiny drops whenever a bimodal rider hit `+25..+32 min` once (e.g., drop `1432: +5.76m`, `1284: +5.17m`, `1667: +3.75m`). Weighting each observation by `1 / σ_i²` killed **6/6 poisoned drops** (`+3.75 → +0.07`, `+5.76 → +0.62`, `+4.12 → -0.14`, `+5.17 → -0.01`) with **zero extra parameters**!

### Q9. What is `lp_1h` and `lp_rz`? Why are they so strong?
- `lp_1h = log(P(hour | rider) / P(hour | city))` measures whether a rider is working during their **preferred shift hour** (`corr = -0.0905`, **`p = 2e-140`** against `v10` residuals; `101/128` riders negative!). Combined with `k = 1, 2, 3` circadian harmonics (`±28–33%` speed curve per rider), it dropped `P3_ISO` from `5.05 → 4.84`!
- `lp_rz = log(P(pickup_zone | rider) / P(pickup_zone | city))` captures a `+0.37 min` short-distance delay (`dist < 2 km`, **`p = 9.2e-12`**, `84/128` riders positive!) that decays to zero beyond `4.5 km`.

### Q10. Why did combining multiple generations (`v9 + v10 + v11 [+ v12]`) beat using only the latest generation?
- Classic **James-Stein shrinkage**! Newer physics models add richer per-rider parameters (e.g., `8 × 138 = 1,104` circadian terms). Blending `~20–30%` weight onto simpler lower-variance models naturally shrinks noisy/small-`n` riders toward zero. In `v12`, we also addressed the root cause directly with `rider_l2_gate` (in-fold `b_r > 0.12` and `n < 90` extra L2)!

### Q11. Why did you keep a 4-family Level-2 stack on top of the physics model?
- Even after encoding the exact analytical physics equations, residual interactions remain (non-linear `detour × rain × vehicle`, `queue × peak hour`, `dt_prev × deadhead`, subtle spatial edge effects). Stacking **4 distinct inductive biases** — leaf-wise **LightGBM**, oblivious-tree **CatBoost**, depth-wise **XGBoost**, and smooth **PyTorch Tabular ResNet** — with pure zero-echo features reliably shaves another **`-0.02` to `-0.05` RMSE** across every single fold.

### Q12. What was the hardest bug or false lead you caught?
- Two great stories judges love:
  1. **Deleting our own `4.85` L2 stack** once `rest_mean_std(delta)` caught `OOF = 0.489 vs TEST = 0.366` negative K-fold echo!
  2. **Catching a `float32` floor bug** that made `P2_DMY` look missing at `:05/:20/:35/:50` (actually uniform across `{0,5,10,...,55}`!), **and** rejecting `use_rh24` (`4.890` vs `4.862`), `[lerp]` (`5.087`), and Student-t IRLS (`+0.096`) when CV refuted them.

---

## 3. Quick Cheat-Card of Exact Numbers
- Train / Test rows: **`77,382` / `33,061`** (`120` days: `2026-10-01` → `2027-01-28`)
- Baseline progression: Constant Mean **`18.512`** → Starter LR **`17.903`** → Harmonized LGBM **`6.824`** → `v3` Fourier **`5.905`** → `v8_hier` **`5.001`** → `v8` Ens **`4.942`** *(LB `4.86159`)* → `v9` **`4.904`** → `v10` **`4.885`** → `v11` **`4.778`** → `v11` Ens **`4.73120`** *(LB **`4.65896`**)* → `v12_physics` **`4.71983`** → **`v12` Final Ens `4.67398`** (`0.5753` CB + `0.4247` PyTorch ResNet; **0% weight on v9/v10/v11**; folds `4.7364, 4.6553, 4.6621, 4.6631, 4.6525`!)
- Clean-row `RMSE` (`89.8%` of rows): `P1_YMD = 3.61`, `P2_DMY unm = 3.75`, `P2_DMY mrg = 3.95`, `P3_ISO = 4.82` *(~9.3–9.5% multiplicative noise floor!)*
- Exact submission checks: `33,061` rows, `id,delivery_minutes`, `0.47 MB < 5 MB`, `0` NaNs/Infs/negatives, bounds `[6, 250]`.
