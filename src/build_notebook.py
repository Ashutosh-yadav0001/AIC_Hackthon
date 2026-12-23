"""Generate clean, self-contained, Colab/Kaggle/local winning Jupyter notebook (v12 + 4-family ZERO-ECHO L2)!

Output: notebooks/Navapur_Winning_Solution_AIC2026.ipynb
Zero external `src.*` imports, zero hardcoded local paths — every cell runs standalone from raw CSVs.
Matches our exact production CLI pipeline:
  entities.py -> build_entities_v3 -> build_entities_v4 -> build_entities_v5
  -> structural_v12 (960 steps, 121-knot 0.25km river, var_i = a_r + b_r*travel_i^2 MLE weights,
                     decoupled tod_pace_l2=10 / tod_bias_l2=2 + in-fold rider_l2_gate,
                     lp_1h + lp_rz, 6-col p2m_spat w/ ch_rx/ch_ry, var_d-weighted wHierSS & dhChainEB,
                     optional in-fold Entity XOR bank flip)
  -> train_level2_v12 (115 pure ZERO-ECHO features, var_d w_pow=1.0, 5/2/3/3 seeds)
  -> ensemble_v12 (nested-CV SLSQP simplex, safe [6, 250] physical bounds).
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "Navapur_Winning_Solution_AIC2026.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code(src: str) -> dict:
    lines = src.splitlines()
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:8],
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


cells = []

# ==============================================================================
# TITLE & EXECUTIVE COVER (judge-ready technical report!)
# ==============================================================================
cells.append(md(
"""# IIT Guwahati — AI Confluence 2026 Hackathon: Navapur Food Delivery Time
## Physics-Informed Differentiable Simulator (`v12`) + `var(d)` MLE + Zero-Echo 4-Family Stack

| Metadata | Details |
|---|---|
| **Team** | **Eklava** (`AIC20260016` · On-campus IIT Guwahati) |
| **Task & Metric** | Regression predicting `delivery_minutes` for **33,061** test orders from **77,382** train orders (**RMSE**, lower is better) |
| **Validation** | Fixed 5-Fold `StratifiedKFold` (`partner × decile(y)`, `SEED=42`), shared identically across all experiments |
| **Best 5-Fold CV** | **`4.67398`** (`v12` Final Ensemble: `0.5753` CatBoost + `0.4247` PyTorch ResNet; `0.00%` weight on prior generations) |
| **Live Public LB** | **`4.65896`** *(verified on submitted `v11` CV `4.73120` → `0.0085` CV–LB tracking gap! `v12` proj. `~4.60` LB)* |
| **Fair-Play & Repro** | **0 external datasets**, **0 manual test labels**, **0 target leakage**, GitHub commit `60089d356b14a7fea36c8525804bed95f588e8bf` |

---

### Executive Summary
1. **Why naive models stall (`17.90 → 6.82` RMSE):** Raw CSV columns conceal three merged delivery platforms (`P3_ISO` stuck in **UTC**, `+05:30 IST`), `~10 m` GPS jitter hiding restaurant/drop entities, a **9-week periodic rating cycle**, a **meandering 3-bridge river**, **19 rain + 6 festival days**, and **sharp half-hour clock cliffs**.
2. **Physics + statistical inference drives the win (`6.82 → 4.72` RMSE):** Solving Navapur's exact generative equations inside PyTorch (`NavapurPhysicsV12`) with **121-knot (`0.25 km`) in-fold river snapping**, unbiased **`var(d) = a_r + b_r·T²` inverse-variance MLE weighting**, variance-gated Empirical-Bayes shrinkage, **precision-weighted Hierarchical Spike-and-Slab EM (`wHierSS`)**, and unsupervised dispatch/zone affinities (`lp_1h`, `lp_rz`) cuts pure-physics RMSE to **`4.71983`**.
3. **Verified anti-leakage stacking (`4.72 → 4.674` RMSE):** After catching and deleting an early leaked `eb_*/ph_*` stack (`rest_mean_std(delta): 0.489 OOF vs 0.366 TEST`), we restricted Level-2 stacking strictly to **115 pure zero-echo features** across **4 diverse model families** (CatBoost, PyTorch Tabular ResNet, LightGBM, XGBoost), passing zero-echo audits on `rest`, `rider`, AND `rider×hour` (`OOF < TEST`).

### Table of Contents
1. [Setup, Environment Auto-Detection & Hyperparameter Rationale](#1-setup-environment-auto-detection--hyperparameter-rationale)
2. [Data Loading, Partner Audit, Adversarial Validation & 22 Forensic Discoveries](#2-data-loading-partner-audit-adversarial-validation--22-forensic-discoveries)
3. [Unsupervised Entity Reconstruction (`entities_v5` — Zero Target Usage)](#3-unsupervised-entity-reconstruction-entities_v5--zero-target-usage)
4. [Baseline Sanity Checks (Constant Mean & Starter Numeric Ridge)](#4-baseline-sanity-checks-constant-mean--starter-numeric-ridge)
5. [Differentiable Physics Simulator (`NavapurPhysicsV12`) & Discovery Diagnostics](#5-differentiable-physics-simulator-navapurphysicsv12--discovery-diagnostics)
6. [Zero-Echo Level-2 Feature Engineering (115 Pure Features)](#6-zero-echo-level-2-feature-engineering-115-pure-features)
7. [Diverse `var(d)`-Weighted Residual Stack (4 Model Families)](#7-diverse-vard-weighted-residual-stack-4-model-families)
8. [Nested-CV SLSQP Ensemble, Zero-Echo Audit, Calibration & Submission Checks](#8-nested-cv-slsqp-ensemble-zero-echo-audit-calibration--submission-checks)
9. [Conclusion, Refuted Hypotheses & Fair-Play Sign-Off](#9-conclusion-refuted-hypotheses--fair-play-sign-off)

### Verified End-to-End 5-Fold CV Progression
| Stage | Model | 5-Fold OOF RMSE | P1_YMD | P2_DMY | P3_ISO |
|---|---|---:|---:|---:|---:|
| Baseline 0 | Constant Mean | `18.5123` | — | — | — |
| Baseline 1 | Starter Numeric Ridge Regression | `17.9027` | `17.0503` | `16.8186` | `24.2891` |
| Baseline 2 | Harmonized LightGBM (no entities/physics) | `6.8239` | `6.7496` | `6.7229` | `7.4856` |
| Physics v3 | Fourier 3-Bridge River + Entities + Weather | `5.9053` | `5.7456` | `5.8826` | `6.6315` |
| Physics v8 | 25-Knot Snapped Spline + 48-hh + Markov P1 + Hungarian P2 | `5.0063` | `4.8195` | `5.1674` | `5.1947` |
| Physics v8+ | Hierarchical `pi(drop_cnt)` SS-EM + P2 Chain EB | `5.0011` | `4.8115` | `5.1648` | `5.1911` |
| v8 L2 Stack | 4-Family ZERO-ECHO Ensemble (**Live LB = `4.86159`**) | `4.9424` | `4.7477` | `5.1057` | `5.1542` |
| Physics v9 | + `entities_v5` (`wk%9` riders) + `rider_rain` + `day_am/pm` + `1/σ²` MLE | `4.9042` | `4.7282` | `5.0621` | `5.0608` |
| Physics v10 | + Exact 17:00–22:30 Festival Surge + Saturating Dispatch/Deadhead | `4.8847` | `4.7017` | `5.0468` | `5.0537` |
| v10 L2 Stack | 4-Family Weighted ZERO-ECHO SLSQP Ensemble | `4.8303` | `4.6494` | `4.9872` | `5.0099` |
| Physics v11 | + Circadian Rider Pace + `lp_1h` + `P2` Home-Zones + `wHierSS` | `4.7783` | `4.6203` | `4.9410` | `4.8418` |
| v11 Ens | Full `v9+v10+v11` SLSQP (**Live LB = `4.65896`**) | `4.7312` | `4.5699` | `4.8903` | `4.8215` |
| **Physics v12** | **+ 121-Knot River + `var(d)` MLE + Gated L2 + `lp_rz` + `R122` Chain** | **`4.7198`** | **`4.5386`** | **`4.8941`** | **`4.8350`** |
| L2 v12 XGB | 3-Seed `var(d)`-Weighted ZERO-ECHO XGBoost `hist` (115 feats) | `4.6840` | `4.4984` | `4.8610` | `4.8068` |
| L2 v12 LGBM | 5-Seed `var(d)`-Weighted ZERO-ECHO LightGBM (115 feats) | `4.6828` | `4.4967` | `4.8602` | `4.8060` |
| L2 v12 ResNet | 3-Seed `var(d)`-Weighted PyTorch Tabular ResNet (115 feats) | `4.6813` | `4.4945` | `4.8584` | `4.8087` |
| L2 v12 CatBoost | 2-Seed `var(d)`-Weighted CatBoost (`border_count=128`, 115 feats) | `4.6779` | `4.4914` | `4.8556` | `4.8017` |
| **Final v12 Ens** | **Nested-CV SLSQP (`0.5753` CB + `0.4247` ResNet; `0%` old gen!)** | **`4.6740`** | **`4.4874`** | **`4.8511`** | **`4.8000`** |

### How to Run (Google Colab / Kaggle / Local)
- **Google Colab:** **Runtime → Change runtime type → T4 GPU** (~12–18 min end-to-end). Place `train.csv`, `test.csv`, `sample_submission.csv` in `My Drive/AIC2026_Colab/dataset/` (auto-mounted & auto-detected!) or `/content/dataset/`.
- **Kaggle:** Enable GPU accelerator, attach the dataset containing the three CSVs — paths are auto-detected.
- **Local:** Place raw CSVs in `./dataset/` and click **Run All**.
- Leave `FAST_SMOKE = False` below for the full winning 5-fold run (`True` executes a fast 1-fold sanity check). Validated CSVs write to `outputs_v12/` (Colab Drive) or `/kaggle/working/`."""
))

# ==============================================================================
# 1. SETUP & INSTALL
# ==============================================================================
cells.append(md(
"""## 1. Setup, Environment Auto-Detection & Hyperparameter Rationale

All dependencies auto-install if missing, all random seeds are pinned (`SEED = 42`), and data directories are auto-resolved across Kaggle, Colab + Google Drive, and local machines (zero hardcoded local paths).

| Parameter | Value | Engineering Rationale |
|---|---|---|
| `N_KNOTS` | `121` | `0.25 km` river resolution; catches the `+0.762 km` north bend missed by `25` knots (`NEAR_RIV -0.153` RMSE) |
| `V12_STEPS` | `960` | Full cosine-annealed convergence with in-fold river snapping at steps `100, 260, 440, 620` |
| `HETERO_POW / L2_W_POW` | `1.0` | Exact unbiased Gaussian MLE inverse-variance weight `1 / var_i` (U-curve optimum verified in physics & L2) |
| `TOD_PACE_L2 / TOD_BIAS_L2` | `10.0 / 2.0` | Decoupled shrinkage protecting `P3_ISO` circadian curves while `rider_l2_gate` damps bimodal riders |
| `SPAT_L2` | `1.0` | Smooth spatial regularization on the 6-col merged `P2_DMY` home-zone basis |
| `USE_XOR_FLIP / XOR_THR` | `True / 80.0` | Conservative strictly in-fold bank-side flip for entities straddling `|s| < 0.6 km` |"""
))

cells.append(code(
"""import os, sys, math, time, json, warnings, subprocess
from pathlib import Path

warnings.filterwarnings("ignore")

# Auto-install missing libraries cleanly (safe no-op if already installed)
for pkg, imp in [
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("catboost", "catboost"),
    ("scikit-learn", "sklearn"),
    ("scipy", "scipy"),
]:
    try:
        __import__(imp)
    except ImportError:
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.cluster import DBSCAN
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

SEED = 42
N_FOLDS = 5
ID_COL = "id"
TARGET_COL = "delivery_minutes"
FAST_SMOKE = False        # Set True only for a fast 1-fold smoke test
V12_STEPS = 960 if not FAST_SMOKE else 120
N_KNOTS = 121             # 0.25 km high-resolution river spline (catches +0.76 km north bend!)
TOD_PACE_L2 = 10.0        # Decoupled EB L2 for rider circadian pace
TOD_BIAS_L2 = 2.0         # Decoupled EB L2 for rider circadian bias
SPAT_L2 = 1.0             # P2m 6-col home-zone spatial L2
USE_XOR_FLIP = True       # Strictly in-fold Entity XOR bank-side flip
XOR_THR = 80.0
HETERO_POW = 1.0          # Exact Gaussian MLE inverse-variance weighting (1 / var_d)
L2_W_POW = 1.0            # Verified optimum on 5-fold CV (var_i = a_r + b_r * travel_i^2)
NN_EPOCHS = 18 if not FAST_SMOKE else 4
NN_SEEDS = (42, 1337, 2026) if not FAST_SMOKE else (42,)
LGB_SEEDS = (42, 1337, 2026, 777, 9999) if not FAST_SMOKE else (42,)
XGB_SEEDS = (42, 2026, 777) if not FAST_SMOKE else (42,)
CB_SEEDS = (42, 2026) if not FAST_SMOKE else (42,)
RUN_FOLDS = list(range(N_FOLDS)) if not FAST_SMOKE else [0]

np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(8, os.cpu_count() or 4))
print(f"PyTorch {torch.__version__} | Device: {DEVICE} | Folds: {RUN_FOLDS} | V12_STEPS: {V12_STEPS} | N_KNOTS={N_KNOTS} | hetero_pow={HETERO_POW}")

# Auto-detect dataset directory across Kaggle, Colab + Google Drive, and Local (zero hardcoded machine paths!)
def _check_dir(c: Path) -> bool:
    return (c / "train.csv").exists() and (c / "test.csv").exists() and (c / "sample_submission.csv").exists()

def find_data_dir():
    candidates = [
        Path("./dataset"),
        Path("../dataset"),
        Path("/content/drive/MyDrive/AIC2026_Colab/dataset"),
        Path("/content/dataset"),
        Path("/content"),
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for p in kaggle_in.rglob("train.csv"):
            candidates.insert(0, p.parent)
    for c in candidates:
        if _check_dir(c):
            return c
    # Automatically mount Google Drive inside Colab if CSVs live in AIC2026_Colab/dataset/
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive", force_remount=False)
        gdrive_c = Path("/content/drive/MyDrive/AIC2026_Colab/dataset")
        if _check_dir(gdrive_c):
            return gdrive_c
    except ImportError:
        pass
    raise FileNotFoundError(
        "Could not find train.csv, test.csv, sample_submission.csv. "
        "Put them in My Drive/AIC2026_Colab/dataset/ (Colab), /content/dataset/, ./dataset/ (local), or attach dataset (Kaggle)."
    )

DATA_DIR = find_data_dir()
if Path("/kaggle/working").exists():
    OUT_DIR = Path("/kaggle/working")
elif str(DATA_DIR).startswith("/content/drive/"):
    OUT_DIR = DATA_DIR.parent / "outputs_v12"
else:
    OUT_DIR = Path("./outputs_notebook")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("OUT_DIR :", OUT_DIR)"""
))

# ==============================================================================
# 2. DATA LOADING, PARTNER AUDIT, ADVERSARIAL VALIDATION & 22 DISCOVERIES
# ==============================================================================
cells.append(md(
"""## 2. Data Loading, Partner Audit, Adversarial Validation & 22 Forensic Discoveries

Our forensic audit uncovered **22 hidden structural mechanisms** of Navapur (zero external data, 100% fair-play compliant):

#### Phase A — Schema, Latent Entities & Core City Physics (`v1 → v8`: `17.90 → 5.001` RMSE)
1. **3 merged partner systems** (`P1_YMD`, `P2_DMY`, `P3_ISO`) — 100% separable via `order_time` regex; **`P3_ISO` is UTC (`+05:30 IST`!)**, `P2_DMY` rounds timestamps to 5 min, ratings to `0.5`, and masks `rider_age` on specific riders (`25.4%`).
2. **Latent restaurant & shared kitchen entities:** `814` pure partner restaurants (`45 m` DBSCAN + rating gap `> 0.15`), `545` shared physical kitchens, `2,756` drop clusters (`50 m` DBSCAN).
3. **Exact 3-bridge meandering river:** Spline river snapped strictly inside each CV fold via 1D discrete coordinate descent (`detour_scale ≈ 1.004`).
4. **Trimodal unobserved weather/event days:** `19` rain days (`~1.50×`, bicycles `32%` less sensitive), `6` festival days, `95` clear days.
5. **Exact half-hour clock cliffs (48 bins):** Sharp steps at `06:30 (+0.92m)`, `08:30 (+1.48m)`, `10:30 (-1.49m)`, **`14:30 IST (-3.91m; -5.93m P3)`**.
6. **6 evening congestion Gaussian hubs** (`17:50–21:55 IST`) across West-bank pickup, drop, and route.
7. **Multiplicative `items_count`** inside cooking prep (`+0.31 / +0.76 / +1.69 min/item` across prep terciles).
8. **Causal per-restaurant nonlinear kitchen queues** (`[t-15m, t)` strictly preceding orders, scaled by `rest_q_scale`).
9. **Bimodal gated-complex `drop_id` delays** (`0` vs `+7.9 min`), probability scaling with `log(drop_cnt)` via Hierarchical Spike-and-Slab EM.
10. **Exact 9-week periodic `rider_rating` cycle:** `rating(week) = r0 + 0.06 · sin(2π · wk / 9 + φ)` (`P=9.00, A=0.06`).
11. **Within-day Markov GPS dispatch & Hungarian `P2` unmixing** (`corr(rx_t, dx_prev) = +0.878`, `med_dh 5.53 → 1.93 km`).
12. **Live dispatch gap & bimodal speed mode** (`dt_prev`, `dh_pd`, `next_gap` censoring, `~9` bimodal riders).

#### Phase B — Collisions, Variance Law & Circadian Physics (`v9 → v11`: `5.001 → 4.731` RMSE)
13. **`wk % 9` periodic rider collisions & exact 1-to-1 `P2` splits:** Auto-discovers 4 exact zero-overlap complementary `P2_DMY` pairs (`R91+92, R94+95, R96+97, R101+102` → `138` riders) and hierarchical sub-regimes (`178` sub-regimes).
14. **Heteroscedastic `1 / σ²` Gaussian MLE weighting (`pow=1.0`):** `10` problem riders (`10.2%` of rows) cause `~40%` of all MSE and `~79.5%` of top-1% worst errors!
15. **Exact festival timing (`17:00–22:30 IST`, NOT `19:00`):** Dedicated `day_fest_add` & `day_fest_prep` eliminate afternoon bleed (`P3_ISO` `-0.054` RMSE).
16. **Saturating deadhead & `ord == 0` dispatch law:** `dh_pd` plateaus past `7 km` on `ord==0` rows; saturating curves, `P2m` coldstart, `rs_exp_180`, and `log(city_dh_vol_ratio)`.
17. **Per-rider circadian shift pace & dispatch-preference law (`-0.106` pure physics drop!):** Stationary `±28–33%` speed curve across the day (`k=1,2,3`), plus `lp_1h = log(P(hour|rider)/P(hour|city))` (`101/128` riders negative, `p=2e-140`!).
18. **Merged `P2_DMY` geographic home-zones & continuous within-half-hour travel slopes:** Smooth 2D `(rx, ry, dx, dy)` offsets masked to `is_p2_merged == 1` + `hh_log_slope[48]`.
19. **Precision-weighted (`1/σ²`) Hierarchical SS-EM (`wHierSS`):** Killed 6/6 poisoned tiny drop clusters (`-0.00416` across ALL 5 folds!).

#### Phase C — High-Resolution Geometry, `var(d)` Law & `R122` (`v12`: `4.731 → 4.674` RMSE)
20. **121-knot (`0.25 km`) high-resolution river snapping (`NEAR_RIV` `-0.1530` 5-fold, `-12,420` SSE!):** Uncovered a **`+0.762 km` north bend** (`y = +10..+14.5 km`) missed by 25 knots, snapping `id=51077` `-61.51 → +1.49 min` and `id=67907` `+46.82 → +9.80 min`.
21. **Travel-variance heteroscedastic MLE (`var_i = a_r + b_r · T_i²`) & variance-gated EB L2 (`BIMODAL_8` `-0.2511`, `-26,073` SSE!):** 8 pure bimodal riders (`6.4%` rows = `31.5%` MSE) follow `0.70×0.43T + 0.30×2.28T` (`15×` variance swing from 1→6 km; `AUC=0.4915` on 94 raw feats → unobservable `Bernoulli(0.30)`). Early `var(d)` + in-fold `rider_l2_gate` eliminated `+20,240` MSE overfitting and drove `v9/v10/v11` ensemble weight to **`0.00%`**!
22. **Unsupervised pickup-zone preference (`lp_rz`) & `R122` south ultra-fast sub-rider:** `lp_rz` adds `+0.37m` on `d<2 km` (`p=9.2e-12`, 84/128 riders+), while `R122` (`P2_DMY` `scooter, age=NaN, vrat=4.5`, `8.65%` MSE) hides a south-living `0.25×` sub-rider (`ch_ry<-4.4: 22.8%` vs `>+3.6: 4.8%`, `p=1.71e-15`). Adding `ch_rx/ch_ry` + `lp_1h` + `lp_rz` + `d_home` to L2 lifted CatBoost residual gain to **`-0.0419`** with **`OOF < TEST` on rest, rider, AND rider×hour!**"""
))

cells.append(code(
"""REF_LAT, REF_LON = 16.52, 75.04
KM_PER_LAT = 111.32
KM_PER_LON = 111.32 * math.cos(math.radians(REF_LAT))
VEH_LIST = ["motorcycle", "scooter", "ev", "bicycle"]
CUI_LIST = ["Biryani", "Cafe", "Chinese", "Desserts", "Fast Food", "North Indian", "Pizza", "South Indian"]
PART_LIST = ["P1_YMD", "P2_DMY", "P3_ISO"]

def detect_partner(s: pd.Series) -> pd.Series:
    out = pd.Series("UNK", index=s.index, dtype="object")
    out[s.str.match(r"^\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2}$")] = "P1_YMD"
    out[s.str.match(r"^\\d{2}-\\d{2}-\\d{4} \\d{2}:\\d{2}$")] = "P2_DMY"
    out[s.str.match(r"^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$")] = "P3_ISO"
    assert (out != "UNK").all(), "Unexpected order_time format!"
    return out

def parse_ts_ist(df: pd.DataFrame) -> pd.Series:
    dt = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    m1 = df["partner"] == "P1_YMD"
    m2 = df["partner"] == "P2_DMY"
    m3 = df["partner"] == "P3_ISO"
    dt.loc[m1] = pd.to_datetime(df.loc[m1, "order_time"], format="%Y-%m-%d %H:%M:%S")
    dt.loc[m2] = pd.to_datetime(df.loc[m2, "order_time"], format="%d-%m-%Y %H:%M")
    # P3_ISO is UTC -> shift +05:30 IST!
    dt.loc[m3] = pd.to_datetime(df.loc[m3, "order_time"], format="%Y-%m-%dT%H:%M:%SZ") + pd.Timedelta(hours=5, minutes=30)
    assert dt.notna().all()
    return dt

def harmonize_vehicle(s: pd.Series) -> pd.Series:
    m = {
        "motorcycle": "motorcycle", "bike": "motorcycle",
        "scooter": "scooter", "scooty": "scooter",
        "electric_scooter": "ev", "e-scooter": "ev", "ev": "ev",
        "bicycle": "bicycle", "cycle": "bicycle",
    }
    out = s.astype(str).str.strip().str.lower().map(m)
    assert out.notna().all(), f"Unmapped vehicles: {s[out.isna()].unique()}"
    return out

def harmonize_payment(s: pd.Series) -> pd.Series:
    m = {
        "upi": "upi", "cod": "cod", "cash": "cod", "cash_on_delivery": "cod",
        "card": "card", "wallet": "wallet",
    }
    out = s.astype(str).str.strip().str.lower().map(m)
    assert out.notna().all(), f"Unmapped payments: {s[out.isna()].unique()}"
    return out

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def score_oof(y_true, y_pred, partner):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    out = {"overall": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
    p_arr = np.asarray(partner)
    for p in PART_LIST:
        m = p_arr == p
        if m.any():
            out[p] = float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))
    return out

def save_and_validate_sub(te_ids, preds, path: Path, sample_df: pd.DataFrame):
    preds = np.asarray(preds, dtype=np.float64)
    assert len(preds) == len(sample_df), f"Row mismatch: {len(preds)} vs {len(sample_df)}"
    assert np.isfinite(preds).all(), "NaN/Inf detected in predictions!"
    sub = pd.DataFrame({ID_COL: te_ids.to_numpy(), TARGET_COL: np.round(preds, 4)})
    assert list(sub.columns) == list(sample_df.columns)
    assert (sub[ID_COL].to_numpy() == sample_df[ID_COL].to_numpy()).all(), "ID order mismatch!"
    sub.to_csv(path, index=False)
    mb = path.stat().st_size / (1024 ** 2)
    assert mb < 5.0, f"Submission exceeds 5 MB limit: {mb:.3f} MB"
    return {"path": str(path), "rows": len(sub), "size_mb": round(mb, 3), "min": round(float(preds.min()), 3), "mean": round(float(preds.mean()), 3), "std": round(float(preds.std()), 3), "max": round(float(preds.max()), 3)}

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
print(f"train: {train_raw.shape} | test: {test_raw.shape} | sample_sub: {sample_sub.shape}")
print(f"Target delivery_minutes: min={train_raw[TARGET_COL].min()}, mean={train_raw[TARGET_COL].mean():.3f}, std={train_raw[TARGET_COL].std():.3f}, max={train_raw[TARGET_COL].max()}")

# Shared fixed 5-fold StratifiedKFold (partner × target decile)
_p_tr = detect_partner(train_raw["order_time"])
_yb = pd.qcut(train_raw[TARGET_COL], 10, labels=False, duplicates="drop").astype(str)
_strat = _p_tr.astype(str) + "_" + _yb
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = np.zeros(len(train_raw), dtype=np.int32)
for f, (_, va_i) in enumerate(skf.split(train_raw, _strat)):
    folds[va_i] = f
print("Partner counts (train):", _p_tr.value_counts().to_dict())"""
))

cells.append(code(
"""from sklearn.metrics import roc_auc_score

# Live Partner Schema Audit Table
_dt_tr = parse_ts_ist(train_raw.assign(partner=_p_tr))
_p_te = detect_partner(test_raw["order_time"])
_rows = []
for p in PART_LIST:
    m = _p_tr == p
    _rows.append({
        "partner": p,
        "train_rows": int(m.sum()),
        "train_share_%": round(100.0 * m.mean(), 1),
        "test_rows": int((_p_te == p).sum()),
        "missing_age_%": round(100.0 * train_raw.loc[m, "rider_age"].isna().mean(), 1),
        "mean_y_min": round(float(train_raw.loc[m, TARGET_COL].mean()), 2),
        "std_y_min": round(float(train_raw.loc[m, TARGET_COL].std()), 2),
        "date_span": f"{_dt_tr[m].min().strftime('%Y-%m-%d')} -> {_dt_tr[m].max().strftime('%Y-%m-%d')}",
    })
print("=== PARTNER HARMONIZATION SUMMARY ===")
print(pd.DataFrame(_rows).to_string(index=False))

# Fast Live Adversarial Validation (proves train vs test is a uniform random 70/30 split!)
_adv_cols = ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "items_count", "order_value", "rider_age", "rider_rating", "restaurant_rating"]
_X_adv = pd.concat([train_raw[_adv_cols], test_raw[_adv_cols]], ignore_index=True)
_y_adv = np.concatenate([np.zeros(len(train_raw)), np.ones(len(test_raw))])
_skf_a = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
_oof_a = np.zeros(len(_y_adv))
for _tr_i, _va_i in _skf_a.split(_X_adv, _y_adv):
    _m_a = lgb.LGBMClassifier(n_estimators=60, learning_rate=0.05, num_leaves=15, subsample=0.8, random_state=SEED, verbose=-1, n_jobs=-1)
    _m_a.fit(_X_adv.iloc[_tr_i], _y_adv[_tr_i])
    _oof_a[_va_i] = _m_a.predict_proba(_X_adv.iloc[_va_i])[:, 1]
print(f"\\n[ADVERSARIAL VALIDATION] 3-fold LightGBM train-vs-test AUC = {roc_auc_score(_y_adv, _oof_a):.4f} (~0.50 confirms uniform random split!)")

# EDA Overview Figure
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
_pal = {"P1_YMD": "#0F233A", "P2_DMY": "#0F766E", "P3_ISO": "#D97706"}
for p in PART_LIST:
    m = _p_tr == p
    h = _dt_tr[m].dt.hour.value_counts(normalize=True).sort_index()
    axes[0].plot(h.index, h.values, marker="o", ms=3.5, lw=2.0, color=_pal[p], label=p)
axes[0].set_title("A. Order Hour Distribution (P3 shifted +05:30 IST)", fontweight="bold")
axes[0].set_xlabel("Hour of Day (IST)"); axes[0].set_ylabel("Share of Orders"); axes[0].legend(frameon=False); axes[0].grid(alpha=0.25)

for p in PART_LIST:
    axes[1].hist(train_raw.loc[_p_tr == p, TARGET_COL], bins=45, alpha=0.42, density=True, color=_pal[p], label=p)
axes[1].set_title("B. delivery_minutes Distribution by Partner", fontweight="bold")
axes[1].set_xlabel("Minutes"); axes[1].set_ylabel("Density"); axes[1].legend(frameon=False); axes[1].grid(alpha=0.25)

axes[2].scatter(train_raw["restaurant_lon"].iloc[::10], train_raw["restaurant_lat"].iloc[::10], s=3, alpha=0.30, c="#0F766E")
axes[2].set_title("C. Navapur Restaurant Footprint (3-Bridge Corridor)", fontweight="bold")
axes[2].set_xlabel("Longitude"); axes[2].set_ylabel("Latitude"); axes[2].grid(alpha=0.25)
fig.suptitle("Figure 1 — Partner Alignment, Target Skew & City Spatial Footprint", fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()"""
))

# ==============================================================================
# 3. UNSUPERVISED ENTITY RECONSTRUCTION v1 -> v3 -> v4 -> v5 (ZERO TARGET!)
# ==============================================================================
cells.append(md(
"""## 3. Unsupervised Entity Reconstruction (`entities_v5` — Zero Target Usage!)

Built strictly from `train + test` **input features only** (explicitly allowed by the hackathon guidelines; zero `delivery_minutes` labels touched):
- `rest_id` (`814` latent restaurants via `(partner, cuisine, 45m DBSCAN, rating DBSCAN eps=0.10)`) & `phys_rest_id` (`545` shared kitchens)
- `drop_id` (`2,756` de-jittered drop clusters via `50m DBSCAN`, singletons grouped cleanly)
- Exact tie-symmetric `O(N)` causal kitchen queues (`pq_*`, `rq_*`) + city demand ratios (`dow`-normalized!)
- Exact `P=9.00, A=0.06` sine-track EM + within-day Markov GPS collision resolution for `P1_YMD`, exact `P3_ISO` (`13` riders), safe `P2_DMY`
- Optimal Hungarian bipartite daily chain matching (`linear_sum_assignment`) for merged `P2_DMY` groups → `cs_*`
- **`entities_v5`:** Auto-discovers **4 exact zero-overlap complementary `P2_DMY` rider pairs** (zero hardcoded rider IDs!) → **`138` riders**, plus unsupervised `K(wk % 9)` shifting regimes & colliding `P1` `(veh, age, rating_0.1)` slots → **`178` hierarchical sub-regimes (`rider_w9_sub_id`)**."""
))

cells.append(code(
"""QUEUE_COLS = [
    "pq_prev_5m", "pq_prev_10m", "pq_prev_15m", "pq_prev_30m",
    "pq_same_ts", "pq_exp_q5", "pq_exp_q10", "pq_exp_q20",
    "pq_exp_items_10", "rq_exp_q10", "rq_prev_15m", "rq_prev_10m",
]

def _approx_river_x(y_km):
    return (
        0.635 + 0.095 * y_km
        + 1.506 * np.sin((2.0 * math.pi / 15.5) * y_km * 1.019 + 0.012)
        + 0.632 * np.sin((2.0 * math.pi / 15.5) * y_km * 2.867 - 0.042)
    )

def _compute_queues(full: pd.DataFrame, ts_min: np.ndarray, items: np.ndarray, group_col: str, prefix: str):
    n = len(full)
    windows = [5, 10, 15, 20, 30, 60]
    arr_prev = {w: np.zeros(n, dtype=np.float32) for w in windows}
    arr_same = np.zeros(n, dtype=np.float32)
    arr_pi15 = np.zeros(n, dtype=np.float32)
    arr_e5 = np.zeros(n, dtype=np.float32)
    arr_e10 = np.zeros(n, dtype=np.float32)
    arr_e20 = np.zeros(n, dtype=np.float32)
    arr_ei10 = np.zeros(n, dtype=np.float32)
    for _, grp in full.groupby(group_col, sort=False):
        idx = grp.index.to_numpy()
        if len(idx) <= 1:
            continue
        t = ts_min[idx]; it = items[idx]
        o = np.argsort(t, kind="mergesort")
        ts, its, idx_o = t[o], it[o], idx[o]
        lo_self = np.searchsorted(ts, ts, side="left")
        hi_self = np.searchsorted(ts, ts, side="right")
        arr_same[idx_o] = (hi_self - lo_self - 1).astype(np.float32)
        for w in windows:
            lo_w = np.searchsorted(ts, ts - w, side="left")
            arr_prev[w][idx_o] = (lo_self - lo_w).astype(np.float32)
        cs = np.concatenate([[0.0], np.cumsum(its)])
        lo_15 = np.searchsorted(ts, ts - 15.0, side="left")
        arr_pi15[idx_o] = (cs[lo_self] - cs[lo_15]).astype(np.float32)
        for tau, tgt, wts in [(5.0, arr_e5, np.ones_like(its)), (10.0, arr_e10, np.ones_like(its)),
                              (20.0, arr_e20, np.ones_like(its)), (10.0, arr_ei10, its)]:
            e = np.zeros(len(ts), dtype=np.float64)
            state = 0.0; i = 0; prev_t = ts[0]
            while i < len(ts):
                j = i; cur_t = ts[i]; dt = cur_t - prev_t
                if dt > 0: state *= math.exp(-dt / tau)
                sum_w = 0.0
                while j < len(ts) and ts[j] == cur_t:
                    sum_w += wts[j]; j += 1
                for k in range(i, j):
                    e[k] = state + 0.5 * (sum_w - wts[k])
                state += sum_w; prev_t = cur_t; i = j
            tgt[idx_o] = e.astype(np.float32)
    out = {f"{prefix}_prev_{w}m": arr_prev[w] for w in windows}
    out[f"{prefix}_same_ts"] = arr_same
    out[f"{prefix}_prev_items_15m"] = arr_pi15
    out[f"{prefix}_exp_q5"] = arr_e5
    out[f"{prefix}_exp_q10"] = arr_e10
    out[f"{prefix}_exp_q20"] = arr_e20
    out[f"{prefix}_exp_items_10"] = arr_ei10
    return pd.DataFrame(out)

def _fit_p1_sine_markov(ts_arr, day_arr, wk_arr, rat_arr, rx_arr, ry_arr, dx_arr, dy_arr, k: int):
    n = len(wk_arr)
    if k == 1:
        return np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.float32), 0
    phase = wk_arr % 9
    r_round = np.round(rat_arr, 1)
    wk_r_df = pd.DataFrame({"ph": phase, "r": r_round}).value_counts().reset_index(name="cnt")
    ph_u = wk_r_df["ph"].to_numpy(np.int32)
    r_u = wk_r_df["r"].to_numpy(np.float64)
    cnt_u = wk_r_df["cnt"].to_numpy(np.float64)
    m_u = len(ph_u)
    ang_mat = (2.0 * math.pi / 9.0) * ph_u[:, None]
    s_u = np.sin((2.0 * math.pi / 9.0) * ph_u)
    c_u = np.cos((2.0 * math.pi / 9.0) * ph_u)
    r0_init = np.quantile(rat_arr, np.linspace(0.0, 1.0, k + 2)[1:-1])
    for j in range(1, k):
        if r0_init[j] <= r0_init[j - 1]:
            r0_init[j] = r0_init[j - 1] + 0.05
    best_nll, best_params = 1e18, None
    rng = np.random.default_rng(42 + 100 * k)
    for trial in range(40):
        r0_t = r0_init.copy() if trial == 0 else r0_init + rng.uniform(-0.12, 0.12, size=k)
        phi_t = np.linspace(0, 2 * math.pi, k, endpoint=False) if trial == 0 else rng.uniform(0, 2 * math.pi, size=k)
        amp_t = np.full(k, 0.06); pi_t = np.full(k, 1.0 / k)
        for _ in range(30):
            pred_r = r0_t[None, :] + amp_t[None, :] * np.sin(ang_mat + phi_t[None, :])
            diff = np.abs(r_u[:, None] - pred_r)
            excess = np.maximum(0.0, diff - 0.045)
            ll = -0.5 * (diff / 0.065) ** 2 - 4.0 * (excess / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))
            W = np.exp(ll - ll.max(axis=1, keepdims=True)); W /= W.sum(axis=1, keepdims=True)
            Wc = W * cnt_u[:, None]
            for j in range(k):
                wj = Wc[:, j]; ws = float(wj.sum())
                if ws < 5.0: continue
                X = np.column_stack([np.ones(m_u), s_u, c_u])
                Xw = X * wj[:, None]
                beta = np.linalg.solve(Xw.T @ X + np.diag([1e-2, 1.0, 1.0]), Xw.T @ r_u)
                r0_t[j] = float(np.clip(beta[0], 3.1, 5.1))
                amp_t[j] = float(np.clip(math.hypot(beta[1], beta[2]), 0.045, 0.075))
                phi_t[j] = float(math.atan2(beta[2], beta[1]))
                pi_t[j] = ws / float(cnt_u.sum())
        pred_r = r0_t[None, :] + amp_t[None, :] * np.sin(ang_mat + phi_t[None, :])
        diff = np.abs(r_u[:, None] - pred_r)
        excess = np.maximum(0.0, diff - 0.045)
        ll = -0.5 * (diff / 0.065) ** 2 - 4.0 * (excess / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))
        nll = -float(np.sum(cnt_u * np.logaddexp.reduce(ll, axis=1)) / np.sum(cnt_u))
        if pi_t.min() < 0.02: nll += 5.0
        if nll < best_nll:
            best_nll = nll; best_params = (r0_t.copy(), amp_t.copy(), phi_t.copy(), pi_t.copy())
    r0_t, amp_t, phi_t, pi_t = best_params
    ang_n = (2.0 * math.pi / 9.0) * phase[:, None] + phi_t[None, :]
    diff_n = np.abs(r_round[:, None] - (r0_t[None, :] + amp_t[None, :] * np.sin(ang_n)))
    excess_n = np.maximum(0.0, diff_n - 0.045)
    ll_r = -0.5 * (diff_n / 0.065) ** 2 - 4.0 * (excess_n / 0.025) ** 2 + np.log(np.clip(pi_t[None, :], 1e-3, 1.0))
    W_row = np.exp(ll_r - ll_r.max(axis=1, keepdims=True)); W_row /= W_row.sum(axis=1, keepdims=True)
    assign = np.argmax(W_row, axis=1).astype(np.int32)
    max_p = W_row.max(axis=1).astype(np.float32)
    ambig_idx = np.where(max_p < 0.92)[0]
    if len(ambig_idx) > 0:
        day_groups = {}
        for i in np.argsort(ts_arr):
            day_groups.setdefault(int(day_arr[i]), []).append(int(i))
        for _ in range(3):
            for i in ambig_idx:
                idxs = day_groups[int(day_arr[i])]; ti = ts_arr[i]
                ll_tot = ll_r[i].copy()
                for j in range(k):
                    if ll_r[i, j] < ll_r[i].max() - 4.0: continue
                    best_dp = best_dn = 1e9; dp = dn = None
                    for m in idxs:
                        if m == i or assign[m] != j: continue
                        dt = ti - ts_arr[m]
                        if 0.0 < dt < best_dp:
                            best_dp = dt; dp = math.hypot(rx_arr[i] - dx_arr[m], ry_arr[i] - dy_arr[m])
                        elif 0.0 < -dt < best_dn:
                            best_dn = -dt; dn = math.hypot(rx_arr[m] - dx_arr[i], ry_arr[m] - dy_arr[i])
                    if dp is not None and best_dp < 480.0:
                        sg = 1.9 + 0.011 * best_dp; ll_tot[j] += -0.5 * (dp / sg) ** 2 - math.log(sg)
                    else:
                        ll_tot[j] += -0.5 * (6.0 / 6.5) ** 2 - math.log(6.5)
                    if dn is not None and best_dn < 480.0:
                        sg = 1.9 + 0.011 * best_dn; ll_tot[j] += -0.5 * (dn / sg) ** 2 - math.log(sg)
                    else:
                        ll_tot[j] += -0.5 * (6.0 / 6.5) ** 2 - math.log(6.5)
                p_i = np.exp(ll_tot - ll_tot.max()); p_i /= p_i.sum()
                assign[i] = int(np.argmax(p_i)); max_p[i] = float(p_i.max())
    return assign, max_p, len(ambig_idx)

def _link_day_hungarian(ts, rx, ry, dx, dy, max_dt=420.0, new_cost=3.3):
    m = len(ts)
    if m == 0:
        return np.array([], np.int32), np.array([], np.int32), np.array([], np.int32)
    ord_i = np.argsort(ts, kind="mergesort")
    ts, rx, ry, dx, dy = ts[ord_i], rx[ord_i], ry[ord_i], dx[ord_i], dy[ord_i]
    cost = np.full((m, 2 * m), 1e4, dtype=np.float64)
    for i in range(m):
        cost[i, m + i] = new_cost
        for p in range(i):
            dt = ts[i] - ts[p]
            if dt <= 0.0 or dt > max_dt: continue
            d = math.hypot(rx[i] - dx[p], ry[i] - dy[p])
            sig = 1.7 + 0.010 * dt
            cost[i, p] = 0.5 * (d / sig) ** 2 + math.log(sig) + (0.8 if dt < 8.0 else 0.0)
    r_ind, c_ind = linear_sum_assignment(cost)
    prev_p = np.full(m, -1, np.int32); next_p = np.full(m, -1, np.int32)
    for i, c in zip(r_ind, c_ind):
        if c < m: prev_p[i] = c; next_p[c] = i
    cid = np.full(m, -1, np.int32); nc = 0
    for i in range(m):
        if prev_p[i] == -1: cid[i] = nc; nc += 1
        else: cid[i] = cid[prev_p[i]]
    inv = np.empty(m, np.int32); inv[ord_i] = np.arange(m)
    return cid[inv], np.where(prev_p[inv] >= 0, ord_i[np.maximum(0, prev_p[inv])], -1), np.where(next_p[inv] >= 0, ord_i[np.maximum(0, next_p[inv])], -1)

def _discover_complementary_p2_pairs(full: pd.DataFrame):
    p2 = full[full["partner"] == "P2_DMY"].copy()
    p2["age_g"] = p2["rider_age"].fillna(-1).astype(int)
    pairs = []
    for (veh, ag), sg in p2.groupby(["vehicle", "age_g"]):
        rids = sorted(sg["true_rider_id"].unique().tolist())
        w_sets = {int(r): set(sg.loc[sg["true_rider_id"] == r, "w9"].unique()) for r in rids}
        c_vals = {int(r): int((sg["true_rider_id"] == r).sum()) for r in rids}
        partial = [r for r in rids if c_vals[r] >= 100 and len(w_sets[r]) < 9]
        if len(partial) == 2:
            a, b = partial
            if len(w_sets[a] & w_sets[b]) == 0 and (w_sets[a] | w_sets[b]) == set(range(9)):
                ra = float(sg.loc[sg["true_rider_id"] == a, "rider_rating"].median())
                rb = float(sg.loc[sg["true_rider_id"] == b, "rider_rating"].median())
                if abs(ra - rb) <= 0.51:
                    pairs.append((a, b))
    return sorted(pairs)

def build_entities(train_df: pd.DataFrame, test_df: pd.DataFrame):
    t0 = time.time()
    n_tr = len(train_df)
    full = pd.concat([train_df.reset_index(drop=True), test_df.reset_index(drop=True)], ignore_index=True)
    full["partner"] = detect_partner(full["order_time"])
    full["dt_ist"] = parse_ts_ist(full)
    full["vehicle"] = harmonize_vehicle(full["rider_vehicle"])
    full["payment"] = harmonize_payment(full["payment_method"])
    full["dist_km"] = haversine_km(full["restaurant_lat"], full["restaurant_lon"], full["drop_lat"], full["drop_lon"])

    cos_lat = math.cos(math.radians(REF_LAT))
    rmx = (full["restaurant_lon"].to_numpy() - REF_LON) * 111320.0 * cos_lat
    rmy = (full["restaurant_lat"].to_numpy() - REF_LAT) * 111320.0
    rcoords = np.column_stack([rmx, rmy])

    # 1. Partner-specific rest_id (45m DBSCAN + rating gap > 0.15) & cross-partner phys_rest_id
    rest_id = np.full(len(full), -1, dtype=np.int32); nid = 0
    for _, grp_i in full.groupby(["partner", "cuisine"]).groups.items():
        ia = np.asarray(grp_i)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[ia])
        for sub_l in np.unique(lbl):
            m = ia[lbl == sub_l]
            rr = full["restaurant_rating"].to_numpy()[m]
            if rr.max() - rr.min() > 0.15:
                rl = DBSCAN(eps=0.10, min_samples=1).fit_predict(rr[:, None])
                for s2 in np.unique(rl):
                    rest_id[m[rl == s2]] = nid; nid += 1
            else:
                rest_id[m] = nid; nid += 1
    full["rest_id"] = pd.factorize(rest_id, sort=True)[0].astype(np.int32)

    phys_rest_id = np.full(len(full), -1, dtype=np.int32); pnid = 0
    for _, grp_i in full.groupby("cuisine").groups.items():
        ia = np.asarray(grp_i)
        lbl = DBSCAN(eps=45.0, min_samples=1).fit_predict(rcoords[ia])
        phys_rest_id[ia] = lbl + pnid; pnid += int(lbl.max() + 1)
    full["phys_rest_id"] = pd.factorize(phys_rest_id, sort=True)[0].astype(np.int32)

    full["r_lat_c"] = full.groupby("rest_id")["restaurant_lat"].transform("mean").to_numpy()
    full["r_lon_c"] = full.groupby("rest_id")["restaurant_lon"].transform("mean").to_numpy()

    # 2. Drop clusters (50m DBSCAN, singletons grouped cleanly to drop_id=0)
    dmx = (full["drop_lon"].to_numpy() - REF_LON) * 111320.0 * cos_lat
    dmy = (full["drop_lat"].to_numpy() - REF_LAT) * 111320.0
    drop_raw = DBSCAN(eps=50.0, min_samples=1).fit_predict(np.column_stack([dmx, dmy]))
    drop_counts = pd.Series(drop_raw).map(pd.Series(drop_raw).value_counts()).to_numpy()
    drop_id = np.where(drop_counts >= 2, drop_raw + 1, 0).astype(np.int32)
    full["drop_id"] = pd.factorize(drop_id, sort=True)[0].astype(np.int32)
    full["drop_cnt"] = drop_counts.astype(np.int32)
    d_lat_c = full.groupby("drop_id")["drop_lat"].transform("mean").to_numpy()
    d_lon_c = full.groupby("drop_id")["drop_lon"].transform("mean").to_numpy()
    use_dc = drop_id > 0
    full["d_lat_c"] = np.where(use_dc, d_lat_c, full["drop_lat"].to_numpy())
    full["d_lon_c"] = np.where(use_dc, d_lon_c, full["drop_lon"].to_numpy())
    full["dist_clean_km"] = haversine_km(full["r_lat_c"], full["r_lon_c"], full["d_lat_c"], full["d_lon_c"])

    # Local km coordinates centered at (16.52, 75.04)
    full["rx_km"] = ((full["r_lon_c"] - REF_LON) * KM_PER_LON).astype(np.float32)
    full["ry_km"] = ((full["r_lat_c"] - REF_LAT) * KM_PER_LAT).astype(np.float32)
    full["dx_km"] = ((full["d_lon_c"] - REF_LON) * KM_PER_LON).astype(np.float32)
    full["dy_km"] = ((full["d_lat_c"] - REF_LAT) * KM_PER_LAT).astype(np.float32)
    full["delta_x_km"] = (full["dx_km"] - full["rx_km"]).astype(np.float32)
    full["delta_y_km"] = (full["dy_km"] - full["ry_km"]).astype(np.float32)
    full["r_rad_km"] = np.hypot(full["rx_km"], full["ry_km"]).astype(np.float32)
    full["d_rad_km"] = np.hypot(full["dx_km"], full["dy_km"]).astype(np.float32)
    full["bearing_sin"] = (full["delta_y_km"] / np.maximum(1e-4, full["dist_clean_km"])).astype(np.float32)
    full["bearing_cos"] = (full["delta_x_km"] / np.maximum(1e-4, full["dist_clean_km"])).astype(np.float32)

    is_p2 = (full["partner"] == "P2_DMY").to_numpy()
    full["is_p2_missing_age"] = (is_p2 & full["rider_age"].isna().to_numpy()).astype(np.int8)
    rk = (full["partner"].astype(str) + "|" + full["vehicle"].astype(str) + "|"
          + full["rider_age"].fillna(-1).astype(int).astype(str) + "|"
          + full["rider_rating"].round(2).astype(str))
    full["rider_id"] = pd.factorize(rk, sort=True)[0].astype(np.int32)

    # Time, city-wide volume ratios (dow-normalized!), and causal queues
    ts_min = (full["dt_ist"].astype("int64") / 6e10).to_numpy(np.float64)
    ts_sorted = np.sort(ts_min)
    for w in (15, 30, 60):
        lo = np.searchsorted(ts_sorted, ts_min - w, side="left")
        hi = np.searchsorted(ts_sorted, ts_min + w, side="right")
        full[f"city_vol_pm{w}m"] = (hi - lo - 1).astype(np.float32)

    full["date_str"] = full["dt_ist"].dt.strftime("%Y-%m-%d")
    full["day_idx_int"] = (full["dt_ist"].dt.floor("D") - pd.Timestamp("2026-10-01")).dt.days.astype(np.int32)
    full["hour_int"] = full["dt_ist"].dt.hour.astype(np.int32)
    full["hour_float"] = (full["dt_ist"].dt.hour + full["dt_ist"].dt.minute / 60.0 + full["dt_ist"].dt.second / 3600.0).astype(np.float32)
    full["half_hour_int"] = np.clip((full["hour_float"].to_numpy() * 2.0).astype(np.int32), 0, 47)
    full["dow"] = full["dt_ist"].dt.dayofweek.astype(np.int32)
    full["is_weekend"] = (full["dow"] >= 5).astype(np.int8)
    full["is_evening"] = (full["hour_float"] >= 16.5).astype(np.int8)
    full["ts_min"] = full["day_idx_int"] * 1440.0 + full["hour_float"] * 60.0
    full["city_day_vol"] = full.groupby("day_idx_int")["id"].transform("size").astype(np.float32)
    full["city_day_hour_vol"] = full.groupby(["day_idx_int", "hour_int"])["id"].transform("size").astype(np.float32)
    dow_med = full.groupby("dow")["city_day_vol"].transform("median")
    full["city_day_vol_ratio"] = (full["city_day_vol"] / dow_med).astype(np.float32)
    dh_med = full.groupby(["dow", "hour_int"])["city_day_hour_vol"].transform("median")
    full["city_dh_vol_ratio"] = (full["city_day_hour_vol"] / np.maximum(1.0, dh_med)).astype(np.float32)

    items_f = full["items_count"].to_numpy(np.float64)
    full = pd.concat([
        full,
        _compute_queues(full, ts_min, items_f, "phys_rest_id", "pq"),
        _compute_queues(full, ts_min, items_f, "rest_id", "rq"),
    ], axis=1)

    # 3. True Rider Reconstruction v3 (P3 exact, P1 9-wk sine + Markov GPS, P2 safe)
    wk = (full["day_idx_int"].to_numpy() // 7).astype(np.int32)
    day = full["day_idx_int"].to_numpy(np.int32)
    ts = full["ts_min"].to_numpy(np.float64)
    rat = full["rider_rating"].to_numpy(np.float64)
    rx, ry = full["rx_km"].to_numpy(np.float64), full["ry_km"].to_numpy(np.float64)
    dx, dy = full["dx_km"].to_numpy(np.float64), full["dy_km"].to_numpy(np.float64)
    true_rider = np.full(len(full), -1, np.int32)
    rider_prob = np.ones(len(full), np.float32)
    is_pure = np.zeros(len(full), np.int8)
    nid = 0
    for (_, _), idx in full[full["partner"] == "P3_ISO"].groupby(["vehicle", "rider_age"]).groups.items():
        ia = np.asarray(idx); true_rider[ia] = nid; is_pure[ia] = 1; nid += 1
    p1_amb = 0
    for (_, _), idx in full[full["partner"] == "P1_YMD"].groupby(["vehicle", "rider_age"]).groups.items():
        ia = np.asarray(idx)
        k_est = max(1, int(pd.DataFrame({"w": wk[ia], "r": np.round(rat[ia], 1)}).groupby("w")["r"].nunique().max()))
        asg, prb, na = _fit_p1_sine_markov(ts[ia], day[ia], wk[ia], rat[ia], rx[ia], ry[ia], dx[ia], dy[ia], k_est)
        true_rider[ia] = nid + asg; rider_prob[ia] = prb
        if k_est == 1: is_pure[ia] = 1
        p1_amb += na; nid += k_est
    for _, idx in full[full["partner"] == "P2_DMY"].groupby("rider_id").groups.items():
        true_rider[np.asarray(idx)] = nid; nid += 1
    full["true_rider_id"] = pd.factorize(true_rider, sort=True)[0].astype(np.int32)
    full["true_rider_prob"] = rider_prob
    full["is_pure_rider"] = is_pure
    full["wk"] = wk; full["w9"] = (wk % 9).astype(np.int32)

    # Raw rider sequences `rs_*`
    n = len(full); rest_arr = full["rest_id"].to_numpy(np.int32); dist_c = full["dist_clean_km"].to_numpy(np.float64)
    sr_a = rx - _approx_river_x(ry); sd_a = dx - _approx_river_x(dy)
    rs = {
        "rs_dt_prev": np.full(n, 2000.0, np.float32), "rs_dt_next": np.full(n, 2000.0, np.float32),
        "rs_dh_pd": np.full(n, -1.0, np.float32), "rs_dh_pp": np.full(n, -1.0, np.float32), "rs_dh_next": np.full(n, -1.0, np.float32),
        "rs_ord_in_day": np.zeros(n, np.float32), "rs_is_last_day": np.zeros(n, np.float32),
        "rs_same_prev_rest": np.zeros(n, np.float32), "rs_same_next_rest": np.zeros(n, np.float32),
        "rs_prev_cross": np.zeros(n, np.float32), "rs_prev_dist": np.full(n, -1.0, np.float32),
        "rs_prev_idx": np.full(n, -1, np.int32), "rs_next_idx": np.full(n, -1, np.int32),
        "rs_cnt_60": np.zeros(n, np.float32), "rs_cnt_120": np.zeros(n, np.float32),
        "rs_cnt_240": np.zeros(n, np.float32), "rs_cnt_480": np.zeros(n, np.float32),
        "rs_exp_30": np.zeros(n, np.float32), "rs_exp_180": np.zeros(n, np.float32),
    }
    for _, idxs in full.groupby("true_rider_id").groups.items():
        ia = np.asarray(idxs); ia = ia[np.argsort(ts[ia], kind="mergesort")]
        t = ts[ia]; j60 = j120 = j240 = j480 = 0; e30 = e180 = 0.0; c_day = 0
        for pos in range(len(ia)):
            cur = ia[pos]; ti = t[pos]
            if pos > 0:
                prv = ia[pos - 1]; dt = float(ti - t[pos - 1])
                rs["rs_dt_prev"][cur] = dt; rs["rs_prev_idx"][cur] = prv
                rs["rs_dh_pd"][cur] = float(math.hypot(rx[cur] - dx[prv], ry[cur] - dy[prv]))
                rs["rs_dh_pp"][cur] = float(math.hypot(rx[cur] - rx[prv], ry[cur] - ry[prv]))
                rs["rs_same_prev_rest"][cur] = 1.0 if rest_arr[cur] == rest_arr[prv] else 0.0
                rs["rs_prev_cross"][cur] = 1.0 if (sd_a[prv] * sr_a[cur] < 0.0) else 0.0
                rs["rs_prev_dist"][cur] = dist_c[prv]
                e30 = (e30 + 1.0) * math.exp(-dt / 30.0); e180 = (e180 + 1.0) * math.exp(-dt / 180.0)
                c_day = c_day + 1 if day[cur] == day[prv] else 0
            rs["rs_ord_in_day"][cur] = float(c_day)
            if pos + 1 < len(ia):
                nxt = ia[pos + 1]
                rs["rs_dt_next"][cur] = float(t[pos + 1] - ti); rs["rs_next_idx"][cur] = nxt
                rs["rs_dh_next"][cur] = float(math.hypot(rx[nxt] - dx[cur], ry[nxt] - dy[cur]))
                rs["rs_same_next_rest"][cur] = 1.0 if rest_arr[cur] == rest_arr[nxt] else 0.0
                if day[nxt] != day[cur]: rs["rs_is_last_day"][cur] = 1.0
            else:
                rs["rs_is_last_day"][cur] = 1.0
            while t[j60] < ti - 60.0: j60 += 1
            while t[j120] < ti - 120.0: j120 += 1
            while t[j240] < ti - 240.0: j240 += 1
            while t[j480] < ti - 480.0: j480 += 1
            rs["rs_cnt_60"][cur] = float(pos - j60); rs["rs_cnt_120"][cur] = float(pos - j120)
            rs["rs_cnt_240"][cur] = float(pos - j240); rs["rs_cnt_480"][cur] = float(pos - j480)
            rs["rs_exp_30"][cur] = float(e30); rs["rs_exp_180"][cur] = float(e180)
    rs["rs_is_first_day"] = (rs["rs_ord_in_day"] == 0).astype(np.float32)
    full = pd.concat([full, pd.DataFrame(rs)], axis=1)

    # 4. Hungarian daily chain matching for merged P2_DMY groups (v4)!
    merged_p2 = set()
    for rid, g in full[full["partner"] == "P2_DMY"].groupby("true_rider_id"):
        m60 = g["rs_dt_prev"] < 60.0
        med_dh = float(g.loc[m60, "rs_dh_pd"].median()) if m60.sum() >= 20 else 0.0
        if med_dh > 3.5 or len(g) > 1350:
            merged_p2.add(int(rid))
    chain_id = np.full(n, -1, np.int32); is_p2m = np.zeros(n, np.int8)
    cs_prev_idx = full["rs_prev_idx"].to_numpy(np.int32).copy()
    cs_next_idx = full["rs_next_idx"].to_numpy(np.int32).copy()
    nxt_cid = 0
    for rid, gidx in full.groupby("true_rider_id").groups.items():
        ia_all = np.asarray(gidx)
        if int(rid) in merged_p2:
            is_p2m[ia_all] = 1
            by_d = {}
            for i in ia_all: by_d.setdefault(int(day[i]), []).append(int(i))
            for dlist in by_d.values():
                ia = np.asarray(dlist, np.int32)
                lc, pp_l, np_l = _link_day_hungarian(ts[ia], rx[ia], ry[ia], dx[ia], dy[ia])
                chain_id[ia] = nxt_cid + lc
                cs_prev_idx[ia] = np.where(pp_l >= 0, ia[np.maximum(0, pp_l)], -1)
                cs_next_idx[ia] = np.where(np_l >= 0, ia[np.maximum(0, np_l)], -1)
                nxt_cid += int(lc.max()) + 1
        else:
            for d in np.unique(day[ia_all]):
                chain_id[ia_all[day[ia_all] == d]] = nxt_cid; nxt_cid += 1

    ky_r = np.array([-15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0])
    kx_r = np.array([0.95, 1.45, 0.90, -1.15, -1.05, -0.75, -0.10, 2.25, 2.40, 2.40, -0.20, -0.60, -0.85])
    sr_v4 = rx - np.interp(ry, ky_r, kx_r); sd_v4 = dx - np.interp(dy, ky_r, kx_r)
    cs = {
        "chain_id": chain_id, "is_p2_merged": is_p2m, "cs_prev_idx": cs_prev_idx, "cs_next_idx": cs_next_idx,
        "cs_dt_prev": full["rs_dt_prev"].to_numpy(np.float32).copy(),
        "cs_dt_next": full["rs_dt_next"].to_numpy(np.float32).copy(),
        "cs_dh_pd": full["rs_dh_pd"].to_numpy(np.float32).copy(),
        "cs_dh_pp": full["rs_dh_pp"].to_numpy(np.float32).copy(),
        "cs_dh_next": full["rs_dh_next"].to_numpy(np.float32).copy(),
        "cs_ord_in_day": full["rs_ord_in_day"].to_numpy(np.float32).copy(),
        "cs_cnt_240": full["rs_cnt_240"].to_numpy(np.float32).copy(),
        "cs_prev_cross": full["rs_prev_cross"].to_numpy(np.float32).copy(),
        "cs_is_first_day": full["rs_is_first_day"].to_numpy(np.float32).copy(),
    }
    for i in np.where(is_p2m == 1)[0]:
        p, nx = cs_prev_idx[i], cs_next_idx[i]
        if p >= 0:
            cs["cs_dt_prev"][i] = float(ts[i] - ts[p])
            cs["cs_dh_pd"][i] = float(math.hypot(rx[i] - dx[p], ry[i] - dy[p]))
            cs["cs_dh_pp"][i] = float(math.hypot(rx[i] - rx[p], ry[i] - ry[p]))
            cs["cs_prev_cross"][i] = 1.0 if (sd_v4[p] * sr_v4[i] < 0.0) else 0.0
            cs["cs_is_first_day"][i] = 0.0
        else:
            cs["cs_dt_prev"][i] = 1200.0; cs["cs_dh_pd"][i] = -1.0; cs["cs_dh_pp"][i] = -1.0
            cs["cs_prev_cross"][i] = 0.0; cs["cs_is_first_day"][i] = 1.0
        if nx >= 0:
            cs["cs_dt_next"][i] = float(ts[nx] - ts[i])
            cs["cs_dh_next"][i] = float(math.hypot(rx[nx] - dx[i], ry[nx] - dy[i]))
        else:
            cs["cs_dt_next"][i] = 1200.0; cs["cs_dh_next"][i] = -1.0
    for i in np.where((is_p2m == 0) & (cs_prev_idx >= 0))[0]:
        cs["cs_prev_cross"][i] = 1.0 if (sd_v4[cs_prev_idx[i]] * sr_v4[i] < 0.0) else 0.0
    tmp_p2 = pd.DataFrame({"cid": chain_id, "m": is_p2m})
    for _, idxs in tmp_p2[tmp_p2["m"] == 1].groupby("cid").groups.items():
        ia = np.asarray(idxs); ia = ia[np.argsort(ts[ia], kind="mergesort")]; j240 = 0
        for pos, cur in enumerate(ia):
            cs["cs_ord_in_day"][cur] = float(pos)
            while ts[ia[j240]] < ts[cur] - 240.0: j240 += 1
            cs["cs_cnt_240"][cur] = float(pos - j240)
    cs["chain_size"] = pd.Series(chain_id).map(pd.Series(chain_id).value_counts()).to_numpy(np.int32)
    full = pd.concat([full, pd.DataFrame(cs)], axis=1)

    # 5. entities_v5: Auto-discover complementary 0-overlap P2_DMY pairs + wk%9 sub-regimes!
    discovered_pairs = _discover_complementary_p2_pairs(full)
    remap = {b: a for a, b in discovered_pairs}
    rid_v4 = full["true_rider_id"].to_numpy(np.int32)
    rid_mapped = np.array([remap.get(int(r), int(r)) for r in rid_v4], dtype=np.int32)
    uniq_r = sorted(np.unique(rid_mapped)); r2idx = {r: i for i, r in enumerate(uniq_r)}
    full["rider_v5_id"] = np.array([r2idx[int(r)] for r in rid_mapped], dtype=np.int32)
    full["orig_rider_v4_id"] = rid_v4

    p2_sub = full[full["partner"] == "P2_DMY"].copy()
    p2_sub["age_g"] = p2_sub["rider_age"].fillna(-1).astype(int)
    w9_change_map = {}
    for (veh, ag), sg in p2_sub.groupby(["vehicle", "age_g"]):
        if sg["orig_rider_v4_id"].nunique() < 2: continue
        piv = sg.pivot_table(index="orig_rider_v4_id", columns="w9", values="id", aggfunc="size", fill_value=0)
        for w in range(9):
            if w not in piv.columns: piv[w] = 0
        piv = piv[list(range(9))]
        sibling_mask = np.zeros(9, dtype=np.int32)
        for _, row in piv.iterrows():
            vals = row.to_numpy()
            if (vals == 0).any() and vals.max() >= 25:
                for w in range(9):
                    sibling_mask[w] = sibling_mask[w] * 2 + (1 if vals[w] >= 15 else 0)
        if len(set(sibling_mask)) > 1:
            for rid_s, row in piv.iterrows():
                if row.min() >= 10 and int(rid_s) not in (98, 108):
                    reg_id = {}; seen = {}
                    for w in range(9):
                        k = int(sibling_mask[w])
                        if k not in seen: seen[k] = len(seen)
                        reg_id[w] = seen[k]
                    if len(seen) >= 2: w9_change_map[int(rid_s)] = reg_id
        for rid_s, row in piv.iterrows():
            if int(rid_s) in w9_change_map or int(rid_s) in (98, 108): continue
            vals = row.to_numpy(np.float64)
            if vals.min() >= 3 and vals.max() >= 3.0 * np.median(vals):
                hi_mask = vals >= 2.0 * np.median(vals)
                reg_id = {w: (1 if hi_mask[w] else 0) for w in range(9)}
                w9_change_map[int(rid_s)] = reg_id
                for rid_o, row_o in piv.iterrows():
                    if int(rid_o) != int(rid_s) and int(rid_o) not in w9_change_map and row_o.mean() >= 100:
                        w9_change_map[int(rid_o)] = reg_id

    p1_sub = full[full["partner"] == "P1_YMD"]
    p1_overlap_keys = {(v, float(a), float(r)) for (v, a, r), sg in p1_sub.groupby(["vehicle", "rider_age", "rider_rating"]) if sg["orig_rider_v4_id"].nunique() >= 2}
    sub_keys = []
    v5_arr = full["rider_v5_id"].to_numpy(np.int32); w9_arr = full["w9"].to_numpy(np.int32)
    part_arr = full["partner"].to_numpy(); veh_arr = full["vehicle"].to_numpy()
    age_arr = full["rider_age"].to_numpy(np.float64); rat_arr = full["rider_rating"].to_numpy(np.float64)
    for i in range(n):
        r4 = int(rid_v4[i]); r5 = int(v5_arr[i])
        if r4 in w9_change_map: sub_keys.append((r5, 1, w9_change_map[r4][int(w9_arr[i])]))
        elif part_arr[i] == "P1_YMD" and (veh_arr[i], float(age_arr[i]), float(rat_arr[i])) in p1_overlap_keys:
            sub_keys.append((r5, 2, int(round(rat_arr[i] * 10))))
        else: sub_keys.append((r5, 0, 0))
    u_sub = sorted(set(sub_keys)); s2idx = {k: i for i, k in enumerate(u_sub)}
    full["rider_w9_sub_id"] = np.array([s2idx[k] for k in sub_keys], dtype=np.int32)
    full["is_p1_slot_coll"] = np.array([1 if k[1] == 2 else 0 for k in sub_keys], dtype=np.int8)
    full["is_p2_regime_mix"] = np.array([1 if (int(rid_v4[i]) in w9_change_map or full["is_p2_merged"].iloc[i] == 1) else 0 for i in range(n)], dtype=np.int8)

    meta = {
        "n_rest": int(full["rest_id"].nunique()), "n_phys_rest": int(full["phys_rest_id"].nunique()),
        "n_drop": int(full["drop_id"].nunique()), "n_rider_v4": int(full["true_rider_id"].nunique()),
        "n_rider_v5": len(uniq_r), "n_rider_sub": len(u_sub), "n_days": int(full["day_idx_int"].nunique()),
        "n_chain": int(nxt_cid), "exact_p2_pairs": discovered_pairs, "p1_amb_resolved": p1_amb,
    }
    print(f"Entities v5 built in {time.time()-t0:.1f}s | {meta}")
    m_chk = (full["is_p2_merged"] == 1) & (full["cs_dt_prev"] < 60.0)
    print(f"  Merged P2 Hungarian chains: raw med_dh={full.loc[full['is_p2_merged']==1, 'rs_dh_pd'].median():.2f} km -> cleaned={full.loc[m_chk, 'cs_dh_pd'].median():.2f} km")
    tr_out, te_out = full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True)
    for col in ("rest_id", "phys_rest_id", "drop_id", "rider_v5_id"):
        cov = 100.0 * te_out[col].isin(set(tr_out[col].unique())).mean()
        print(f"  Test entity coverage [{col:12s}]: {cov:.2f}% of test orders seen in train")
    return tr_out, te_out, meta

tr_e, te_e, META = build_entities(train_raw, test_raw)
y_all = tr_e[TARGET_COL].to_numpy(np.float64)
partner_tr = tr_e["partner"].to_numpy()
te_ids = te_e[ID_COL]"""
))

# ==============================================================================
# 4. BASELINE SANITY CHECKS
# ==============================================================================
cells.append(md(
"""## 4. Baseline Sanity Checks (Constant Mean & Starter Numeric Ridge)

Establishing simple, reproducible anchors on the **exact same 5-fold split**:
- **Constant Mean (`~18.51` RMSE):** Variance of `delivery_minutes` alone.
- **Starter Numeric Ridge (`~17.90` RMSE):** Raw coordinates, ratings, items, order value, and age explain almost none of the city physics — `P3_ISO` suffers `24.29` RMSE!
- *(For reference, Harmonized LightGBM without entity recovery or physics plateaus at `6.8239` RMSE — confirming that domain discovery drives `>98%` of our improvement.)*"""
))

cells.append(code(
"""oof_mean = np.zeros(len(y_all))
for f in RUN_FOLDS:
    oof_mean[folds == f] = y_all[folds != f].mean()
m_eval = np.isin(folds, RUN_FOLDS)
print(f"Constant Mean RMSE (folds={RUN_FOLDS}): {np.sqrt(np.mean((y_all[m_eval] - oof_mean[m_eval])**2)):.4f}")

raw_num_cols = ["restaurant_lat", "restaurant_lon", "restaurant_rating", "drop_lat", "drop_lon", "items_count", "order_value", "rider_age", "rider_rating"]
oof_lr = np.zeros(len(y_all))
for f in RUN_FOLDS:
    mt, mv = folds != f, folds == f
    med = tr_e.loc[mt, raw_num_cols].median()
    oof_lr[mv] = Ridge(alpha=1.0).fit(tr_e.loc[mt, raw_num_cols].fillna(med), y_all[mt]).predict(tr_e.loc[mv, raw_num_cols].fillna(med))
print("Starter Numeric LR RMSE:", {k: round(v, 4) for k, v in score_oof(y_all[m_eval], oof_lr[m_eval], partner_tr[m_eval]).items()})"""
))

# ==============================================================================
# 5. NAVAPUR PHYSICS V12 (121-KNOT RIVER + VAR(D) MLE + GATED EB L2 + LP_RZ + R122)
# ==============================================================================
cells.append(md(
"""## 5. Differentiable Physics Simulator (`NavapurPhysicsV12`) & Discovery Diagnostics

Every delivery duration is modeled additively and multiplicatively in PyTorch, with **every target-dependent parameter fit strictly inside each CV training fold (`folds != f`)**:

$$
\\hat{y}_i = \\text{prep}_i(\\text{rest, cui, items, hh, fest}) + \\text{queue}_i(\\text{rest}, t) + \\text{travel}_i\\bigl(d_{121\\text{-knot}},\\text{veh},\\text{rider}_{\\text{circ}},\\text{lp}_{1h},\\text{day},\\text{hubs}\\bigr) + \\text{handover}_i(\\text{drop}_{\\text{wHierSS}},\\text{cod},\\text{lp}_{rz}) + \\text{disp}_i(\\Delta t, dh) + \\text{fest}_{17{:}00,i}
$$

- **Heteroscedastic Variance Law:** $\\text{var}_i = a_r + b_r \\cdot T_i^2$, estimated in-fold to compute unbiased $1 / \\text{var}_i$ Gaussian MLE weights **and** automatic `rider_l2_gate` shrinkage on bimodal/small-$n$ riders.
- **River Geometry:** `121`-knot (`0.25 km`) smoothing spline snapped strictly inside each fold via localized 1D discrete coordinate descent (`snap_river_knots_fast`) at steps `100, 260, 440, 620`.
- **Bayesian Post-Steps:** `var(d)` precision-weighted Hierarchical Spike-and-Slab EM (`wHierSS`), precision-weighted `dhChainEB` (`lam=12.0`), and conservative in-fold Entity XOR bank-side flip (`thr=80.0`)."""
))

cells.append(code(
"""_INIT_KY = np.array([-15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0], dtype=np.float32)
_INIT_KX = np.array([0.95, 1.45, 0.90, -1.15, -1.05, -0.75, -0.10, 2.25, 2.40, 2.40, -0.20, -0.60, -0.85], dtype=np.float32)

def _hub_init_km():
    hubs_ll = [
        (16.530, 75.010), (16.500, 74.992), (16.565, 75.030),
        (16.530, 75.070), (16.490, 75.070), (16.570, 75.070),
    ]
    lats = np.array([h[0] for h in hubs_ll], dtype=np.float32)
    lons = np.array([h[1] for h in hubs_ll], dtype=np.float32)
    return torch.tensor((lons - REF_LON) * KM_PER_LON), torch.tensor((lats - REF_LAT) * KM_PER_LAT)

def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

def _estimate_infold_prec(r_tr: np.ndarray, rid_tr: np.ndarray, pred_tr: np.ndarray, prior_n: float = 25.0):
    g = pd.DataFrame({"r": rid_tr, "s2": r_tr ** 2}).groupby("r")["s2"].agg(n="size", s="sum")
    glob = float(np.mean(r_tr ** 2))
    s2_lut = (g["s"] + prior_n * glob) / (g["n"] + prior_n)
    var_r = pd.Series(rid_tr).map(s2_lut).to_numpy(np.float64)
    var_i = np.clip(0.70 * var_r + 0.30 * ((0.105 * np.maximum(pred_tr, 15.0)) ** 2), 9.0, 260.0)
    return 1.0 / var_i, float(np.median(var_i))

def exact_hier_ss_em_weighted(r_nd_tr, d_tr, w_prec_tr, cnt_all, d_eval, n_drop, sig_base2):
    prec = np.clip(np.asarray(w_prec_tr, dtype=np.float64), 1e-4, 1.0)
    r = np.asarray(r_nd_tr, dtype=np.float64)
    g = pd.DataFrame({"d": d_tr, "pw": prec, "pwr": prec * r, "cnt1": 1.0}).groupby("d").agg(sw=("pw", "sum"), swr=("pwr", "sum"), n=("cnt1", "sum"))
    idx = g.index.to_numpy()
    sw = g["sw"].to_numpy(np.float64); m_arr = g["swr"].to_numpy(np.float64) / sw; n_arr = g["n"].to_numpy(np.float64)
    logc_all = np.log1p(cnt_all.astype(np.float64))
    fit_m = (sw * sig_base2) >= 10.0
    if fit_m.sum() < 100: fit_m = n_arr >= 10.0
    swf, mf, lf = sw[fit_m], m_arr[fit_m], logc_all[idx[fit_m]]
    mu0 = float(np.median(mf)); hi = mf[mf > mu0 + 3.5]
    mu1 = float(np.median(hi)) if len(hi) >= 10 else mu0 + 7.9
    a, b, s0_2, s1_2 = -5.0, 0.70, 0.25 ** 2, 1.70 ** 2
    for _ in range(55):
        pi_f = np.clip(_sigmoid_np(a + b * lf), 0.005, 0.70)
        v0, v1 = 1.0 / swf + s0_2, 1.0 / swf + s1_2
        lp0 = np.log(1.0 - pi_f) - 0.5 * ((mf - mu0) ** 2 / v0 + np.log(v0))
        lp1 = np.log(pi_f) - 0.5 * ((mf - mu1) ** 2 / v1 + np.log(v1))
        mx = np.maximum(lp0, lp1)
        w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx)); w0 = 1.0 - w1
        def nll(ab):
            p = _sigmoid_np(np.clip(ab[0] + ab[1] * lf, -12.0, 12.0))
            return -float(np.mean(w1 * np.log(p + 1e-9) + w0 * np.log(1.0 - p + 1e-9))) + 1e-3 * (ab[1] ** 2)
        res = minimize(nll, [a, b], method="BFGS")
        a, b = float(res.x[0]), float(np.clip(res.x[1], -1.0, 2.0))
        pv0, pv1 = 1.0 / (swf + 1.0 / s0_2), 1.0 / (swf + 1.0 / s1_2)
        pm0, pm1 = pv0 * (swf * mf + mu0 / s0_2), pv1 * (swf * mf + mu1 / s1_2)
        mu0 = float(np.sum(w0 * pm0) / max(np.sum(w0), 1e-6))
        mu1 = max(mu0 + 4.5, float(np.sum(w1 * pm1) / max(np.sum(w1), 1e-6)))
        s0_2 = float(np.clip(np.sum(w0 * ((pm0 - mu0) ** 2 + pv0)) / max(np.sum(w0), 1e-6), 0.02, 1.0))
        s1_2 = float(np.clip(np.sum(w1 * ((pm1 - mu1) ** 2 + pv1)) / max(np.sum(w1), 1e-6), 0.5, 6.0))
    pi_all = np.clip(_sigmoid_np(a + b * logc_all), 0.003, 0.70)
    pi_o = pi_all[idx]; v0, v1 = 1.0 / sw + s0_2, 1.0 / sw + s1_2
    lp0 = np.log(1.0 - pi_o) - 0.5 * ((m_arr - mu0) ** 2 / v0 + np.log(v0))
    lp1 = np.log(pi_o) - 0.5 * ((m_arr - mu1) ** 2 / v1 + np.log(v1))
    mx = np.maximum(lp0, lp1)
    w1 = np.exp(lp1 - mx) / (np.exp(lp0 - mx) + np.exp(lp1 - mx))
    pv0, pv1 = 1.0 / (sw + 1.0 / s0_2), 1.0 / (sw + 1.0 / s1_2)
    pm0, pm1 = pv0 * (sw * m_arr + mu0 / s0_2), pv1 * (sw * m_arr + mu1 / s1_2)
    lut_d = (1.0 - pi_all) * mu0 + pi_all * mu1; lut_d[idx] = w1 * pm1 + (1.0 - w1) * pm0
    lut_w = pi_all.copy(); lut_w[idx] = w1
    return lut_d[d_eval], lut_w[d_eval], (a, b, mu0, mu1, math.sqrt(s0_2), math.sqrt(s1_2))

def compute_unsupervised_log_pref(tr_df: pd.DataFrame, te_df: pd.DataFrame):
    full = pd.concat([tr_df[["rider_v5_id", "hour_int"]], te_df[["rider_v5_id", "hour_int"]]], ignore_index=True)
    n_r = int(full["rider_v5_id"].max()) + 1
    c_rh = np.zeros((n_r, 24), dtype=np.float64)
    np.add.at(c_rh, (full["rider_v5_id"].to_numpy(), full["hour_int"].to_numpy()), 1.0)
    p_city = np.maximum(c_rh.sum(axis=0) / c_rh.sum(), 1e-4)
    p_r_h = (c_rh + 8.0 * p_city[None, :]) / (c_rh.sum(axis=1, keepdims=True) + 8.0)
    lp_mat = np.clip(np.log(p_r_h / p_city[None, :]), -2.5, 2.5)
    return lp_mat[tr_df["rider_v5_id"].to_numpy(), tr_df["hour_int"].to_numpy()], lp_mat[te_df["rider_v5_id"].to_numpy(), te_df["hour_int"].to_numpy()]

def compute_unsupervised_v12_feats(tr_df: pd.DataFrame, te_df: pd.DataFrame):
    full = pd.concat([
        tr_df[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int", "is_p2_merged"]],
        te_df[["id", "rider_v5_id", "chain_id", "rx_km", "ry_km", "dx_km", "dy_km", "hour_int", "is_p2_merged"]],
    ], ignore_index=True)
    n_tr = len(tr_df)
    n_r = int(full["rider_v5_id"].max()) + 1
    rz_all = (np.round(full["rx_km"].to_numpy() / 2.0).astype(int) + 5) * 10 + (np.round(full["ry_km"].to_numpy() / 2.0).astype(int) + 5)
    rz_c, _ = pd.factorize(rz_all)
    cnt_z = np.zeros((n_r, int(rz_c.max()) + 1), dtype=np.float64)
    np.add.at(cnt_z, (full["rider_v5_id"].to_numpy(), rz_c), 1.0)
    pz = np.maximum(cnt_z.sum(0) / cnt_z.sum(), 1e-6)
    prz = (cnt_z + 8.0 * pz[None, :]) / (cnt_z.sum(1, keepdims=True) + 8.0)
    lp_rz = np.clip(np.log(prz / pz[None, :]), -3.0, 3.0)[full["rider_v5_id"].to_numpy(), rz_c]

    hx = full.groupby("rider_v5_id")["rx_km"].transform("mean").to_numpy(np.float64)
    hy = full.groupby("rider_v5_id")["ry_km"].transform("mean").to_numpy(np.float64)
    d_home = np.hypot(full["rx_km"].to_numpy(np.float64) - hx, full["ry_km"].to_numpy(np.float64) - hy) / 5.0

    ch_rx = full.groupby("chain_id")["rx_km"].transform("mean").to_numpy(np.float32) / 5.0
    ch_ry = full.groupby("chain_id")["ry_km"].transform("mean").to_numpy(np.float32) / 5.0
    p2_spat = np.column_stack([
        full["rx_km"].to_numpy(np.float32) / 5.0, full["ry_km"].to_numpy(np.float32) / 5.0,
        full["dx_km"].to_numpy(np.float32) / 5.0, full["dy_km"].to_numpy(np.float32) / 5.0,
        ch_rx, ch_ry,
    ]).astype(np.float32)
    lp1_tr, lp1_te = compute_unsupervised_log_pref(tr_df, te_df)
    return lp1_tr, lp1_te, lp_rz[:n_tr], lp_rz[n_tr:], d_home[:n_tr], d_home[n_tr:], p2_spat[:n_tr], p2_spat[n_tr:]

def estimate_var_travel_infold(r_tr, rid_tr, trav_tr, pred_tr, n_rider, prior_n=30.0):
    r2 = np.asarray(r_tr, dtype=np.float64) ** 2
    t2 = np.clip(np.asarray(trav_tr, dtype=np.float64), 1.0, 120.0) ** 2
    glob_a = float(np.clip(np.median(r2) * 1.4, 8.0, 40.0))
    glob_b = float(np.clip(np.sum((r2 - glob_a) * t2) / max(np.sum(t2 ** 2), 1e-6), 0.002, 0.10))
    cnt = np.bincount(rid_tr, minlength=n_rider).astype(np.float64)
    sr2 = np.bincount(rid_tr, weights=r2, minlength=n_rider)
    st2 = np.bincount(rid_tr, weights=t2, minlength=n_rider)
    sr2t2 = np.bincount(rid_tr, weights=r2 * t2, minlength=n_rider)
    st4 = np.bincount(rid_tr, weights=t2 ** 2, minlength=n_rider)
    a0 = 14.0
    b_r = np.clip((sr2t2 - a0 * st2 + 30000.0 * glob_b) / (st4 + 30000.0), 0.0, 0.90)
    a_r = np.clip((sr2 - b_r * st2 + prior_n * 14.0) / (cnt + prior_n), 6.0, 120.0)
    var_d = a_r[rid_tr] + b_r[rid_tr] * t2
    var_tot = np.clip(0.85 * var_d + 0.15 * ((0.105 * np.maximum(pred_tr, 15.0)) ** 2), 6.0, 650.0)
    return var_tot, float(np.median(var_tot)), b_r, cnt

def compute_hetero_weights_v12(r_tr, rid_tr, trav_tr, pred_tr, n_rider, power=1.0, dev=DEVICE):
    var_tot, sig_b2, b_r, cnt = estimate_var_travel_infold(r_tr, rid_tr, trav_tr, pred_tr, n_rider=n_rider, prior_n=30.0)
    w = (1.0 / var_tot) ** power
    w = w / np.mean(w)
    l2_gate = np.ones(n_rider, dtype=np.float32)
    l2_gate = np.where(b_r > 0.12, np.clip(1.0 + 120.0 * (b_r - 0.12), 1.0, 40.0), l2_gate)
    l2_gate = np.where(cnt < 90.0, np.maximum(l2_gate, 12.0), l2_gate)
    return torch.tensor(w, dtype=torch.float32, device=dev), var_tot, sig_b2, torch.tensor(l2_gate, dtype=torch.float32, device=dev)

def make_disp_mat_v10(df: pd.DataFrame) -> np.ndarray:
    dt_p = np.clip(df["cs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0)
    dt_n = np.clip(df["cs_dt_next"].to_numpy(np.float32), 0.0, 5000.0)
    dh_p = np.clip(df["cs_dh_pd"].to_numpy(np.float32), 0.0, 25.0)
    dh_n = np.clip(df["cs_dh_next"].to_numpy(np.float32), 0.0, 25.0)
    c240 = df["cs_cnt_240"].to_numpy(np.float32)
    ord0 = (df["cs_ord_in_day"].to_numpy(np.float32) == 0).astype(np.float32)
    is_p2m = df["is_p2_merged"].to_numpy(np.float32)
    p_cr = df["cs_prev_cross"].to_numpy(np.float32)
    has_p = (df["cs_dh_pd"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    has_n = (df["cs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32)
    exp180 = np.clip(df["rs_exp_180"].to_numpy(np.float32), 0.0, 12.0)
    vol_r = np.log(np.clip(df["city_dh_vol_ratio"].to_numpy(np.float32), 0.3, 4.0))
    ldp, ldn = np.log1p(dt_p), np.log1p(dt_n)
    s_long = 1.0 / (1.0 + np.exp(-(dt_p - 140.0) / 50.0))
    same = 1.0 - ord0
    return np.column_stack([
        has_p * np.exp(-dt_p / 8.0), has_p * np.exp(-dt_p / 25.0),
        has_p * np.maximum(0.0, ldp - 4.0), has_p * np.maximum(0.0, ldp - 5.2),
        has_p * np.maximum(0.0, ldp - 6.2), has_p * np.maximum(0.0, ldp - 7.0),
        has_p * same * (1.0 - s_long) * np.minimum(dh_p, 14.0) / 5.0,
        has_p * same * s_long * np.minimum(dh_p, 14.0) / 5.0,
        has_p * same * s_long * np.tanh((dh_p - 6.0) / 3.0),
        has_p * same * np.maximum(0.0, dh_p - 14.0) / 5.0,
        has_p * ord0 * np.minimum(dh_p, 8.0) / 5.0,
        has_p * ord0 * (1.0 / (1.0 + np.exp(-(dh_p - 4.2) / 1.3))),
        ord0 * (1.0 - is_p2m), ord0 * is_p2m,
        (c240 == 0).astype(np.float32), np.maximum(0.0, c240 - 4.0) / 2.0,
        has_p * p_cr * s_long,
        has_n * (np.clip(ldn, 0.0, 6.5) - 3.8), has_n * np.maximum(0.0, ldn - 5.2),
        has_n * np.minimum(dh_n, 14.0) / 5.0,
        has_n * np.exp(-dt_n / 18.0), has_n * np.exp(-dt_n / 40.0),
        np.log1p(exp180), np.maximum(0.0, exp180 - 2.5),
        vol_r, np.maximum(0.0, vol_r - 0.35), np.maximum(0.0, vol_r - 0.35) * np.log1p(exp180),
    ]).astype(np.float32)

def _make_tensors_v12(df, lp_1h, lp_rz, d_home, p2_spat, dev=DEVICE):
    rx, ry = df["rx_km"].to_numpy(np.float32), df["ry_km"].to_numpy(np.float32)
    dx, dy = df["dx_km"].to_numpy(np.float32), df["dy_km"].to_numpy(np.float32)
    hf = df["hour_float"].to_numpy(np.float32)
    hh = df["half_hour_int"].to_numpy(np.float32)
    ang1 = (2.0 * math.pi / 24.0) * hf
    vi = df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy()
    ci = df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy()
    pi = df["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy()
    return {
        "rx": torch.tensor(rx, device=dev), "ry": torch.tensor(ry, device=dev),
        "dx": torch.tensor(dx, device=dev), "dy": torch.tensor(dy, device=dev),
        "mx": torch.tensor(0.5 * (rx + dx), device=dev), "my": torch.tensor(0.5 * (ry + dy), device=dev),
        "d_dir": torch.tensor(df["dist_clean_km"].to_numpy(np.float32), device=dev),
        "rest_id": torch.tensor(df["rest_id"].to_numpy(np.int64), device=dev),
        "drop_id": torch.tensor(df["drop_id"].to_numpy(np.int64), device=dev),
        "rider_id": torch.tensor(df["rider_v5_id"].to_numpy(np.int64), device=dev),
        "rider_sub_id": torch.tensor(df["rider_w9_sub_id"].to_numpy(np.int64), device=dev),
        "day_idx": torch.tensor(df["day_idx_int"].to_numpy(np.int64), device=dev),
        "hh_int": torch.tensor(hh.astype(np.int64), device=dev),
        "hour_f": torch.tensor(hf, device=dev),
        "is_wknd": torch.tensor(df["is_weekend"].to_numpy(np.float32), device=dev),
        "items": torch.tensor(df["items_count"].to_numpy(np.float32) - 2.0, device=dev),
        "is_cod": torch.tensor((df["payment"].to_numpy() == "cod").astype(np.float32), device=dev),
        "is_p2_miss": torch.tensor(df["is_p2_missing_age"].to_numpy(np.float32), device=dev),
        "veh": torch.tensor(vi, dtype=torch.int64, device=dev),
        "cui": torch.tensor(ci, dtype=torch.int64, device=dev),
        "part": torch.tensor(pi, dtype=torch.int64, device=dev),
        "q_mat": torch.tensor(df[QUEUE_COLS].to_numpy(np.float32), device=dev),
        "disp_mat": torch.tensor(make_disp_mat_v10(df), device=dev),
        "cs_dt_prev": torch.tensor(np.clip(df["cs_dt_prev"].to_numpy(np.float32), 0.0, 5000.0), device=dev),
        "cs_dt_next": torch.tensor(np.clip(df["cs_dt_next"].to_numpy(np.float32), 0.0, 5000.0), device=dev),
        "has_next": torch.tensor((df["cs_dh_next"].to_numpy(np.float32) >= 0.0).astype(np.float32), device=dev),
        "tod_basis": torch.tensor(np.column_stack([
            np.sin(ang1), np.cos(ang1), np.sin(2.0 * ang1), np.cos(2.0 * ang1),
            np.sin(3.0 * ang1), np.cos(3.0 * ang1),
        ]).astype(np.float32), device=dev),
        "lp_1h": torch.tensor(lp_1h.astype(np.float32), device=dev),
        "lp_rz": torch.tensor(lp_rz.astype(np.float32), device=dev),
        "d_home": torch.tensor(d_home.astype(np.float32), device=dev),
        "exp_d_short": torch.tensor(np.exp(-df["dist_clean_km"].to_numpy(np.float32) / 2.5), device=dev),
        "u_hh": torch.tensor(np.clip((hf * 2.0 - hh) - 0.5, -0.5, 0.5).astype(np.float32), device=dev),
        "is_p2m": torch.tensor(df["is_p2_merged"].to_numpy(np.float32), device=dev),
        "spat_xy": torch.tensor(p2_spat.astype(np.float32), device=dev),
    }

class NavapurPhysicsV12(nn.Module):
    def __init__(self, n_rest, n_drop, n_rider, n_rider_sub, n_days, n_q, n_disp,
                 n_knots=121, n_bridges=3, n_hubs=6, tod_pace_l2=10.0, tod_bias_l2=2.0, spat_l2=1.0):
        super().__init__()
        self.n_knots = n_knots
        self.tod_pace_l2 = tod_pace_l2
        self.tod_bias_l2 = tod_bias_l2
        self.spat_l2 = spat_l2
        ky = np.linspace(-15.0, 15.0, n_knots, dtype=np.float32)
        self.register_buffer("ky", torch.tensor(ky))
        self.register_buffer("rider_l2_gate", torch.ones(n_rider))
        self.knot_x = nn.Parameter(torch.tensor(np.interp(ky, _INIT_KY, _INIT_KX).astype(np.float32)))
        self.dy_k = float(ky[1] - ky[0])
        self.by = nn.Parameter(torch.tensor([-8.50, 0.60, 9.35]))
        self.log_detour_scale = nn.Parameter(torch.tensor(0.0))
        self.bridge_toll = nn.Parameter(torch.zeros(n_bridges))
        self.global_toll = nn.Parameter(torch.tensor(0.0))
        self.veh_cross_toll = nn.Parameter(torch.zeros(len(VEH_LIST)))
        self.rain_cross_toll = nn.Parameter(torch.tensor(0.0))
        self.global_bias = nn.Parameter(torch.tensor(22.0))
        self.alpha_item = nn.Parameter(torch.tensor(0.075))
        self.b_items_add = nn.Parameter(torch.tensor(-0.70))
        self.b_cod = nn.Parameter(torch.tensor(1.34))
        self.b_p2_miss = nn.Parameter(torch.tensor(0.0))
        self.w_q = nn.Parameter(torch.zeros(n_q))
        self.w_q_pow = nn.Parameter(torch.tensor(0.0))
        self.rest_q_scale = nn.Parameter(torch.zeros(n_rest))
        self.cui_bias = nn.Parameter(torch.zeros(len(CUI_LIST)))
        self.part_bias = nn.Parameter(torch.zeros(len(PART_LIST)))
        self.rest_bias = nn.Parameter(torch.zeros(n_rest))
        self.rest_eve_bias = nn.Parameter(torch.zeros(n_rest))
        self.drop_bias = nn.Parameter(torch.zeros(n_drop))
        self.rider_bias = nn.Parameter(torch.zeros(n_rider))
        self.rider_sub_bias = nn.Parameter(torch.zeros(n_rider_sub))
        self.rider_log_pace = nn.Parameter(torch.zeros(n_rider))
        self.rider_sub_pace = nn.Parameter(torch.zeros(n_rider_sub))
        self.rider_eve_pace = nn.Parameter(torch.zeros(n_rider))
        self.rider_rain_delta = nn.Parameter(torch.zeros(n_rider))
        self.rider_tod_pace = nn.Parameter(torch.zeros(n_rider, 6))
        self.rider_tod_bias = nn.Parameter(torch.zeros(n_rider, 2))
        self.beta_lp_pace = nn.Parameter(torch.tensor(0.0))
        self.beta_lp_bias = nn.Parameter(torch.tensor(0.0))
        self.beta_lprz_all = nn.Parameter(torch.tensor(0.0))
        self.beta_lprz_short = nn.Parameter(torch.tensor(0.0))
        self.beta_lprz_pace = nn.Parameter(torch.tensor(0.0))
        self.p2m_spat_bias = nn.Parameter(torch.zeros(n_rider, 6))
        self.p2m_spat_pace = nn.Parameter(torch.zeros(n_rider, 6))
        self.prep_hh_bias = nn.Parameter(torch.zeros(48))
        self.prep_hh_b_slope = nn.Parameter(torch.zeros(48))
        self.prep_wknd_hh_delta = nn.Parameter(torch.zeros(48))
        self.prep_hh_log_mult = nn.Parameter(torch.zeros(48))
        self.prep_wknd_mult_delta = nn.Parameter(torch.zeros(48))
        self.hh_log_mult = nn.Parameter(torch.zeros(48))
        self.hh_log_slope = nn.Parameter(torch.zeros(48))
        self.wknd_hh_log_delta = nn.Parameter(torch.zeros(48))
        self.veh_hh_log_delta = nn.Parameter(torch.zeros(len(VEH_LIST), 48))
        hx, hy = _hub_init_km()
        self.hub_x = nn.Parameter(hx[:n_hubs].clone())
        self.hub_y = nn.Parameter(hy[:n_hubs].clone())
        self.hub_log_sig = nn.Parameter(torch.full((n_hubs,), math.log(1.4)))
        self.hub_amp_pick = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_drop = nn.Parameter(torch.zeros(n_hubs))
        self.hub_amp_route = nn.Parameter(torch.zeros(n_hubs))
        self.hub_eve_start = nn.Parameter(torch.tensor(17.85))
        self.hub_eve_end = nn.Parameter(torch.tensor(21.90))
        self.day_log_mult = nn.Parameter(torch.zeros(n_days))
        self.day_am_log_delta = nn.Parameter(torch.zeros(n_days))
        self.day_pm_log_delta = nn.Parameter(torch.zeros(n_days))
        self.day_fest_add = nn.Parameter(torch.zeros(n_days))
        self.day_fest_prep = nn.Parameter(torch.zeros(n_days))
        self.t_am = nn.Parameter(torch.tensor(11.5))
        self.t_eve = nn.Parameter(torch.tensor(19.0))
        self.veh_log_pace = nn.Parameter(torch.log(torch.tensor([4.30, 4.75, 6.18, 8.38])))
        self.veh_rain_delta = nn.Parameter(torch.zeros(len(VEH_LIST) - 1))
        self.w_disp = nn.Parameter(torch.zeros(n_disp))
        self.w_disp_p_scale = nn.Parameter(torch.tensor([1.0, 0.8, 1.0]))
        self.b_disp_idle_day = nn.Parameter(torch.tensor(0.0))
        self.b_disp_busy_prev = nn.Parameter(torch.tensor(0.0))
        self.b_disp_busy_step = nn.Parameter(torch.tensor(0.0))
        self.b_next_gap_step = nn.Parameter(torch.tensor(0.0))
        self.b_next_gap_decay = nn.Parameter(torch.tensor(0.0))
        self.b_floor_soft = nn.Parameter(torch.tensor(0.0))

    def _river_x(self, y_km):
        u = ((y_km - self.ky[0]) / self.dy_k).clamp(0.0, float(self.n_knots - 1) - 1e-4)
        i0 = u.long(); t = u - i0.float()
        return (1.0 - t) * self.knot_x[i0] + t * self.knot_x[i0 + 1]

    def forward_components(self, b, soft_cross=True, temp=0.08, prev_pred=None, self_pred=None):
        rx, ry, dx, dy, d_dir = b["rx"], b["ry"], b["dx"], b["dy"], b["d_dir"]
        sr = rx - self._river_x(ry); sd = dx - self._river_x(dy)
        cross = 0.5 * (1.0 - torch.tanh(sr / temp) * torch.tanh(sd / temp)) if soft_cross else (sr * sd < 0.0).float()
        bx = self._river_x(self.by)
        d_via = torch.sqrt((rx[:, None] - bx[None, :]) ** 2 + (ry[:, None] - self.by[None, :]) ** 2 + 1e-6) + torch.sqrt((dx[:, None] - bx[None, :]) ** 2 + (dy[:, None] - self.by[None, :]) ** 2 + 1e-6)
        w_b = F.softmax(-d_via / (0.20 if soft_cross else 0.03), dim=1)
        detour = F.relu((w_b * d_via).sum(dim=1) - d_dir)
        d_eff = d_dir + torch.exp(self.log_detour_scale) * cross * detour
        hh, hf = b["hh_int"], b["hour_f"]
        h_log = self.hh_log_mult[hh] + self.hh_log_slope[hh] * b["u_hh"] + b["is_wknd"] * self.wknd_hh_log_delta[hh] + self.veh_hh_log_delta[b["veh"], hh]
        eve_gate = torch.sigmoid((hf - self.hub_eve_start) / 0.22) * torch.sigmoid((self.hub_eve_end - hf) / 0.22)
        sig2 = torch.exp(2.0 * self.hub_log_sig)[None, :]
        gp = torch.exp(-((rx[:, None] - self.hub_x[None, :]) ** 2 + (ry[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gd = torch.exp(-((dx[:, None] - self.hub_x[None, :]) ** 2 + (dy[:, None] - self.hub_y[None, :]) ** 2) / sig2)
        gm = torch.exp(-((b["mx"][:, None] - self.hub_x[None, :]) ** 2 + (b["my"][:, None] - self.hub_y[None, :]) ** 2) / sig2)
        hub_add = eve_gate * (gp @ self.hub_amp_pick + gd @ self.hub_amp_drop)
        hub_route = eve_gate * ((0.25 * (gp + gd) + 0.5 * gm) @ self.hub_amp_route)
        rid, rsub = b["rider_id"], b["rider_sub_id"]
        is_am = torch.sigmoid((self.t_am - hf) / 0.35); is_pm = torch.sigmoid((hf - self.t_eve) / 0.30)
        ve_full = torch.cat([torch.zeros(1, device=self.veh_rain_delta.device), self.veh_rain_delta])
        day_base = self.day_log_mult[b["day_idx"]] + is_am * self.day_am_log_delta[b["day_idx"]] + is_pm * self.day_pm_log_delta[b["day_idx"]]
        day_tot = day_base * (1.0 + ve_full[b["veh"]] + self.rider_rain_delta[rid])
        fg = torch.sigmoid((hf - 16.95) / 0.14) * torch.sigmoid((22.5 - hf) / 0.30)
        fest_add = fg * self.day_fest_add[b["day_idx"]]
        toll_b = (w_b * self.bridge_toll[None, :]).sum(dim=1) + self.global_toll + self.veh_cross_toll[b["veh"]] + self.rain_cross_toll * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0)
        r_pace = (
            self.rider_log_pace[rid] + self.rider_sub_pace[rsub] + eve_gate * self.rider_eve_pace[rid]
            + (self.rider_tod_pace[rid] * b["tod_basis"]).sum(dim=1)
            + self.beta_lp_pace * b["lp_1h"]
            + self.beta_lprz_pace * b["lp_rz"]
            + b["is_p2m"] * (self.p2m_spat_pace[rid] * b["spat_xy"]).sum(dim=1)
        )
        r_tod_b = (
            (self.rider_tod_bias[rid] * b["tod_basis"][:, :2]).sum(dim=1)
            + self.beta_lp_bias * b["lp_1h"]
            + (self.beta_lprz_all + self.beta_lprz_short * b["exp_d_short"]) * b["lp_rz"]
        )
        p2m_b = b["is_p2m"] * (self.p2m_spat_bias[rid] * b["spat_xy"]).sum(dim=1)
        travel = d_eff * torch.exp((self.veh_log_pace[b["veh"]] + r_pace + h_log + day_tot + hub_route).clamp(-3.5, 4.5)) + cross * toll_b
        q_lin = b["q_mat"] @ self.w_q
        q_tot = (q_lin + self.w_q_pow * (F.relu(q_lin) ** 1.5)) * torch.exp(self.rest_q_scale[b["rest_id"]].clamp(-2.5, 2.2))
        rest_base = self.global_bias + self.cui_bias[b["cui"]] + self.part_bias[b["part"]] + self.rest_bias[b["rest_id"]]
        pm_log = self.prep_hh_log_mult[hh] + b["is_wknd"] * self.prep_wknd_mult_delta[hh] + fg * self.day_fest_prep[b["day_idx"]]
        prep_rest = F.softplus(rest_base) * torch.exp(pm_log.clamp(-0.6, 0.9)) * torch.exp((self.alpha_item * b["items"]).clamp(-0.6, 0.9))
        ps = self.w_disp_p_scale[b["part"]]
        disp_eff = ps * (b["disp_mat"] @ self.w_disp + self.b_disp_idle_day * b["disp_mat"][:, 2] * (torch.exp(day_tot.clamp(-1.0, 1.0)) - 1.0))
        if prev_pred is not None:
            rem = prev_pred - b["cs_dt_prev"]
            disp_eff = disp_eff + ps * (self.b_disp_busy_prev * F.relu(rem - 5.0) + self.b_disp_busy_step * torch.sigmoid((rem - 10.0) / 3.0))
        if self_pred is not None:
            ng = b["cs_dt_next"] - self_pred
            disp_eff = disp_eff + ps * b["has_next"] * (
                self.b_next_gap_step * (torch.sigmoid(ng / 4.0) - 0.5) * torch.exp(-F.relu(ng) / 90.0)
                + self.b_next_gap_decay * torch.sigmoid((-ng - 5.0) / 6.0)
            )
        r_bias_tot = self.rider_bias[rid] + self.rider_sub_bias[rsub] + r_tod_b + p2m_b
        handover = (
            self.drop_bias[b["drop_id"]] + r_bias_tot + self.b_items_add * b["items"]
            + self.b_cod * b["is_cod"] + self.b_p2_miss * b["is_p2_miss"]
            + self.prep_hh_bias[hh] + self.prep_hh_b_slope[hh] * b["u_hh"]
            + b["is_wknd"] * self.prep_wknd_hh_delta[hh] + eve_gate * self.rest_eve_bias[b["rest_id"]]
        )
        pred_lin = prep_rest + q_tot + handover + hub_add + travel + disp_eff + fest_add
        pred = pred_lin + F.softplus(self.b_floor_soft) * F.softplus((12.0 - pred_lin) / 2.5)
        return {"pred": pred, "travel": travel, "d_eff": d_eff, "cross": cross, "sr_river": sr, "sd_river": sd, "disp_eff": disp_eff, "fest_add": fest_add}

    def forward(self, b, soft_cross=True, temp=0.08, prev_pred=None, self_pred=None):
        return self.forward_components(b, soft_cross=soft_cross, temp=temp, prev_pred=prev_pred, self_pred=self_pred)["pred"]

    def reg_loss(self, n_train: float):
        inv_n = 1.0 / n_train
        g = self.rider_l2_gate[:, None]
        w_k = torch.tensor([60.0, 60.0, 140.0, 140.0, 260.0, 260.0], device=self.rider_tod_pace.device)
        reg = inv_n * (
            1.0 * (self.rest_bias ** 2).sum() + 20.0 * (self.drop_bias ** 2).sum()
            + 5.0 * (self.rider_bias ** 2).sum() + 18.0 * (self.rider_sub_bias ** 2).sum()
            + 20.0 * (self.rider_log_pace ** 2).sum() + 80.0 * (self.rider_sub_pace ** 2).sum()
            + 40.0 * (self.rider_eve_pace ** 2).sum() + 120.0 * (self.rider_rain_delta ** 2).sum()
            + 0.25 * max(0.0, self.tod_pace_l2 - 1.0) * 40.0 * ((self.rider_eve_pace ** 2) * self.rider_l2_gate).sum()
            + self.tod_pace_l2 * ((self.rider_tod_pace ** 2) * w_k[None, :] * g).sum()
            + self.tod_bias_l2 * (80.0 * (self.rider_tod_bias ** 2) * g).sum()
            + self.spat_l2 * (40.0 * (self.p2m_spat_bias ** 2).sum() + 160.0 * (self.p2m_spat_pace ** 2).sum())
            + 80.0 * (self.hh_log_slope ** 2).sum() + 30.0 * (self.prep_hh_b_slope ** 2).sum()
            + 12.0 * (self.rest_eve_bias ** 2).sum() + 18.0 * (self.rest_q_scale ** 2).sum()
            + 1.5 * (self.day_log_mult ** 2).sum() + 8.0 * (self.day_am_log_delta ** 2).sum()
            + 2.5 * (self.day_pm_log_delta ** 2).sum() + 10.0 * (self.day_fest_add ** 2).sum()
            + 25.0 * (self.day_fest_prep ** 2).sum()
            + 3.0 * (self.w_q ** 2).sum() + 10.0 * (self.w_q_pow ** 2)
            + 10.0 * (self.bridge_toll ** 2).sum() + 10.0 * (self.global_toll ** 2)
            + 15.0 * (self.veh_cross_toll ** 2).sum() + 15.0 * (self.rain_cross_toll ** 2)
            + 10.0 * (self.veh_rain_delta ** 2).sum() + 60.0 * (self.veh_hh_log_delta ** 2).sum()
            + 8.0 * (self.hub_amp_pick ** 2).sum() + 8.0 * (self.hub_amp_drop ** 2).sum() + 8.0 * (self.hub_amp_route ** 2).sum()
            + 15.0 * (self.w_disp ** 2).sum() + 10.0 * (self.b_items_add ** 2)
            + 30.0 * (self.b_disp_idle_day ** 2 + self.b_disp_busy_prev ** 2 + self.b_disp_busy_step ** 2 + self.b_next_gap_step ** 2 + self.b_next_gap_decay ** 2)
        )
        reg = reg + 0.004 * ((self.hh_log_mult - torch.roll(self.hh_log_mult, 1)) ** 2).mean()
        reg = reg + 0.020 * ((self.wknd_hh_log_delta - torch.roll(self.wknd_hh_log_delta, 1)) ** 2).mean()
        reg = reg + 0.004 * ((self.prep_hh_bias - torch.roll(self.prep_hh_bias, 1)) ** 2).mean()
        reg = reg + 0.020 * ((self.prep_wknd_hh_delta - torch.roll(self.prep_wknd_hh_delta, 1)) ** 2).mean()
        reg = reg + 0.025 * ((self.prep_hh_log_mult - torch.roll(self.prep_hh_log_mult, 1)) ** 2).mean()
        reg = reg + 0.120 * ((self.prep_wknd_mult_delta - torch.roll(self.prep_wknd_mult_delta, 1)) ** 2).mean()
        d2 = self.knot_x[2:] - 2.0 * self.knot_x[1:-1] + self.knot_x[:-2]
        scale_d2 = 0.006 + (0.012 if 30 < self.n_knots <= 70 else (0.040 if self.n_knots > 70 else 0.0))
        return reg + scale_d2 * (d2 ** 2).sum()

@torch.no_grad()
def snap_river_knots_fast(model, b_tr, yt_tr, prev_pred_tr, self_pred_tr, w_tr=None, min_gain=80.0):
    ky = model.ky.detach().cpu().numpy()
    kx = model.knot_x.detach().clone()
    ry = b_tr["ry"].detach().cpu().numpy()
    dy = b_tr["dy"].detach().cpu().numpy()
    n_k = len(ky); n_moved = 0
    for k in range(n_k):
        lo_y = ky[max(0, k - 1)]; hi_y = ky[min(n_k - 1, k + 1)]
        aff_np = ((ry >= lo_y) & (ry <= hi_y)) | ((dy >= lo_y) & (dy <= hi_y))
        if aff_np.sum() < 8:
            continue
        aff = torch.tensor(aff_np, device=yt_tr.device)
        sub_b = {key: val[aff] for key, val in b_tr.items()}
        ys = yt_tr[aff]
        pps = prev_pred_tr[aff] if prev_pred_tr is not None else None
        sps = self_pred_tr[aff] if self_pred_tr is not None else None
        ws = w_tr[aff] if w_tr is not None else None
        p0 = model.forward(sub_b, soft_cross=False, prev_pred=pps, self_pred=sps)
        sq0 = (ys - p0) ** 2
        best_sse = float((ws * sq0).sum() if ws is not None else sq0.sum())
        best_x = cur_x = float(kx[k])
        for x0 in np.unique(np.concatenate([np.linspace(cur_x - 0.85, cur_x + 0.85, 25), [cur_x]])):
            model.knot_x.data[k] = float(x0)
            p = model.forward(sub_b, soft_cross=False, prev_pred=pps, self_pred=sps)
            sq = (ys - p) ** 2
            sse = float((ws * sq).sum() if ws is not None else sq.sum())
            if sse < best_sse - min_gain:
                best_sse, best_x = sse, float(x0)
        if best_x != cur_x:
            kx[k] = best_x; model.knot_x.data[k] = best_x; n_moved += 1
        else:
            model.knot_x.data[k] = cur_x
    return n_moved

def _infold_xor_bank_flip(r_tr, c_tr, cd_tr, sr_tr, sd_tr, rid_r_tr, rid_d_tr, clean_tr,
                          c_ev, cd_ev, rid_r_ev, rid_d_ev, thr=80.0):
    mt = clean_tr & (cd_tr > 1.5)
    flip_r, flip_d = set(), set()
    for r_i in np.unique(rid_r_tr[np.abs(sr_tr) < 0.6]):
        mi = mt & (rid_r_tr == r_i)
        if mi.sum() < 2: continue
        dc = (1.0 - 2.0 * c_tr[mi]) * cd_tr[mi]
        if np.sum((r_tr[mi] - dc) ** 2) < np.sum(r_tr[mi] ** 2) - thr: flip_r.add(int(r_i))
    for d_i in np.unique(rid_d_tr[np.abs(sd_tr) < 0.6]):
        mi = mt & (rid_d_tr == d_i)
        if mi.sum() < 2: continue
        dc = (1.0 - 2.0 * c_tr[mi]) * cd_tr[mi]
        if np.sum((r_tr[mi] - dc) ** 2) < np.sum(r_tr[mi] ** 2) - thr: flip_d.add(int(d_i))
    fxor = (np.isin(rid_r_ev, list(flip_r)) ^ np.isin(rid_d_ev, list(flip_d))).astype(np.float64)
    return fxor * (1.0 - 2.0 * c_ev) * cd_ev, len(flip_r), len(flip_d)

def run_physics_v12(tr_e, te_e, y, folds, meta, run_folds, n_steps=960, n_knots=121,
                    tod_pace_l2=10.0, tod_bias_l2=2.0, spat_l2=1.0, hetero_pow=1.0, use_xor_flip=True, xor_thr=80.0):
    n_tr = len(tr_e); n_rider = int(meta["n_rider_v5"])
    lp1_tr, lp1_te, lprz_tr, lprz_te, dh_tr, dh_te_u, p2sp_tr, p2sp_te = compute_unsupervised_v12_feats(tr_e, te_e)
    b_tr_all = _make_tensors_v12(tr_e, lp1_tr, lprz_tr, dh_tr, p2sp_tr)
    b_te_all = _make_tensors_v12(te_e, lp1_te, lprz_te, dh_te_u, p2sp_te)
    b_full_all = {k: torch.cat([b_tr_all[k], b_te_all[k]], dim=0) for k in b_tr_all}
    prev_idx_full = np.concatenate([tr_e["cs_prev_idx"].to_numpy(np.int32), te_e["cs_prev_idx"].to_numpy(np.int32)])
    y_t = torch.tensor(y, dtype=torch.float32, device=DEVICE)

    cnt_all = np.zeros(meta["n_drop"], dtype=np.float64)
    for d_df in (tr_e, te_e):
        gd = d_df.groupby("drop_id")["drop_cnt"].first()
        cnt_all[gd.index.to_numpy()] = gd.to_numpy()

    rx_tr_a, ry_tr_a = tr_e["rx_km"].to_numpy(np.float64), tr_e["ry_km"].to_numpy(np.float64)
    dx_tr_a, dy_tr_a = tr_e["dx_km"].to_numpy(np.float64), tr_e["dy_km"].to_numpy(np.float64)
    ddir_tr_a = tr_e["dist_clean_km"].to_numpy(np.float64)
    rx_te_a, ry_te_a = te_e["rx_km"].to_numpy(np.float64), te_e["ry_km"].to_numpy(np.float64)
    dx_te_a, dy_te_a = te_e["dx_km"].to_numpy(np.float64), te_e["dy_km"].to_numpy(np.float64)
    ddir_te_a = te_e["dist_clean_km"].to_numpy(np.float64)
    rr_tr_a, rd_tr_a = tr_e["rest_id"].to_numpy(), tr_e["drop_id"].to_numpy()
    rr_te_a, rd_te_a = te_e["rest_id"].to_numpy(), te_e["drop_id"].to_numpy()

    oof_raw = np.zeros(n_tr); oof_ss = np.zeros(n_tr); oof_eb = np.zeros(n_tr); oof_trav = np.zeros(n_tr, dtype=np.float64)
    pred_raw = np.zeros(len(te_e)); pred_ss = np.zeros(len(te_e)); pred_eb = np.zeros(len(te_e))
    f0_knots = None
    for f in run_folds:
        ft0 = time.time()
        tr_m_np, va_m_np = folds != f, folds == f
        tr_m = torch.tensor(tr_m_np, device=DEVICE); va_m = torch.tensor(va_m_np, device=DEVICE)
        b_tr = {k: v[tr_m] for k, v in b_tr_all.items()}; b_va = {k: v[va_m] for k, v in b_tr_all.items()}
        yt_tr, yt_va = y_t[tr_m], y_t[va_m]; n_train = float(tr_m_np.sum())
        rid_tr_np = tr_e.loc[tr_m_np, "rider_v5_id"].to_numpy()

        torch.manual_seed(SEED + f)
        model = NavapurPhysicsV12(
            meta["n_rest"], meta["n_drop"], n_rider, meta["n_rider_sub"],
            meta["n_days"], len(QUEUE_COLS), int(b_tr_all["disp_mat"].shape[1]),
            n_knots=n_knots, tod_pace_l2=tod_pace_l2, tod_bias_l2=tod_bias_l2, spat_l2=spat_l2,
        ).to(DEVICE)
        r_ids = {id(model.knot_x), id(model.by)}
        opt = torch.optim.Adam([
            {"params": [p for p in model.parameters() if id(p) not in r_ids], "lr": 0.10},
            {"params": [model.knot_x, model.by], "lr": 0.025},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)
        pp_tr = sp_tr = pp_va = sp_va = pp_te = sp_te = None
        w_tr = None

        def refresh():
            nonlocal pp_tr, sp_tr, pp_va, sp_va, pp_te, sp_te
            with torch.no_grad():
                pf = model.forward(b_full_all, soft_cross=False).detach().cpu().numpy()
                pp = np.where(prev_idx_full >= 0, pf[np.maximum(0, prev_idx_full)], 0.0).astype(np.float32)
                pt, st = torch.tensor(pp, device=DEVICE), torch.tensor(pf.astype(np.float32), device=DEVICE)
                pp_tr, sp_tr = pt[:n_tr][tr_m], st[:n_tr][tr_m]
                pp_va, sp_va = pt[:n_tr][va_m], st[:n_tr][va_m]
                pp_te, sp_te = pt[n_tr:], st[n_tr:]

        best_va, best_state = 1e9, None
        snap_s = min(100, n_steps // 3)
        ref_set = {140, 260, 380, 500, 660, 820} if n_steps >= 520 else {n_steps // 2}
        wt_set = {100, 180, 300, 420, 540, 700, 860} if n_steps >= 560 else {min(60, n_steps // 2)}
        resnap_set = {260, 440, 620} if n_steps >= 650 else set()
        for step in range(n_steps):
            if step == snap_s:
                nm = snap_river_knots_fast(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=None, min_gain=120.0)
                if f == run_folds[0]: print(f"  [f{f} step {step}] fast river knots ({n_knots}) snapped: {nm}")
            if step in ref_set:
                refresh()
            if hetero_pow > 0.0 and step in wt_set:
                with torch.no_grad():
                    out_tr = model.forward_components(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr)
                    w_tr, _, _, l2_gate = compute_hetero_weights_v12(
                        y[tr_m_np] - out_tr["pred"].detach().cpu().numpy(), rid_tr_np,
                        out_tr["travel"].detach().cpu().numpy(), out_tr["pred"].detach().cpu().numpy(),
                        n_rider=n_rider, power=hetero_pow, dev=DEVICE,
                    )
                    model.rider_l2_gate.copy_(l2_gate)
            if step in resnap_set and w_tr is not None:
                mg = 80.0 if step == 260 else (60.0 if step == 440 else 45.0)
                nm2 = snap_river_knots_fast(model, b_tr, yt_tr, pp_tr, sp_tr, w_tr=w_tr, min_gain=mg)
                if f == run_folds[0]: print(f"  [f{f} step {step}] weighted fast river knots re-snapped: {nm2}")
            temp = 0.25 * (0.08 ** (step / max(1, n_steps - 1)))
            opt.zero_grad()
            pred = model(b_tr, soft_cross=True, temp=temp, prev_pred=pp_tr, self_pred=sp_tr)
            sq = (pred - yt_tr) ** 2
            ((w_tr * sq).mean() if w_tr is not None else sq.mean()).add(model.reg_loss(n_train)).backward()
            opt.step(); sched.step()
            if (step + 1) % 120 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    vr = float(torch.sqrt(F.mse_loss(model(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va), yt_va)))
                    if vr < best_va:
                        best_va = vr; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state); model.eval(); refresh()
        with torch.no_grad():
            tr_out = model.forward_components(b_tr, soft_cross=False, prev_pred=pp_tr, self_pred=sp_tr)
            va_out = model.forward_components(b_va, soft_cross=False, prev_pred=pp_va, self_pred=sp_va)
            te_out = model.forward_components(b_te_all, soft_cross=False, prev_pred=pp_te, self_pred=sp_te)
            db_np = model.drop_bias.detach().cpu().numpy()
            ky_np = model.ky.detach().cpu().numpy(); kx_np = model.knot_x.detach().cpu().numpy()
            by_np = model.by.detach().cpu().numpy(); bx_np = np.interp(by_np, ky_np, kx_np)
        p_tr_np = tr_out["pred"].cpu().numpy(); p_va_np = va_out["pred"].cpu().numpy(); p_te_np = te_out["pred"].cpu().numpy()
        t_tr_np = tr_out["travel"].cpu().numpy(); t_va_np = va_out["travel"].cpu().numpy(); t_te_np = te_out["travel"].cpu().numpy()
        oof_trav[va_m_np] = t_va_np
        if f == run_folds[0]:
            f0_knots = {
                "ky": ky_np, "kx": kx_np, "by": by_np,
                "hh_trav": np.exp(model.hh_log_mult.detach().cpu().numpy()),
                "hh_prep": np.exp(model.prep_hh_log_mult.detach().cpu().numpy()),
            }

        d_tr_i = tr_e.loc[tr_m_np, "drop_id"].to_numpy(); d_va_i = tr_e.loc[va_m_np, "drop_id"].to_numpy(); d_te_i = te_e["drop_id"].to_numpy()
        var_tr, sig_base2, b_r_tr, _ = estimate_var_travel_infold(y[tr_m_np] - p_tr_np, rid_tr_np, t_tr_np, p_tr_np, n_rider=n_rider, prior_n=30.0)
        prec_tr = 1.0 / var_tr
        r_nd_tr = y[tr_m_np] - (p_tr_np - db_np[d_tr_i])
        ss_va, _, par = exact_hier_ss_em_weighted(r_nd_tr, d_tr_i, prec_tr, cnt_all, d_va_i, meta["n_drop"], sig_base2)
        ss_te, _, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_i, prec_tr, cnt_all, d_te_i, meta["n_drop"], sig_base2)
        ss_tr, _, _ = exact_hier_ss_em_weighted(r_nd_tr, d_tr_i, prec_tr, cnt_all, d_tr_i, meta["n_drop"], sig_base2)
        p_va_ss = (p_va_np - db_np[d_va_i]) + ss_va; p_te_ss = (p_te_np - db_np[d_te_i]) + ss_te
        r_tr_ss = y[tr_m_np] - ((p_tr_np - db_np[d_tr_i]) + ss_tr)

        # Precision-weighted dhChainEB on P2_merged chains (lam=12.0)
        mp2_tr = tr_e.loc[tr_m_np, "is_p2_merged"].to_numpy() == 1
        pw_c = prec_tr[mp2_tr] * sig_base2
        gc = pd.DataFrame({"c": tr_e.loc[tr_m_np, "chain_id"].to_numpy()[mp2_tr], "w": pw_c, "wr": pw_c * r_tr_ss[mp2_tr]}).groupby("c").agg(sw=("w", "sum"), swr=("wr", "sum"))
        c_lut = np.zeros(meta["n_chain"]); c_lut[gc.index.to_numpy()] = gc["swr"].to_numpy() / (gc["sw"].to_numpy() + 12.0)
        dh_va = np.minimum(np.where(tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_pd"].to_numpy(), 99.0),
                           np.where(tr_e.loc[va_m_np, "cs_dh_next"].to_numpy() >= 0, tr_e.loc[va_m_np, "cs_dh_next"].to_numpy(), 99.0))
        dh_te = np.minimum(np.where(te_e["cs_dh_pd"].to_numpy() >= 0, te_e["cs_dh_pd"].to_numpy(), 99.0),
                           np.where(te_e["cs_dh_next"].to_numpy() >= 0, te_e["cs_dh_next"].to_numpy(), 99.0))
        w_dh_va = np.where(dh_va < 90.0, np.exp(-np.maximum(dh_va - 2.0, 0.0) / 4.0), 0.5)
        w_dh_te = np.where(dh_te < 90.0, np.exp(-np.maximum(dh_te - 2.0, 0.0) / 4.0), 0.5)
        eb_va = np.where(tr_e.loc[va_m_np, "is_p2_merged"].to_numpy() == 1, w_dh_va * c_lut[tr_e.loc[va_m_np, "chain_id"].to_numpy()], 0.0)
        eb_te = np.where(te_e["is_p2_merged"].to_numpy() == 1, w_dh_te * c_lut[te_e["chain_id"].to_numpy()], 0.0)
        p_va_eb, p_te_eb = p_va_ss + eb_va, p_te_ss + eb_te

        n_fr = n_fd = 0
        if use_xor_flip:
            def _cd(rx_, ry_, dx_, dy_, dd_, tr_, de_):
                dv = np.min(np.hypot(rx_[:, None] - bx_np[None, :], ry_[:, None] - by_np[None, :]) +
                            np.hypot(dx_[:, None] - bx_np[None, :], dy_[:, None] - by_np[None, :]), axis=1)
                return np.clip(tr_ / np.maximum(de_, 0.1), 2.0, 25.0) * np.maximum(0.0, dv - dd_) + 1.5
            cd_tr = _cd(rx_tr_a[tr_m_np], ry_tr_a[tr_m_np], dx_tr_a[tr_m_np], dy_tr_a[tr_m_np], ddir_tr_a[tr_m_np], t_tr_np, tr_out["d_eff"].cpu().numpy())
            cd_va = _cd(rx_tr_a[va_m_np], ry_tr_a[va_m_np], dx_tr_a[va_m_np], dy_tr_a[va_m_np], ddir_tr_a[va_m_np], t_va_np, va_out["d_eff"].cpu().numpy())
            cd_te = _cd(rx_te_a, ry_te_a, dx_te_a, dy_te_a, ddir_te_a, t_te_np, te_out["d_eff"].cpu().numpy())
            clean_tr_m = b_r_tr[rid_tr_np] < 0.18
            adj_va, n_fr, n_fd = _infold_xor_bank_flip(
                r_tr_ss, (tr_out["cross"].cpu().numpy() > 0.5).astype(float), cd_tr,
                tr_out["sr_river"].cpu().numpy(), tr_out["sd_river"].cpu().numpy(),
                rr_tr_a[tr_m_np], rd_tr_a[tr_m_np], clean_tr_m,
                (va_out["cross"].cpu().numpy() > 0.5).astype(float), cd_va,
                rr_tr_a[va_m_np], rd_tr_a[va_m_np], thr=xor_thr,
            )
            adj_te, _, _ = _infold_xor_bank_flip(
                r_tr_ss, (tr_out["cross"].cpu().numpy() > 0.5).astype(float), cd_tr,
                tr_out["sr_river"].cpu().numpy(), tr_out["sd_river"].cpu().numpy(),
                rr_tr_a[tr_m_np], rd_tr_a[tr_m_np], clean_tr_m,
                (te_out["cross"].cpu().numpy() > 0.5).astype(float), cd_te,
                rr_te_a, rd_te_a, thr=xor_thr,
            )
            p_va_eb = p_va_eb + adj_va; p_te_eb = p_te_eb + adj_te

        oof_raw[va_m_np] = p_va_np; oof_ss[va_m_np] = p_va_ss; oof_eb[va_m_np] = p_va_eb
        pred_raw += p_te_np / len(run_folds); pred_ss += p_te_ss / len(run_folds); pred_eb += p_te_eb / len(run_folds)
        n_gated = int((model.rider_l2_gate > 1.5).sum())
        print(f"  Fold {f}: raw={best_va:.5f} -> wHierSS={np.sqrt(np.mean((y[va_m_np]-p_va_ss)**2)):.5f} -> +wEB+XOR({n_fr}r/{n_fd}d)={np.sqrt(np.mean((y[va_m_np]-p_va_eb)**2)):.5f} [gated={n_gated}, a={par[0]:.2f}, b={par[1]:+.2f}] ({time.time()-ft0:.1f}s)")
    return oof_eb, pred_eb, oof_trav, f0_knots

oof_v12, pred_v12, TRAV_OOF, f0_knots = run_physics_v12(
    tr_e, te_e, y_all, folds, META, RUN_FOLDS, n_steps=V12_STEPS, n_knots=N_KNOTS,
    tod_pace_l2=TOD_PACE_L2, tod_bias_l2=TOD_BIAS_L2, spat_l2=SPAT_L2, hetero_pow=HETERO_POW,
    use_xor_flip=USE_XOR_FLIP, xor_thr=XOR_THR,
)
sc_v12 = score_oof(y_all[m_eval], oof_v12[m_eval], partner_tr[m_eval])
print("\\n[NavapurPhysicsV12 + 121-knot River + var(d) MLE + Gated L2 + lp_rz + R122]", {k: round(v, 5) for k, v in sc_v12.items()})

# Live Physics Figure 2 — River Geometry, Residual Distribution & High-Variance Concentration
ky, kx, by_k = f0_knots["ky"], f0_knots["kx"], f0_knots["by"]
fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.4))
ax[0].scatter(tr_e["rx_km"].iloc[::15], tr_e["ry_km"].iloc[::15], s=2.5, alpha=0.20, c="#64748B", label="Restaurants")
ax[0].plot(kx, ky, lw=2.8, c="#DC2626", label=f"Learned {N_KNOTS}-Knot River")
bx_k = np.interp(by_k, ky, kx)
ax[0].scatter(bx_k, by_k, s=115, marker="s", c="#F59E0B", edgecolor="black", zorder=5, label="3 Discovered Bridges")
ax[0].set_title("A. Learned Navapur River & Bridges (km)", fontweight="bold")
ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("y (km)"); ax[0].legend(frameon=False); ax[0].grid(alpha=0.25)

res_v12 = y_all[m_eval] - oof_v12[m_eval]
ax[1].hist(res_v12, bins=75, color="#0F766E", alpha=0.78)
ax[1].axvline(0, color="#0F233A", ls="--", lw=1.2)
ax[1].set_title(f"B. v12 Residuals (RMSE={sc_v12['overall']:.4f} min)", fontweight="bold")
ax[1].set_xlabel("Actual - Predicted (min)"); ax[1].set_ylabel("Count"); ax[1].grid(alpha=0.25)

df_rv = pd.DataFrame({"r": tr_e.loc[m_eval, "rider_v5_id"].to_numpy(), "r2": res_v12 ** 2})
top10_r = df_rv.groupby("r")["r2"].mean().sort_values(ascending=False).head(10).index
m_t10 = df_rv["r"].isin(top10_r).to_numpy()
thr99 = np.quantile(np.abs(res_v12), 0.99); m99 = np.abs(res_v12) >= thr99
cats = ["Other Riders", "Top-10 High-Var Riders"]
xb = np.arange(2); wb = 0.26
ax[2].bar(xb - wb, [(~m_t10).mean()*100, m_t10.mean()*100], wb, color="#64748B", label="% Orders")
ax[2].bar(xb, [(res_v12[~m_t10]**2).sum()/(res_v12**2).sum()*100, (res_v12[m_t10]**2).sum()/(res_v12**2).sum()*100], wb, color="#D97706", label="% Total MSE")
ax[2].bar(xb + wb, [(~m_t10[m99]).mean()*100, m_t10[m99].mean()*100], wb, color="#0F233A", label=f"% Top-1% (|r|>={thr99:.0f}m)")
ax[2].set_xticks(xb); ax[2].set_xticklabels(cats); ax[2].set_ylim(0, 108); ax[2].set_ylabel("Share (%)")
ax[2].set_title("C. Why var(d) MLE Weighting Wins", fontweight="bold"); ax[2].legend(fontsize=8, frameon=False); ax[2].grid(axis="y", alpha=0.25)
fig.suptitle("Figure 2 — Differentiable Physics Geometry, Residuals & Heteroscedastic Concentration", fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()

# Live Discovery Figure 3 — Clock Cliffs, Bimodal 2-Speed Law & Spatial Merged-Scooter Heterogeneity
fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.3))
hrs_hh = np.arange(48) * 0.5
ax[0].step(hrs_hh, f0_knots["hh_trav"], where="post", lw=2.1, c="#0F233A", label="Travel mult")
ax[0].step(hrs_hh, f0_knots["hh_prep"], where="post", lw=2.1, c="#D97706", label="Prep mult")
_ymax0 = ax[0].get_ylim()[1]
for xh, lbl in [(8.5, "08:30"), (10.5, "10:30"), (14.5, "14:30")]:
    ax[0].axvline(xh, color="#DC2626", ls=":", lw=1.2)
    ax[0].text(xh + 0.15, _ymax0 * 0.96, lbl, fontsize=7.5, color="#DC2626", rotation=90, va="top")
ax[0].set_title("A. Learned 48 Half-Hour Clock Cliffs (IST)", fontweight="bold")
ax[0].set_xlabel("Hour of Day (IST)"); ax[0].set_ylabel("Relative Multiplier"); ax[0].legend(frameon=False); ax[0].grid(alpha=0.25)

# Ratio proxy using actual / predicted travel (dynamically picks top-8 high-variance riders vs clean riders!)
top8_r = df_rv.groupby("r")["r2"].mean().sort_values(ascending=False).head(8).index
m_bi = df_rv["r"].isin(top8_r).to_numpy()
trav_e = np.maximum(TRAV_OOF[m_eval], 2.0)
ratio_e = np.clip((trav_e + res_v12) / trav_e, 0.0, 3.0)
ax[1].hist(ratio_e[~m_bi], bins=40, density=True, alpha=0.55, color="#60A5FA", label="Clean riders (~1.0x)")
ax[1].hist(ratio_e[m_bi], bins=40, density=True, alpha=0.60, color="#DC2626", label="Top-8 high-var riders")
ax[1].set_title("B. Bimodal 2-Speed Travel Ratio (Live Data)", fontweight="bold")
ax[1].set_xlabel("(Predicted Travel + Residual) / Predicted Travel"); ax[1].set_ylabel("Density"); ax[1].legend(fontsize=8, frameon=False); ax[1].grid(alpha=0.25)

# Dynamically pick largest merged P2_DMY scooter bucket to visualize south-living fast sub-rider!
_m_sc = (tr_e.loc[m_eval, "is_p2_merged"].to_numpy() == 1) & (tr_e.loc[m_eval, "vehicle"].to_numpy() == "scooter")
if _m_sc.sum() > 200:
    _r_sc = tr_e.loc[m_eval].loc[_m_sc, "rider_v5_id"].value_counts().index[0]
    _idx_sc = (tr_e.loc[m_eval, "rider_v5_id"].to_numpy() == _r_sc)
    _ry_sc = tr_e.loc[m_eval, "ry_km"].to_numpy()[_idx_sc]
    _rat_sc = ratio_e[_idx_sc]
    _res_sc = res_v12[_idx_sc]
    _bins_sc = pd.qcut(_ry_sc, 6, duplicates="drop")
    _g_sc = pd.DataFrame({"b": _bins_sc, "fast": (_rat_sc < 0.48).astype(float) * 100.0, "r2": _res_sc ** 2}).groupby("b", observed=False).agg(fast=("fast", "mean"), mse=("r2", "mean"))
    _xl = [f"{iv.mid:+.1f}" for iv in _g_sc.index]
    _b2 = ax[2].bar(_xl, _g_sc["fast"], color="#0EA5E9", alpha=0.85, label="Ultra-fast (<0.48x) %")
    ax[2].set_ylabel("Ultra-Fast Share (%)", color="#0284C7"); ax[2].set_xlabel("Pickup y_km Bin (South → North)")
    _ax2 = ax[2].twinx()
    _ax2.spines["top"].set_visible(False)
    _ax2.plot(_xl, np.sqrt(_g_sc["mse"]), marker="o", lw=2.2, color="#D97706", label="RMSE (min)")
    _ax2.set_ylabel("RMSE (min)", color="#B45309")
    ax[2].set_title("C. Largest Merged P2 Scooter Spatial Split", fontweight="bold"); ax[2].grid(axis="y", alpha=0.25)
fig.suptitle("Figure 3 — Live Forensic Verification: Clock Cliffs, Bimodal Law & Spatial Sub-Rider", fontsize=12.5, fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()"""
))

# ==============================================================================
# 6. ZERO-ECHO LEVEL-2 FEATURE ENGINEERING (115 PURE FEATURES!)
# ==============================================================================
cells.append(md(
"""## 6. ZERO-ECHO Level-2 Feature Engineering (115 Pure Private-LB-Safe Features)

> **Critical Anti-Leakage Safeguard:** During development, our leakage audit caught a subtle **negative K-fold stacking echo**: when a Level-2 GBDT trained on K-fold physics residuals receives high-cardinality entity IDs (`rest_id`, `drop_id`, `rider_id`) or residual target encodings (`eb_*`), trees exploit the `-0.25 × mean(r_va)` echo left when folds `k ≠ f` fit physics using fold `f` (`rest_mean_std(delta): 0.489 OOF vs 0.366 TEST` — **rejected & deleted**).

| Feature Group | Count | Examples (Zero Entity IDs, Zero `eb_*`, Zero `ph_*`) |
|---|---:|---|
| Harmonized Categoricals | `5` | `partner_c`, `vehicle_c`, `cuisine_c`, `payment_c`, `dow` |
| Spatial, Order & Volume Context | `30` | `dist_clean_km`, `rx/ry/dx/dy`, `bearing_sin/cos`, `city_vol_pm*`, `city_dh_vol_ratio` |
| Causal Kitchen Queues | `12` | `pq_prev_5/10/15/30m`, `pq_exp_q5/10/20`, `rq_exp_q10`, `rq_prev_10/15m` |
| Cyclic Time & Order Ratios | `6` | `dist_diff`, `val_per_item`, `sin/cos_hf`, `sin/cos_dow` |
| Markov & Hungarian Chain Gaps | `25` | `cs_dt_prev/next`, `cs_dh_pd/pp/next`, `rs_exp_30/180`, `rs_cnt_60..480` |
| Log-Gaps, Flags & Clock Blocks | `15` | `log_cs_dt_*`, `drop_cnt_log`, `is_north/south_tip`, `min_to_1430`, `dh_div_dt` |
| Geometry & Rain Interactions | `6` | `l1_dist`, `l1_minus_l2`, `is_am_blk`, `bank_cross_approx`, `dist_x_rain` |
| Unsupervised `v12` Signals | `16` | `lp_1h`, `lp_1h_x_dist`, `lp_rz`, `lp_rz_x_expd`, `d_home`, `ch_rx/ry/hf`, `min_s_riv_init`, `fest_x_vol`, `u_hh` |
| **Total Zero-Echo Features** | **`115`** | *`rider_v5_id` & `TRAV_OOF` used **solely** in-fold for `var(d)` `sample_weight`!* |"""
))

cells.append(code(
"""def build_clean_l2_tables(tr, te):
    lp1_tr, lp1_te, lprz_tr, lprz_te, dh_tr, dh_te, p2sp_tr, p2sp_te = compute_unsupervised_v12_feats(tr, te)
    full_ch = pd.concat([tr[["chain_id", "hour_float"]], te[["chain_id", "hour_float"]]], ignore_index=True)
    ch_hf_all = full_ch.groupby("chain_id")["hour_float"].transform("mean").to_numpy(np.float32)
    n_tr = len(tr)
    def _asm(df, lp1, lprz, dh, p2s, chf):
        d = {}
        d["partner_c"] = df["partner"].map({k: i for i, k in enumerate(PART_LIST)}).to_numpy(np.float32)
        d["vehicle_c"] = df["vehicle"].map({k: i for i, k in enumerate(VEH_LIST)}).to_numpy(np.float32)
        d["cuisine_c"] = df["cuisine"].map({k: i for i, k in enumerate(CUI_LIST)}).to_numpy(np.float32)
        d["payment_c"] = df["payment"].map({"upi": 0, "card": 1, "wallet": 2, "cod": 3}).fillna(0).to_numpy(np.float32)
        d["is_cod"] = (df["payment"].to_numpy() == "cod").astype(np.float32)
        # Strictly non-entity-identifying numerical inputs (NO rest_cnt/drop_cnt/rider_cnt/ages/ratings/eb_*!)
        for c in [
            "items_count", "order_value", "is_p2_missing_age", "dist_km", "dist_clean_km",
            "rx_km", "ry_km", "dx_km", "dy_km", "delta_x_km", "delta_y_km",
            "r_rad_km", "d_rad_km", "bearing_sin", "bearing_cos",
            "hour_float", "hour_int", "half_hour_int", "dow", "is_weekend", "is_evening",
            "chain_size", "is_p2_merged", "is_pure_rider", "true_rider_prob",
            "city_vol_pm15m", "city_vol_pm30m", "city_vol_pm60m",
            "city_day_vol_ratio", "city_dh_vol_ratio",
        ] + QUEUE_COLS:
            d[c] = df[c].to_numpy(np.float32)
        d["dist_diff"] = d["dist_km"] - d["dist_clean_km"]
        d["val_per_item"] = d["order_value"] / np.maximum(1.0, d["items_count"])
        d["sin_hf"] = np.sin(2.0 * math.pi * d["hour_float"] / 24.0)
        d["cos_hf"] = np.cos(2.0 * math.pi * d["hour_float"] / 24.0)
        d["sin_dow"] = np.sin(2.0 * math.pi * d["dow"] / 7.0)
        d["cos_dow"] = np.cos(2.0 * math.pi * d["dow"] / 7.0)
        for c in [
            "cs_dt_prev", "cs_dt_next", "cs_dh_pd", "cs_dh_pp", "cs_dh_next", "cs_ord_in_day", "cs_cnt_240",
            "cs_prev_cross", "cs_is_first_day", "rs_dt_prev", "rs_dt_next", "rs_dh_pd", "rs_dh_next",
            "rs_ord_in_day", "rs_is_first_day", "rs_is_last_day", "rs_same_prev_rest", "rs_same_next_rest",
            "rs_prev_dist", "rs_cnt_60", "rs_cnt_120", "rs_cnt_240", "rs_cnt_480", "rs_exp_30", "rs_exp_180",
        ]:
            d[c] = df[c].to_numpy(np.float32)
        d["log_cs_dt_prev"] = np.log1p(np.clip(d["cs_dt_prev"], 0.0, 5000.0))
        d["log_cs_dt_next"] = np.log1p(np.clip(d["cs_dt_next"], 0.0, 5000.0))
        d["log_rs_dt_prev"] = np.log1p(np.clip(d["rs_dt_prev"], 0.0, 5000.0))
        d["log_rs_dt_next"] = np.log1p(np.clip(d["rs_dt_next"], 0.0, 5000.0))
        d["has_cs_prev"] = (d["cs_dh_pd"] >= 0.0).astype(np.float32)
        d["has_cs_next"] = (d["cs_dh_next"] >= 0.0).astype(np.float32)
        d["drop_cnt_log"] = np.log1p(df["drop_cnt"].to_numpy(np.float32))
        d["is_north_tip"] = ((df["r_lat_c"].to_numpy() > 16.605) | (df["d_lat_c"].to_numpy() > 16.605)).astype(np.float32)
        d["is_south_tip"] = ((df["r_lat_c"].to_numpy() < 16.430) | (df["d_lat_c"].to_numpy() < 16.430)).astype(np.float32)
        d["min_to_1430"] = np.abs(d["hour_float"] - 14.5)
        d["is_lunch_blk"] = ((d["hour_float"] >= 12.0) & (d["hour_float"] < 14.5)).astype(np.float32)
        d["is_morn_blk"] = ((d["hour_float"] >= 8.5) & (d["hour_float"] < 10.5)).astype(np.float32)
        d["is_din_blk"] = ((d["hour_float"] >= 18.0) & (d["hour_float"] < 22.0)).astype(np.float32)
        d["dh_div_dt"] = np.clip(d["cs_dh_pd"], 0.0, 25.0) / np.maximum(1.0, d["cs_dt_prev"])
        d["dh_x_long"] = np.clip(d["cs_dh_pd"], 0.0, 25.0) * (d["cs_dt_prev"] > 140.0).astype(np.float32)
        # 6 pure geometric / rain-interaction features
        d["l1_dist"] = np.abs(d["delta_x_km"]) + np.abs(d["delta_y_km"])
        d["l1_minus_l2"] = d["l1_dist"] - d["dist_clean_km"]
        d["is_am_blk"] = (d["hour_float"] < 11.5).astype(np.float32)
        d["bank_cross_approx"] = ((d["rx_km"] > 0.0) != (d["dx_km"] > 0.0)).astype(np.float32)
        d["log_dt_prev_x_rain"] = d["log_cs_dt_prev"] * np.maximum(0.0, d["city_day_vol_ratio"] - 1.0)
        d["dist_x_rain"] = d["dist_clean_km"] * np.maximum(0.0, d["city_day_vol_ratio"] - 1.0)
        # 16 unsupervised v12 ZERO-ECHO features (matches train_level2_v12.py!)
        expd = np.exp(-d["dist_clean_km"] / 2.5).astype(np.float32)
        d["lp_1h"] = lp1.astype(np.float32)
        d["lp_1h_x_dist"] = (lp1 * d["dist_clean_km"]).astype(np.float32)
        d["lp_rz"] = lprz.astype(np.float32)
        d["lp_rz_x_expd"] = (lprz * expd).astype(np.float32)
        d["d_home"] = dh.astype(np.float32)
        d["exp_d_short"] = expd
        d["is_p1_slot_coll"] = df["is_p1_slot_coll"].to_numpy(np.float32)
        d["is_p2_regime_mix"] = df["is_p2_regime_mix"].to_numpy(np.float32)
        d["ch_rx"] = p2s[:, 4].astype(np.float32)
        d["ch_ry"] = p2s[:, 5].astype(np.float32)
        d["ch_hf"] = chf.astype(np.float32)
        xr = np.interp(df["ry_km"].to_numpy(np.float32), _INIT_KY, _INIT_KX)
        xd = np.interp(df["dy_km"].to_numpy(np.float32), _INIT_KY, _INIT_KX)
        sr_i = df["rx_km"].to_numpy(np.float32) - xr; sd_i = df["dx_km"].to_numpy(np.float32) - xd
        d["min_s_riv_init"] = np.minimum(np.abs(sr_i), np.abs(sd_i)).astype(np.float32)
        d["cross_init"] = (sr_i * sd_i < 0.0).astype(np.float32)
        d["is_fest_win"] = ((d["hour_float"] >= 16.9) & (d["hour_float"] <= 22.5)).astype(np.float32)
        d["fest_x_vol"] = d["is_fest_win"] * np.maximum(0.0, d["city_day_vol_ratio"] - 1.0)
        d["u_hh"] = np.clip((d["hour_float"] * 2.0 - d["half_hour_int"]) - 0.5, -0.5, 0.5).astype(np.float32)
        return pd.DataFrame(d, index=df.index)
    Xtr = _asm(tr, lp1_tr, lprz_tr, dh_tr, p2sp_tr, ch_hf_all[:n_tr])
    Xte = _asm(te, lp1_te, lprz_te, dh_te, p2sp_te, ch_hf_all[n_tr:])
    cat_cols = ["partner", "vehicle", "cuisine", "payment", "dow"]
    return Xtr, Xte, tr[cat_cols].copy(), te[cat_cols].copy()

def _infold_var_d_w(rt, rid_tr, trav_tr, base_tr, n_rider, power=1.0):
    if power <= 0.0:
        return np.ones(len(rt), dtype=np.float32)
    var_tot, _, _, _ = estimate_var_travel_infold(rt, rid_tr, trav_tr, base_tr, n_rider=n_rider, prior_n=30.0)
    w = (1.0 / var_tot) ** power
    return (w / np.mean(w)).astype(np.float32)

if not FAST_SMOKE:
    X_tr_clean, X_te_clean, cats_tr_clean, cats_te_clean = build_clean_l2_tables(tr_e, te_e)
    FEAT_COLS = list(X_tr_clean.columns)
    RID_ALL = tr_e["rider_v5_id"].to_numpy()
    N_RIDER = int(META["n_rider_v5"])
    print(f"Prepared {len(FEAT_COLS)} ZERO-ECHO Level-2 features!")
else:
    FEAT_COLS = []
    print("FAST_SMOKE=True: skipping multi-fold L2 stacking.")"""
))

# ==============================================================================
# 7. TRAIN 4 DIVERSE HETEROSCEDASTIC ZERO-ECHO LEVEL-2 MODELS
# ==============================================================================
cells.append(md(
"""## 7. Diverse `var(d)`-Weighted ZERO-ECHO Level-2 Residual Stack (4 Families)

Training 4 distinct inductive biases on the exact residual `r = y - v12_pred` with strictly in-fold `var(d)` inverse-variance sample weights:

| Model Family | Inductive Bias | Seeds × Folds | Key Regularization |
|---|---|---:|---|
| **`l2_lgbm_v12`** | Leaf-wise histogram GBDT | `5 × 5` | `num_leaves=31, min_child_samples=120, l1=3, l2=35` |
| **`l2_catboost_v12`** | Symmetric oblivious trees | `2 × 5` | `depth=6, border_count=128, l2_leaf_reg=20`, low-card cats only |
| **`l2_xgb_v12`** | Depth-wise `hist` GBDT | `3 × 5` | `max_depth=5, min_child_weight=80, colsample=0.58, reg_lambda=30` |
| **`l2_resnet_v12`** | Smooth PyTorch Tabular ResNet | `3 × 5` | `3 ResBlocks, LayerNorm + SiLU + Dropout(0.30)`, AdamW cosine LR |"""
))

cells.append(code(
"""RESULTS = {"v12_physics": (oof_v12, pred_v12)}

if FEAT_COLS:
    # 7.1 LightGBM Clean Residual (5-seed, var_d w_pow=1.0)
    t0 = time.time()
    oof_lgb = np.zeros(len(y_all)); pred_lgb = np.zeros(len(te_ids)); lgb_imp = np.zeros(len(FEAT_COLS))
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        rt, rv = y_all[mt] - oof_v12[mt], y_all[mv] - oof_v12[mv]
        wt = _infold_var_d_w(rt, RID_ALL[mt], TRAV_OOF[mt], oof_v12[mt], N_RIDER, power=L2_W_POW)
        vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
        for sd in LGB_SEEDS:
            dtr = lgb.Dataset(X_tr_clean.loc[mt, FEAT_COLS], label=rt, weight=wt)
            dva = lgb.Dataset(X_tr_clean.loc[mv, FEAT_COLS], label=rv, reference=dtr)
            gbm = lgb.train(
                {"objective": "regression", "metric": "rmse", "learning_rate": 0.02, "num_leaves": 31,
                 "max_depth": 6, "min_child_samples": 120, "feature_fraction": 0.62, "bagging_fraction": 0.80,
                 "bagging_freq": 1, "lambda_l1": 3.0, "lambda_l2": 35.0, "verbose": -1, "seed": sd + f * 17, "n_jobs": -1},
                dtr, num_boost_round=2500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            vp += gbm.predict(X_tr_clean.loc[mv, FEAT_COLS], num_iteration=gbm.best_iteration) / len(LGB_SEEDS)
            tp += gbm.predict(X_te_clean[FEAT_COLS], num_iteration=gbm.best_iteration) / len(LGB_SEEDS)
            lgb_imp += gbm.feature_importance("gain") / (len(LGB_SEEDS) * N_FOLDS)
        oof_lgb[mv] = oof_v12[mv] + vp; pred_lgb += (pred_v12 + tp) / N_FOLDS
    RESULTS["l2_lgbm_v12"] = (oof_lgb, pred_lgb)
    print(f"[l2_lgbm_v12]     OOF = {score_oof(y_all, oof_lgb, partner_tr)} ({time.time()-t0:.0f}s)")
    print("  Top-12 Zero-Echo LGBM Gains:", dict(pd.Series(lgb_imp, index=FEAT_COLS).sort_values(ascending=False).head(12).round(0).items()))

    # 7.2 CatBoost Clean Residual (2-seed, low-card cats only, var_d w_pow=1.0)
    t0 = time.time()
    oof_cb = np.zeros(len(y_all)); pred_cb = np.zeros(len(te_ids))
    cat_c = list(cats_tr_clean.columns)
    num_cb = [c for c in FEAT_COLS if c not in cat_c]
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        rt, rv = y_all[mt] - oof_v12[mt], y_all[mv] - oof_v12[mv]
        wt = _infold_var_d_w(rt, RID_ALL[mt], TRAV_OOF[mt], oof_v12[mt], N_RIDER, power=L2_W_POW)
        tr_cb = pd.concat([X_tr_clean.loc[mt, num_cb], cats_tr_clean.loc[mt].astype(str)], axis=1)
        va_cb = pd.concat([X_tr_clean.loc[mv, num_cb], cats_tr_clean.loc[mv].astype(str)], axis=1)
        te_cb = pd.concat([X_te_clean[num_cb], cats_te_clean.astype(str)], axis=1)
        vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
        for sd in CB_SEEDS:
            cb = CatBoostRegressor(
                iterations=2800, learning_rate=0.035, depth=6, l2_leaf_reg=20.0, border_count=128,
                loss_function="RMSE", eval_metric="RMSE", random_seed=sd + f * 19,
                early_stopping_rounds=100, verbose=False,
            )
            cb.fit(Pool(tr_cb, rt, cat_features=cat_c, weight=wt), eval_set=Pool(va_cb, rv, cat_features=cat_c), use_best_model=True)
            vp += cb.predict(Pool(va_cb, cat_features=cat_c)) / len(CB_SEEDS)
            tp += cb.predict(Pool(te_cb, cat_features=cat_c)) / len(CB_SEEDS)
        oof_cb[mv] = oof_v12[mv] + vp; pred_cb += (pred_v12 + tp) / N_FOLDS
    RESULTS["l2_catboost_v12"] = (oof_cb, pred_cb)
    print(f"[l2_catboost_v12] OOF = {score_oof(y_all, oof_cb, partner_tr)} ({time.time()-t0:.0f}s)")

    # 7.3 XGBoost Hist Clean Residual (3-seed, var_d w_pow=1.0)
    t0 = time.time()
    oof_xgb = np.zeros(len(y_all)); pred_xgb = np.zeros(len(te_ids))
    xgb_dev = "cuda" if DEVICE.type == "cuda" else "cpu"
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        rt, rv = y_all[mt] - oof_v12[mt], y_all[mv] - oof_v12[mv]
        wt = _infold_var_d_w(rt, RID_ALL[mt], TRAV_OOF[mt], oof_v12[mt], N_RIDER, power=L2_W_POW)
        vp = np.zeros(mv.sum()); tp = np.zeros(len(te_ids))
        for sd in XGB_SEEDS:
            reg = xgb.XGBRegressor(
                n_estimators=2500, learning_rate=0.02, max_depth=5, min_child_weight=80,
                subsample=0.80, colsample_bytree=0.58, reg_alpha=2.0, reg_lambda=30.0,
                tree_method="hist", device=xgb_dev, eval_metric="rmse",
                early_stopping_rounds=100, random_state=sd + f * 13, n_jobs=-1,
            )
            reg.fit(X_tr_clean.loc[mt, FEAT_COLS], rt, sample_weight=wt, eval_set=[(X_tr_clean.loc[mv, FEAT_COLS], rv)], verbose=False)
            vp += reg.predict(X_tr_clean.loc[mv, FEAT_COLS]) / len(XGB_SEEDS)
            tp += reg.predict(X_te_clean[FEAT_COLS]) / len(XGB_SEEDS)
        oof_xgb[mv] = oof_v12[mv] + vp; pred_xgb += (pred_v12 + tp) / N_FOLDS
    RESULTS["l2_xgb_v12"] = (oof_xgb, pred_xgb)
    print(f"[l2_xgb_v12]      OOF = {score_oof(y_all, oof_xgb, partner_tr)} ({time.time()-t0:.0f}s)")"""
))

cells.append(code(
"""class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout * 0.5),
        )
    def forward(self, x):
        return x + self.net(x)

class CleanTabularResNet(nn.Module):
    def __init__(self, n_num, hidden=192, n_blocks=3, dropout=0.30):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(n_num, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[1].weight); nn.init.zeros_(self.head[1].bias)
    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks: h = blk(h)
        return self.head(h).squeeze(-1)

if FEAT_COLS:
    t0 = time.time()
    oof_nn = np.zeros(len(y_all)); pred_nn = np.zeros(len(te_ids))
    Xn_all = X_tr_clean[FEAT_COLS].to_numpy(np.float32)
    Xn_te_raw = X_te_clean[FEAT_COLS].to_numpy(np.float32)
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        rt = (y_all[mt] - oof_v12[mt]).astype(np.float32); rv = (y_all[mv] - oof_v12[mv]).astype(np.float32)
        wt = _infold_var_d_w(rt, RID_ALL[mt], TRAV_OOF[mt], oof_v12[mt], N_RIDER, power=L2_W_POW)
        xtr, xva, xte = Xn_all[mt].copy(), Xn_all[mv].copy(), Xn_te_raw.copy()
        med = np.nanmedian(xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        xtr = np.where(np.isfinite(xtr), xtr, med); xva = np.where(np.isfinite(xva), xva, med); xte = np.where(np.isfinite(xte), xte, med)
        mu = xtr.mean(0); sd = np.where(xtr.std(0) < 1e-6, 1.0, xtr.std(0))
        xtr = np.clip((xtr - mu) / sd, -10, 10); xva = np.clip((xva - mu) / sd, -10, 10); xte = np.clip((xte - mu) / sd, -10, 10)
        tx_va, tx_te = torch.tensor(xva, device=DEVICE), torch.tensor(xte, device=DEVICE)
        vb = np.zeros(mv.sum()); tb = np.zeros(len(te_ids))
        for sd_i in NN_SEEDS:
            torch.manual_seed(sd_i + f * 101); np.random.seed(sd_i + f * 101)
            dl = DataLoader(TensorDataset(torch.tensor(xtr), torch.tensor(rt), torch.tensor(wt)), batch_size=512, shuffle=True)
            mdl = CleanTabularResNet(xtr.shape[1], hidden=192, n_blocks=3, dropout=0.30).to(DEVICE)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=3e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NN_EPOCHS, eta_min=2e-5)
            br, bvp, btp = 1e9, None, None
            for ep in range(NN_EPOCHS):
                mdl.train()
                for bx, by, bw in dl:
                    bx, by, bw = bx.to(DEVICE), by.to(DEVICE), bw.to(DEVICE)
                    opt.zero_grad(); loss = (bw * (mdl(bx) - by) ** 2).mean(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
                sch.step(); mdl.eval()
                with torch.no_grad():
                    pv = mdl(tx_va).cpu().numpy()
                    rm = float(np.sqrt(np.mean((rv - pv) ** 2)))
                    if rm < br:
                        br, bvp, btp = rm, pv.copy(), mdl(tx_te).cpu().numpy().copy()
            vb += bvp / len(NN_SEEDS); tb += btp / len(NN_SEEDS)
        oof_nn[mv] = oof_v12[mv] + vb; pred_nn += (pred_v12 + tb) / N_FOLDS
    RESULTS["l2_resnet_v12"] = (oof_nn, pred_nn)
    print(f"[l2_resnet_v12]   OOF = {score_oof(y_all, oof_nn, partner_tr)} ({time.time()-t0:.0f}s)")"""
))

# ==============================================================================
# 8. NESTED-CV SLSQP ENSEMBLE, ZERO-ECHO AUDIT & SUBMISSION VALIDATION
# ==============================================================================
cells.append(md("## 8. Nested-CV SLSQP Ensemble, Zero-Echo Audit & Validated Submissions"))

cells.append(code(
"""def fit_nn_simplex(O, y):
    k = O.shape[1]
    res = minimize(
        lambda w: float(np.mean((O @ w - y) ** 2)), np.ones(k) / k, method="SLSQP",
        bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()

if len(RESULTS) > 1:
    names = list(RESULTS.keys())
    O = np.column_stack([RESULTS[n][0] for n in names])
    P = np.column_stack([RESULTS[n][1] for n in names])
    print("=== INDIVIDUAL 5-FOLD OOF SCORES ===")
    for n in names:
        sc = score_oof(y_all, RESULTS[n][0], partner_tr)
        print(f"  {n:18s}: OOF={sc['overall']:.5f} | P1={sc['P1_YMD']:.4f}, P2={sc['P2_DMY']:.4f}, P3={sc['P3_ISO']:.4f}")
    print("\\n=== RESIDUAL CORRELATION MATRIX ===")
    print(pd.DataFrame({n: y_all - RESULTS[n][0] for n in names}).corr().round(4).to_string())

    oof_ens = np.zeros(len(y_all)); pred_ens = np.zeros(len(te_ids)); ws = []
    for f in range(N_FOLDS):
        mt, mv = folds != f, folds == f
        wf = fit_nn_simplex(O[mt], y_all[mt]); ws.append(wf)
        oof_ens[mv] = O[mv] @ wf; pred_ens += (P @ wf) / N_FOLDS
    w_mean = np.mean(ws, axis=0)
    print("\\nSLSQP Nested-CV Weights:", {n: round(float(w), 4) for n, w in zip(names, w_mean)})
    oof_final = np.clip(oof_ens, 6.0, 250.0)
    pred_final = np.clip(pred_ens, 6.0, 250.0)
    sc_fin = score_oof(y_all, oof_final, partner_tr)
    fold_rmses = [round(float(np.sqrt(np.mean((y_all[folds == f] - oof_final[folds == f]) ** 2))), 5) for f in range(N_FOLDS)]
    print(f"\\n>>> FINAL v12 ENSEMBLE OOF RMSE = {sc_fin['overall']:.5f} | P1={sc_fin['P1_YMD']:.4f}, P2={sc_fin['P2_DMY']:.4f}, P3={sc_fin['P3_ISO']:.4f}")
    print(f"    Per-Fold RMSEs: {fold_rmses}")

    # Zero-echo check across rest_id, rider_v5_id, and rider*hour: OOF std(delta) should NOT exceed TEST!
    print("\\n=== ZERO-ECHO STACKING AUDIT (Pass requires OOF <= TEST) ===")
    d_oo = oof_final - oof_v12; d_te = pred_final - pred_v12
    for grp_name, cols_g in [("rest", ["rest_id"]), ("rider", ["rider_v5_id"]), ("rider*hr", ["rider_v5_id", "hour_int"])]:
        s_oo = float(tr_e[cols_g].assign(d=d_oo).groupby(cols_g)["d"].mean().std())
        s_te = float(te_e[cols_g].assign(d=d_te).groupby(cols_g)["d"].mean().std())
        verdict = "PASS" if s_oo <= s_te else "WARN"
        print(f"  [{verdict}] {grp_name:8s} mean_std(delta): OOF={s_oo:.4f} vs TEST={s_te:.4f}")

    cal = pd.DataFrame({"y": y_all, "p": oof_final}).groupby(pd.qcut(oof_final, 10), observed=False).agg(n=("y", "size"), y_m=("y", "mean"), p_m=("p", "mean"))
    cal["bias"] = cal["y_m"] - cal["p_m"]
    print("\\n=== DECILE CALIBRATION ===")
    print(cal.round(3).to_string())

    # Train Target vs Test Prediction Quantile Sanity Check
    qs = [0.0, 0.05, 0.25, 0.50, 0.75, 0.95, 1.0]
    q_df = pd.DataFrame({
        "quantile": [f"q{int(q*100):02d}" for q in qs],
        "train_y": np.round(np.quantile(y_all, qs), 3),
        "oof_pred": np.round(np.quantile(oof_final, qs), 3),
        "test_pred": np.round(np.quantile(pred_final, qs), 3),
    })
    print("\\n=== DISTRIBUTION & SHIFT CHECK ===")
    print(q_df.to_string(index=False))

    # Live Figure 4 — CV Progression, Calibration Curve & Distribution Alignment
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.4))
    _lbls = ["Const\\nMean", "Starter\\nRidge", "Harm.\\nLGBM", "v3\\nFourier", "v8\\nHierEM", "v10\\nPhys", "v11\\nPhys", "v12\\nPhys", "v12\\nEns"]
    _vals = [float(np.sqrt(np.mean((y_all - oof_mean) ** 2))), float(np.sqrt(np.mean((y_all - oof_lr) ** 2))), 6.8239, 5.9053, 5.0011, 4.8847, 4.7783, float(sc_v12["overall"]), float(sc_fin["overall"])]
    _cols = ["#94A3B8", "#94A3B8", "#64748B", "#475569", "#334155", "#0284C7", "#0D9488", "#0F766E", "#0F233A"]
    bars = ax[0].bar(_lbls, _vals, color=_cols)
    for b, v in zip(bars, _vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax[0].set_ylim(0, max(_vals) * 1.15); ax[0].set_ylabel("5-Fold OOF RMSE (min)")
    ax[0].set_title("A. End-to-End 5-Fold CV Collapse", fontweight="bold"); ax[0].grid(axis="y", alpha=0.25)

    ax[1].plot(cal["p_m"], cal["y_m"], marker="o", ms=5, lw=2.2, c="#0F766E", label="Decile Mean")
    lo_c, hi_c = float(min(cal["p_m"].min(), cal["y_m"].min())), float(max(cal["p_m"].max(), cal["y_m"].max()))
    ax[1].plot([lo_c, hi_c], [lo_c, hi_c], ls="--", lw=1.4, c="#DC2626", label="Perfect (y = x)")
    ax[1].set_xlabel("Mean Predicted (min)"); ax[1].set_ylabel("Mean Actual (min)")
    ax[1].set_title("B. Decile Calibration (OOF)", fontweight="bold"); ax[1].legend(frameon=False); ax[1].grid(alpha=0.25)

    ax[2].hist(y_all, bins=60, density=True, alpha=0.40, color="#64748B", label=f"Train y (μ={y_all.mean():.2f})")
    ax[2].hist(pred_final, bins=60, density=True, alpha=0.55, color="#0F766E", label=f"Test pred (μ={pred_final.mean():.2f})")
    ax[2].set_xlim(0, 140); ax[2].set_xlabel("delivery_minutes"); ax[2].set_ylabel("Density")
    ax[2].set_title("C. Train Target vs Test Prediction Distribution", fontweight="bold"); ax[2].legend(frameon=False); ax[2].grid(alpha=0.25)
    fig.suptitle("Figure 4 — Final Model Validation: CV Ladder, Calibration & Zero-Shift Check", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout(); plt.show()

    sub_primary = save_and_validate_sub(te_ids, pred_final, OUT_DIR / "submission_FINAL_v12_ensemble.csv", sample_sub)
    sub_backup = save_and_validate_sub(te_ids, np.clip(pred_v12, 6.0, 250.0), OUT_DIR / "submission_BACKUP_v12_physics.csv", sample_sub)
    print("\\n[PRIMARY Validated]", sub_primary)
    print("[BACKUP  Validated]", sub_backup)
else:
    sub_info = save_and_validate_sub(te_ids, np.clip(pred_v12, 6.0, 250.0), OUT_DIR / "submission_v12_physics_smoke.csv", sample_sub)
    print("[SMOKE Validated]", sub_info)"""
))

cells.append(md(
"""## 9. Conclusion, Refuted Hypotheses & Fair-Play Sign-Off

### Scientific Discipline — Key Hypotheses Tested & Rejected
| Rejected Experiment | Measured Impact vs Baseline | Why Discarded |
|---|---|---|
| Legacy `eb_*/ph_*` L2 features | `rest_mean_std: 0.489 OOF vs 0.366 TEST` | Negative K-fold stacking echo (deleted!) |
| Student-t IRLS loss | `+0.096` RMSE regression | Biased conditional mean `E[Y | X]` on skewed tails |
| Linear clock interpolation (`[lerp]` / `[linit]`) | `5.087 / 5.035` vs `5.001` | Smoothed out sharp half-hour cliffs (`14:30 -3.91m`) |
| 24-bin `rider × hour` table (`use_rh24`) | `4.890` vs `4.862` (Fold 0) | Overfit sparse bins compared to `k=1,2,3 + lp_1h` |
| Spatiotemporal residual kernel (`st_kernel`) | `+0.014 .. +0.35` regression | Amplified noise on clean & `R122` segments |

### Submission Files & Reproduction Note
- **Primary submission:** `submission_FINAL_v12_ensemble.csv` — `id,delivery_minutes`, `33,061` rows, exact `sample_submission.csv` ID order, `~0.470 MB` (`< 5 MB`), `0` NaN/Inf/negatives.
- **Diverse backup #2:** `submission_BACKUP_v12_physics.csv` — pure differentiable physics (`NavapurPhysicsV12`).
- **Hardware tolerance:** CPU vs T4 GPU floating-point differences typically remain within `±0.002–0.008` RMSE.
- **GitHub Repository Snapshot:** `https://github.com/Ashutosh-yadav0001/AIC_Hackthon` · commit `60089d356b14a7fea36c8525804bed95f588e8bf`.

### Fair-Play Declaration
All modeling, feature engineering, entity recovery, and ensembling in this notebook rely **exclusively** on the official competition CSVs (`train.csv`, `test.csv`, `sample_submission.csv`). No external datasets, APIs, manual test labels, or future/target leakages were used. Unsupervised `train + test` input-only statistics (DBSCAN centroids, order counts, `lp_1h`, `lp_rz`, Markov/Hungarian chain gaps) touch zero `delivery_minutes` labels."""
))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Wrote {NB_PATH} ({len(cells)} cells, {NB_PATH.stat().st_size / 1024:.1f} KB)")
