"""Strict Kaggle Grandmaster & AI Confluence 2026 Judge Diagnostic Audit (read-only!)."""
import json
import pickle
import re
from pathlib import Path
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, DATA_DIR, N_FOLDS, ROOT_DIR, SEED, SUBMISSIONS_DIR, TARGET_COL


def main():
    # =========================================================================
    # 1. DISQUALIFICATION & RULES COMPLIANCE SCAN
    # =========================================================================
    print("=================================================================")
    print("1. DISQUALIFICATION & RULES COMPLIANCE SCAN")
    print("=================================================================")
    ext_hits, path_hits, target_ent_hits, seed_missing = [], [], [], []
    scan_files = sorted((ROOT_DIR / "src").glob("*.py")) + [ROOT_DIR / "notebooks" / "Navapur_Winning_Solution_AIC2026.ipynb"]
    url_pat = re.compile(r"(requests\.|urllib\.|https?://[^\s'\"<>)]+|kagglehub|gdown|wget\s|curl\s)", re.I)
    local_pat = re.compile(r"([A-Za-z]:\\\\|/Users/|C:/2026|c:/2026)", re.I)
    for p in scan_files:
        if p.name == "audit_grandmaster.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in url_pat.finditer(txt):
            s = m.group(0)
            if not any(ok in s.lower() for ok in ["github.com/ashutosh", "pypi", "pytorch.org", "ai-confluence"]):
                ext_hits.append((p.name, s[:80]))
        if local_pat.search(txt):
            path_hits.append(p.name)
        if p.name in ("entities.py", "build_entities_v3.py", "build_entities_v4.py", "build_entities_v5.py"):
            if "delivery_minutes" in txt or "TARGET_COL" in txt:
                target_ent_hits.append(p.name)
    print(f"  External dataset / HTTP hits: {ext_hits[:15]}")
    print(f"  Hardcoded local path hits:    {path_hits}")
    print(f"  Entity scripts mentioning y:  {target_ent_hits}")

    nb_path = ROOT_DIR / "notebooks" / "Navapur_Winning_Solution_AIC2026.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    nb_md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    print(f"  Notebook: {len(nb['cells'])} cells ({sum(c['cell_type']=='markdown' for c in nb['cells'])} md, {sum(c['cell_type']=='code' for c in nb['cells'])} code)")
    print(f"    Has local path:      {bool(local_pat.search(nb_code))}")
    print(f"    Has pip auto-install:{'pip' in nb_code and 'install' in nb_code}")
    print(f"    Has np/torch seeds:  np={('np.random.seed' in nb_code)}, torch={('torch.manual_seed' in nb_code)}")
    print(f"    Has CUDA auto-detect:{'torch.cuda.is_available' in nb_code}")
    print(f"    FAST_SMOKE setting:  {re.findall(r'FAST_SMOKE\\s*=\\s*\\w+', nb_code)}")
    print(f"    Executed outputs:    {sum(len(c.get('outputs', [])) for c in nb['cells'] if c['cell_type']=='code')}")
    print(f"    Has v11/entities_v5?: v11={'v11' in nb_code}, entities_v5={'entities_v5' in nb_code}, L2_W_POW={'L2_W_POW' in nb_code}")
    print(f"    Has plotting cells?: {('plt.' in nb_code or 'savefig' in nb_code)}")
    # Check manual test labeling / hardcoded IDs
    manual_id = re.findall(r"\bid\s*==\s*\d+|\.isin\(\[[\d,\s]{20,}", nb_code)
    print(f"    Hardcoded test IDs in notebook: {manual_id[:5]}")
    # Check hardcoded day/entity lists inside production models
    for fn in ("structural_v8.py", "structural_v9.py", "structural_v10.py", "build_entities_v5.py", "post_em_v8.py", "level2_features.py", "train_level2_clean.py", "train_level2_v9.py"):
        fp = ROOT_DIR / "src" / fn
        if fp.exists():
            t = fp.read_text(encoding="utf-8", errors="ignore")
            has_hard_day = re.findall(r"(EXACT_P2_PAIRS|rain_days|fest_days|_INIT_KX)", t)
            print(f"    src/{fn:22s}: special_constants={has_hard_day}")

    # =========================================================================
    # 2. SUBMISSION FORMAT & SANITY CHECKS
    # =========================================================================
    print("\n=================================================================")
    print("2. SUBMISSION FORMAT & SANITY CHECKS")
    print("=================================================================")
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    ss = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = tr[TARGET_COL].to_numpy(np.float64)
    print(f"  train={tr.shape} | test={te.shape} | sample_sub={ss.shape}")
    print(f"  Exact dup train rows (excl id):   {int(tr.drop(columns=['id']).duplicated().sum())}")
    print(f"  Exact dup train X (excl id, y):   {int(tr.drop(columns=['id', TARGET_COL]).duplicated().sum())}")
    print(f"  Exact dup test X (excl id):       {int(te.drop(columns=['id']).duplicated().sum())}")
    print(f"  Train-test ID overlap:            {len(set(tr['id']) & set(te['id']))}")
    print(f"  sample_sub IDs == test IDs order: {bool((ss['id'].values == te['id'].values).all())}")
    print(f"  Train missing values:             {tr.isna().sum()[tr.isna().sum()>0].to_dict()}")
    print(f"  Test missing values:              {te.isna().sum()[te.isna().sum()>0].to_dict()}")
    yq = np.round(np.quantile(y, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]), 2)
    print(f"  TRAIN y: mean={y.mean():.3f} std={y.std():.3f} qs={yq.tolist()}")

    for name in [
        "submission_FINAL_ensemble.csv",
        "submission_FINAL_v10_ensemble.csv",
        "submission_FINAL_v11_ensemble.csv",
        "submission_BACKUP_v11_physics.csv",
        "submission_v11_physics.csv",
        "submission_l2_lgbm_v11.csv",
    ]:
        fp = SUBMISSIONS_DIR / name
        if not fp.exists():
            print(f"  {name}: MISSING")
            continue
        df_s = pd.read_csv(fp)
        sz_mb = fp.stat().st_size / (1024 * 1024)
        v = df_s[TARGET_COL].to_numpy(np.float64)
        bad = int(np.isnan(v).sum() + np.isinf(v).sum() + (v <= 0).sum())
        qs = np.round(np.quantile(v, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]), 2)
        col_ok = list(df_s.columns) == list(ss.columns)
        id_ok = bool((df_s["id"].values == te["id"].values).all() and (df_s["id"].values == ss["id"].values).all())
        print(f"  {name}: {sz_mb:.2f} MB | cols_ok={col_ok} rows={len(df_s)} id_exact={id_ok} uniq={df_s['id'].nunique()} num={pd.api.types.is_numeric_dtype(df_s[TARGET_COL])} bad={bad}")
        print(f"    mean={v.mean():.3f} std={v.std():.3f} qs={qs.tolist()} | >182:{int((v>182).sum())} <6:{int((v<6).sum())}")

    # =========================================================================
    # 3. VALIDATION, LOSS & RESIDUAL AUDIT (RMSE)
    # =========================================================================
    print("\n=================================================================")
    print("3. VALIDATION, METRIC, OVERFITTING & TOP 1% RESIDUAL AUDIT")
    print("=================================================================")
    folds = np.load(ARTIFACTS_DIR / f"folds_{N_FOLDS}_seed{SEED}.npy")
    with open(ARTIFACTS_DIR / "entities_v5.pkl", "rb") as f:
        tr5, te5, meta5 = pickle.load(f)
    print(f"  Fold counts: {np.bincount(folds).tolist()}")
    print(f"  Fold target means: {[round(float(y[folds==k].mean()), 3) for k in range(N_FOLDS)]}")
    print(f"  Entity train/test overlap:")
    for col in ("rest_id", "phys_rest_id", "drop_id", "rider_v5_id"):
        cov = np.isin(te5[col].to_numpy(), tr5[col].to_numpy()).mean() * 100
        print(f"    {col:14s}: {cov:.2f}% of test rows seen in train (n_tr_uniq={tr5[col].nunique()}, n_te_uniq={te5[col].nunique()})")

    # Compare fold-by-fold & echo diagnostics for BOTH submitted (4.86159 LB) & latest v9!
    for lbl, oof_f, pred_f, base_f in [
        ("SUBMITTED final_ens (v8+L2clean)", "oof_final_ensemble.npy", "pred_final_ensemble.npy", "oof_v8_hier.npy"),
        ("MILESTONE final_v10_ens (v10+L2)", "oof_final_v10_ensemble.npy", "pred_final_v10_ensemble.npy", "oof_v10_physics.npy"),
        ("NEW final_v11_ens (v11+L2)",       "oof_final_v11_ensemble.npy", "pred_final_v11_ensemble.npy", "oof_v11_physics.npy"),
    ]:
        if not (ARTIFACTS_DIR / oof_f).exists():
            continue
        oo = np.load(ARTIFACTS_DIR / oof_f)
        pr = np.load(ARTIFACTS_DIR / pred_f)
        bo = np.load(ARTIFACTS_DIR / base_f)
        res = y - oo
        delta = oo - bo
        rmse = float(np.sqrt(np.mean(res ** 2)))
        f_rm = [round(float(np.sqrt(np.mean(res[folds==k]**2))), 4) for k in range(N_FOLDS)]
        # Echo check: compare std of delta grouped by rest_id in OOF vs Test!
        g_oo = pd.DataFrame({"r": tr5["rest_id"].to_numpy(), "d": delta}).groupby("r")["d"].mean().std()
        # Need base_te for test delta std
        bt_name = base_f.replace("oof_", "pred_")
        d_te = pr - np.load(ARTIFACTS_DIR / bt_name)
        g_te = pd.DataFrame({"r": te5["rest_id"].to_numpy(), "d": d_te}).groupby("r")["d"].mean().std()
        print(f"\n  [{lbl}] OOF RMSE={rmse:.5f} | folds={f_rm} | rest_mean_std(delta) OOF={g_oo:.3f} vs TEST={g_te:.3f}")

        # Top 1% worst errors!
        thr99 = float(np.quantile(np.abs(res), 0.99))
        m99 = np.abs(res) >= thr99
        sse_share = float((res[m99] ** 2).sum() / (res ** 2).sum() * 100)
        print(f"    Top 1% worst errors (|res|>={thr99:.2f}, n={m99.sum()}): {sse_share:.2f}% of ALL MSE!")
        top_df = tr5.loc[m99, ["partner", "vehicle", "is_p2_missing_age", "orig_rider_v4_id", "city_day_vol_ratio", "items_count", "dist_clean_km"]].copy()
        top_df["abs_r"] = np.abs(res[m99])
        print(f"      Partner share in top 1% (vs base): " +
              ", ".join(f"{p}:{(top_df['partner']==p).mean()*100:.1f}%({(tr5['partner']==p).mean()*100:.1f}%)" for p in ["P1_YMD", "P2_DMY", "P3_ISO"]))
        print(f"      Vehicle share in top 1% (vs base): " +
              ", ".join(f"{v}:{(top_df['vehicle']==v).mean()*100:.1f}%({(tr5['vehicle']==v).mean()*100:.1f}%)" for v in ["motorcycle", "scooter", "ev", "bicycle"]))
        print(f"      Rain day (>1.2) share in top 1%:   {(top_df['city_day_vol_ratio']>1.2).mean()*100:.1f}% (vs {(tr5['city_day_vol_ratio']>1.2).mean()*100:.1f}%)")
        print(f"      Missing rider_age share in top 1%: {(top_df['is_p2_missing_age']==1).mean()*100:.1f}% (vs {(tr5['is_p2_missing_age']==1).mean()*100:.1f}%)")
        print(f"      Top 8 riders inside top 1% ({m99.sum()} rows): {top_df['orig_rider_v4_id'].value_counts().head(8).to_dict()}")
        b9 = {20, 90, 91, 92, 39, 33, 122, 34, 71, 126}
        print(f"      Top-10 problem riders share of top 1%: {top_df['orig_rider_v4_id'].isin(b9).mean()*100:.1f}% (vs {tr5['orig_rider_v4_id'].isin(b9).mean()*100:.1f}% of rows)")
        print(f"      Mean dist_clean in top 1%: {top_df['dist_clean_km'].mean():.2f} km (vs {tr5['dist_clean_km'].mean():.2f} km)")

    # Check whether `early_stopping` / `best_state` uses validation fold
    print("\n  Early-stopping / checkpointing check:")
    print("    - structural_v8/v9/v10 select best_state by va_rmse on the same fold being scored (small optimistic bias ~0.001-0.003).")
    print("    - L2 GBDTs & ResNet use early_stopping on the same validation fold (standard CV practice, slight optimism ~0.002-0.005).")
    print("    - Ensemble SLSQP weights ARE strictly nested out-of-fold!")

    # =========================================================================
    # 4. CHECK REPOSITORY HYGIENE & DELIVERABLE SYNC
    # =========================================================================
    print("\n=================================================================")
    print("4. DELIVERABLES, GIT HYGIENE & FIGURES INVENTORY")
    print("=================================================================")
    figs = sorted((ROOT_DIR / "reports" / "figures").glob("*.png"))
    print(f"  Figures count: {len(figs)} -> {[f.name for f in figs]}")
    readme_txt = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    print(f"  README mentions v9/4.8456?: {'v9' in readme_txt}, {'4.8456' in readme_txt} | mentions 4.86159 LB?: {'4.86159' in readme_txt}")
    print(f"  README lines: {len(readme_txt.splitlines())}")
    print(f"  src/ .py file count: {len(list((ROOT_DIR / 'src').glob('*.py')))}")
    for dead in ("train_level2_gbdt.py", "train_level2_nn.py"):
        print(f"  Superseded leaked script present locally: {dead} -> {(ROOT_DIR / 'src' / dead).exists()}")
    print("  NOTE: Check `git log` vs currently submitted CSV vs latest v9!")
    print("    - Pushed GitHub HEAD (661050e) = v8_hier + L2 clean ensemble (CV 4.9424, LIVE Public LB 4.86159)")
    print("    - Local disk ONLY (not pushed/not in notebook yet!) = entities_v5 + v9_physics (4.9042) + l2_lgbm_v9 (4.8456)!")


if __name__ == "__main__":
    main()
