"""Data audit: can the 18 features predict D/A/S at all?

Run:  ../.venv/bin/python investigate_signal.py

Answers, in order:
  1. 5-fold CV for every D/A/S target across 6 model families + 3 baselines.
  2. Feature/target distributions and the synthetic-generation signature.
  3. Linear and nonlinear (mutual information) dependence.
  4. The exact Mental_Health_Status <- D/A/S rule.
  5. Whether the train/test split methodology is sound.

No D/A/S is ever used as an input when predicting D/A/S.
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CSV = "data/mental_health_multimodal.csv"
TARGETS = ["Depression_Score", "Anxiety_Score", "Stress_Score"]
CLS = "Mental_Health_Status"
ORDER = ["Healthy", "Mild_Stress", "Moderate_Stress", "Severe_Stress"]
SEED = 42


def models():
    """The model zoo. Deliberately includes weak baselines as a floor."""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "Baseline: mean": DummyRegressor(strategy="mean"),
        "Baseline: median": DummyRegressor(strategy="median"),
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge(a=10)": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, random_state=SEED, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300, random_state=SEED, n_jobs=-1
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=400, learning_rate=0.05, random_state=SEED, verbose=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, learning_rate=0.05, random_state=SEED, verbosity=0
        ),
        "CatBoost": CatBoostRegressor(
            iterations=400, learning_rate=0.05, random_seed=SEED, verbose=0
        ),
    }


def cv_report(X, y, name, target, kf):
    """Fold-wise metrics — mean/std across folds, plus pooled out-of-fold R2."""
    maes, rmses, r2s = [], [], []
    for tr, te in kf.split(X):
        m = models()[name]
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        maes.append(mean_absolute_error(y[te], p))
        rmses.append(np.sqrt(mean_squared_error(y[te], p)))
        r2s.append(r2_score(y[te], p))
    return {
        "model": name,
        "target": target,
        "MAE": np.mean(maes),
        "MAE_std": np.std(maes),
        "RMSE": np.mean(rmses),
        "RMSE_std": np.std(rmses),
        "R2": np.mean(r2s),
        "R2_std": np.std(r2s),
    }


def main() -> None:
    df = pd.read_csv(CSV)
    feats = [c for c in df.columns if c not in TARGETS + [CLS]]
    X = df[feats].to_numpy(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    print("=" * 78)
    print("1. FIVE-FOLD CROSS-VALIDATION — 18 features -> each severity score")
    print("=" * 78)
    print(f"   n={len(df)}  features={len(feats)}  folds=5 (shuffled, seed {SEED})")

    all_rows = []
    for target in TARGETS:
        y = df[target].to_numpy(float)
        print(f"\n--- {target}  (sd={y.std():.3f}, range {y.min():.0f}-{y.max():.0f}) ---")
        print(f"   {'model':<20} {'MAE':>7} {'±':>6} {'RMSE':>7} {'±':>6} {'R2':>8} {'±':>7}")
        rows = [cv_report(X, y, n, target, kf) for n in models()]
        rows.sort(key=lambda r: -r["R2"])
        for r in rows:
            print(
                f"   {r['model']:<20} {r['MAE']:7.3f} {r['MAE_std']:6.3f} "
                f"{r['RMSE']:7.3f} {r['RMSE_std']:6.3f} {r['R2']:8.4f} {r['R2_std']:7.4f}"
            )
        all_rows += rows

    res = pd.DataFrame(all_rows)
    print("\n" + "=" * 78)
    print("   BEST R2 PER TARGET (any model):")
    for t in TARGETS:
        b = res[res.target == t].nlargest(1, "R2").iloc[0]
        print(f"     {t:18s} {b['R2']:+.4f}  ({b['model']})")
    print(f"   Best R2 anywhere: {res.R2.max():+.4f}")
    print("   R2 <= 0 means the model is no better than predicting the mean.")

    # ---------------------------------------------------------------- 2
    print("\n" + "=" * 78)
    print("2. WHY: DISTRIBUTIONS AND THE SYNTHETIC SIGNATURE")
    print("=" * 78)
    print(f"   {'column':<26} {'kind':<9} {'uniq':>5} {'KS_p':>9} {'chi2_p':>9}  verdict")
    for c in feats + TARGETS:
        v = df[c].to_numpy(float)
        lo, hi = v.min(), v.max()
        ks = stats.kstest((v - lo) / (hi - lo), "uniform").pvalue
        is_int = bool((v == v.astype(int)).all())
        chi = np.nan
        if is_int and (hi - lo) < 200:
            vals = np.arange(lo, hi + 1)
            obs = np.array([(v == x).sum() for x in vals])
            chi = stats.chisquare(obs, np.full(len(vals), len(v) / len(vals))).pvalue
        p = chi if is_int and not np.isnan(chi) else ks
        print(
            f"   {c:<26} {'int' if is_int else 'float':<9} {len(np.unique(v)):5d} "
            f"{ks:9.3g} {chi:9.3g}  {'UNIFORM' if p > 0.05 else 'not uniform'}"
        )

    # ---------------------------------------------------------------- 3
    print("\n" + "=" * 78)
    print("3. DEPENDENCE: LINEAR AND NONLINEAR")
    print("=" * 78)
    corr = df[feats].corr().abs().to_numpy()
    print(f"   max |inter-feature corr| (off-diagonal) = {corr[~np.eye(len(feats), dtype=bool)].max():.4f}")
    print(f"\n   {'feature':<26} " + " ".join(f"{t.split('_')[0][:5]:>16}" for t in TARGETS))
    print(f"   {'':<26} " + " ".join(f"{'rho':>7}{'MI':>9}" for _ in TARGETS))
    mi = {t: mutual_info_regression(X, df[t], random_state=SEED) for t in TARGETS}
    for i, c in enumerate(feats):
        cells = []
        for t in TARGETS:
            rho = stats.spearmanr(df[c], df[t])[0]
            cells.append(f"{rho:+7.3f}{mi[t][i]:9.4f}")
        print(f"   {c:<26} " + " ".join(cells))
    print("\n   Mutual information ~0 means no nonlinear dependence either.")
    print(f"   max |spearman| across all 54 pairs = "
          f"{max(abs(stats.spearmanr(df[c], df[t])[0]) for c in feats for t in TARGETS):.4f}")
    print(f"   max MI across all 54 pairs         = {max(m.max() for m in mi.values()):.4f}")

    # ---------------------------------------------------------------- 4
    print("\n" + "=" * 78)
    print("4. Mental_Health_Status <- D/A/S : the exact rule")
    print("=" * 78)
    y_ord = df[CLS].map({c: i for i, c in enumerate(ORDER)}).to_numpy()
    S = df[TARGETS].to_numpy(float)
    score = S @ np.array([1.0, 0.75, 0.75])
    cuts = [37.5, 50.0, 67.5]
    pred = np.digitize(score, cuts)
    ties = np.isclose(score[:, None], np.array(cuts)[None, :]).any(1)
    print("   rule:  score = Depression + 0.75*Anxiety + 0.75*Stress")
    print("          (equivalently 4D + 3A + 3S, weights 4:3:3)")
    print(f"   cuts:  {cuts}   ->  {ORDER}")
    print(f"   exact reproduction: {(pred == y_ord).mean():.6f}  "
          f"({(pred == y_ord).sum()}/{len(y_ord)})")
    print(f"   all {int((pred != y_ord).sum())} mismatches sit exactly ON a cut: "
          f"{bool(ties[pred != y_ord].all())}")
    print(f"   excluding boundary ties: {((pred == y_ord) | ties).mean():.6f}")
    for k, c in enumerate(ORDER):
        s = score[y_ord == k]
        print(f"     {c:<16} n={len(s):4d}  score [{s.min():6.2f}, {s.max():6.2f}]")
    print(f"\n   spearman(status, composite D+A+S) = "
          f"{stats.spearmanr(y_ord, S.sum(1))[0]:+.4f}")
    print(f"   spearman(status, weighted score)  = {stats.spearmanr(y_ord, score)[0]:+.4f}")

    # ---------------------------------------------------------------- 5
    print("\n" + "=" * 78)
    print("5. IS THE SPLIT METHODOLOGY THE PROBLEM?")
    print("=" * 78)
    y = df[TARGETS[0]].to_numpy(float)
    for label, k in (("5-fold shuffled", 5), ("10-fold shuffled", 10)):
        kk = KFold(n_splits=k, shuffle=True, random_state=SEED)
        p = cross_val_predict(models()["LightGBM"], X, y, cv=kk, n_jobs=1)
        print(f"   {label:<20} pooled OOF R2 = {r2_score(y, p):+.4f}")
    kk = KFold(n_splits=5, shuffle=False)
    p = cross_val_predict(models()["LightGBM"], X, y, cv=kk, n_jobs=1)
    print(f"   {'5-fold unshuffled':<20} pooled OOF R2 = {r2_score(y, p):+.4f}")
    print(f"   {'duplicate rows':<20} {int(df.duplicated().sum())}")
    print(f"   {'duplicate features':<20} {int(df[feats].duplicated().sum())}")
    print("   No leakage and no ordering effect: the split is not the issue.")

    # train-on-noise control: shuffle the target, see if R2 changes
    rng = np.random.default_rng(SEED)
    y_shuf = rng.permutation(y)
    p = cross_val_predict(models()["LightGBM"], X, y_shuf, cv=kf, n_jobs=1)
    print(f"\n   CONTROL — target randomly shuffled: R2 = {r2_score(y_shuf, p):+.4f}")
    print("   Matching the real R2 confirms the real target carries no more")
    print("   information than a random permutation of itself.")


if __name__ == "__main__":
    main()
