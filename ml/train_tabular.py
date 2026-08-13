# =============================================================================
# 1) TABULAR CORE  —  scored 4-class classifier + multi-output regressor
# Data:  hackathon/mental_health_multimodal.csv     Runs on CPU in seconds.
# Saves: tabular_models.pkl  (all models + scaler)  and  tabular_metrics.json
# =============================================================================
import os, json, glob, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score, explained_variance_score)

SEED = 42

# ---- locate data + output dir (works on Kaggle or local PC) -----------------
def find_csv():
    cands = (glob.glob('/kaggle/input/**/mental_health_multimodal.csv', recursive=True)
             + glob.glob('**/mental_health_multimodal.csv', recursive=True))
    for c in cands:
        if os.path.isfile(c): return c
    raise FileNotFoundError("Set CSV path manually — file not found.")
CSV = find_csv()
OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else './artifacts'
os.makedirs(OUT, exist_ok=True)
print("CSV:", CSV, "| OUT:", OUT)

# ---- load + quick EDA -------------------------------------------------------
df = pd.read_csv(CSV)
CLASS_ORDER = ['Healthy', 'Mild_Stress', 'Moderate_Stress', 'Severe_Stress']
TARGET_CLS  = 'Mental_Health_Status'
TARGET_REG  = ['Depression_Score', 'Anxiety_Score', 'Stress_Score']
FEATURES    = [c for c in df.columns if c not in [TARGET_CLS] + TARGET_REG]
print("shape:", df.shape, "| n_features:", len(FEATURES))
print("class balance:\n", df[TARGET_CLS].value_counts())
print("target ranges:\n", df[TARGET_REG].describe().loc[['min', 'max']])
print("total NaNs:", int(df.isna().sum().sum()))

# ---- prepare X / y ----------------------------------------------------------
lab2idx = {c: i for i, c in enumerate(CLASS_ORDER)}
y  = df[TARGET_CLS].astype(str).str.replace(' ', '_').map(lab2idx).values
X  = df[FEATURES].values.astype(float)
Yr = df[TARGET_REG].values.astype(float)
assert not np.isnan(y).any(), "Unmapped class label — check CLASS_ORDER vs CSV values."

Xtr, Xte, ytr, yte, Rtr, Rte = train_test_split(
    X, y, Yr, test_size=0.2, random_state=SEED, stratify=y)
scaler = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

# ---- model backend: LightGBM if available, else sklearn HGB -----------------
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    mk_clf = lambda: LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31,
                subsample=0.8, colsample_bytree=0.8, class_weight='balanced', random_state=SEED)
    mk_reg = lambda: LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                subsample=0.8, colsample_bytree=0.8, random_state=SEED)
    BACKEND = 'lightgbm'
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    mk_clf = lambda: HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05,
                random_state=SEED, class_weight='balanced')
    mk_reg = lambda: HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=SEED)
    BACKEND = 'sklearn-hgb'
print("backend:", BACKEND)

# ---- Objective 1: classification -------------------------------------------
clf   = mk_clf().fit(Xtr_s, ytr)
proba = clf.predict_proba(Xte_s)
pred  = proba.argmax(1)
acc = accuracy_score(yte, pred)
p, r, f1, _ = precision_recall_fscore_support(yte, pred, labels=range(4), average=None, zero_division=0)
macro_f1    = f1_score(yte, pred, average='macro')
weighted_f1 = f1_score(yte, pred, average='weighted')
try:    auc = roc_auc_score(yte, proba, multi_class='ovr', average='macro')
except Exception: auc = float('nan')
cm = confusion_matrix(yte, pred)
print("\n=== CLASSIFICATION ===")
print(classification_report(yte, pred, target_names=CLASS_ORDER, digits=4))
print(f"Macro-F1 {macro_f1:.4f} | Weighted-F1 {weighted_f1:.4f} | ROC-AUC(ovr) {auc:.4f}")
print("Confusion matrix:\n", cm)

# ---- Objective 2: multi-output regression ----------------------------------
regs, reg_metrics = {}, {}
print("\n=== REGRESSION ===")
for i, t in enumerate(TARGET_REG):
    m  = mk_reg().fit(Xtr_s, Rtr[:, i]); pr = m.predict(Xte_s)
    reg_metrics[t] = {
        'MAE':  float(mean_absolute_error(Rte[:, i], pr)),
        'MSE':  float(mean_squared_error(Rte[:, i], pr)),
        'RMSE': float(mean_squared_error(Rte[:, i], pr) ** 0.5),
        'R2':   float(r2_score(Rte[:, i], pr)),
        'EVS':  float(explained_variance_score(Rte[:, i], pr))}
    regs[t] = m
    print(f"{t:16s}", {k: round(v, 3) for k, v in reg_metrics[t].items()})

# ---- save models + metrics --------------------------------------------------
joblib.dump({'classifier': clf, 'regressors': regs, 'scaler': scaler,
             'features': FEATURES, 'class_order': CLASS_ORDER, 'backend': BACKEND},
            os.path.join(OUT, 'tabular_models.pkl'))
json.dump({'backend': BACKEND, 'accuracy': float(acc), 'macro_f1': float(macro_f1),
           'weighted_f1': float(weighted_f1), 'roc_auc_ovr': float(auc),
           'per_class': {CLASS_ORDER[i]: {'precision': float(p[i]), 'recall': float(r[i]),
                         'f1': float(f1[i])} for i in range(4)},
           'confusion_matrix': cm.tolist(), 'regression': reg_metrics},
          open(os.path.join(OUT, 'tabular_metrics.json'), 'w'), indent=2)
print("\nSaved: tabular_models.pkl + tabular_metrics.json  ->", OUT)

# ---- optional: verify SHAP works (explainability for Objective 3) -----------
try:
    import shap
    top = np.abs(shap.TreeExplainer(clf).shap_values(Xte_s[:200])).mean(0)
    top = np.array(top).reshape(-1, len(FEATURES)).mean(0) if np.ndim(top) > 1 else top
    order = np.argsort(top)[::-1][:8]
    print("SHAP OK — top features:", [FEATURES[i] for i in order])
except Exception as e:
    print("SHAP optional (compute in backend later):", e)
