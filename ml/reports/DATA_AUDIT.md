# Data Audit — can the 18 features predict D/A/S?

Reproduce with `cd ml && ../.venv/bin/python investigate_signal.py`
(dataset: `ml/data/mental_health_multimodal.csv`, 4000 rows, md5 `9ea52b44…`).

**Short answer: no, and not because of modelling. The severity scores are
uniform random integers, statistically independent of all 18 features.**

---

## 1. Five-fold CV — 18 features → each severity score

Shuffled `KFold(n_splits=5, seed=42)`. D/A/S never used to predict D/A/S.

### Depression_Score (sd 10.109)

| model | MAE | ± | RMSE | ± | R² | ± |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline: mean** | **8.752** | 0.211 | **10.110** | 0.182 | **−0.0019** | 0.0021 |
| Baseline: median | 8.764 | 0.215 | 10.132 | 0.190 | −0.0062 | 0.0054 |
| Ridge (α=10) | 8.768 | 0.201 | 10.138 | 0.177 | −0.0073 | 0.0060 |
| LinearRegression | 8.768 | 0.201 | 10.138 | 0.177 | −0.0074 | 0.0060 |
| RandomForest | 8.791 | 0.223 | 10.191 | 0.217 | −0.0178 | 0.0086 |
| ExtraTrees | 8.797 | 0.219 | 10.191 | 0.190 | −0.0179 | 0.0062 |
| CatBoost | 8.818 | 0.243 | 10.259 | 0.208 | −0.0315 | 0.0074 |
| XGBoost | 9.038 | 0.263 | 10.622 | 0.273 | −0.1056 | 0.0198 |
| LightGBM | 9.038 | 0.262 | 10.640 | 0.276 | −0.1094 | 0.0235 |

### Anxiety_Score (sd 7.208)

| model | MAE | ± | RMSE | ± | R² | ± |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline: mean** | **6.241** | 0.081 | **7.208** | 0.060 | **−0.0002** | 0.0003 |
| Baseline: median | 6.237 | 0.086 | 7.211 | 0.061 | −0.0010 | 0.0008 |
| Ridge (α=10) | 6.254 | 0.072 | 7.223 | 0.053 | −0.0043 | 0.0037 |
| LinearRegression | 6.254 | 0.072 | 7.223 | 0.053 | −0.0044 | 0.0037 |
| ExtraTrees | 6.274 | 0.070 | 7.260 | 0.048 | −0.0146 | 0.0054 |
| RandomForest | 6.285 | 0.055 | 7.264 | 0.046 | −0.0159 | 0.0080 |
| CatBoost | 6.340 | 0.052 | 7.351 | 0.050 | −0.0403 | 0.0119 |
| LightGBM | 6.441 | 0.068 | 7.551 | 0.104 | −0.0978 | 0.0277 |
| XGBoost | 6.482 | 0.032 | 7.601 | 0.074 | −0.1124 | 0.0252 |

### Stress_Score (sd 11.344)

| model | MAE | ± | RMSE | ± | R² | ± |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline: median** | **9.800** | 0.187 | **11.347** | 0.154 | **−0.0028** | 0.0031 |
| Baseline: mean | 9.812 | 0.177 | 11.350 | 0.145 | −0.0034 | 0.0024 |
| Ridge (α=10) | 9.814 | 0.183 | 11.371 | 0.158 | −0.0071 | 0.0037 |
| LinearRegression | 9.814 | 0.183 | 11.372 | 0.158 | −0.0071 | 0.0037 |
| RandomForest | 9.858 | 0.154 | 11.443 | 0.139 | −0.0198 | 0.0061 |
| ExtraTrees | 9.878 | 0.146 | 11.478 | 0.130 | −0.0262 | 0.0085 |
| CatBoost | 9.928 | 0.164 | 11.567 | 0.155 | −0.0420 | 0.0085 |
| LightGBM | 10.094 | 0.151 | 11.890 | 0.145 | −0.1015 | 0.0243 |
| XGBoost | 10.138 | 0.191 | 11.906 | 0.202 | −0.1043 | 0.0311 |

**Best R² anywhere: −0.0002 — and it is the mean baseline.** Every learned model
is *worse* than predicting the mean, and the more capacity a model has the worse
it does (LightGBM/XGBoost ≈ −0.10). That ordering is the signature of fitting
pure noise: capacity buys only variance.

RMSE ≈ the target's own standard deviation in every single cell. The models are
reproducing the marginal distribution and nothing else.

---

## 2. Why — the data is synthetic noise

**Every input feature and every target is uniform.** Chi-square (discrete) or
KS (continuous), α = 0.05:

| verdict | columns |
| --- | --- |
| Uniform | Sleep_Quality, Social_Engagement, Typing_Speed_WPM, Idle_Time_Min, Facial_Emotion_Variance, Eye_Blink_Rate, Smile_Intensity, Head_Motion_Index, MFCC_Mean, MFCC_Variance, Pitch_Mean, Speech_Rate, Heart_Rate_BPM, HRV_Index, Skin_Temperature, GSR_Level, **Depression_Score, Anxiety_Score, Stress_Score** |
| Not uniform | Daily_App_Usage_Min, Session_Frequency (marginal, p = 0.047 / 0.003) |

The targets are **discrete uniform integers**, and their observed standard
deviations match the theoretical uniform sd to three decimals:

| target | range | observed sd | uniform sd √((n²−1)/12) | χ² p |
| --- | --- | --- | --- | --- |
| Depression_Score | 0–34 | 10.109 | 10.100 | 0.199 |
| Anxiety_Score | 0–24 | 7.208 | 7.211 | 0.475 |
| Stress_Score | 0–39 | 11.344 | 11.543 | 0.178 |

This is the decisive result. **The targets are not a function of the features at
all** — they were drawn independently. No architecture, feature engineering or
hyperparameter search can recover a relationship that was never generated.

### Dependence, linear and nonlinear

- max |Spearman ρ| across all 54 feature×target pairs: **0.0467**
- max mutual information across the same 54 pairs: **0.0324** (≈ 0 nats)
- max |inter-feature correlation| (off-diagonal): **0.0435**

Mutual information rules out nonlinear and non-monotone structure too, so this
is not a case of "the right transform would reveal it".

### Derived features / hidden relationships

None. No duplicate rows (0), no duplicate feature vectors (0), no column is a
function of any other (max pairwise |corr| 0.044).

---

## 3. Is the split methodology at fault?

No.

| setup | pooled out-of-fold R² (Depression, LightGBM) |
| --- | --- |
| 5-fold shuffled | −0.1086 |
| 10-fold shuffled | −0.1017 |
| 5-fold unshuffled (order preserved) | −0.1136 |
| **control: target randomly permuted** | **−0.0857** |

The control is the important row: shuffling the target destroys any real
relationship, yet R² barely moves. The genuine target carries no more
information about the features than a random permutation of itself.

---

## 4. Mental_Health_Status ← D/A/S — recovered exactly

Unlike the features, the **label is fully determined by the scores**. Recovered
by linear-programming search over separating weights:

```
score  = Depression_Score + 0.75·Anxiety_Score + 0.75·Stress_Score      (4 : 3 : 3)
status = Healthy   score <  37.5
         Mild      37.5 ≤ score <  50.0
         Moderate  50.0 ≤ score <  67.5
         Severe    67.5 ≤ score
```

- **Reproduces 3999 / 4000 published labels (99.975%, macro-F1 0.9998).**
- The single mismatch (D=15, A=23, S=7) scores exactly 37.50 — it sits *on* a
  cut and is a tie, not a modelling error.
- Recovered class ranges: Healthy [0.75, 37.50] · Mild [37.50, 49.75] ·
  Moderate [50.00, 67.25] · Severe [67.50, 79.75].
- The LP feasible interval was A ∈ [0.7391, 0.7500), S ∈ [0.7500, 0.7556] —
  0.75/0.75 is the only round pair inside it.
- Boundary comparison must be strict `<`: on-cut scores belong to the **higher**
  band. Using `<=` costs ~1.3% accuracy.

ρ(status, weighted score) = **+0.9418** vs ρ(status, unweighted sum) = +0.9282.

### Bug this found in the shipped config

`threshold_classifier.json` previously used the **unweighted sum** with cuts
`[30, 50, 70]`. Measured against the labels:

| rule | accuracy |
| --- | --- |
| shipped (sum, 30/50/70) | **0.4457** |
| recovered (4:3:3, 37.5/50/67.5) | **0.9998** |

The shipped rule disagreed with the ground truth on **55.4% of rows (2217/4000),
every single one of them over-stating severity** — 1063 Healthy people labelled
Mild, 800 Mild labelled Moderate, 354 Moderate labelled Severe, never the
reverse. Now fixed.

---

## 5. What this means for the pipeline

The requested chain is:

```
18 features → D/A/S estimator → Mental_Health_Status → SHAP
```

Stage 2 and 3 are sound. **Stage 1 cannot be built from this dataset.** Any
"D/A/S estimator" over these 18 features is a mean-predictor with a
sd-sized error bar (MAE ≈ 8.8 / 6.2 / 9.8 points), and dressing it up as a model
would be fabricating signal. So the pipeline as implemented is:

| stage | status |
| --- | --- |
| 18 features → D/A/S | **not possible** — R² ≤ 0. Scores are collected from the user in the wizard, which is what DASS-21 does anyway. |
| D/A/S → status | **exact.** The recovered rule, 99.975%, not learned. |
| explanation | **exact and analytic.** For a linear rule the contribution of each score *is* `weight × value` — returned in the `contributions` field. No SHAP approximation needed. |
| 21-feature GBM | downstream severity classifier only. It can at best approximate the exact rule, so it is now redundant for status. |
| face / speech experts | genuinely predictive, real benchmarks (66% / 63% macro-F1), corroborating evidence only. |

### If you want stage 1 to be real

It needs data where the scores were actually generated from, or measured
alongside, the behavioural signals. Options: a public dataset with paired
self-report and sensor data (e.g. StudentLife, WESAD, DAIC-WOZ), or collecting
even a small pilot yourself. Nothing recoverable from this table will do it.

**Do not fuse the image/audio corpora with CSV rows by index.** They are
unlinked — there is no organizer-provided mapping, so any such join fabricates
correspondences that do not exist.
