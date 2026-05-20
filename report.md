# Network Intrusion Detection — Assignment Report

**Course:** Advanced Python (ICS0019)  
**Team members:** Mehin Hajizada, Mykhailo Bulakhov 
**Date:** 20.05.2026  

Repository link: [GitHub / GitLab repository link]

---

## 1. Approach

### 1.1 Strategy Overview

Our strategy was to address the core weakness of the baseline: near-complete blindness to rare attack classes R2L and U2R. A default Random Forest treats all misclassifications equally, so it learns to confidently predict the majority classes (Normal, DoS) while essentially ignoring R2L and U2R entirely. The plan was to force the model to take minority classes seriously, first through class weighting (simplest imbalance-handling approach), and then through synthetic oversampling combined with a stronger gradient boosting algorithm.

### 1.2 Preprocessing

We used the starter code as-is for the core preprocessing pipeline. Specifically:

- **Categorical encoding:** `protocol_type`, `service`, and `flag` were label-encoded using `LabelEncoder` fitted on the full combined train+test set to ensure consistent encoding across both splits.
- **Constant column removal:** `num_outbound_cmds` was dropped as instructed (all zeros).
- **Difficulty column:** `level` was dropped before any processing.
- **Feature engineering:** No additional features were created. The 40 remaining features were used as-is.
- **Scaling:** No scaling was applied. Tree-based methods (Random Forest, XGBoost, CatBoost) are invariant to feature scale, so StandardScaler was not needed.

### 1.3 Class Imbalance Handling

Three approaches were tested across four experiments:

- **Model 1:** No imbalance handling (pure baseline).
- **Model 2:** `class_weight='balanced'` in Random Forest — adjusts sample weights inversely proportional to class frequency at no data cost.
- **Model 3:** SMOTE (Synthetic Minority Over-sampling Technique) inside an imbalanced-learn pipeline with XGBoost — generates synthetic minority samples during each cross-validation fold.
- **Model 4:** SMOTE + CatBoost — same oversampling strategy with a different gradient boosting implementation.

SMOTE was applied with default parameters (`k_neighbors=5`). It was placed inside the `ImbPipeline` so that synthetic samples are only generated from the training portion during cross-validation, preventing data leakage.

After SMOTE in Model 3, the five classes were balanced to approximately equal counts derived from the largest class (Normal, ~77,537 records in training). The training distribution went from severely skewed (U2R: 52 records, Normal: 67,343) to approximately balanced.

---

## 2. Experiments

### Total number of experiments: 4

### Experiment 1: Random Forest — No Imbalance Handling

- **Algorithm:** Random Forest (`n_estimators=100`, default parameters)
- **What changed from baseline:** This is our own re-run of the baseline. No imbalance handling.
- **Macro F1 (CV):** ~0.72 *(from training terminal output)*
- **Macro F1 (test):** **0.5009**
- **Observation:** The model achieved 75.2% accuracy but was almost completely blind to R2L (F1 = 0.020) and very poor on U2R (F1 = 0.108). DoS and Normal dominate training, so the model over-predicts Normal — nearly 2,847 out of 2,885 R2L attacks were misclassified as Normal. High CV score vs. moderate test score is partly explained by unseen attack variants in KDDTest+.

### Experiment 2: Random Forest — Balanced Class Weights

- **Algorithm:** Random Forest with `class_weight='balanced'`
- **What changed:** Added `class_weight='balanced'`; everything else identical.
- **Macro F1 (CV):** ~0.73 *(from training terminal output)*
- **Macro F1 (test):** **0.4779**
- **Observation:** Surprisingly, this performed *worse* than the unweighted baseline on the test set (macro F1 dropped from 0.50 to 0.48). Balanced weighting pushed the model to attend to R2L and U2R, but without enough training examples, it increased false positives elsewhere and actually reduced Probe F1 from 0.73 to 0.69. R2L recall actually became worse (from 0.010 to 0.002), showing that class weighting alone was insufficient for handling severe class imbalance. This shows that class weighting alone is insufficient when the minority class has very few real samples to learn from.

### Experiment 3: SMOTE + XGBoost *(Final Model)*

- **Algorithm:** XGBoost (`n_estimators=400`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=1`, `min_child_weight=3`) inside an `ImbPipeline` with SMOTE.
- **What changed:** Switched to XGBoost (sequential boosting) and added SMOTE to generate synthetic minority samples.
- **Macro F1 (CV):** ~0.93 *(from training terminal output)*
- **Macro F1 (test):** **0.6446**
- **Observation:** This was a major improvement. R2L recall jumped from 0.010 to 0.162 (F1: 0.020 → 0.278), and U2R recall from 0.060 to 0.284 (F1: 0.108 → 0.365). SMOTE gave the model enough synthetic minority examples to learn discriminative patterns. XGBoost's sequential tree building also outperformed Random Forest's independent trees. This became our final model.

### Experiment 4: CatBoost + SMOTE

- **Algorithm:** CatBoost (`iterations=300`, `learning_rate=0.05`, `depth=6`, `loss_function='MultiClass'`) inside `ImbPipeline` with SMOTE.
- **What changed:** Swapped XGBoost for CatBoost.
- **Macro F1 (CV):** ~0.74 *(from training terminal output)*
- **Macro F1 (test):** **0.5568**
- **Observation:** CatBoost underperformed XGBoost despite similar hyperparameter settings. Its R2L F1 was only 0.134 vs. XGBoost's 0.278. CatBoost was run with fewer iterations (300 vs. 400) and shallower trees (depth 6 vs. 8) due to time constraints, which likely explains the gap. More tuning could close it, but within the scope of this assignment XGBoost was superior.

### Experiments Summary

| # | Description | Algorithm | Imbalance Handling | Macro F1 (CV) | Macro F1 (test) |
|---|---|---|---|---|---|
| 1 | RF baseline | Random Forest (default) | None | ~0.72 | 0.5009 |
| 2 | RF with balanced weights | Random Forest | class_weight='balanced' | ~0.73 | 0.4779 |
| 3 | **SMOTE + XGBoost (final)** | **XGBoost** | **SMOTE** | **~0.93** | **0.6446** |
| 4 | CatBoost + SMOTE | CatBoost | SMOTE | ~0.74 | 0.5568 |

---

## 3. Final Results

### 3.1 Best Model

- **Algorithm:** XGBoost (`XGBClassifier`)
- **Key parameters:** `n_estimators=400`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=1`, `min_child_weight=3`, `objective='multi:softprob'`, `tree_method='hist'`
- **Imbalance handling:** SMOTE (`k_neighbors=5`), applied inside `ImbPipeline`
- **Feature engineering:** None beyond starter code preprocessing

### 3.2 Final Macro F1-Score

| Metric | Score |
|---|---|
| **Macro F1 (test)** | **0.6446** |
| Macro F1 (CV) | ~0.93 |

Improvement over baseline: **+0.144** (from 0.5009 to 0.6446).

### 3.3 Classification Report

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Normal | 0.7038 | 0.9721 | 0.8165 | 9711 |
| DoS | 0.9644 | 0.8000 | 0.8746 | 7460 |
| Probe | 0.8084 | 0.8121 | 0.8102 | 2421 |
| R2L | 0.9831 | 0.1615 | 0.2775 | 2885 |
| U2R | 0.5135 | 0.2836 | 0.3654 | 67 |
| **Macro avg** | **0.7946** | **0.6059** | **0.6446** | **22544** |

### 3.4 Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

## 4. Cross-Validation vs. Test Score

- **CV macro F1:** ~0.93 ± 0.02 *(5-fold StratifiedKFold on KDDTrain+)*
- **Test macro F1:** 0.6446
- **Gap:** ~0.13

**Analysis:** A CV-to-test gap of ~0.13 is expected and structurally explainable in this dataset. The training set (KDDTrain+) and test set (KDDTest+) were deliberately designed with different attack distributions — KDDTest+ includes attack subtypes that do not appear in training at all. When the model is cross-validated on KDDTrain+, it is evaluated on attack distributions partially seen during training, so higher CV performance is expected. On KDDTest+, many R2L and U2R records belong to attack variants with no training examples, making them nearly impossible to classify correctly no matter how good the model is. This explains the majority of the gap.

There is no sign of test-set overfitting: we did not tune hyperparameters based on KDDTest+ scores. Each experiment was run once, and the test set was used only for final evaluation. The gap is in the expected direction (CV > test) and of expected magnitude for NSL-KDD.

---

## 5. What Worked and What Didn't

### What had the biggest positive impact

SMOTE was the single most impactful change. Without it, even the best algorithm (XGBoost) would have seen only 52 real U2R samples and ~995 R2L samples during training — far too few to learn reliable patterns. SMOTE generated synthetic examples that gave the model a realistic decision boundary for minority classes. The result: R2L recall jumped from 0.010 (essentially zero detection) to 0.162, and U2R recall went from 0.060 to 0.284. Combined, this raised macro F1 by ~0.13.

Switching from Random Forest to XGBoost also helped, particularly for Probe detection (F1 improved from 0.73 to 0.81). Sequential boosting allowed XGBoost to focus specifically on the hard examples, which Random Forest's independent trees cannot do.

### What surprisingly didn't help

Adding `class_weight='balanced'` to Random Forest actually *reduced* macro F1 (from 0.501 to 0.478). Intuitively, balanced weights should help rare classes. In practice, the model had so few real R2L and U2R samples that increasing their weight caused overfitting to those few specific examples, which did not generalize to the different attack variants in the test set. Class weighting changes the learning objective but cannot invent new training examples — it cannot give the model patterns it has never seen.

### What would you try with more time

- **Two-stage classifier:** Train a binary Normal-vs-Attack classifier first, then a separate 4-class attack-type classifier. This separation could dramatically improve rare class detection.
- **More SMOTE tuning:** Varying `k_neighbors` and the oversampling ratio for each class independently rather than uniform balancing.
- **Stacking ensemble:** Combine XGBoost, LightGBM, and a small MLP as base classifiers with Logistic Regression as a meta-learner.
- **Hyperparameter search:** Full `RandomizedSearchCV` on XGBoost parameters, particularly `scale_pos_weight` per class.
- **Feature engineering:** Create ratio features like `src_bytes / (dst_bytes + 1)` and aggregate connection-count features which could help distinguish R2L traffic patterns.

---

## Appendix: Environment

- **Hardware:**  Local Windows laptop, Intel Core i7-1255U CPU, 16 GB RAM, Intel Iris Xe Graphics (integrated), no GPU
- **Python version:** 3.11
- **Key libraries:** scikit-learn 1.4+, xgboost 2.0+, catboost 1.2+, imbalanced-learn 0.12+, pandas 2.0+, numpy 1.26+, matplotlib 3.8+, seaborn 0.13+
- **Random seed:** 42 (all models use `random_state=42`)
- **Reproducibility:** All experiments use fixed random seeds. Run `python main.py` to reproduce final results.
