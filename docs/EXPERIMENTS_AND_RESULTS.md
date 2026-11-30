# Experiments and results

**Two sets of experiments:**
- **Original experiments** (`python -m src.train`, saved in `results/results.json`). They chose the app's settings.
- **NEW experiments** (`python -m src.experiments`, saved in `results/experiments_extra.json`). Added later to check whether those choices really hold.

**Protocol for both:**
- The same 519 training students and the same 5 stratified folds (`FOLDS`, seed 42).
- Preprocessing is re-fitted inside every fold.
- The comparison metric is **F1 for the at-risk class**, because the goal is finding failing students and only 15% fail.
- The 130 test students are used only for the final test, after all choices.

**How to read cross-validation (CV) numbers:**
- F1 varies a lot between the 5 folds (standard deviation about ±0.15), because each fold has only 16 at-risk students.
- Retraining the same network with a different random seed moves the average CV F1 by about ±0.02.
- **Differences smaller than about 0.03 are not meaningful.**

---

## 1. Original experiments: how the app's settings were chosen

They were done in this order, keeping the winner each time (`src/train.py`).

**A. How many input columns** (starting settings: 16-8, dropout 0.3, learning rate 0.001, ReLU, Adam)

| Columns kept | CV accuracy | CV F1 |
|---|---|---|
| **5** | 0.910 | **0.711** |
| 10 | 0.919 | 0.700 |
| 20 | 0.894 | 0.656 |
| all 45 | 0.896 | 0.643 |

**B. Grid search** (5 inputs): 2 layer sizes × 2 dropout rates × 2 learning rates

| Layers | Dropout | Learning rate | CV accuracy | CV F1 |
|---|---|---|---|---|
| **16-8** | **0.4** | **0.01** | **0.925** | **0.767** |
| 32-16 | 0.4 | 0.01 | 0.919 | 0.738 |
| 32-16 | 0.2 | 0.01 | 0.913 | 0.732 |
| 16-8 | 0.2 | 0.01 | 0.910 | 0.715 |
| 32-16 | 0.2 | 0.001 | 0.912 | 0.714 |
| 16-8 | 0.4 | 0.001 | 0.908 | 0.696 |
| 16-8 | 0.2 | 0.001 | 0.900 | 0.688 |
| 32-16 | 0.4 | 0.001 | 0.904 | 0.681 |

**C. Activation:** ReLU **0.767** · sigmoid 0.762 · tanh 0.684.
**D. Optimizer:** Adam **0.767** · SGD 0.679.

**Result:** 5 inputs → 16 → 8 → 1, ReLU, dropout 0.4, Adam with learning rate 0.01. This is the app's model.

![choices](../results/figures/5_experiments/design_checks.png)

---

## 2. NEW: how much is luck? (random seed)

**Same settings, 5 different seeds** (CV on the training students):

| Seed | CV F1 | CV accuracy | CV recall |
|---|---|---|---|
| **42 (the app's)** | **0.767** | 0.925 | 0.812 |
| 0 | 0.718 | 0.915 | 0.738 |
| 1 | 0.731 | 0.923 | 0.688 |
| 2 | 0.721 | 0.917 | 0.713 |
| 3 | 0.755 | 0.929 | 0.725 |
| **Average** | **0.738 ± 0.022** | 0.922 | 0.735 |

The settings were chosen using seed 42, which turned out to be the luckiest. The **honest CV estimate for this design is about 0.74 F1 and 92% accuracy**.

**The final model retrained on all 519 students with 10 seeds and tested on the 130 test students:**

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Test accuracy | 0.915 | 0.915 | 0.938 | 0.923 | 0.915 | 0.931 | 0.931 | 0.938 | 0.923 | 0.900 |
| Test recall | 0.85 | 0.75 | 0.85 | 0.75 | 0.90 | 0.80 | 0.75 | 0.85 | 0.70 | 0.80 |

- **Average test accuracy: 0.923 ± 0.012** (range 0.900–0.938).
- **The app model (seed 42): 0.931**, inside that range.

---

## 3. NEW: each design choice re-tested with the final settings

All rows are CV on the training students; ± is the standard deviation over the 5 folds. The app's choice is in **bold**.

**Dropout**

| Rate | F1 | Accuracy | Recall |
|---|---|---|---|
| 0.0 | 0.685 ± 0.161 | 0.902 | 0.688 |
| 0.2 | 0.715 ± 0.135 | 0.910 | 0.750 |
| **0.4** | **0.767 ± 0.142** | 0.925 | 0.812 |
| 0.6 | 0.741 ± 0.152 | 0.925 | 0.700 |

**Hidden layers**

| Layers | F1 | Accuracy | Recall |
|---|---|---|---|
| 8 | 0.761 ± 0.167 | 0.931 | 0.738 |
| 16 | 0.750 ± 0.165 | 0.927 | 0.725 |
| **16-8** | **0.767 ± 0.142** | 0.925 | 0.812 |
| 32-16 | 0.738 ± 0.160 | 0.919 | 0.738 |
| 64-32 | 0.730 ± 0.160 | 0.915 | 0.738 |
| 16-8-4 | 0.723 ± 0.164 | 0.915 | 0.713 |

**Optimizer** (learning rate 0.01)

| Optimizer | F1 | Accuracy | Recall |
|---|---|---|---|
| **Adam** | **0.767 ± 0.142** | 0.925 | 0.812 |
| RMSprop | 0.719 ± 0.154 | 0.913 | 0.738 |
| SGD + momentum 0.9 | 0.718 ± 0.163 | 0.919 | 0.675 |
| SGD | 0.679 ± 0.160 | 0.915 | 0.588 |

**Activation**

| Activation | F1 | Accuracy | Recall |
|---|---|---|---|
| **ReLU** | **0.767 ± 0.142** | 0.925 | 0.812 |
| sigmoid | 0.762 ± 0.143 | 0.929 | 0.762 |
| tanh | 0.684 ± 0.158 | 0.906 | 0.662 |

**Inputs kept** (final settings)

| Inputs | F1 | Accuracy | Recall |
|---|---|---|---|
| **5** | **0.767 ± 0.142** | 0.925 | 0.812 |
| 10 | 0.753 ± 0.102 | 0.925 | 0.762 |
| 20 | 0.654 ± 0.154 | 0.898 | 0.625 |
| all 45 | 0.667 ± 0.118 | 0.900 | 0.637 |

![NEW experiments](../results/figures/5_experiments/design_checks.png)

**What is supported by evidence** (differences bigger than seed noise):
- **Few inputs beat many:** 5–10 inputs give F1 of about 0.75–0.77; 20 or all give about 0.65–0.67.
- **Adam beats plain SGD:** 0.767 vs 0.679. With the same learning rate and number of epochs, SGD takes the same size of step for every weight and learns more slowly. Its recall (0.59) shows it hasn't learned to flag failing students well.
- **ReLU and sigmoid beat tanh** (about 0.76 vs 0.68).
- **Some dropout beats none** (0.69 without).

**What is NOT supported** (within noise; say so honestly):
- ReLU vs sigmoid; Adam vs RMSprop or SGD with momentum.
- 16-8 vs a single hidden layer of 8 or 16; dropout 0.4 vs 0.6.
- 5 vs 10 inputs.

The two-hidden-layer design is kept because the brief asks for a deep network and it is at least as good as the simpler options.

---

## 4. NEW: what if we remove the grades G1 and G2?

| Model (CV on training students) | F1 | Accuracy | Recall | ROC-AUC |
|---|---|---|---|---|
| DNN with the 5 inputs (app) | 0.767 | 0.925 | 0.812 | 0.969 |
| DNN, top 5 non-grade inputs | 0.258 | 0.840 | 0.175 | 0.829 |
| DNN, all non-grade inputs | 0.135 | 0.840 | 0.100 | 0.758 |
| Logistic regression, all non-grade inputs | 0.375 | 0.850 | 0.300 | 0.778 |
| Random forest, all non-grade inputs | 0.206 | 0.854 | 0.125 | 0.828 |
| Always "pass" | 0 | 0.846 | 0 | 0.5 |

**Without the period grades, no model is clearly better than always saying "pass"** on accuracy, and recall collapses. The probabilities still rank students somewhat (ROC-AUC about 0.76–0.83), but at the 0.5 threshold almost nobody is flagged.

**Conclusion:** the model's skill comes from G1 and G2, so it is useful only after the first grading periods.

![no grades](../results/figures/3_features/without_grades.png)

---

## 5. NEW: adding one excluded input to the 5

This uses a fixed list of input columns (no selection step), so the comparison is exact.

| Inputs | CV F1 | Accuracy | Recall |
|---|---|---|---|
| **the 5 inputs** | **0.772 ± 0.140** | 0.933 | 0.775 |
| + address | 0.732 ± 0.148 | 0.919 | 0.738 |
| + absences | 0.744 ± 0.158 | 0.925 | 0.725 |
| + studytime | 0.741 ± 0.154 | 0.921 | 0.750 |
| + sex | 0.735 ± 0.166 | 0.921 | 0.750 |

No added input improves the model.

**Address, tested formally** with likelihood-ratio tests on the training students. The question: does a logistic model fit significantly better with address added?

| Base model | Statistic | Extra parameters | p-value |
|---|---|---|---|
| G2 only | 0.16 | 1 | **0.686** |
| The 5 inputs | 0.35 | 1 | **0.552** |

- **No evidence** that address adds information once grades are known.
- **Raw fail rates:** rural 21.3% vs urban 12.7%. But rural students have lower grades (mean G2 10.8 vs 11.9), and 59% of them attend MS.

---

## 6. Comparison with traditional machine learning

**Cross-validation** (same 5 inputs, same folds; each traditional model with a small grid of its main setting):

| Model | Setting | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **DNN (app settings, seed 42)** | 16-8, dropout 0.4 | 0.925 | 0.755 | **0.812** | **0.767** | 0.861 | 0.969 |
| DNN (average of 5 seeds) | | 0.922 | – | 0.735 | 0.738 | – | 0.968 |
| SVM, RBF kernel (NEW) | C = 1 | 0.931 | 0.802 | 0.750 | 0.766 | **0.863** | 0.965 |
| Decision tree | depth 2 | **0.937** | **0.893** | 0.662 | 0.755 | 0.859 | 0.883 |
| Logistic regression | C = 10 | 0.929 | 0.796 | 0.725 | 0.753 | 0.856 | **0.970** |
| Random forest | 300 trees | 0.929 | 0.802 | 0.725 | 0.751 | 0.855 | 0.963 |
| Rule: AT RISK if G2 < 10 (NEW) | – | 0.896 | 0.624 | 0.887 | 0.730 | 0.833 | 0.960 |
| Always "pass" | – | 0.846 | 0 | 0 | 0 | 0.458 | 0.5 |

**Final test** (130 students, each model scored once). McNemar's exact test asks whether the DNN and the other model make significantly different numbers of mistakes on the same students:

| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | Confusion [[TN, FP], [FN, TP]] | McNemar p vs DNN |
|---|---|---|---|---|---|---|---|---|
| **DNN (saved app model)** | 0.931 | 0.789 | 0.750 | 0.769 | 0.864 | 0.952 | [[106, 4], [5, 15]] | – |
| Decision tree | **0.938** | **0.875** | 0.700 | **0.778** | **0.871** | 0.919 | [[108, 2], [6, 14]] | 1.00 |
| Logistic regression | 0.923 | 0.750 | 0.750 | 0.750 | 0.852 | **0.959** | [[105, 5], [5, 15]] | 1.00 |
| SVM (NEW) | 0.915 | 0.696 | 0.800 | 0.744 | 0.847 | 0.916 | [[103, 7], [4, 16]] | 0.63 |
| Random forest | 0.900 | 0.640 | 0.800 | 0.711 | 0.825 | 0.924 | [[101, 9], [4, 16]] | 0.39 |
| Rule: G2 < 10 | 0.900 | 0.621 | **0.900** | 0.735 | 0.837 | 0.953 | – | 0.34 |
| Always "pass" | 0.846 | 0 | 0 | 0 | 0.458 | 0.5 | [[110, 0], [20, 0]] | – |

**Honest conclusion:**
1. **No model is significantly better than another.** On the test set, McNemar p ≥ 0.34 for every comparison with the DNN. In cross-validation, all trained models have F1 between 0.75 and 0.77, within the noise.
2. **The DNN is not "the best model".** It matches the traditional models. The decision tree is 1 student better on test accuracy, which is not significant (p = 1.0). The SVM ties it in cross-validation. Averaged over seeds, the DNN is slightly below the others.
3. **Why the project still uses the DNN:** the brief requires a deep neural network. It is as accurate as the alternatives, and its probabilities rank students well (test ROC-AUC 0.95, against 0.92 for the decision tree).
4. **Recall trade-off:** the simple rule "G2 < 10" catches the most failing students (18 of 20) but raises 11 false alarms. A school that cares most about not missing anyone could prefer a lower threshold.
5. **Why simple models do so well:** with G2 known, the problem is almost a threshold on one number. That is the setting where complex models have no advantage.

---

## 7. NEW: which inputs does the app model rely on?

**Permutation importance** on the test students: shuffle one input 50 times and measure the average drop in performance.

| Input | Accuracy drop | ROC-AUC drop |
|---|---|---|
| G2 | **0.098** | 0.118 |
| G1 | 0.035 | **0.138** |
| failures | 0.008 | 0.001 |
| school | 0.006 | −0.003 |
| higher | −0.001 | 0.000 |

- **The model relies almost entirely on G1 and G2.**
- **Failures, school and higher education** were selected because they carry real information on their own (failures: 9% vs 45% fail; school: 7% vs 31%; higher: 12% vs 46%). But once the grades are known, the model barely uses them on these test students.
- The app's "what pushed this result" panel shows the same pattern for most students, although for borderline students (G2 around 9–10) school and higher can tip the decision.

![importance](../results/figures/3_features/permutation_importance.png)

---

## 8. NEW: combining Portuguese and Maths students

- **Setup:** train on the Portuguese training students plus the Maths students, and test on the same 130 Portuguese test students.
- **Leakage removed first:** 71 Maths rows match a Portuguese test student on the 13 personal columns, so they were removed. That leaves 843 training rows.

| Training data | Test accuracy | Precision | Recall | F1 | ROC-AUC | Inputs chosen |
|---|---|---|---|---|---|---|
| Portuguese only (app) | 0.931 | 0.789 | 0.750 | 0.769 | 0.952 | school, higher, failures, G1, G2 |
| Portuguese + Maths | 0.931 | 0.739 | 0.850 | 0.791 | 0.957 | higher, failures, absences, G1, G2 |

**Reading this:**
- **Same accuracy;** recall is 2 students better and precision 2 students worse. That is a single run, within seed noise, so there is **no clear benefit**.
- **A drawback:** the model mixes two different targets (passing Maths vs passing Portuguese).
- **The selected inputs change** (school is replaced by absences), so the model would describe a different population.

---

## 9. NEW: the same model on the Maths file (why Portuguese)

Same code and settings, each file with its own 80/20 split and 5-fold CV (`python -m src.experiments subjects` → `results/subject_comparison.json`).

| | Portuguese | Maths |
|---|---|---|
| DNN CV accuracy (seeds 42 / 0 / 1) | **0.925 / 0.915 / 0.923** | 0.902 / 0.889 / 0.896 |
| Rule "G2 < 10", CV accuracy | 0.896 | **0.924** |
| Logistic regression, CV accuracy | 0.929 | 0.908 |
| DNN CV F1 (seeds 42 / 0 / 1) | 0.767 / 0.718 / 0.731 | 0.859 / 0.839 / 0.834 |
| Rule, CV F1 | 0.730 | **0.892** |
| Test accuracy: DNN / rule / logistic regression | **0.931** / 0.900 / 0.923 | 0.899 / 0.899 / 0.911 |
| Inputs selected | school, higher, failures, G1, G2 | age, failures, absences, G1, G2 |

**What it shows:**
- **On Maths, a one-line rule beats every model we tried.** In cross-validation the rule beats both the network and logistic regression.
- **On Portuguese, the network is more accurate than the rule** (and ties on F1).
- **F1 can't be compared across the files,** because 33% fail in Maths vs 15% in Portuguese.

Full reasoning: `WHY_PORTUGUESE.md`.

## 10. The local (93.1%) vs Kaggle (92.3%) difference

See notebook section 7 ("Training it live") and `results/reproducibility_predictions_local.csv`.

**Facts:**
1. **The app model is a fixed file.** The model in the app (`models/dnn.keras` + `models/preprocessor.joblib`) scores **121/130 = 93.1%** on the test students. `tests/test_project.py` checks this, and it is the same on any computer that loads the file.
2. **Kaggle's 92.3% is a different model.** The earlier Kaggle notebook did not load that file. It **retrained** a new network inside the notebook.
3. **Same test students.** The split is deterministic. The test-set fingerprint is `49d3d9447142` locally, and the Kaggle data copy is checked to be identical to the UCI file.
4. **Local retraining is exactly reproducible.** Retraining on the original laptop (Python 3.12.2, torch 2.15.0, keras 3.15.1, scikit-learn 1.9.1) reproduces the app model exactly: same epochs (56, best 36), 0 of 130 predictions different.
5. **Kaggle has different versions.** The earlier Kaggle run trained for 46 epochs (best 26) instead of 56 (best 36). That shows the training path was different. The seed fixes the random numbers only within the same library versions.
6. **The gap is ordinary seed-level variation.** Retraining with 10 different seeds on the laptop gives 90.0%–93.8%, average 92.3%. A one-student difference (0.8%) is exactly this kind of variation.

**Row-by-row comparison** (Kaggle run of the notebook vs this laptop; files `results/reproducibility_predictions_kaggle.csv`, `..._local.csv`, `results/reproducibility_differences.csv`):

| | This laptop | Kaggle |
|---|---|---|
| Versions | Python 3.12.2, numpy 2.5.5, scikit-learn 1.9.1, torch 2.15.0, keras 3.15.1 | Python 3.13.18, numpy 2.1.3, scikit-learn 1.6.1, torch 2.11.0, keras 3.13.2 |
| Test-set fingerprint (which 130 students) | 49d3d9447142 | **49d3d9447142 (same)** |
| **Saved app model** (loaded from its weights) | **121/130 = 93.1%** | **121/130 = 93.1%**; probabilities identical (max difference 0.0) |
| Model **retrained** inside the notebook | 121/130 = 93.1%; 56 epochs, best 36; identical to the app model | 120/130 = 92.3%; 46 epochs, best 26 |

**The 7 students where the two retrained models disagree** (1 = at risk):

| Student (row) | G1 | G2 | failures | school | higher | Actual | Laptop p | Kaggle p | Laptop | Kaggle |
|---|---|---|---|---|---|---|---|---|---|---|
| 173 | 9 | 8 | 2 | GP | yes | 0 | 0.547 | 0.498 | 1 ✗ | 0 ✓ |
| 493 | 9 | 9 | 0 | MS | yes | 0 | 0.483 | 0.501 | 0 ✓ | 1 ✗ |
| 368 | 8 | 9 | 0 | GP | yes | 0 | 0.389 | 0.511 | 0 ✓ | 1 ✗ |
| 528 | 9 | 9 | 0 | MS | yes | 1 | 0.483 | 0.501 | 0 ✗ | 1 ✓ |
| 257 | 10 | 8 | 0 | GP | yes | 1 | 0.401 | 0.504 | 0 ✗ | 1 ✓ |
| 552 | 9 | 9 | 2 | MS | no | 0 | 0.455 | 0.505 | 0 ✓ | 1 ✗ |
| 176 | 8 | 9 | 0 | GP | yes | 0 | 0.389 | 0.511 | 0 ✓ | 1 ✗ |

**What this shows:**
- **Only borderline students change.** All 7 have mid-year grades of 8–10. Their probabilities are near 0.5 (on Kaggle, within 0.012 of the cut-off). Over all 130 students the probabilities differ by only 0.023 on average.
- **The net effect is one student.** Kaggle's retrained model is right on 3 of these and wrong on 4: 120 vs 121. It catches 17 of 20 at-risk students (recall 0.85) instead of 15, but raises more false alarms.

**Conclusion:**
- The difference is caused by **different library versions** (PyTorch 2.11 vs 2.15, Keras 3.13 vs 3.15), which make the random starting weights and batch order different even with the same seed.
- It is **not** a different split: the fingerprint is the same.
- It is **not** different data: the Kaggle copy is checked identical to the UCI file.
- It is **not** different preprocessing: deterministic, and the test confirms it.
- It is **not** a different threshold: 0.5 in both.
- A one-student difference is well inside the 90.0%–93.8% range seen when retraining with 10 seeds on the same laptop, so it is **scientifically acceptable**.
- **The model that powers the app is the 93.1% model on every computer.**

**One more cross-version finding:** Keras 3.13 (Kaggle) **cannot open** `models/dnn.keras` saved by Keras 3.15. The newer file format stores extra settings for the He initialiser that the older version doesn't recognise. `train.py` therefore also saves `models/dnn_weights.npz` (plain NumPy arrays), and the notebook rebuilds the identical network and loads those weights. `tests/test_project.py` checks that it gives identical predictions.

---

## 11. NEW: the professor's checklist (Leaky ReLU, class weights, regression)

Run with `python -m src.experiments checklist` (about 4 minutes) → `results/checklist_experiments.json`. Same 519 training students, same 5 folds, same settings (5 inputs, 16-8, dropout 0.4, Adam 0.01). The app model is unchanged.

### 11.1 Leaky ReLU and class weights (5-fold CV, the same 5 seeds each)

| Variant | Mean CV F1 | F1 range over seeds | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| ReLU (app settings) | **0.738** | 0.718–0.767 | 0.764 | 0.735 | 0.922 |
| Leaky ReLU (negative slope 0.2) | 0.734 | 0.716–0.744 | 0.785 | 0.708 | 0.923 |
| ReLU + class weights (pass 0.59, at risk 3.24) | 0.729 | 0.708–0.741 | 0.759 | 0.720 | 0.919 |

- **Leaky ReLU: tie.** It prevents dead neurons, but the app model has only 1 dead neuron of 8 in layer 2.
- **Class weights: tie, and recall did not rise.** Weights = n ÷ (2 × class size), so both classes count equally in the loss. A likely reason (not tested separately): the at-risk students the model misses are mostly dropouts or borderline cases.
- **Test set, for information** (one run, seed 42): Leaky ReLU 0.923 accuracy, F1 0.750; ReLU + class weights 0.931 accuracy, F1 0.769 (the same as the app model).

![Leaky ReLU and class weights](../results/figures/5_experiments/leaky_relu_and_class_weights.png)

### 11.2 Regression: predicting the final grade G3

Same network, but a **linear output** and **MSE loss**; same 5 inputs. MAE = average error in marks; R² = share of grade variation explained (1 = perfect, 0 = no better than the average).

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test R² | Test as pass/fail: accuracy / precision / recall |
|---|---|---|---|---|---|---|
| DNN regression (5 seeds) | 0.93–1.22 (mean 1.10) | 1.42–1.71 | 0.70–0.79 (mean 0.74) | 1.21 | 0.76 | 0.838 / 0.487 / 0.95 |
| **Linear regression** | **0.80** | **1.21** | **0.85** | 0.81 | 0.84 | 0.869 / 0.545 / 0.90 |
| Rule: G3 = G2 | 0.77 | 1.28 | 0.83 | 0.75 | 0.84 | 0.800 / 0.432 / 0.95 |
| Always the average grade | 2.36 | 3.14 | 0.00 | 2.60 | 0.00 | 0.846 / 0 / 0 |

- **The DNN regression works** (test: off by 1.21 marks on average, R² 0.76) **but linear regression is better.** G3 is nearly a straight-line function of G2 (correlation 0.92), which is what linear regression models; the network's settings were tuned for classification.
- **As a warning system** (AT RISK if the predicted mark < 10), regression catches 19 of 20 at-risk test students but raises many false alarms (precision 0.49). The classification model (accuracy 0.931, precision 0.789) is the better tool for the app.

![Regression](../results/figures/6_evaluation/regression.png)
