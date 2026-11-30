# The notebook, section by section (viva study guide)

> **Context prompt for Claude** (paste together with this PDF and 09_Notebook_with_Outputs.pdf):
> "This explains every section of my DNN project notebook: each code cell, each figure and each number. Teach it to me one section at a time in simple English. After each section, ask me 3 cross-questions the way a strict professor would ('what is this?', 'why?', 'why not X?') and correct my answers. Use only the numbers in these files."

The notebook is `student_performance_dnn.ipynb` (same file on GitHub and Kaggle). It has 13 sections, runs in about 30 seconds, and shows 24 figures, each once.

**Where things come from:**

| What | Source | How long to recompute |
|---|---|---|
| Data checks, preprocessing, the app model's test scores, one training run | Computed live in the notebook | seconds |
| The original experiments (inputs, grid, activation, optimizer) | `results/results.json` from `python -m src.train` | about 25 min |
| The extra checks (seeds, dropout, layers, models, McNemar, importance) | `results/experiments_extra.json` from `python -m src.experiments` | about 10 min |
| Portuguese vs Maths model test | `results/subject_comparison.json` from `python -m src.experiments subjects` | about 3 min |
| The professor's checklist: Leaky ReLU, class weights, regression | `results/checklist_experiments.json` from `python -m src.experiments checklist` | about 4 min |
| Every figure | drawn by `src/figures.py` from the files above and the saved app model | about 1 min |

**Safety net:** the first cell calls `F.check_numbers(d)`. It stops the notebook if the saved app model no longer gives 121 of 130 correct and the saved confusion matrix. So no figure can show a stale or invented number.

---

## Section 1. Introduction

**Markdown.** A summary table (data, task, model, result), the contents, the problem, what we predict (`at_risk = 1` if G3 < 10), the six objectives from the brief, and how the notebook works (live vs saved).

**Setup cell, line by line:**
1. `os.environ.setdefault("KERAS_BACKEND", "torch")`: Keras 3 runs on PyTorch. It must be set **before** `import keras`.
2. `glob("/kaggle/input/**/student-por.csv")`: on Kaggle, use the attached UCI dataset.
3. `git clone ...`: on Kaggle, the project code (`src/`) is downloaded from GitHub so the notebook uses exactly the same code as the app.
4. Imports: our own modules `src.data`, `src.eda`, `src.model`, `src.experiments`, `src.reasons`, and `src.figures as F`.
5. Prints the library versions (needed to explain any difference between computers).
6. `d = F.load()`: loads the data, makes the same 80/20 split, loads the five saved result files and the saved app model, and predicts the 130 test students once.
7. `F.check_numbers(d)`: the safety net above.

**Professor might ask:**
- *Why PyTorch backend, not TensorFlow?* Keras 3 supports both; PyTorch installs cleanly on the laptop's Python 3.12. The model code is pure Keras, so the backend doesn't change the method.
- *Why load saved results instead of rerunning?* The full experiments take about 35 minutes. Every saved number can be regenerated with the command shown.

---

## Section 2. Dataset selection: Portuguese vs Mathematics

**Code cell 1.** `compare_subjects(df, maths)` computes for both files: students, fails, fail rate, G3 = 0 count, students at MS, test size; and the overlap (students matched on 13 personal columns, the dataset authors' own method).

**Figure `dataset_comparison`** (4 panels):

| | Portuguese | Maths |
|---|---|---|
| Students | **649** | 395 |
| Fail rate | 15.4% | 32.9% |
| Final grade 0 | **15** | 38 |
| Students at MS | **226** | 46 |

**Overlap printout:** 382 students in both files; their two final grades correlate only 0.48; 104 fail Maths but pass Portuguese.

**Figure `rule_vs_model_by_subject`.** Same pipeline on each file, 5-fold CV accuracy:
- Maths: rule "G2 < 10" **0.924** beats the DNN (0.889–0.902 over 3 seeds).
- Portuguese: DNN **0.915–0.925** beats the rule (0.896). Logistic regression 0.929.

**Say:** "Portuguese is bigger, has a bigger test set and fewer unexplained zero grades. I tested the same model on Maths: a one-line rule beats the network there, so a DNN adds nothing. On Portuguese it does."

**Don't claim:** "Maths gave worse results." (Maths F1 is actually higher because a third of students fail; F1 can't be compared across files with different fail rates.)

---

## Section 3. Exploratory data analysis

**3.1 Overview cell.** A table of the 32 inputs (meaning, group, type, number of values), shown as counts per group: Academic 12, Demographic 10, Social 6, Behavioural 4.

**3.2 Figure `target_distribution`.**
- Left: students per final grade; orange = at risk (G3 < 10). 15 students have G3 = 0, all with 0 absences (likely dropouts).
- Right: **549 PASS (84.6%) vs 100 AT RISK (15.4%)**.
- **Why it matters:** always saying "pass" is already 84.6% accurate. So accuracy alone is misleading, and settings are chosen by **F1**.

**3.3 Figure `g2_vs_g3`.** Every student's G2 vs G3, coloured by outcome. Correlation **0.92**. The dashed lines are the pass mark: nearly everyone left of G2 = 10 fails. The dots at G3 = 0 are dropouts with normal-looking G2.

**3.4 Figure `risk_by_category`.** Fail rate per group, green = inputs the model uses:
- failures 0 → 9%, 1 → 46%; no higher-education plans 48% vs 12%; school MS 30% vs GP 8%.
- address (rural 22% vs urban 12%, all students), internet, sex: grey, not used (section 5 explains why).

**3.5 Figure `correlation_heatmap` + VIF printout.** Training students only.
- G1–G2 0.86; G1/G2–G3 0.83/0.92; failures–grades about −0.40; Medu–Fedu 0.64; Dalc–Walc 0.61.
- VIF: G1 4.05, G2 4.03, all others below 2. **No VIF above 5.**

**Professor might ask:**
- *G1 and G2 are correlated; isn't that multicollinearity?* Yes (VIF about 4, below the usual 5 threshold). It matters for interpreting individual weights, not for prediction accuracy. Both add information: shuffling G1 alone still lowers test accuracy by 0.035 (section 10.4).
- *Why compute correlations on training students only?* So nothing about the test students influences any decision.

---

## Section 4. Data preprocessing

**4.1 `audit(df)` printout.** Shape (649, 34 incl. `at_risk`), **0 missing values, 0 duplicates**, 15.4% at risk, 15 students with G3 = 0 all with 0 absences, G1/G2 correlation with G3 0.826/0.919, rule "G2 ≥ 10 → pass" 89.7% accurate, absences skew 2.02 (max 32).

**Figure `outliers_absences`.**
- Left: absences histogram with the box-plot fence Q3 + 1.5 × IQR = **15**; **21 students** above it.
- Right: they fail more often (**24% vs 15%**).
- **Decision: keep them.** They are real students, not data errors, and they carry signal. Standardisation handles the scale.

**4.2 Split cell.** 519 training (80 at risk) / 130 test (20 at risk), stratified, seed 42, fingerprint `49d3d9447142` (proves the same 130 test students everywhere).

**4.3 Encoding and scaling cell.**
- `make_preprocessor(k)` = a scikit-learn `Pipeline`: `ColumnTransformer` (OneHotEncoder with `drop="if_binary"` on 17 text columns + StandardScaler on 15 number columns) → `SelectKBest(mutual information, k=5)`.
- `.fit(train, ...)`: learned from training students **only** (no leakage).
- Prints "32 inputs → 45 columns → 5 kept".
- Shows one test student before and after: e.g. G1 = 11 becomes −0.166 (just below the training average of 11.45, in standard-deviation units), and 0 past failures becomes −0.384.

**Professor might ask:**
- *Why one-hot and not label encoding?* Label encoding (GP = 0, MS = 1, or Mjob 0–4) would invent an order between categories. One-hot doesn't.
- *Why standardise?* Gradient descent works best when inputs have similar scales; otherwise the big-number columns dominate the first updates.
- *Why split before preprocessing?* If the scaler saw the test students, their averages would leak into training.

---

## Section 5. Feature selection

**Figure `feature_scores`.** Top 15 of the 45 columns by mutual information (training students). Kept (green): **G2 0.274, G1 0.252, failures 0.071, school_MS 0.044, higher_yes 0.035**. Next best: absences (just below).

**Figure `feature_count`.** CV F1 for keeping 5 / 10 / 20 / all 45 columns:

| Kept | Starting settings | Final settings |
|---|---|---|
| **5** | **0.711** | **0.767** |
| 10 | 0.700 | 0.753 |
| 20 | 0.656 | 0.654 |
| all 45 | 0.643 | 0.667 |

**5.1 Table of the 5 features** with meaning, score and the plain-English reason (from `src/reasons.py`, the same text as the app tooltips).

**5.2 Figure `without_grades`.** Without G1 and G2: DNN top 5 non-grade inputs F1 0.258, all non-grade 0.135, logistic regression 0.375, random forest 0.206 (vs 0.767 with the 5 inputs). Accuracy about 0.84 = no better than always "pass".

**5.3 Figure `address_check`.** Rural 21% vs urban 13% fail overall (training students); inside each G2 band the rates are almost equal (e.g. G2 ≤ 8: 92% vs 91%). Likelihood-ratio test p = 0.69 (next to G2) and 0.55 (next to the 5 inputs). Adding address to the network lowered CV F1 0.772 → 0.732.

**Say:** "Mutual information ranked the columns; cross-validation showed 5 is best. I checked the excluded ones: address only looks useful because rural students have lower grades. Once G2 is known it adds nothing."

**Professor might ask:**
- *Why mutual information, not correlation?* It catches any relationship, not only straight-line ones, and works for categories.
- *Why not PCA?* PCA makes mixed components that can't be explained to a teacher, and it ignores the target.
- *Why not let the network use all 45?* We tried: F1 drops to about 0.65. With 519 students, extra columns add noise.

---

## Section 6. Model architecture

**Figure `architecture`.** The network drawn neuron by neuron: 5 inputs (blue) → 16 ReLU → 8 ReLU → 1 sigmoid (orange). Parameter counts under each layer: 96, 136, 9 = **241**.

**Table.** Each layer's formula: a¹ = ReLU(W¹x + b¹), a² = ReLU(W²a¹ + b²), p = sigmoid(W³a² + b³). Dropout layers have 0 parameters.

**Code cell.** `build_model(...)` with the saved settings, then `net.summary()`: Total params 241, trainable 241.

**Professor might ask:**
- *Count the parameters.* 5×16 + 16 = 96; 16×8 + 8 = 136; 8×1 + 1 = 9; total 241.
- *Why sigmoid at the output, not softmax?* One output for a yes/no question; sigmoid gives P(at risk). Softmax with 2 outputs is equivalent but has more parameters.
- *Why so small?* 519 students. Bigger networks (32-16, 64-32) scored lower in section 8.

---

## Section 7. Training and optimisation

**Table of settings.** Binary cross-entropy, Adam, learning rate 0.01, batch 32, validation split 15% (last 78 of 519), up to 300 epochs (441 students per epoch = 14 updates), early stopping patience 20 with best weights restored.

**How the best configuration was chosen** (4 steps): 5-fold stratified CV on training students → metric F1 → inputs → grid → activation → optimizer → retrain on all 519 with early stopping → saved weights = app model.

**Grid table + figure `grid_search`.** 8 combinations; winner **16-8, dropout 0.4, lr 0.01 (F1 0.767)**; runner-up 32-16, dropout 0.4, lr 0.01 (0.738). Every lr 0.01 setting beat its lr 0.001 twin.

**"Training it live" cell.** Trains a new network with the same code, settings and seed, then compares with the saved app model:
- Laptop output: **56 epochs, best epoch 36, test accuracy 0.931, same prediction for 130 of 130 students.**
- On Kaggle (different library versions) the same cell gives a slightly different model (92.3%): normal seed variation. The app always uses the saved model.
- Saves `results/reproducibility_predictions.csv` for row-by-row comparison between computers.

**Professor might ask:**
- *What is early stopping restoring?* The weights from the epoch with the lowest validation loss (epoch 36), not the last epoch (56).
- *Why F1 for choosing, not accuracy?* Accuracy is inflated by the 85% who pass; F1 only rises if we actually find the failing students.
- *Isn't choosing by CV and then reporting CV optimistic?* Yes, slightly. That's why the test set was kept apart and used once.

---

## Section 8. Experiments

**Tables.** Mean CV accuracy, CV F1 and the F1 spread over folds for activation, optimizer, hidden layers and dropout.

**Figure `design_checks`** (green = app's choice; grey band = seed-to-seed range 0.718–0.767):

| Choice | Results (CV F1) | Verdict |
|---|---|---|
| Activation | ReLU 0.767, sigmoid 0.762, tanh 0.684 | ReLU = sigmoid (tie); tanh worse |
| Optimizer | Adam 0.767, RMSprop 0.719, SGD+momentum 0.718, SGD 0.679 | Adam clearly beats plain SGD |
| Dropout | 0.4: 0.767, 0.6: 0.741, 0.2: 0.715, 0: 0.685 | no dropout clearly worse |
| Hidden layers | 16-8 0.767, 8 0.761, 16 0.750, 32-16 0.738, 64-32 0.730, 16-8-4 0.723 | all within noise; bigger never better |

**Say:** "I re-tested every choice. Some alternatives are clearly worse (tanh, plain SGD, no dropout, many inputs). Others are a tie, and I say so."

**8.1 Leaky ReLU and class weights** (the same 5 seeds each; figure `leaky_relu_and_class_weights`):

| Variant | Mean CV F1 | Precision | Recall |
|---|---|---|---|
| ReLU (app) | 0.738 | 0.764 | 0.735 |
| Leaky ReLU (slope 0.2 for negatives) | 0.734 | 0.785 | 0.708 |
| ReLU + class weights (at risk 3.24, pass 0.59) | 0.729 | 0.759 | 0.720 |

- Both are **ties**. Leaky ReLU fixes dead neurons, but there was only 1. Class weights did not raise recall.
- The design-checks figure now also shows Leaky ReLU in the activation panel (0.744 with seed 42).

**Don't claim:** "ReLU is the best activation", "two layers are necessary", or "class weights improved recall".

---

## Section 9. Evaluation on the 130 test students

**Metrics table** (computed live with formulas):

| Metric | Value | Formula |
|---|---|---|
| Accuracy | **0.931** | (15 + 106) / 130 |
| Precision | **0.789** | 15 / 19 |
| Recall | **0.750** | 15 / 20 |
| F1 | **0.769** | 2·P·R / (P + R) |
| Macro-F1 | **0.864** | average F1 of PASS and AT RISK |
| ROC-AUC | **0.952** | area under the ROC curve |

**Figure `confusion_matrix`.** 106 correct PASS, 4 false alarms, 5 missed, 15 caught.
- The 4 false alarms all ended with G3 = 10 or 11 (just passed).
- The 5 misses: 3 borderline (p 0.40–0.48), one whose G2 of 12 fell to G3 = 9, one with G3 = 1 (likely dropout).

**Figure `metrics`.** The six metrics as bars, with the always-pass accuracy (0.846) as a dashed line: the model adds 8.5 points of accuracy and, unlike the baseline, finds 15 of 20 failing students.

**Example predictions table.** 3 at-risk and 3 passing test students with their inputs, chance of failing, prediction and actual outcome (the same calculation the app does).

**Professor might ask:**
- *Which mistake is worse here?* A miss (a failing student gets no help). A false alarm costs a teacher's conversation.
- *Could you catch more?* Lowering the threshold below 0.5 raises recall and lowers precision; we kept the standard 0.5 and did not tune it on the test set.

---

## Section 10. Visualisations

**10.1 Figure `learning_curve`** (from `results/training_history.json`, the app model's real training run):
- Validation loss falls fast and is lowest at **epoch 36**; training stopped at **56** (20 epochs without improvement).
- **Training loss above validation loss** because dropout is active only during training. Normal.

**10.2 Figure `roc_curves`.** For each threshold: at-risk caught (up) vs passing students flagged (right).
- AUCs: DNN **0.952**, rule G2 < 10 0.953, logistic regression 0.959, random forest 0.924, decision tree 0.919, SVM 0.916.
- All models rank students almost equally well. The DNN ≈ the G2 rule: G2 carries most of the information.
- The traditional models' test probabilities were made once by refitting them exactly as in `src/experiments.py`, checked against their saved test accuracy and ROC-AUC, and saved to `results/test_probabilities.csv`. (Kaggle's newer scikit-learn builds a slightly different random forest, so the notebook reads the saved file instead of refitting.)

**10.3 Figure `probability_distribution`.** The app model's predicted chance of failing for all 130 test students (green = passed, orange = failed).
- 95 students get below 0.05 (93 pass, 2 at risk), so the axis is cut at 25 to show the rest.
- **7 of the 9 mistakes have a probability near 0.5.** That is why the app labels 0.35–0.65 "uncertain".
- 2 misses were confident (the G3 = 1 dropout and the 12 → 9 student).

**10.4 Figure `permutation_importance`.** Shuffle one input 50 times on the test students:
- accuracy drop: **G2 0.098, G1 0.035**, failures 0.008, school 0.006, higher −0.001;
- ROC-AUC drop: G1 0.138, G2 0.118, others about 0.
- The trained model relies on the period grades, matching section 5.

---

## Section 11. Comparison with traditional machine learning

**Figure `model_comparison`.** Left: CV F1 (mean ± spread over 5 folds) with the DNN's seed range shaded. Right: test accuracy (●) and F1 (■).

| Model | CV F1 | Test accuracy | Test F1 |
|---|---|---|---|
| **DNN (app)** | **0.767** | **0.931** | **0.769** |
| SVM (RBF) | 0.766 | 0.915 | 0.744 |
| Decision tree | 0.755 | 0.938 | 0.778 |
| Logistic regression | 0.753 | 0.923 | 0.750 |
| Random forest | 0.751 | 0.900 | 0.711 |
| Rule G2 < 10 | 0.730 | 0.900 | 0.735 |
| Always "pass" | 0.000 | 0.846 | 0.000 |

**Table cell** adds test recall, ROC-AUC and the **McNemar p-value vs the DNN: all ≥ 0.34**.

**Say:** "The DNN is statistically tied with the traditional models. McNemar's test compares the mistakes two models make on the same students; every p is above 0.34, far from 0.05. I use the DNN because the project is about deep networks and it performs as well as the alternatives."

**Don't claim:** "The DNN is the best model." (The decision tree has a higher test accuracy, 0.938, and none of the differences is significant.)

**11.2 Regression version.** Same network, but a **linear output** and **MSE loss**, predicting the mark G3. Two tables (CV and test) and figure `regression`:
- Left: predicted vs actual G3 for the test students. Points near the dotted diagonal are good predictions; the far-left points are G3 = 0/1 dropouts.
- Right: CV MAE: always the average 2.36, rule G3 = G2 0.77, **linear regression 0.80 (R² 0.85)**, DNN regression 1.10 (R² 0.74, mean of 5 seeds).
- Test: DNN regression MAE **1.21 marks**, R² **0.76**. Read as pass/fail it catches 19 of 20 at-risk students but with precision 0.49.

**Say:** "I built a regression version too. It predicts the mark within about 1.2 marks, but linear regression is more accurate because G3 is almost a straight line of G2. For the warning system the classifier is better."

**Don't claim:** "The regression DNN beats linear regression." 

---

## Section 12. Findings and limitations

**Figure `seed_variation`.**
- Left: same settings, 5 seeds, CV F1 0.767 / 0.718 / 0.731 / 0.721 / 0.755, average **0.738**. Seed 42 (the app's) was the luckiest.
- Right: the final network retrained with 10 seeds: test accuracy **0.900–0.938**, average **0.923**. The app model (0.931) is a typical, slightly lucky run.
- **Lesson:** differences under about 0.03 F1 are noise.

**Key findings:** grades carry almost everything; the DNN works but ties with simpler models; small and simple was right; imbalance is why F1 is used.

**Limitations table:** depends on period grades (mid-year warning only), small data (20 at-risk test students: each = 5 points of recall), imbalance (1 in 4 missed), unpredictable dropouts, seed sensitivity (90.0–93.8%), school as a sensitive proxy.

---

## Section 13. Conclusion

A one-table summary of the whole project (data, target, preprocessing, inputs, model, training, test result, comparison, deployment) and three takeaways:
1. A small DNN predicts at-risk students well once mid-year grades exist.
2. Careful evaluation matters more than model size: the honest result is a tie, and the seed alone moves scores by about 3 points.
3. The model supports teachers; it does not replace their judgement.

---

## The 24 figures at a glance

| Folder | Figure | One-line message |
|---|---|---|
| 1_dataset | dataset_comparison | Portuguese is bigger, cleaner, better balanced across schools |
| 1_dataset | rule_vs_model_by_subject | On Maths a one-line rule wins; on Portuguese the DNN wins |
| 2_eda | target_distribution | 15.4% fail; always "pass" = 84.6% accuracy |
| 2_eda | g2_vs_g3 | G2 almost decides G3 (r = 0.92) |
| 2_eda | risk_by_category | Failures, higher-ed plans and school show big gaps |
| 2_eda | correlation_heatmap | G1–G2 0.86; no VIF above 5 |
| 2_eda | outliers_absences | 21 high-absence students kept: real, and they fail more |
| 3_features | feature_scores | G2, G1, failures, school_MS, higher_yes score highest |
| 3_features | feature_count | 5 inputs beat 10, 20, 45 |
| 3_features | without_grades | Without G1/G2 nothing works |
| 3_features | address_check | Address gap vanishes at equal G2 (p = 0.69) |
| 3_features | permutation_importance | The model relies on G2, then G1 |
| 4_model | architecture | 5 → 16 → 8 → 1, 241 parameters |
| 4_model | learning_curve | Best epoch 36 of 56; dropout keeps training loss higher |
| 5_experiments | grid_search | 16-8 / dropout 0.4 / lr 0.01 wins (0.767) |
| 5_experiments | design_checks | tanh, plain SGD, no dropout worse; the rest ties |
| 5_experiments | leaky_relu_and_class_weights | Leaky ReLU and class weights tie with ReLU |
| 5_experiments | seed_variation | Seed alone: CV 0.718–0.767, test 0.900–0.938 |
| 6_evaluation | confusion_matrix | 121 / 130 correct, 15 / 20 caught |
| 6_evaluation | metrics | All six metrics vs the 0.846 baseline |
| 6_evaluation | probability_distribution | Most mistakes sit near 0.5 |
| 6_evaluation | roc_curves | All models AUC 0.92–0.96 |
| 6_evaluation | model_comparison | Statistical tie (McNemar p ≥ 0.34) |
| 6_evaluation | regression | Predicts G3 within 1.2 marks; linear regression better |

All figures: `python -m src.figures` (about 1 minute; trains nothing new). The Streamlit app shows the same files.
