# Project defence report

**Student Academic Performance Prediction using a Deep Neural Network**
Kavin Thakur · 24CAI0306 Deep Neural Networks · B.E. CSE-AIML, Semester 5
GitHub: github.com/auraCodesKM/student-performance-dnn · Kaggle: kaggle.com/code/kavinthakurkm/student-performance-dnn

**Labels used throughout:**
- **(verified):** checked by code in this repository.
- **(NEW):** comes from the added experiments in `src/experiments.py`.
- **(suggestion):** not tested.

---

## 1. Executive summary

- **Goal:** predict whether a Portuguese secondary-school student will fail the year (final grade G3 < 10), so teachers can help early.
- **Data:** UCI Student Performance, Portuguese course: 649 students, 32 inputs.
- **Model:** a Keras network, 5 inputs → 16 → 8 → 1 (241 parameters). Inputs: G2, G1, past failures, school, wants higher education.
- **The app's model on the 130 held-out students (verified):**
  - **93.1% accuracy** (121/130);
  - precision 78.9%, **recall 75%** (15 of 20 caught), F1 0.769, ROC-AUC 0.952.
- **Honest findings (NEW):**
  1. **Tie with traditional ML.** The network is statistically tied with logistic regression, a decision tree, random forest and an SVM: cross-validation F1 0.75–0.77 for all, and McNemar p ≥ 0.34 on test.
  2. **Grades are essential.** Without G1 and G2, no model beats always saying "pass".
  3. **Luck matters.** Retraining with other random seeds gives 90.0–93.8% test accuracy (average 92.3%), and the chosen seed was the luckiest of 5 in cross-validation.
  4. **Kaggle explained.** Kaggle's 92.3% is a model *retrained* with older library versions. It differs on 7 borderline students. The app's saved model scores 93.1% on Kaggle too.
- **Conclusion:** a correct, leakage-free and reproducible neural network that matches the traditional models on this task. It is a mid-year warning tool and should be used only to start a conversation with a student.

## 2. Exact project architecture

| File | Role |
|---|---|
| `src/data.py` | Load data, target, split, preprocessing (one-hot + scaling + top-k mutual information) |
| `src/model.py` | Keras network (`build_model`) and training with early stopping (`train_model`) |
| `src/train.py` | Original experiments (inputs, grid search, activation, optimizer), final training, comparison, saving |
| `src/experiments.py` | NEW checks of every decision |
| `src/eda.py` | Data checks, Portuguese vs Maths, correlations, VIF, graphs |
| `src/reasons.py` | Why each input is or is not used |
| `app.py` | Streamlit app (Predict, Results & graphs, Feature choices, About) |
| `tests/test_project.py` | 18 automated checks |
| `models/` | `preprocessor.joblib`, `dnn.keras`, `dnn_weights.npz` (version-proof copy) |
| `results/` | `results.json`, `experiments_extra.json`, `eda_summary.json`, figures, reproducibility CSVs |

The full pipeline diagram is in `MODEL_ARCHITECTURE.md` section 1.

## 3. Dataset analysis

| | Portuguese (used) | Maths |
|---|---|---|
| Students | 649 | 395 |
| Fail (G3 < 10) | 100 (15.4%) | 130 (32.9%) |
| G3 = 0 (all with 0 absences) | 15 | 38 |
| Missing values / duplicates | 0 / 0 | 0 / 0 |
| Test set at 20% | 130 | 79 |

- **Overlap (verified):** 382 students appear in both files, matched on 13 personal columns.
- **Different targets:** their two final grades correlate only 0.48, and 104 fail Maths but pass Portuguese. So the files measure different things and can't be merged safely.
- **Same model tested on both files (NEW):**
  - **On Maths** the rule "G2 < 10" beats the network in cross-validation (accuracy 0.924 vs 0.889–0.902).
  - **On Portuguese** the network beats the rule (0.915–0.925 vs 0.896).
  - **Why:** in Maths, 93.8% of fails already had G2 < 10.
- **Details:** `DATASET_AND_EDA.md`, `WHY_PORTUGUESE.md`.

## 4. EDA findings

- **Class imbalance:** 15.4% fail, so always saying "pass" is already 84.6% accurate. Models are compared by F1 and recall.
- **Strongest signals:** G2 (correlation with failing −0.59), G1 (−0.56), failures (+0.38).
- **Multicollinearity:** G1–G2 r = 0.86 (VIF about 4); Medu–Fedu 0.65; Dalc–Walc 0.62. Every VIF is below 5.
- **Outliers:** absences up to 32, ages up to 22. They are real values and were kept.
- **Address:** rural 21% vs urban 13% fail, but the rates are almost equal among students with the same G2.
- **School as a proxy:** MS students are more often rural (54% vs 20%), have less-educated mothers, and less often have internet at home. Fail rate 31% vs 7%.

## 5. Feature-selection reasoning

- **Method:** mutual information between each of the 45 encoded columns and pass/fail, calculated inside every fold on training students only. Keep the top k.
- **Choosing k:**

| k | CV F1, original settings | CV F1, final settings (NEW) |
|---|---|---|
| **5** | **0.711** | **0.767** |
| 10 | 0.700 | 0.753 |
| 20 | 0.656 | 0.654 |
| all 45 | 0.643 | 0.667 |

- **Without G1 and G2 (NEW):** CV F1 0.26 with the top 5 non-grade inputs, 0.13 with all of them. Accuracy 84%, the same as always-pass.
- **Adding one excluded input to the 5 (NEW):** base 0.772; + address 0.732; + absences 0.744; + studytime 0.741; + sex 0.735. None helps.
- **Address, likelihood-ratio test (NEW):** p = 0.69 when added to G2 alone, p = 0.55 when added to the 5 inputs. No evidence it adds information.
- **Permutation importance on the test set (NEW):**
  - G2: accuracy drop 0.098, AUC drop 0.118.
  - G1: accuracy drop 0.035, AUC drop 0.138.
  - failures 0.008, school 0.006, higher −0.001 (accuracy drop).
- **Limitations:**
  - Mutual information scores columns one at a time.
  - 5 vs 10 inputs is within noise.
  - In the final model, school and higher matter only for borderline students.

## 6. Preprocessing pipeline

1. **Load and target:** `load_data()` adds `at_risk = (G3 < 10)` (1 = at risk). No cleaning was needed.
2. **Split:** stratified 80/20 with seed 42, giving 519 / 130 (80 / 20 at risk). The test fingerprint is `49d3d9447142`, the same on Kaggle.
3. **Encode and scale (training rows only):** one-hot encode 17 categories and standardise 15 numbers, giving 45 columns.
4. **Select:** the top 5 by mutual information, giving `school_MS`, `higher_yes`, `failures`, `G1`, `G2`.
5. **No leakage (verified):** the scaler's averages equal the training averages; G3 is never an input; no student is in both parts.

## 7. DNN mathematical explanation

```
a¹ = ReLU(W¹x + b¹)    W¹: 16×5,  b¹: 16      →  96 parameters
a² = ReLU(W²a¹ + b²)   W²: 8×16,  b²: 8       → 136 parameters
p  = σ(W³a² + b³)      W³: 1×8,   b³: 1       →   9 parameters      total 241 (verified = Keras summary)
L  = −[y log p + (1−y) log(1−p)]              binary cross-entropy
∂L/∂z³ = p − y;  w ← w − η · (Adam-scaled gradient),  η = 0.01
```

**Worked example** with the real weights (G1 = 9, G2 = 9, one failure, MS, no higher education):
- x = [1, 0, 1.198, −0.901, −0.897]
- 6 of the 16 first-layer neurons and 3 of the 8 second-layer neurons are active
- z³ = 0.355, so **p = 0.588: AT RISK**, matching Keras's 0.5879

**Details:** `MATHEMATICAL_EXPLANATION.md`.

## 8. Training methodology

- **Optimisation:** Adam with learning rate 0.01, binary cross-entropy, batches of 32, at most 300 epochs.
- **Validation:** the last 15% of the training rows. Early stopping with patience 20 restores the best weights. The app model trained 56 epochs; the best was epoch 36.
- **Regularisation:** dropout 0.4 after each hidden layer; He initialisation; seed 42.
- **Settings search:** chosen step by step with 5-fold stratified CV on the training students (in `src/train.py`):
  1. number of inputs;
  2. a grid of 2 layer sizes × 2 dropouts × 2 learning rates;
  3. activation;
  4. optimizer.

## 9. Alternative models and comparison

**Cross-validation F1:**

| Model | CV F1 |
|---|---|
| DNN (seed 42) | 0.767 |
| DNN (5-seed average) | 0.738 |
| SVM | 0.766 |
| Decision tree | 0.755 |
| Logistic regression | 0.753 |
| Random forest | 0.751 |
| G2 rule | 0.730 |
| Always pass | 0 |

**Test set:**

| Model | Accuracy | Recall | F1 | McNemar p vs DNN |
|---|---|---|---|---|
| **DNN (app)** | 0.931 | 0.750 | 0.769 | – |
| Decision tree | 0.938 | 0.700 | 0.778 | 1.00 |
| Logistic regression | 0.923 | 0.750 | 0.750 | 1.00 |
| SVM | 0.915 | 0.800 | 0.744 | 0.63 |
| Random forest | 0.900 | 0.800 | 0.711 | 0.39 |
| G2 rule | 0.900 | 0.900 | 0.735 | 0.34 |
| Always pass | 0.846 | 0 | 0 | – |

**No significant differences.** The DNN is used because the brief requires one, and it performs as well as the alternatives.

## 10. Hyperparameter experiments

Cross-validation F1; the app's choice is in bold.

| Setting | Options → CV F1 | Beyond noise? |
|---|---|---|
| Dropout | 0: 0.685 · 0.2: 0.715 · **0.4: 0.767** · 0.6: 0.741 | Some dropout vs none: yes; 0.4 vs 0.6: no |
| Hidden layers | 8: 0.761 · 16: 0.750 · **16-8: 0.767** · 32-16: 0.738 · 64-32: 0.730 · 16-8-4: 0.723 | No |
| Optimizer | **Adam: 0.767** · RMSprop: 0.719 · SGD + momentum: 0.718 · SGD: 0.679 | Adam vs plain SGD: yes |
| Activation | **ReLU: 0.767** · sigmoid: 0.762 · tanh: 0.684 | ReLU/sigmoid vs tanh: yes |
| Learning rate | **0.01: 0.767** · 0.001: 0.696 (16-8, dropout 0.4) | Yes (one comparison) |
| Seed (same settings) | **42: 0.767** · 0: 0.718 · 1: 0.731 · 2: 0.721 · 3: 0.755 | This is the noise level: ±0.022 |

## 11. Evaluation and interpretation

| Metric | Value | Meaning |
|---|---|---|
| Confusion matrix | [[106, 4], [5, 15]] | 106 passes correct, 4 false alarms, 5 missed, 15 caught |
| Accuracy | 0.931 | |
| Precision | 0.789 | |
| Recall | 0.750 | |
| F1 | 0.769 | |
| Macro-F1 | 0.864 | |
| ROC-AUC | 0.952 | |

- **Who was missed:** 4 borderline students (final grade 8–9, mid-year 8–12) and 1 likely dropout (10, 10, then 1).
- **Overfitting:** no sign of it. CV accuracy 0.925 vs test 0.931, and the validation loss flattens.
- **Small test set:** one student is 0.8% of accuracy.

## 12. Local vs Kaggle reproducibility investigation

| | Laptop | Kaggle |
|---|---|---|
| Versions | Python 3.12.2, scikit-learn 1.9.1, torch 2.15.0, keras 3.15.1 | Python 3.13.18, scikit-learn 1.6.1, torch 2.11.0, keras 3.13.2 |
| Test students | fingerprint 49d3d9447142 | **same** |
| **App's saved model** | **93.1%** | **93.1%**, identical probabilities (max difference 0.0) |
| Model retrained in the notebook | 93.1% (identical to the app model; 56 epochs) | 92.3% (46 epochs, best 26) |

- **Where the retrained models differ:** on 7 students, all borderline (G1/G2 8–10, probabilities 0.39–0.55). Net one student.
- **Cause:** different library versions produce different random starting weights and batch order, even with the same seed.
- **Ruled out:** a different split, different data, different preprocessing, or a different threshold.
- **Acceptable:** the difference is inside the 10-seed range of 90.0–93.8%.
- **Extra finding:** Keras 3.13 cannot open a `.keras` file saved by Keras 3.15, so a weights-only copy (`dnn_weights.npz`) is provided and tested.

Details: `EXPERIMENTS_AND_RESULTS.md` section 10, and the files `results/reproducibility_*.csv`.

## 13. Streamlit application workflow

1. Load `preprocessor.joblib` and `dnn.keras` once (cached).
2. The user fills in 32 inputs in 4 groups. Sliders and dropdowns allow only valid values, and each input has a tooltip with its reason.
3. The answers are put in training column order, then `transform` runs (never `fit`), keeping the 5 columns.
4. The network gives P(at risk). **AT RISK if ≥ 0.5**; within 15 points of 50% the app says "uncertain".
5. "What pushed this result" sets each used input back to a typical value and shows how much the risk changes.
6. **Tabs:**
   - **Results & graphs:** verified metrics, the seed range, the comparison with the honest McNemar note, the choices graph, the learning curve.
   - **Feature choices:** evidence for each input and a lookup box.
   - **About:** data, method and limitations.

## 14. Limitations and ethical considerations

**Limitations:**
- Small, old data from 2 schools.
- 20 at-risk test students.
- The model depends on mid-year grades.
- It is no better than simpler models.
- Results depend on the seed.
- Search was sequential (slightly optimistic winning score).
- The 0.5 threshold is not tuned, and the probabilities are not calibrated.
- Early-stopping validation is not stratified.

**Ethics:**
- School is a proxy for background.
- Sensitive questions are asked in the app.
- The model must only prompt support, never decide.

Full list: `LIMITATIONS.md`.

## 15. All important design decisions and their evidence

See the decision table in `MODEL_ARCHITECTURE.md` section 3. Each row gives: what, why, alternatives, evidence, limitation.

## 16. Viva questions

`VIVA_PREPARATION.md` contains **144 questions** in 11 groups (objective, dataset, EDA, data engineering, fundamentals, architecture, alternatives, evaluation, app, research-level, the professor's checklist). Each has a spoken answer, the deeper explanation, the maths where relevant, evidence from this project, a likely follow-up, and what not to claim.

## 17. 10-minute presentation script

| Time | Say | Show |
|---|---|---|
| 0:00 | "I built an early-warning system that predicts whether a student will fail the year, so teachers can help in time." | App title |
| 0:45 | "The data is UCI Student Performance, Portuguese course: 649 students, 32 inputs in four groups. I chose Portuguese over Maths because it has more students, a bigger test set and fewer unexplained zero grades. I didn't merge the files because 382 students are in both and the two subjects are different targets." | `dataset_comparison.png` |
| 2:00 | "15% fail, so always saying 'pass' is already 85% accurate. That's why I judge models by F1 and recall. There are no missing values. The zero grades look like dropouts, and I kept them." | `target_distribution.png` |
| 3:00 | "I split 80/20 first. Then, learning only from the training students, I one-hot encoded the categories, standardised the numbers, and kept the 5 columns with the highest mutual information. Cross-validation showed 5 inputs beat 20 or all 45." | Notebook sections 4–5 (`feature_scores.png`); feature tab |
| 4:15 | "The network is 5 → 16 → 8 → 1, with ReLU, 40% dropout and a sigmoid output: 241 parameters. It is trained with Adam and binary cross-entropy, with early stopping on a validation set." | `architecture.png` (notebook section 6) |
| 5:30 | "Every setting was chosen by 5-fold cross-validation. Later I re-checked each choice, including different random seeds. Few inputs, Adam over plain SGD, and some dropout are clearly better. Many other differences are within the noise of the random start." | `grid_search.png`, `design_checks.png` |
| 6:45 | **Demo:** "A typical student: PASS. G1 and G2 of 6: AT RISK, 93%. A 9/9 student is borderline: changing higher education and school tips them to AT RISK." | App, Predict tab |
| 8:00 | "On 130 unseen students the app's model is 93.1% accurate and catches 15 of 20 failing students. The traditional models do as well: no significant difference. Retrained elsewhere the score varies between 90 and 94%, which explains Kaggle's 92.3%." | Results tab |
| 9:00 | "Limitations: it relies on mid-year grades, the data is small and old, and school partly reflects background. So it should only start conversations, never make decisions." | About tab |
| 9:40 | "In short: a careful, leakage-free neural network that finds most at-risk students, honestly shown to match simpler models." | – |

## 18. 2-minute project explanation

> "My project predicts whether a secondary-school student will fail the year, so that teachers can step in early.
> I used the UCI Student Performance dataset for the Portuguese course: 649 students with 32 pieces of information about family, school, habits and their first two grades. 'At risk' means a final grade below 10 out of 20, which is 15% of students.
> I split off 20% of the students as a test set and never used them for decisions. On the rest I scored every input by how much it tells us about failing, and kept the top 5: the two period grades, past failures, the school, and whether the student wants higher education.
> The model is a small Keras neural network: 5 inputs, two hidden layers of 16 and 8 ReLU neurons with dropout, and a sigmoid output giving the chance of failing. It is trained with Adam and binary cross-entropy, with early stopping. All settings were chosen by 5-fold cross-validation.
> On the 130 test students it is 93.1% accurate and catches 15 of the 20 failing students. Logistic regression, a decision tree, a random forest and an SVM perform the same, with no statistically significant difference. Without the period grades, no model works. So this is a mid-year warning tool, and the data is too small and too old to apply elsewhere without retraining.
> Everything is in a Streamlit app that shows the prediction, why the model said it, and evidence for every design choice."

## 19. One-page revision sheet

| Topic | Key facts |
|---|---|
| Data | UCI, Portuguese, 649 × 33; 100 fail (15.4%); 15 with G3 = 0; Maths 395 (130 fail, 38 zeros); overlap 382; same student's two grades correlate 0.48 |
| Why Portuguese | 649 vs 395 students; test 130 vs 79; zero grades 15 vs 38; MS students 226 vs 46; same model on Maths loses to the rule 'G2 < 10' (CV accuracy 0.924 vs about 0.90), while on Portuguese it beats it (about 0.92 vs 0.90) |
| Target | at_risk = 1 if G3 < 10, else 0 |
| Split | 519 train (80 at risk) / 130 test (20); stratified; seed 42; fingerprint 49d3d9447142 |
| Preprocessing | One-hot 17 + standardise 15 → 45 columns → top 5 by mutual information (school_MS, higher_yes, failures, G1, G2); fitted on training rows only |
| Network | 5 → 16 ReLU → Dropout 0.4 → 8 ReLU → Dropout 0.4 → 1 sigmoid; 96 + 136 + 9 = 241 parameters |
| Training | Adam, learning rate 0.01, binary cross-entropy, batch 32, 15% validation, early stopping patience 20; 56 epochs, best 36; He initialisation |
| Choices (CV F1) | 5 inputs 0.711 > 10 0.700 > 20 0.656 > all 0.643 · ReLU 0.767, sigmoid 0.762, tanh 0.684 · Adam 0.767, SGD 0.679 · dropout 0.4 0.767, 0 0.685 |
| Noise | Seeds: CV F1 0.718–0.767 (average 0.738); test accuracy 0.900–0.938 (average 0.923) |
| Test result | 93.1% (121/130), precision 0.789, recall 0.75, F1 0.769, macro-F1 0.864, AUC 0.952; [[106, 4], [5, 15]] |
| Comparison | CV F1: SVM 0.766, tree 0.755, logistic regression 0.753, random forest 0.751, rule 0.730; test: tree 93.8%, logistic regression 92.3%, SVM 91.5%, random forest 90.0%, rule 90.0%; all McNemar p ≥ 0.34 → tie |
| No grades | CV F1 0.26, accuracy 0.84 ≈ always pass |
| Address | Rural 21% vs urban 13% raw; same G2 → same rate; LR test p 0.69 / 0.55; adding it: 0.772 → 0.732 |
| Kaggle | Retrained with keras 3.13 / torch 2.11 → 92.3%, differs on 7 borderline students; the app's saved model is 93.1% on Kaggle too |
| Don't say | "best model", "95%", "school causes failure", "works at admission time", "probabilities are calibrated" |

## 20. Exact commands

```bash
cd ~/Desktop/DNN && source .venv/bin/activate         # or: python3.12 -m venv .venv && pip install -r requirements.txt
streamlit run app.py                                   # the app (http://localhost:8501)
jupyter lab student_performance_dnn.ipynb              # the notebook (runs in under a minute)
python tests/test_project.py                           # 18 automated checks
python -m src.eda                                      # EDA numbers -> results/eda_summary.json
python -m src.train                                    # original experiments + final model (about 25 min; overwrites models/)
python -m src.experiments                              # NEW checks (about 10 min)
python -m src.figures                                  # redraw every graph (about 1 min)
```

Keras must run on PyTorch. The project's files set `KERAS_BACKEND=torch` themselves. If you import Keras yourself, set it first:

```bash
export KERAS_BACKEND=torch
```

**Kaggle:** open the notebook link → *Copy & Edit* → *Run All*. The dataset `uciml/student-alcohol-consumption` is attached, and internet access is needed to clone the code.
