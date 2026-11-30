# Viva preparation: 144 questions with answers

**Each question has six parts:**
- **Say:** a natural spoken answer.
- **Deeper:** the technical explanation.
- **Maths:** where it applies.
- **Evidence:** from this project.
- **Follow-up:** the question the professor is likely to ask next.
- **Don't claim:** what NOT to say.

All evidence comes from the repository (`results/results.json`, `results/experiments_extra.json`, `results/eda_summary.json`, `tests/test_project.py`).
"CV" means 5-fold cross-validation on the 519 training students. "Test" means the 130 held-out students.

---

## A. Project objective

**A1. What does your project do?**
- **Say:** "It predicts whether a secondary-school student will pass the year or is at risk of failing, so teachers can help them early. A neural network takes 5 pieces of information about the student and outputs the chance of failing."
- **Deeper:** Binary classification on tabular data. Target: G3 < 10 out of 20 → at risk (1), otherwise pass (0).
- **Evidence:** `load_data()` in `src/data.py`. The test check "at_risk = 1 exactly when G3 < 10" passes.
- **Follow-up:** "Why binary and not the exact grade?"
- **Don't claim:** that it predicts the exact final grade.

**A2. Why is this problem useful?**
- **Say:** "If a school knows mid-year which students are likely to fail, it can offer tutoring before the final exam."
- **Deeper:** It is an early-warning system. Because it uses the period grades, the earliest point it can be used is after the 2nd grading period.
- **Evidence:** Without G1 and G2 the model is no better than always saying "pass" (CV F1 0.26).
- **Follow-up:** "So it can't be used at the start of the year?"
- **Don't claim:** that it works at admission time.

**A3. Why binary classification instead of predicting the grade (regression)?**
- **Say:** "A school's decision is yes or no: help this student or not. The pass mark of 10 is a natural line, and the brief asks for a performance category."
- **Deeper:** Regression would predict G3 directly. Classification lets us measure exactly what matters, which is how many failing students we catch (recall).
- **Evidence:** `load_data()` creates the 0/1 target; the brief says 'displays the predicted academic performance category'.
- **Follow-up:** "Could you do 5 grade bands instead?"
- **Don't claim:** that regression is impossible. It is possible; we chose classification.

**A4. What is the threshold for "at risk", and why?**
- **Say:** "G3 below 10 out of 20, which is the pass mark in Portugal."
- **Deeper:** A grade threshold turns a 0–20 number into two classes; values just under 10 (8–9) are the hardest to predict.
- **Evidence:** `df["at_risk"] = (df["G3"] < 10).astype(int)`.
- **Follow-up:** "What about the 0.5 probability threshold?" (see H12)
- **Don't claim:** that 10 was tuned. It is the official pass mark.

**A5. Which class is 1 and which is 0?**
- **Say:** "1 means at risk (G3 below 10), 0 means pass. The network outputs the probability of class 1."
- **Deeper:** Making the class we care about the positive class means precision, recall and F1 describe how well we find failing students.
- **Evidence:** `df["at_risk"] = (df["G3"] < 10).astype(int)`; the output neuron is sigmoid → P(class 1).
- **Follow-up:** "What does a 0.3 output mean?" → a 30% estimated chance of failing.
- **Don't claim:** that the output is the chance of passing.

**A6. What are your final results in one sentence?**
- **Say:** "The app's model is right for 93.1% of 130 students it had never seen, catches 15 of 20 failing students, and matches logistic regression, a decision tree, random forest and an SVM."
- **Deeper:** 93.1% = 121/130; recall 15/20; ROC-AUC 0.952; retraining with other seeds gives 90–94% (average 92.3%).
- **Evidence:** `results/results.json` and the test check "121 of 130 correct".
- **Follow-up:** "Is it better than them?" → No, statistically tied (G1).
- **Don't claim:** "best model" or "95% accurate".

**A7. What did the project brief require, and did you meet it?**
- **Say:** "Preprocessing, EDA, feature selection, DNN design, training, hyperparameter tuning, evaluation, comparison with at least one traditional ML model, and a Streamlit app showing the predicted category. All are done."
- **Deeper:** Each brief item maps to a file: EDA → src/eda.py, preprocessing + feature selection → src/data.py, model → src/model.py, tuning + evaluation + comparison → src/train.py and src/experiments.py, app → app.py.
- **Evidence:** `src/eda.py`, `src/data.py`, `src/model.py`, `src/train.py`, `src/experiments.py`, `app.py`.
- **Follow-up:** "Which traditional models?" → logistic regression, decision tree, random forest, and also an SVM.
- **Don't claim:** extra deliverables that don't exist.

**A8. Why did you keep the model so small and simple?**
- **Say:** "So that every part can be explained and checked, and because the evidence showed that bigger networks and more inputs didn't help. With 519 training students, a small network with dropout and early stopping is the right size."
- **Deeper:** Simpler models are easier to explain, faster and less likely to overfit; complexity has to earn its place with evidence.
- **Evidence:** NEW experiments: 64-32 hidden layers → CV F1 0.730, 16-8-4 → 0.723 vs 16-8 → 0.767; 20 or all inputs → about 0.65–0.67 vs 5 inputs → 0.767.
- **Follow-up:** "Then why not just logistic regression?" (see G4)
- **Don't claim:** that a bigger network would definitely be worse with more data.

---
## B. Dataset

**B1. Where does the data come from?**
- **Say:** "The UCI Machine Learning Repository: 'Student Performance' by Cortez and Silva, 2008. Two Portuguese schools, school year 2005–06, from school reports and questionnaires."
- **Deeper:** Cortez & Silva originally used it to compare data-mining models (decision trees, random forests, neural networks, SVMs) for predicting student grades.
- **Evidence:** `data/student.txt` (codebook); DOI 10.24432/C5TG7T, CC BY 4.0.
- **Follow-up:** "Is it real data?" → yes, collected from real students and anonymised.
- **Don't claim:** that it is recent or from India.

**B2. Why are there two datasets?**
- **Say:** "The same questionnaire was linked to two subjects' grades, Portuguese and Maths. Each file has one row per student for that subject."
- **Deeper:** Same students' questionnaire answers; only the grade columns (G1, G2, G3) differ by subject — hence the overlap between files.
- **Evidence:** `student-por.csv` 649 rows; `student-mat.csv` 395 rows; 33 columns each.
- **Follow-up:** "Which did you use and why?"
- **Don't claim:** that they are different students. Many appear in both.

**B3. Why the Portuguese dataset?**
- **Say:** "More students, 649 against 395, so the network has more to learn from and the test set is bigger, 130 against 79. Far fewer unexplained zero grades, 15 against 38. And I tested the same model on Maths: there the simple rule 'G2 below 10' beats the network, while on Portuguese the network is more accurate than that rule."
- **Deeper:**
  - With 130 test students one student is 0.8% of accuracy; with 79 it would be 1.3%.
  - The zero grades with zero absences look like dropouts, which no input can predict.
  - In Maths, 93.8% of failing students already had G2 below 10, so little is left for a model to learn. In Portuguese it's 89.0%.
- **Evidence:**
  - Data facts: `results/eda_summary.json` → subjects.
  - Model test: `results/subject_comparison.json`. CV accuracy on Maths: rule 0.924 vs DNN 0.889–0.902. On Portuguese: DNN 0.915–0.925 vs rule 0.896.
  - Full reasoning: `WHY_PORTUGUESE.md`.
- **Follow-up:** "But Maths has more failing students. Isn't that better for learning?" → Yes, 130 vs 100; that is the one genuine advantage. But 29% of the Maths fails are unpredictable zeros, and the model test shows the network adds nothing there.
- **Don't claim:** that the Maths model is "worse" (its F1 is higher only because a third of Maths students fail), or that you tested Maths before choosing (the model test confirmed the choice afterwards).

**B4. How many students overlap, and how do you know?**
- **Say:** "382. I matched students on the 13 personal columns that the dataset authors' own R script uses, such as school, sex, age and address."
- **Deeper:** It is approximate. 12 Portuguese rows share their 13-column profile with another row.
- **Evidence:** `compare_subjects()` in `src/eda.py` → 382.
- **Follow-up:** "Is the match certain?" → No; there is no student ID.
- **Don't claim:** an exact, ID-based match.

**B5. Why didn't you combine both datasets?**
- **Say:** "Two reasons. Passing Maths and passing Portuguese are different targets: of the shared students, 104 fail Maths but pass Portuguese. And with no ID, the same student could end up in both training and test, which is leakage."
- **Deeper:** Combining would also change the feature selection (school was replaced by absences in the combined run) and mix two grading contexts.
- **Evidence:** The two final grades of shared students correlate only 0.48. NEW experiment: combining (after removing 71 Maths rows that match test students) gave the same test accuracy, 93.1%, with recall 0.85 vs 0.75. That is a single run within seed noise, so there is no clear benefit.
- **Follow-up:** "So combining doesn't hurt?" → Not measurably in one run, but it changes what the model means.
- **Don't claim:** that combining was proven harmful.

**B6. What is G3 = 0, and what did you do with those students?**
- **Say:** "15 Portuguese students have a final grade of 0, and all 15 have 0 absences, so they most likely dropped out or missed the exam. I kept them because they really failed."
- **Deeper:** G3 = 0 with zero absences is implausible for a student who attended all year; it most likely means the student did not sit the final exam or dropped out.
- **Evidence:** `audit()` output: "G3 == 0: 15 students; with zero absences: 15".
- **Follow-up:** "Doesn't that hurt the model?" → It makes some fails unpredictable. One of our 5 missed test students fits this pattern (grades 10 and 10, then 1).
- **Don't claim:** that they are data-entry errors. We don't know.

**B7. Are there missing values or duplicates?**
- **Say:** "No: 0 missing values and 0 duplicate rows in both files."
- **Deeper:** The UCI version was already cleaned by the authors; all values lie within the codebook ranges.
- **Evidence:** `audit()`, `eda_summary.json`.
- **Follow-up:** "What would you do if there were?" → median or most-common-value imputation, learned on training rows only.
- **Don't claim:** that you cleaned anything.

**B8. What is the class balance?**
- **Say:** "15.4% fail: 100 of 649. In training it's 80 of 519, in test 20 of 130."
- **Deeper:** Stratified splitting keeps the same share in each part.
- **Evidence:** Training 80/519, test 20/130 (checked in tests/test_project.py).
- **Follow-up:** "Why does that matter?" → always saying "pass" would already be 84.6% accurate (see C6).
- **Don't claim:** that the data is balanced.

**B9. What are GP and MS?**
- **Say:** "The two schools: Gabriel Pereira and Mousinho da Silveira."
- **Deeper:** Two public secondary schools in the Alentejo region of Portugal; MS students in this data are more often rural and from less-educated families.
- **Evidence:** GP 423 students, MS 226.
- **Follow-up:** "Why does school matter?" (see D10)
- **Don't claim:** to know why MS students fail more. We only see the correlation.

**B10. How many inputs are there, and of what types?**
- **Say:** "32 inputs. 17 are categories like school, sex and address. 15 are numbers, including the grades G1 and G2, age, absences, and ordered 1–5 scales."
- **Deeper:** Ordered 1–5 / 0–4 scales (Medu, studytime, Dalc…) keep their order as numbers; unordered categories (Mjob, reason) are one-hot encoded.
- **Evidence:** `CATEGORICAL` and `NUMERIC` in `src/data.py`.
- **Follow-up:** "Why treat Medu (0–4) as a number?" → it is ordered, so standardising keeps the order.
- **Don't claim:** 30 or 33 inputs (there are 33 columns including the target).

**B11. Is 649 rows enough for a neural network?**
- **Say:** "It's enough for a very small network like mine, 241 parameters, but not for a large one. That's why I kept the network small, used dropout and early stopping, and compared against simple models."
- **Deeper:** About 2 training rows per parameter. Bigger networks (32-16, 64-32) did slightly worse in CV.
- **Evidence:** NEW hidden-layer experiment: 64-32 → 0.730 vs 16-8 → 0.767.
- **Follow-up:** "Would more data help?" → probably, mainly by allowing more inputs.
- **Don't claim:** that deep learning needs 649 rows in general.

**B12. Is the data representative?**
- **Say:** "Only of these two Portuguese schools in 2005–06. I wouldn't apply it elsewhere without retraining."
- **Deeper:** One region, one school year, two public schools; grading culture and student population differ elsewhere.
- **Evidence:** Source description in data/student.txt and the Cortez & Silva paper.
- **Follow-up:** "Could it work for your university?" (see J3)
- **Don't claim:** that it generalises to other countries.
---
## C. EDA

**C1. What did EDA tell you?**
- **Say:** "No missing data. Only 15% fail. G2 is almost the same as G3 (correlation 0.92). 15 zero grades look like dropouts. School, past failures and the wish for higher education show big differences in fail rate."
- **Deeper:** Each finding led to a decision: imbalance → F1/recall; strong G2 → grades as main inputs and the G2-rule baseline; zero grades → kept; no missing values → no imputation.
- **Evidence:** `results/figures/*`, `audit()` output.
- **Follow-up:** "Which finding changed your modelling the most?" → the imbalance (use F1) and the strength of G2.
- **Don't claim:** that EDA proved causes.

**C2. Which features correlate most with the target?**
- **Say:** "G2 (−0.59) and G1 (−0.56) with failing, then past failures (+0.38). Study time and parents' education are weak (about −0.15)."
- **Deeper:** With a 0/1 target the Pearson correlation equals the point-biserial correlation; negative means higher values go with fewer failures.
- **Maths:** Pearson r = cov(X, Y) / (σX σY). With a 0/1 target this is the point-biserial correlation.
- **Evidence:** `eda_summary.json` → correlation_with_at_risk.
- **Follow-up:** "Is correlation enough to choose features?" (see D5)
- **Don't claim:** that correlation shows causation.

**C3. Are there strong correlations between inputs?**
- **Say:** "G1 and G2 (0.86), mother's and father's education (0.65), workday and weekend alcohol (0.62)."
- **Deeper:** Correlated inputs carry overlapping information, which is why some of them add nothing once the other is known (e.g. Walc vs Dalc).
- **Evidence:** `correlation_heatmap.png`.
- **Follow-up:** "Is that multicollinearity a problem?"
- **Don't claim:** that correlated features must be removed.

**C4. Is there multicollinearity?**
- **Say:** "Moderate between G1 and G2: variance inflation factor about 4, below the usual warning level of 5. Everything else is below 2."
- **Deeper:** It matters for interpreting individual coefficients, not for prediction accuracy.
- **Maths:** VIF_j = 1 / (1 − R²_j), where R²_j comes from predicting column j from all the others.
- **Evidence:** `eda_summary.json` → vif (G1 4.05, G2 4.03).
- **Follow-up:** "Why keep both G1 and G2?" → each adds information; in permutation importance, G1 still drops ROC-AUC by 0.14.
- **Don't claim:** that there is no multicollinearity.

**C5. Are there outliers?**
- **Say:** "Some students have many absences (up to 32) and a few are older (up to 22), but these are real students, so I kept them."
- **Deeper:** The 1.5 × IQR rule flags 21 absence values and every non-zero "failures" value. For a count with a mostly-zero distribution, that rule is meaningless.
- **Evidence:** IQR fences: 21 absence values, 16 G1 and 25 G2 values (low grades), every non-zero failures value; `DATASET_AND_EDA.md` section 4.
- **Follow-up:** "Why not remove them?" → removing real but unusual students would hide exactly the students at risk.
- **Don't claim:** that you checked outliers with a formal test beyond IQR.

**C6. What is the impact of class imbalance?**
- **Say:** "A model that always says 'pass' is already 84.6% accurate, so accuracy alone can't tell a good model from a useless one. I chose models by F1 for the at-risk class."
- **Deeper:** Imbalance also makes F1 vary a lot between folds (only about 16 at-risk students per fold).
- **Maths:** Majority accuracy = 549 / 649 = 0.846.
- **Evidence:** "Always pass": accuracy 0.846, F1 0.
- **Follow-up:** "Why not oversample (SMOTE) or use class weights?" → recall was already 0.7–0.8, and keeping the data unchanged is simpler. It's a possible improvement.
- **Don't claim:** that imbalance doesn't matter.

**C7. Any unexpected relationship?**
- **Say:** "All students with a final grade of 0 have zero absences, which is the opposite of what you'd expect. It suggests they stopped attending and weren't recorded. Also, school is linked to background: MS students are more often rural and have less-educated mothers."
- **Deeper:** Data artefacts (like zero absences for dropouts) and proxies (school ≈ background) are common in real educational data.
- **Evidence:** `eda_summary.json` → school_profile.
- **Follow-up:** "Is the model unfair because of that?" (see J9)
- **Don't claim:** that the relationship is causal.

**C8. How did grades behave?**
- **Say:** "The final grades are mostly 8–15. G2 vs G3 is almost a straight line (correlation 0.92), apart from the dropouts at 0."
- **Deeper:** Most mass is 8–15; the few at 0 are the likely dropouts; G2 and G3 lie close to the diagonal.
- **Evidence:** `g2_vs_g3.png`, `target_distribution.png`.
- **Follow-up:** "Then why not just use G2?" (see G5)
- **Don't claim:** that G3 is exactly G2 — 15 students dropped to 0.

**C9. Which categorical features showed differences?**
- **Say:** "Fail rate by school: MS 31% vs GP 7%. Wants higher education: no 46% vs yes 12%. Address: rural 21% vs urban 13%. Internet: no 21% vs yes 14%."
- **Deeper:** Large raw gaps can shrink once grades are controlled for (address does; school partly does).
- **Evidence:** `risk_by_category.png`.
- **Follow-up:** "Then why isn't address used?" (see D7)
- **Don't claim:** that these groups fail *because* of the category.

**C10. Did you compare Portuguese and Maths visually?**
- **Say:** "Yes. The grade distributions show Maths has more fails (33% vs 15%) and more zero grades."
- **Deeper:** Maths: 33% fail and 38 zeros; Portuguese: 15% fail and 15 zeros.
- **Evidence:** `results/figures/1_dataset/dataset_comparison.png`.
- **Follow-up:** "Why is Maths harder?" → not knowable from this data.
- **Don't claim:** that one subject's students are weaker overall — many are the same students.
---
## D. Data engineering

**D1. Walk me through the preprocessing.**
- **Say:** "Load the CSV and create the target. Split 80/20. Then, learning only from the training students: one-hot encode the 17 text columns, standardise the 15 number columns, score every column by mutual information and keep the top 5."
- **Deeper:** Order matters: split first, then fit preprocessing on training rows only, then train; the app only calls transform.
- **Evidence:** `make_preprocessor()` in `src/data.py`.
- **Follow-up:** "Why one-hot?"
- **Don't claim:** that any data cleaning was needed.

**D2. What is one-hot encoding, and why use it?**
- **Say:** "Each category becomes its own 0/1 column. For example, mother's job becomes 5 columns. Numbering the categories 0–4 would invent a fake order. For yes/no columns I keep one column."
- **Deeper:** 45 columns after encoding: 17 categories expand, 15 numbers stay one column each.
- **Evidence:** `OneHotEncoder(drop="if_binary")` → 45 columns.
- **Follow-up:** "What if the app gets a category never seen in training?" → `handle_unknown="ignore"` sets all its columns to 0.
- **Don't claim:** that label encoding would be equivalent.

**D3. What is standardisation, and why use it?**
- **Say:** "Each number column becomes (value minus the training average) divided by the training spread, so all inputs are on a similar scale. Otherwise absences (0–32) would dominate yes/no columns, and gradient descent would be unstable."
- **Deeper:** Standardising does not change the information, only the scale; it helps gradient descent and He initialisation assume inputs of similar size.
- **Maths:** z = (x − μ) / σ, with μ and σ from the 519 training students. For example, G2 has μ = 11.557 and σ = 2.849.
- **Evidence:** The test check "scaler learned from training students only" passes.
- **Follow-up:** "Why not min-max scaling?" → it is sensitive to the single largest value. Either would work here.
- **Don't claim:** that scaling improves accuracy by itself (not tested).

**D4. How did you split the data?**
- **Say:** "80% training (519), 20% test (130), stratified so both have about 15% at risk, with a fixed seed. The test students are only used once, at the end."
- **Deeper:** Stratified = same class share in both parts; seed 42 = the same students every run (fingerprint 49d3d9447142).
- **Evidence:** `split()`; test-set fingerprint `49d3d9447142`, identical on Kaggle.
- **Follow-up:** "Where is the validation set?" → 15% of the training rows, inside `train_model()`, used for early stopping. Cross-validation is used for choosing settings.
- **Don't claim:** that the test set was used for any choice.

**D5. How does feature selection work?**
- **Say:** "Every one of the 45 columns gets an information score, the mutual information with pass or fail, calculated on training students only. I keep the top 5. The number 5 was chosen by cross-validation among 5, 10, 20 and all."
- **Deeper:** Mutual information catches any kind of relationship, not just straight lines. It scores each column alone, so it can't see that two columns overlap.
- **Maths:** I(X; Y) = Σ p(x, y) log[ p(x, y) / (p(x) p(y)) ]. It is 0 when X tells nothing about Y.
- **Evidence:** Original experiment A: 5 → 0.711, 10 → 0.700, 20 → 0.656, all → 0.643. NEW, with the final settings: 5 → 0.767, 10 → 0.753, 20 → 0.654, all → 0.667.
- **Follow-up:** "Is that statistically valid?" (see D6)
- **Don't claim:** that mutual information proves the 5 are the "true causes".

**D6. Is your feature selection statistically valid?**
- **Say:** "It's done properly, with no leakage: inside each fold, only on training rows. Its weaknesses are that it scores features one at a time, and that choosing the best of several options on the same folds is slightly optimistic. 5 vs 10 inputs is within noise, but 20 or all inputs are clearly worse."
- **Deeper:** Mutual information is computed on the training part of each fold; k was chosen by mean CV F1; the 5 vs 10 difference (0.014) is below the seed spread (0.022).
- **Evidence:** NEW: the seed-to-seed spread of CV F1 is ±0.02. 5 vs 10 differs by 0.014; 5 vs all by 0.10.
- **Follow-up:** "What would be more rigorous?" → nested cross-validation and several seeds.
- **Don't claim:** that 5 is proven better than 10 — only that 20 or all are clearly worse.

**D7. Why is address not used?**
- **Say:** "Rural students fail more, 21% against 13%. But they also have lower grades, and 59% of them go to MS. Among students with the same G2 grade, rural and urban fail at almost the same rate. A statistical test found no evidence that address adds anything once grades are known, and adding it back lowered F1."
- **Deeper:** Address correlates with failing because it correlates with G2 and school; conditionally on those, it carries no extra signal.
- **Maths:** Likelihood-ratio test: LR = 2(log L_with − log L_without), compared with a χ² distribution with 1 degree of freedom.
- **Evidence:** p = 0.69 next to G2 alone, p = 0.55 next to the 5 inputs. CV F1: 5 inputs 0.772 → with address 0.732. Same-G2 table, for example G2 ≤ 8: 92% vs 91%.
- **Follow-up:** "So address doesn't matter?" → It matters on its own, but its information is already contained in the grades and school.
- **Don't claim:** that rural students don't fail more. They do, on average.

**D8. What is the difference between correlation and predictive usefulness?**
- **Say:** "A feature can be correlated with failing, but if another feature already tells you the same thing, adding it gives the model nothing new. Address is correlated with failing, but grades already capture it."
- **Deeper:** Formally this is conditional independence; the likelihood-ratio test checks it.
- **Maths:** The question is whether P(fail | G2, address) ≈ P(fail | G2). If they are equal, address is conditionally uninformative.
- **Evidence:** Address: raw gap 21% vs 13%, but p = 0.69 given G2.
- **Follow-up:** "Can a feature with zero correlation be useful?" → yes, if its relationship is not a straight line, or only appears in combination with others.
- **Don't claim:** that correlated features are always useful.

**D9. How do you prevent data leakage?**
- **Say:** "The test set is split off first. The encoder, the scaler and the feature scores are learned from training students only, again inside every cross-validation fold. The target G3 is never an input. Settings are chosen only by cross-validation."
- **Deeper:** Fitting a scaler on all data would leak the test students' averages; cross-validation refits inside each fold for the same reason.
- **Evidence:** Tests: "scaler learned from training students only", "G3 is not an input", "no train/test overlap".
- **Follow-up:** "Isn't G2 leakage?" (see J1)
- **Don't claim:** that leakage is impossible in general — only that this pipeline is checked.

**D10. Why is school used, and is that a problem?**
- **Say:** "School has real information: 31% of MS students fail against 7% at GP. But school partly reflects background. MS students are more often rural and have less-educated mothers. So the model partly uses socioeconomic background, which is an ethical concern."
- **Deeper:** A feature can be predictive and still unfair to use; that is a value judgement, not only a statistical one.
- **Evidence:** `eda_summary.json` → school_profile. Permutation importance: shuffling school changes test accuracy by only 0.006, so the model barely relies on it once grades are known.
- **Follow-up:** "Would you remove it?" → it could be removed with little loss, which would be fairer. Worth testing.
- **Don't claim:** that school causes failure.

**D11. How do you make sure the app uses the same preprocessing?**
- **Say:** "The app loads the preprocessor that was fitted during training, and only calls transform, never fit. It also puts the 32 answers in the same column order as in training."
- **Deeper:** Pipeline.transform reuses the training averages and selected columns; refitting in the app would change them.
- **Evidence:** Tests: "prediction does not depend on input column order"; "a single student can be predicted on its own".
- **Follow-up:** "What if the files get out of sync?" → `train.py` saves both together.
- **Don't claim:** that the app re-learns anything.

**D12. Is the project reproducible?**
- **Say:** "Yes, on the same library versions. A fixed seed (42) is used for the split, the network and the folds. Retraining on my laptop gives exactly the same model. Other library versions give a slightly different retrained model, but the saved app model gives 93.1% everywhere."
- **Deeper:** Seeds fix NumPy, Python and PyTorch random numbers; different library versions can still draw different numbers.
- **Evidence:** Notebook section 7 ("Training it live"): 0 of 130 predictions differ locally. Kaggle: same test students (same fingerprint).
- **Follow-up:** "Why is Kaggle different then?" (see I8)
- **Don't claim:** bit-identical retraining on any computer.

**D13. How many columns go into the network?**
- **Say:** "Five: school_MS, higher_yes, failures, G1 and G2. School and higher are 0/1, the other three are standardised numbers."
- **Deeper:** school_MS = 1 for MS, higher_yes = 1 for wanting higher education; failures, G1, G2 are standardised.
- **Evidence:** The test check "the 5 inputs kept".
- **Follow-up:** "Why those names?" → one-hot encoder names a column after its category.
- **Don't claim:** that all 32 inputs are used.

**D14. Why fixed seed 42?**
- **Say:** "Any fixed number makes runs repeatable. 42 is just a convention. But I checked other seeds too: the result changes by about ±0.02 CV F1 and ±1.2% test accuracy."
- **Deeper:** Seeds control initial weights, dropout masks and batch order.
- **Evidence:** `experiments_extra.json` → seeds and final_seeds.
- **Follow-up:** "Would another seed give another model?" → yes, about ±1.2% test accuracy.
- **Don't claim:** that 42 is special. It happened to be the luckiest of 5 seeds tried.
---
## E. Neural network fundamentals

**E1. What is an artificial neuron?**
- **Say:** "It takes inputs, multiplies each by a weight, adds them up with a bias, and passes the result through an activation function."
- **Deeper:** The neuron is a linear model followed by a non-linearity; stacking many gives a neural network.
- **Maths:** z = Σ wᵢxᵢ + b, a = f(z).
- **Evidence:** Our first layer has 16 such neurons, each with 5 weights + 1 bias.
- **Follow-up:** "What does the bias do?" → it shifts the result, so the output can be non-zero even when every input is 0.
- **Don't claim:** that it works like a biological neuron.

**E2. What are weights and biases, and how are they learned?**
- **Say:** "They are the numbers the network learns. They start random and are adjusted step by step to reduce the loss, using gradients from backpropagation."
- **Deeper:** Learning = minimising the average loss over training students by changing the 241 numbers.
- **Evidence:** 241 of them in our network.
- **Follow-up:** "How are they initialised?" → He initialisation (F9).
- **Don't claim:** that weights are set by hand.

**E3. What is a hidden layer?**
- **Say:** "A layer between the input and the output. Ours has two: 16 neurons, then 8. They learn intermediate combinations of the inputs."
- **Deeper:** Hidden layers let the network combine inputs non-linearly (e.g. 'low G2 AND MS').
- **Evidence:** 16 then 8 neurons.
- **Follow-up:** "Why 'deep'?" → more than one hidden layer.
- **Don't claim:** that hidden layers are interpretable.

**E4. What is forward propagation?**
- **Say:** "Passing the inputs through the layers to get the output: weighted sums, activations, layer by layer, ending with the sigmoid probability."
- **Deeper:** Forward propagation is just matrix multiplications and activations; at prediction time dropout is off.
- **Maths:** a¹ = ReLU(W¹x + b¹); a² = ReLU(W²a¹ + b²); p = σ(W³a² + b³).
- **Evidence:** `MATHEMATICAL_EXPLANATION.md` section 4. A hand calculation gives p = 0.588, and Keras gives 0.5879.
- **Follow-up:** "Walk me through one student." → use that example.
- **Don't claim:** that forward propagation updates weights.

**E5. What is a loss function?**
- **Say:** "A number that says how wrong the predictions are. Training tries to make it small. We use binary cross-entropy."
- **Deeper:** The training loss is averaged over a batch; early stopping watches the validation loss.
- **Maths:** L = −[y log p + (1 − y) log(1 − p)].
- **Evidence:** Learning curve: loss from about 0.48 down to about 0.15 (validation).
- **Follow-up:** "Why that one?" (see F6)
- **Don't claim:** that a low loss guarantees high accuracy.

**E6. What is backpropagation?**
- **Say:** "A way to calculate, for every weight, how much it contributed to the error. It uses the chain rule from the output back to the input."
- **Deeper:** The chain rule multiplies local derivatives from output to input; inactive ReLUs pass no gradient.
- **Maths:** δ³ = p − y; δ² = (W³ᵀδ³) ⊙ ReLU′(z²); ∂L/∂W² = δ² a¹ᵀ; and so on.
- **Evidence:** Keras/PyTorch compute it automatically (autograd).
- **Follow-up:** "What is ReLU′?" → 1 if z > 0, else 0.
- **Don't claim:** that backpropagation updates the weights. It computes gradients; the optimizer updates.

**E7. What is gradient descent?**
- **Say:** "Repeatedly moving every weight a small step in the direction that reduces the loss. The step size is the learning rate."
- **Deeper:** The gradient points uphill; moving against it lowers the loss. Mini-batches give a noisy but cheap estimate.
- **Maths:** w ← w − η ∂L/∂w.
- **Evidence:** Adam with learning rate 0.01, batches of 32.
- **Follow-up:** "What is stochastic or mini-batch gradient descent?" → using a batch of students (32) per step instead of all of them.
- **Don't claim:** that it finds the global best solution.

**E8. What is an epoch? A batch?**
- **Say:** "A batch is 32 students used for one update. An epoch is one pass through all training students: 441 per epoch after the 15% validation hold-out, so 14 updates."
- **Deeper:** Batch size trades gradient noise against update count.
- **Evidence:** `batch_size=32`. The app model trained 56 epochs; the best was epoch 36.
- **Follow-up:** "What is an iteration?" → one batch update.
- **Don't claim:** that epochs were fixed — early stopping decided.

**E9. What is overfitting? Underfitting?**
- **Say:** "Overfitting: the network memorises the training students and does worse on new ones; you see training loss falling while validation loss rises. Underfitting: too simple or too little training, so both losses stay high."
- **Deeper:** The gap between training and validation loss is the usual signal; dropout makes training loss look higher.
- **Evidence:** The learning curve shows both losses dropping and flattening. Early stopping kept epoch 36.
- **Follow-up:** "How did you prevent overfitting?" → small network, dropout, early stopping, few inputs.
- **Don't claim:** that the model cannot overfit.

**E10. What is generalisation?**
- **Say:** "Doing well on data the model has never seen. That's what the test set measures: 93.1% on 130 new students."
- **Deeper:** Generalisation is measured on held-out data drawn from the same population.
- **Evidence:** CV accuracy 0.925 vs test 0.931 — consistent.
- **Follow-up:** "Does it generalise to other schools?" → not tested (see J3).
- **Don't claim:** generalisation to other schools.

**E11. Why do we need non-linear activation functions?**
- **Say:** "Without them, stacking layers is the same as one layer: a product of matrices is just one matrix. The network could then only draw straight-line boundaries."
- **Deeper:** Non-linear activations let the network represent curved decision boundaries.
- **Maths:** W³(W²(W¹x)) = (W³W²W¹)x.
- **Evidence:** A network without hidden layers is equivalent to logistic regression, which scored about the same here.
- **Follow-up:** "Then why did logistic regression do as well?" → the boundary is nearly linear once G2 is known.
- **Don't claim:** that non-linearity was essential for this data.

**E12. What is the difference between parameters and hyperparameters?**
- **Say:** "Parameters are learned during training: the 241 weights and biases. Hyperparameters are chosen before training: layer sizes, dropout, learning rate, batch size, optimizer."
- **Deeper:** Hyperparameters are chosen by cross-validation, parameters by gradient descent.
- **Evidence:** Hyperparameters were chosen by the grid search and the tests in `src/train.py`.
- **Follow-up:** "Which hyperparameters did you tune?" → inputs, layer sizes, dropout, learning rate, activation, optimizer.
- **Don't claim:** that batch size or patience were tuned.
---
## F. Architecture

**F1. Describe your network.**
- **Say:** "5 inputs, then a hidden layer of 16 ReLU neurons, then 8 ReLU neurons, then 1 sigmoid output. Dropout of 40% after each hidden layer. 241 parameters in total."
- **Deeper:** Each hidden block is Dense → ReLU → Dropout; the output is Dense → sigmoid.
- **Evidence:** `build_model()` in `src/model.py`; the test check "241 trainable parameters".
- **Follow-up:** "Calculate the parameters."
- **Don't claim:** BatchNorm or other layers.

**F2. Calculate the number of parameters.**
- **Say:** "Each Dense layer has inputs × neurons weights plus one bias per neuron. 5×16 + 16 = 96, then 16×8 + 8 = 136, then 8×1 + 1 = 9. Total 241. Dropout has none."
- **Deeper:** Dense parameters = inputs × units + units.
- **Evidence:** `model.summary()` → 241.
- **Follow-up:** "How many parameters with 10 inputs?" → 10×16+16 = 176, plus 136 and 9 = 321.
- **Don't claim:** that dropout or activations have parameters.

**F3. What are the matrix shapes?**
- **Say:** "x is 5 numbers. W¹ is 16×5 and b¹ has 16. W² is 8×16 and b² has 8. W³ is 1×8 and b³ has 1."
- **Deeper:** Keras stores the transposes (5×16, 16×8, 8×1) and computes x·W + b.
- **Evidence:** Saved weights: kernels (5,16), (16,8), (8,1); biases (16,), (8,), (1,).
- **Follow-up:** "What is x·W vs W·x?" → the same calculation, transposed.
- **Don't claim:** wrong shapes like 5×5.

**F4. Why 16 and 8 neurons?**
- **Say:** "They were the best in a grid search that also tried 32 and 16. In later checks, bigger networks (64-32) did slightly worse, and one layer of 8 did about the same. For 519 students a small network is right."
- **Deeper:** Funnel shape (16 then 8) compresses information towards one output; it is a convention, not a law.
- **Evidence:** Grid: 16-8 0.767 vs 32-16 0.738. NEW: 8 → 0.761, 16 → 0.750, 64-32 → 0.730, 16-8-4 → 0.723.
- **Follow-up:** "So one layer would do?" → "Yes, within noise. I kept two because the brief asks for a deep network and it was at least as good."
- **Don't claim:** that two layers are proven necessary.

**F5. Why not a much larger network?**
- **Say:** "With 519 students and 5 inputs, a big network would memorise the training data. My checks show larger networks were slightly worse."
- **Deeper:** More parameters than data points makes memorising easy; regularisation then has to work harder.
- **Evidence:** 64-32 → 0.730 vs 16-8 → 0.767.
- **Follow-up:** "How do you know it isn't overfitting now?" → CV ≈ test, flat validation loss.
- **Don't claim:** that bigger is always worse.

**F6. Why binary cross-entropy and not mean squared error?**
- **Say:** "Binary cross-entropy is the standard loss for yes/no problems. It heavily punishes confident wrong answers, and together with sigmoid its gradient is simply p minus y, so learning stays fast."
- **Deeper:** Binary cross-entropy is the negative log-likelihood of a Bernoulli outcome.
- **Maths:** With MSE, ∂L/∂z = (p − y)·p(1 − p). When p is near 0 or 1, that is almost 0 even if the answer is wrong, so learning stalls.
- **Evidence:** Loss set in `model.compile(loss="binary_crossentropy")`.
- **Follow-up:** "What does the loss value mean?" → the average negative log-probability given to the true answer.
- **Don't claim:** that MSE cannot work at all — it just learns worse.

**F7. Why ReLU in the hidden layers?**
- **Say:** "ReLU is max(0, x). It's simple and fast, and its gradient doesn't shrink for positive values. In my test it scored 0.767, tanh 0.684, and sigmoid 0.762, which is almost the same."
- **Deeper:** ReLU's derivative is 1 for z > 0, so gradients don't shrink; sigmoid's is at most 0.25.
- **Evidence:** Original experiment C and the NEW activation experiment.
- **Follow-up:** "So sigmoid is equally good?" → "Here, yes, within noise. The network is shallow, so vanishing gradients barely matter. ReLU is the standard and avoids the problem in deeper networks."
- **Don't claim:** that ReLU was clearly better than sigmoid.

**F8. Why sigmoid at the output?**
- **Say:** "Sigmoid squashes any number into 0–1, so the output can be read as the probability of being at risk. At or above 0.5 means at risk."
- **Deeper:** The output z (logit) can be any number; sigmoid maps it to a probability.
- **Maths:** σ(z) = 1/(1 + e^(−z)), and σ(0) = 0.5.
- **Evidence:** `Dense(1, activation="sigmoid")`.
- **Follow-up:** "Why not softmax?" → for two classes, softmax with 2 outputs is equivalent to one sigmoid output.
- **Don't claim:** that the probability is calibrated.

**F9. How are the weights initialised?**
- **Say:** "He initialisation: random values with variance 2 divided by the number of inputs, which suits ReLU. The seed is fixed at 42."
- **Deeper:** All-zero weights would make every neuron identical forever (the symmetry problem).
- **Evidence:** `kernel_initializer="he_normal"`.
- **Follow-up:** "Why not Xavier/Glorot?" → designed for tanh/sigmoid; for shallow nets either works.
- **Don't claim:** that the initialisation was compared experimentally (it was not in this version).

**F10. What is dropout, and why 40%?**
- **Say:** "During training, each hidden neuron is switched off with 40% probability at every step, so the network can't rely on particular neurons and memorise. 0.4 was best in the grid search."
- **Deeper:** Dropout trains many thinned networks and averages them implicitly; at test time all neurons are used.
- **Evidence:** NEW: 0 → 0.685, 0.2 → 0.715, 0.4 → 0.767, 0.6 → 0.741.
- **Follow-up:** "What if dropout is too high?" → the network underfits (0.6 is a bit lower). "Too low?" → it overfits (0 is clearly lower).
- **Don't claim:** that 0.4 is clearly better than 0.6. That difference is within noise.

**F11. Is dropout used when predicting?**
- **Say:** "No. Dropout is only active during training. Keras scales the surviving neurons up during training, so at prediction time all neurons are used without any change."
- **Deeper:** Inverted dropout multiplies surviving activations by 1/(1−0.4) during training.
- **Evidence:** Hand calculation without dropout matches Keras's prediction (0.588).
- **Follow-up:** "What is MC dropout?" → keeping dropout on at prediction to estimate uncertainty — not used.
- **Don't claim:** that dropout runs in the app.

**F12. Why Adam?**
- **Say:** "Adam gives every weight its own step size based on its recent gradients, so it works well without much tuning. It beat plain SGD clearly (0.767 vs 0.679). RMSprop and SGD with momentum were in between."
- **Deeper:** Adam combines momentum (average gradient) and RMSprop (average squared gradient), with bias correction.
- **Maths:** m ← 0.9m + 0.1g; v ← 0.999v + 0.001g²; w ← w − η m̂ / (√v̂ + ε).
- **Evidence:** NEW: RMSprop 0.719, momentum 0.718.
- **Follow-up:** "Is Adam always best?" → no. With tuned learning rates, SGD with momentum can match it.
- **Don't claim:** that Adam is always better.

**F13. What does learning rate 0.01 mean?**
- **Say:** "It controls how big each update is. 0.01 was better than 0.001 in the grid search: 0.767 vs 0.696 for the same network. Too big would overshoot; too small would learn too slowly before early stopping ends training."
- **Deeper:** Learning rate × gradient = step size; Adam additionally scales it per weight.
- **Evidence:** Grid search.
- **Follow-up:** "Did you try learning-rate schedules?" → not in this version.
- **Don't claim:** that 0.01 is optimal — only 2 values tried.

**F14. What is early stopping, and what happened in training?**
- **Say:** "15% of the training students are held back. After each epoch I check their loss. If it hasn't improved for 20 epochs, training stops and the best weights are restored. The app model trained 56 epochs, and the best was epoch 36."
- **Deeper:** restore_best_weights=True rolls back to epoch 36, so the last 20 epochs don't harm the model.
- **Evidence:** `results.json` → epochs_trained 56, best_epoch 36; `learning_curve.png`.
- **Follow-up:** "Why patience 20?" → small enough to stop overfitting, large enough to ride out noisy epochs. Not tuned.
- **Don't claim:** that the validation set is stratified (Keras uses the last 15% of rows).

**F15. Why batch size 32?**
- **Say:** "A common middle ground: it averages over enough students for a stable gradient, while giving 14 updates per epoch. I didn't tune it."
- **Deeper:** Smaller batches = noisier, more updates; larger = smoother, fewer updates.
- **Evidence:** `batch_size=32` in `train_model()`.
- **Follow-up:** "What would batch size 1 be?" → pure stochastic gradient descent.
- **Don't claim:** that it was tuned.

**F16. Is batch normalisation used?**
- **Say:** "Not in the current version. The inputs are already standardised and the network is shallow."
- **Deeper:** BatchNorm normalises each layer's inputs per batch and learns a scale and shift; helpful in deep networks.
- **Evidence:** No BatchNormalization layer in `build_model()`.
- **Follow-up:** "Would it help?" → unlikely with 2 small layers; not tested in this version.
- **Don't claim:** that BatchNorm is used.

**F17. Why no L1 or L2 regularisation?**
- **Say:** "Dropout and early stopping already prevent overfitting, and the network is small. I didn't test L2 here."
- **Deeper:** L2 adds λΣw² to the loss (shrinks weights); L1 adds λΣ|w| (pushes weights to 0).
- **Evidence:** Not in `build_model()`.
- **Follow-up:** "How would you add it?" → kernel_regularizer=keras.regularizers.l2(1e-4).
- **Don't claim:** that L2 was tested here.

**F18. What is a dead ReLU, and does your model have one?**
- **Say:** "If a ReLU neuron's input is negative for every example, it always outputs 0 and gets no gradient, so it stops learning. In my saved model, 1 of the 8 neurons in the second hidden layer is never active on the training students."
- **Deeper:** A dead ReLU has z ≤ 0 for all inputs, so ReLU′ = 0 and no weight update reaches it.
- **Evidence:** Calculated from the saved weights; `MATHEMATICAL_EXPLANATION.md` section 9.
- **Follow-up:** "Is that a problem?" → minor: 7 neurons still work. LeakyReLU would avoid it.
- **Don't claim:** that the model has no dead neurons.

**F19. What is the vanishing gradient problem?**
- **Say:** "In backpropagation, gradients are multiplied layer by layer. Sigmoid's derivative is at most 0.25, so in deep networks the gradient for early layers becomes tiny and they stop learning. ReLU's derivative is 1 for positive values."
- **Deeper:** With n sigmoid layers the gradient can shrink by up to 0.25ⁿ.
- **Evidence:** With only 2 hidden layers it barely matters here: sigmoid 0.762 vs ReLU 0.767.
- **Follow-up:** "What is the exploding gradient problem?" → the opposite: gradients grow; fixed by clipping or careful initialisation.
- **Don't claim:** that vanishing gradients affected this 2-layer model.

**F20. Why not a CNN, RNN or Transformer?**
- **Say:** "CNNs look for local patterns in grids such as images. RNNs and Transformers model sequences such as text or time. My data is one row of 32 unrelated answers per student, with no spatial or time order, so a feedforward network is the right type."
- **Deeper:** Architecture should match data structure: grids → CNN, sequences → RNN/Transformer, independent rows → MLP or tree models.
- **Evidence:** Each row of student-por.csv is one student with no order.
- **Follow-up:** "Could a Transformer work on tables?" → there are tabular Transformers, but they need far more data than 649 rows.
- **Don't claim:** that CNNs/RNNs were tested.
---
## G. Alternatives and evidence

**G1. Is your DNN better than the traditional models?**
- **Say:** "No, it's statistically tied. In cross-validation all models have F1 between 0.75 and 0.77. On the test set the differences are a few students, and McNemar's test finds none significant (all p ≥ 0.34)."
- **Deeper:** McNemar compares paired predictions on the same students; CV compares averages over folds.
- **Maths:** McNemar's test uses only the students where exactly one model is right. Under "no difference", each of those is a coin flip, so p comes from a binomial test.
- **Evidence:** `EXPERIMENTS_AND_RESULTS.md` section 6.
- **Follow-up:** "Then is your project a failure?" → no: a clean, honest result is the point.
- **Don't claim:** "my DNN is the best model".

**G2. Then why use a DNN at all?**
- **Say:** "The project is about deep neural networks and the brief requires one. It does as well as the alternatives, and its probabilities rank students well (ROC-AUC 0.95 on test). I'm honest that, with grades available, simple models do just as well."
- **Deeper:** The brief asks for a DNN design; showing it matches simpler models is a legitimate finding.
- **Evidence:** Test ROC-AUC: DNN 0.952, decision tree 0.919, logistic regression 0.959.
- **Follow-up:** "Would you deploy the DNN?" → see J11.
- **Don't claim:** that it outperforms the others.

**G3. The decision tree had 93.8% test accuracy. Why not use it?**
- **Say:** "It's one student more (122 vs 121), which is not significant (McNemar p = 1.0). In cross-validation it catches fewer at-risk students (recall 0.66 vs 0.81). And its ROC-AUC is lower (0.92 vs 0.95), because a depth-2 tree only gives a few distinct probabilities."
- **Deeper:** A depth-2 tree splits twice (e.g. on G2 then G1), giving only 4 distinct probability values.
- **Evidence:** Test: tree 122/130, DNN 121/130, McNemar p = 1.0; CV recall tree 0.662 vs DNN 0.812.
- **Follow-up:** "Which is more interpretable?" → the tree, clearly.
- **Don't claim:** that the tree is worse overall. It has higher precision.

**G4. Why not logistic regression?**
- **Say:** "Logistic regression is basically my network without hidden layers, and it does just as well: CV F1 0.753, test accuracy 92.3%. That tells me the relationship is close to linear once G2 is known."
- **Deeper:** Logistic regression = one neuron with sigmoid, i.e. a network with no hidden layer.
- **Evidence:** CV F1 0.753, test 0.923, ROC-AUC 0.959.
- **Follow-up:** "So hidden layers add nothing?" → not measurably here.
- **Don't claim:** that the DNN beats it.

**G5. Why not just use the rule "at risk if G2 < 10"?**
- **Say:** "Good question. That one-line rule gets 90% test accuracy and catches the most failing students (18 of 20), but it raises 11 false alarms against our 4. The models are more balanced. On test the difference from the DNN is not significant (p = 0.34)."
- **Deeper:** The rule is a 1-feature threshold; its high recall comes with low precision (0.62).
- **Evidence:** Rule: CV F1 0.730, test F1 0.735.
- **Follow-up:** "So the rule is good enough?" → it's a strong baseline; models trade some recall for far fewer false alarms.
- **Don't claim:** that the model is significantly better than the rule (p = 0.34).

**G6. Why not an SVM?**
- **Say:** "I tested one in the new experiments. With an RBF kernel and C = 1 it scored CV F1 0.766, the same as the DNN, and 91.5% on test. It's another equally good option."
- **Deeper:** An RBF SVM finds a curved boundary with maximum margin; C trades margin against errors.
- **Evidence:** NEW: CV F1 0.766, test 0.915, recall 0.80.
- **Follow-up:** "Why not choose the SVM?" → same performance; the brief is about DNNs.
- **Don't claim:** that the SVM was in the original plan — it was added in the new experiments.

**G7. Why not random forest?**
- **Say:** "It scored CV F1 0.751 and 90% on test, with the most false alarms of the trained models. With only 5 inputs dominated by G2, many trees don't add much."
- **Deeper:** Random forests shine with many informative features and interactions; here 5 inputs dominated by one grade leave little to exploit.
- **Evidence:** CV F1 0.751; test 0.900, 9 false alarms.
- **Follow-up:** "Would more trees help?" → unlikely.
- **Don't claim:** that random forests are bad in general.

**G8. What alternatives did you test for each decision?**
- **Say:**
  - Inputs: 5, 10, 20, all.
  - Network: 6 hidden-layer configurations, 4 dropout rates, 2 learning rates.
  - Activations: ReLU, tanh, sigmoid.
  - Optimizers: Adam, SGD, SGD with momentum, RMSprop.
  - Models: logistic regression, decision tree, random forest, SVM, the G2 rule, always-pass.
  - Inputs again: without grades, and adding address, absences, studytime or sex.
- **Deeper:** Each experiment changes one thing at a time from the chosen settings.
- **Evidence:** `results.json` (original) and `experiments_extra.json` (NEW).
- **Follow-up:** "Which test convinced you most?" → removing G1/G2 (F1 0.77 → 0.26).
- **Don't claim:** that every combination was tried.

**G9. How much of your result is luck?**
- **Say:** "Quite a bit, honestly. With 5 different random seeds, the same settings give CV F1 from 0.72 to 0.77, an average of 0.74. Retraining with 10 seeds gives test accuracy from 90% to 93.8%. My seed, 42, happened to be on the good side."
- **Deeper:** Random initialisation, dropout masks and batch order change with the seed; small data amplifies this.
- **Evidence:** CV F1 over 5 seeds: 0.718–0.767; test accuracy over 10 seeds: 0.900–0.938.
- **Follow-up:** "Why not average several seeds?" → averaging several seeds (an ensemble) would reduce this; kept simple here.
- **Don't claim:** that 0.767 is the expected performance. The honest CV estimate is about 0.74.

**G10. Which of your claims are solid and which are not?**
- **Say:**
  - **Solid:** the grades are essential; fewer inputs beat many; Adam beats plain SGD; ReLU or sigmoid beat tanh; some dropout beats none.
  - **Not solid:** ReLU vs sigmoid, 16-8 vs one layer, 5 vs 10 inputs, and the DNN vs the other models. Those are within noise.
- **Deeper:** A difference is 'solid' when it is larger than the seed spread (about 0.02–0.03 CV F1).
- **Evidence:** EXPERIMENTS_AND_RESULTS.md section 3.
- **Follow-up:** "How did you decide what counts as noise?" → the 5-seed experiment.
- **Don't claim:** precision you don't have.

**G11. How did you choose settings without touching the test set?**
- **Say:** "Only with 5-fold cross-validation on the 519 training students. The test students were used once, at the end."
- **Deeper:** Choosing on test data would make the test score optimistic (it would be used for training decisions).
- **Evidence:** src/train.py uses only `train` for experiments A–D; test only in step E.
- **Follow-up:** "What is nested cross-validation?" → an outer CV loop to estimate the performance of the whole selection procedure.
- **Don't claim:** nested cross-validation (not done).

**G12. Was the search over settings exhaustive?**
- **Say:** "No. It was sequential: first the number of inputs, then 8 network combinations, then activation, then optimizer. A full search of every combination would be more thorough but slower. Picking the best of many options on the same folds also makes the winning score a bit optimistic."
- **Deeper:** Selecting the max of many noisy scores is biased upwards ('winner's curse').
- **Evidence:** Seed 42 CV F1 0.767 vs 5-seed average 0.738.
- **Follow-up:** "How would you fix it?" → nested CV, several seeds, or a fresh validation set.
- **Don't claim:** that the search was exhaustive or unbiased.
---
## H. Evaluation

**H1. What is accuracy, and what is yours?**
- **Say:** "The share of students predicted correctly: 121 of 130, so 93.1%."
- **Deeper:** Accuracy treats both error types equally.
- **Maths:** (TP + TN) / N = (15 + 106) / 130.
- **Evidence:** Confusion matrix [[106, 4], [5, 15]].
- **Follow-up:** "Is 93% good?" → see H11.
- **Don't claim:** that accuracy is the most important metric here.

**H2. Precision?**
- **Say:** "Of the students flagged at risk, the share that really failed: 15 of 19, so 78.9%."
- **Deeper:** Low precision = many false alarms = wasted teacher time.
- **Maths:** TP / (TP + FP).
- **Evidence:** 15 / (15 + 4).
- **Follow-up:** "Which model has the highest precision?" → decision tree, 0.875 on test.
- **Don't claim:** precision for the pass class.

**H3. Recall?**
- **Say:** "Of the students who really failed, the share we flagged: 15 of 20, so 75%. That's the most important number for an early-warning system."
- **Deeper:** Recall is also called sensitivity or true-positive rate.
- **Maths:** TP / (TP + FN).
- **Evidence:** 15 / (15 + 5).
- **Follow-up:** "How to raise recall?" → lower the 0.5 threshold.
- **Don't claim:** that recall 0.75 is high — 1 in 4 is missed.

**H4. F1?**
- **Say:** "The balance of precision and recall, their harmonic mean: 0.769."
- **Deeper:** The harmonic mean punishes imbalance between P and R more than the arithmetic mean.
- **Maths:** 2PR / (P + R) = 2 × 0.789 × 0.75 / 1.539.
- **Evidence:** Test F1 0.769; CV 0.767 (seed 42) / 0.738 (5 seeds).
- **Follow-up:** "Why F1 and not recall alone?" → recall alone is maximised by flagging everyone.
- **Don't claim:** that F1 includes true negatives.

**H5. Macro-F1?**
- **Say:** "The average of the F1 for 'pass' and the F1 for 'at risk', so both classes count equally: 0.864 on test."
- **Deeper:** Macro-F1 = (0.959 + 0.769)/2; weighted-F1 would weight by class size.
- **Evidence:** Test macro-F1 0.864.
- **Follow-up:** "Why do you choose by at-risk F1, not macro?" → the at-risk class is the goal.
- **Don't claim:** that macro-F1 was used for selection.

**H6. ROC-AUC?**
- **Say:** "If you pick one failing and one passing student at random, it's the chance the model gives the failing one the higher probability. Ours is 0.952 on test, where 1 is perfect and 0.5 is guessing."
- **Deeper:** ROC = true-positive rate vs false-positive rate for every threshold; AUC summarises it independent of 0.5.
- **Evidence:** Test ROC-AUC 0.952; CV 0.969.
- **Follow-up:** "Why is AUC high but F1 lower?" → ranking is good; the 0.5 threshold decides F1.
- **Don't claim:** that AUC 0.95 means 95% accuracy.

**H7. Read your confusion matrix.**
- **Say:** "106 passing students correctly predicted pass, 15 failing students caught, 4 false alarms, 5 missed."
- **Deeper:** Rows = truth, columns = prediction (scikit-learn convention).
- **Evidence:** [[106, 4], [5, 15]].
- **Follow-up:** "Which cell would you reduce first?" → the 5 missed students.
- **Don't claim:** mixed-up rows/columns.

**H8. Which error is worse, a false positive or a false negative?**
- **Say:** "A false negative, a missed failing student, is worse here: they get no help. A false alarm costs a conversation. So recall matters most, and a school could lower the 0.5 threshold to catch more."
- **Deeper:** The relative cost depends on the school's resources; that sets the threshold.
- **Evidence:** Test: 4 FP, 5 FN.
- **Follow-up:** "So what threshold would you choose?" → one agreed with the school, tuned on validation data.
- **Don't claim:** that the threshold was tuned for this.

**H9. Who are the 5 missed students?**
- **Say:** "Four were borderline: mid-year grades of 8–12 and a final grade of 8 or 9. One had 10 and 10, then scored 1, probably a dropout."
- **Deeper:** Borderline students sit near the decision boundary where any model is uncertain.
- **Evidence:** Missed: (G1, G2, G3) = (11, 12, 9), (9, 9, 9), (10, 8, 9), (8, 9, 8), (10, 10, 1).
- **Follow-up:** "Could any input have caught them?" → not reliably with this data.
- **Don't claim:** that the model can catch dropouts.

**H10. Why not report accuracy only?**
- **Say:** "Because 84.6% is free: always saying 'pass' gets that. F1 and recall show whether we actually find failing students."
- **Deeper:** Metrics must reflect the cost of each error; with imbalance, accuracy hides failures.
- **Evidence:** Always 'pass': accuracy 0.846, F1 0.
- **Follow-up:** "What would balanced accuracy be?" → mean of the two recalls ((0.964 + 0.75)/2 ≈ 0.86).
- **Don't claim:** that 93% means 93% of at-risk students are found.

**H11. Is 93.1% meaningful?**
- **Say:** "It's 8.5 points above always-pass and about 3 above the G2 rule. But the test set is small: one student is 0.8%. And retraining with other seeds gives 90–94%. So I'd say the true accuracy is about 92%, give or take."
- **Deeper:** A 95% interval for 121/130 is roughly 87%–97% (binomial); seed variation adds about ±1.2%.
- **Evidence:** 10-seed test range 0.900–0.938.
- **Follow-up:** "What's your best estimate of true accuracy?" → about 92%.
- **Don't claim:** that 93.1% is exact or guaranteed.

**H12. Why the 0.5 threshold?**
- **Say:** "It's the natural reading of a probability. I didn't tune it. A lower threshold would catch more at-risk students at the cost of more false alarms."
- **Deeper:** Probabilities above/below 0.5 map to the two classes; moving the cut-off trades recall for precision.
- **Evidence:** The app shows 'uncertain' within 15 points of 50%.
- **Follow-up:** "Why not tune it?" → tuning needs a validation set and an agreed cost of errors; left as future work.
- **Don't claim:** that 0.5 is optimal.

**H13. Is the model overfitting?**
- **Say:** "No clear signs. Cross-validation accuracy (0.925) and test accuracy (0.931) are close. The learning curve shows the validation loss flattening, not rising, and early stopping kept the best epoch."
- **Deeper:** Overfitting shows as a large train–test gap or rising validation loss.
- **Evidence:** CV accuracy 0.925, test 0.931; learning curve flat after epoch about 30.
- **Follow-up:** "Could it be underfitting?" → no: it matches simpler and larger models.
- **Don't claim:** that overfitting is impossible.

**H14. What is cross-validation, and why 5 folds?**
- **Say:** "Split the training students into 5 parts; train on 4, check on 1; repeat 5 times; average. Every training student is checked exactly once. Five is a common balance: each check part has about 104 students, 16 of them at risk."
- **Deeper:** CV reduces dependence on one lucky split and uses all training data for both training and checking.
- **Evidence:** FOLDS = StratifiedKFold(5, shuffle=True, random_state=42).
- **Follow-up:** "Why not 10 folds?" → each fold would have only 8 at-risk students.
- **Don't claim:** that CV replaces the test set.

**H15. Why is the fold-to-fold spread so big (±0.15 F1)?**
- **Say:** "Each fold has only about 16 at-risk students, so a couple of students change F1 a lot. That's why I compare averages and look at several seeds."
- **Deeper:** With n at-risk students per fold, one student changes recall by 1/n ≈ 6%.
- **Evidence:** Fold standard deviation of F1 about 0.14–0.16 in every experiment.
- **Follow-up:** "How to reduce it?" → repeated CV or more data.
- **Don't claim:** small differences as meaningful.

**H16. Did you test statistical significance?**
- **Say:** "Yes, for the test-set comparisons with McNemar's exact test: no significant differences. For address I used a likelihood-ratio test: not significant. I did not run significance tests on every CV comparison; I used the seed spread as a guide."
- **Deeper:** McNemar: paired test on the same students; likelihood-ratio: nested logistic models.
- **Evidence:** McNemar p ≥ 0.34; address LR p = 0.69 and 0.55.
- **Follow-up:** "What would you use for CV comparisons?" → a corrected paired t-test over repeated folds.
- **Don't claim:** significance for anything not tested.
---
## I. Application and deployment

**I1. How does the app make a prediction?**
- **Say:** "It loads the saved preprocessor and network once. For the entered student it applies exactly the training preprocessing (transform only), keeps the 5 columns, runs the network, and shows the probability with PASS or AT RISK."
- **Deeper:** Same code path as training: FEATURES order → preprocessor.transform → network.predict → threshold.
- **Evidence:** `risk()` in `app.py`.
- **Follow-up:** "What if someone enters nonsense?" → widgets only allow valid values.
- **Don't claim:** that the app retrains.

**I2. How was the model saved?**
- **Say:** "Three files: the fitted preprocessor (`preprocessor.joblib`), the Keras model (`dnn.keras`), and a plain copy of the weights (`dnn_weights.npz`) for other Keras versions."
- **Deeper:** joblib pickles the fitted scikit-learn pipeline; Keras saves architecture + weights + optimizer state.
- **Evidence:** models/ folder; written by src/train.py.
- **Follow-up:** "Why both .keras and .npz?" → see I3.
- **Don't claim:** that the files work with any library version (the .keras file doesn't).

**I3. Why do you also save the weights separately?**
- **Say:** "Kaggle's older Keras couldn't open the .keras file saved by my newer Keras. The weights file lets any version rebuild the identical network. A test confirms the predictions are identical."
- **Deeper:** Newer Keras writes extra initialiser settings ('input_axes') that Keras 3.13 rejects.
- **Evidence:** Kaggle error: "HeNormal.__init__() got an unexpected keyword argument 'input_axes'"; test: portable copy identical (max diff 0.0).
- **Follow-up:** "Is the preprocessor portable?" → it is refitted on Kaggle and checked identical.
- **Don't claim:** that .keras files are version-proof.

**I4. Does the app retrain anything?**
- **Say:** "No. It only loads the saved files, and caches them so they load once."
- **Deeper:** @st.cache_resource keeps the loaded model in memory across interactions.
- **Evidence:** app.py `load_models()`.
- **Follow-up:** "How fast is a prediction?" → milliseconds.
- **Don't claim:** online learning.

**I5. How does the app validate inputs?**
- **Say:** "Sliders and dropdowns only allow values from the dataset's codebook ranges. Absences above 32 (the training maximum) show a warning that the estimate is less reliable."
- **Deeper:** Validation at the input layer prevents impossible values reaching the model.
- **Evidence:** SLIDERS ranges and dropdown options in app.py.
- **Follow-up:** "What about valid but unusual inputs?" → the absences warning.
- **Don't claim:** that every unusual input is caught.

**I6. What does "chance of failing 57%" mean to a teacher?**
- **Say:** "The model's estimate is that a student like this fails a bit more than half the time. It's above 50%, so flagged at risk, but close to 50%, so the app says to treat it as uncertain."
- **Deeper:** Without calibration a 57% is best read as 'more likely than not, but close'.
- **Evidence:** Demo: G1 = 9, G2 = 9, no higher, MS → 57% AT RISK.
- **Follow-up:** "How would you check calibration?" → a reliability plot on held-out data.
- **Don't claim:** that 57% is a certainty, or that the probabilities are calibrated (not tested).

**I7. What does "what pushed this result" show?**
- **Say:** "For each input the model uses that differs from a typical student, it puts that input back to typical, predicts again, and shows how much the chance changed."
- **Deeper:** This is occlusion (a simple, model-agnostic explanation); it measures the effect of one input at a time.
- **Evidence:** app.py 'What pushed this result'.
- **Follow-up:** "Is that SHAP?" → no; SHAP averages over many combinations.
- **Don't claim:** that it shows causal effects.

**I8. Why does Kaggle show 92.3% and your app 93.1%?**
- **Say:** "Kaggle's notebook retrained a new network with different library versions, which changes the random starting weights. The app's saved model gives 93.1% on Kaggle too; I checked, and the probabilities are identical. The retrained Kaggle model differs on 7 borderline students, net one student."
- **Deeper:** A seed fixes random numbers within one library version; other versions draw differently.
- **Evidence:** `results/reproducibility_differences.csv`; same test fingerprint.
- **Follow-up:** "Is that acceptable?" → yes: within the 90–94% seed range, same test students.
- **Don't claim:** "Kaggle is wrong" or "93.1% is the only possible result".

**I9. Which model is in the app?**
- **Say:** "The one trained by `python -m src.train` on all 519 training students with seed 42: 93.1% test accuracy, 15 of 20 caught."
- **Deeper:** Trained once on all 519 training students after all choices; saved by src/train.py.
- **Evidence:** results.json; tests confirm 121/130 and 15/20.
- **Follow-up:** "Could you retrain it now and get the same?" → yes, on the same versions (shown in notebook section 7).
- **Don't claim:** that it is the Kaggle-retrained model.

**I10. Could it be deployed for real?**
- **Say:** "Technically it could be put online with Streamlit, but it would need retraining on that school's data, consent and data-protection rules, a fairness check, and teachers using it only to start conversations."
- **Deeper:** Deployment needs monitoring, retraining on local data, privacy and fairness review.
- **Evidence:** LIMITATIONS.md.
- **Follow-up:** "What would you monitor?" → accuracy and recall each term, per school.
- **Don't claim:** that it is deployment-ready.
---
## J. Research-level questions

**J1. Isn't G2 target leakage?**
- **Say:** "No. Leakage means using information that wouldn't be available when you make the prediction. G1 and G2 are known after the 1st and 2nd terms, before the final grade. But it does limit the use: the model is a mid-year warning."
- **Deeper:** Target leakage = using the target or information created from it; G1/G2 are earlier measurements, not derived from G3.
- **Evidence:** Without G1 and G2 the model is no better than always-pass.
- **Follow-up:** "Then why is it so accurate?" → because mid-year grades predict final grades well.
- **Don't claim:** that grades are unrelated to the target.

**J2. Does the model just learn the previous grades?**
- **Say:** "Mostly, yes. Permutation importance on the test set shows shuffling G2 drops accuracy by about 10 points and G1 by 3.5. Failures, school and higher change it by under 1 point. For borderline students those extra inputs can tip the decision."
- **Deeper:** Permutation importance measures how much performance drops when one input is shuffled.
- **Evidence:** `experiments_extra.json` → permutation_importance.
- **Follow-up:** "Then why keep the other 3 inputs?" → they were chosen by the rule; they matter for borderline students.
- **Don't claim:** that the model learned deep insights beyond grades.

**J3. Can this generalise to another school or university?**
- **Say:** "Not without retraining. It learned from two Portuguese secondary schools in 2005–06. Grading scales, school differences and student populations all differ elsewhere."
- **Deeper:** This is a domain shift problem: different populations change the data distribution.
- **Evidence:** Data from 2 schools, 2005–06 only.
- **Follow-up:** "How would you test it?" → evaluate on another school's data.
- **Don't claim:** transferability.

**J4. Is 649 rows enough?**
- **Say:** "For this small network, yes, with care: few inputs, dropout and early stopping. It's not enough to learn from many weak features. Adding inputs made results worse."
- **Deeper:** Rule of thumb: you want many more examples than parameters; here about 2 per parameter, balanced by regularisation.
- **Evidence:** 20 or all inputs scored worse (0.65–0.67) than 5 (0.77).
- **Follow-up:** "How much data would let you use all features?" → unknown; thousands of students.
- **Don't claim:** that 649 rows are plenty.

**J5. Is the DNN better than the decision tree?**
- **Say:** "No significant difference: McNemar p = 1.0 on test, and similar CV F1 (0.767 vs 0.755). The tree has higher precision; the DNN has higher recall in cross-validation."
- **Deeper:** Different strengths: the tree is more interpretable and precise, the DNN ranks better (AUC).
- **Evidence:** McNemar p = 1.0; CV F1 0.767 vs 0.755.
- **Follow-up:** "Which would you pick?" → see J11.
- **Don't claim:** a winner.

**J6. Is address a proxy for socioeconomic status?**
- **Say:** "Partly. Rural students more often attend MS, have less-educated parents and have less internet. The model doesn't use address, but it uses school, which carries some of the same background information."
- **Deeper:** Proxy variables carry protected or sensitive information indirectly.
- **Evidence:** MS: 54% rural vs 20%; mother's education 2.13 vs 2.75; internet 63% vs 84%.
- **Follow-up:** "So is school also a proxy?" → yes.
- **Don't claim:** that excluding address removes the bias.

**J7. Could the model create unfair outcomes?**
- **Say:** "Yes, potentially. A student at MS could be flagged partly because of their school. That's why it should only be used to offer help, never to make decisions, and why a fairness check by school, sex and address would be the next step."
- **Deeper:** Fairness metrics (e.g. recall per group) would show whether one group is flagged more often for the same risk.
- **Evidence:** Not tested: no per-group (school, sex, address) error rates were computed. School's link to background is in `eda_summary.json` → school_profile.
- **Follow-up:** "How would you measure it?" → compare false-positive and recall rates by school/sex/address.
- **Don't claim:** that the model is fair. That hasn't been tested.

**J8. What would you improve with more data?**
- **Say:** "Earlier signals, like attendance over time and assignment marks, so it can warn before G1. More schools and years to test generalisation. Nested cross-validation with many seeds, a tuned threshold, calibration and fairness checks."
- **Deeper:** Earlier features make earlier warnings; more data allows more inputs without overfitting.
- **Evidence:** Without grades F1 is only 0.26–0.38 — the current features can't warn early.
- **Follow-up:** "Which single new feature would help most?" → attendance over time or early assignment marks.
- **Don't claim:** that these would certainly help.

**J9. What if school were removed?**
- **Say:** "I expect almost no loss, because permutation importance shows the model barely relies on it once grades are known. I haven't run that exact test, so it's a suggestion."
- **Deeper:** Removing a feature with near-zero permutation importance usually costs little.
- **Evidence:** Permutation importance of school: accuracy drop 0.006.
- **Follow-up:** "Why not test it now?" → it's a quick follow-up: same experiment as 'add one', in reverse.
- **Don't claim:** a tested result.

**J10. What are the main limitations of your research?**
- **Say:** "Small, old data from two schools; reliance on mid-year grades; a small test set; results sensitive to the random seed; a sequential settings search; and the fairness of using school."
- **Deeper:** Each limitation is documented with evidence in LIMITATIONS.md.
- **Evidence:** LIMITATIONS.md.
- **Follow-up:** "Which limitation worries you most?" → reliance on mid-year grades.
- **Don't claim:** that the model has no weaknesses.

**J11. If you had to choose one model for a real school, which would it be?**
- **Say:** "Honestly, a simple one, like logistic regression or the DNN with a tuned threshold, chosen together with the school based on how many false alarms they can handle. The accuracy is the same; the threshold matters more than the model."
- **Deeper:** When models tie, prefer the simplest, most interpretable one; tune the threshold to the school's priorities.
- **Evidence:** All models within noise (section 6 of EXPERIMENTS_AND_RESULTS.md).
- **Follow-up:** "Then why build a DNN?" → the course is about DNNs; the comparison is part of the result.
- **Don't claim:** that the DNN is the obvious choice for production.

**J12. What did you learn from this project?**
- **Say:** "That evaluation matters more than model complexity: imbalance, leakage, honest comparisons and random-seed noise. A complex model gave no benefit over simple ones here, and I can show that with evidence."
- **Deeper:** The most valuable parts were the baselines, the leakage checks and the seed analysis.
- **Evidence:** EXPERIMENTS_AND_RESULTS.md.
- **Follow-up:** "What would you do differently?" → nested CV and multiple seeds from the start.
- **Don't claim:** that complexity improved results.

**J13. Are your probabilities calibrated?**
- **Say:** "I haven't tested calibration, so I treat them as rankings rather than exact chances. A calibration plot would be the next step."
- **Deeper:** Calibration = when the model says 60%, about 60% of such students fail.
- **Evidence:** Not tested.
- **Follow-up:** "How would you calibrate?" → Platt scaling or isotonic regression on a validation set.
- **Don't claim:** calibrated probabilities.

**J14. Could the same student be in both training and test?**
- **Say:** "Not within the Portuguese file: each row is one student and the split has no overlap. That would only be a risk if the Maths file were added, which is why I didn't combine them by default."
- **Deeper:** Within one file, each row is a distinct student enrolment; the split assigns each row to exactly one side.
- **Evidence:** The test check "no train/test overlap".
- **Follow-up:** "What about students with identical profiles?" → 12 rows share profiles, but they are different rows with different grades.
- **Don't claim:** that duplicates of people were checked beyond rows.

**J15. How would you defend this project in one sentence?**
- **Say:** "A carefully evaluated, leakage-free neural network that predicts failing students with 93% accuracy from mid-year grades, honestly shown to be as good as, not better than, simpler models."
- **Deeper:** The sentence combines the result, the method quality and the honest comparison.
- **Evidence:** 93.1% test accuracy; no leakage (tests); tie with baselines (McNemar).
- **Follow-up:** "What's the one thing you're proudest of?" → the honest evaluation.
- **Don't claim:** 'best model' or 'state of the art'.

## K. The professor's checklist questions

**K1. Why did you choose this dataset?**
- **Say:** "It's the standard UCI Student Performance dataset, and I took the larger of its two files, Portuguese: 649 students vs 395 in Maths. That gives a bigger test set (130 vs 79) and fewer unexplained zero grades (15 vs 38). I also tested my model on Maths: a one-line rule 'fail if G2 < 10' beats the network there, while on Portuguese the network beats the rule."
- **Deeper:** One test student is worth 0.8% of accuracy on Portuguese vs 1.3% on Maths.
- **Maths:** CV accuracy, Maths: rule 0.924 vs DNN 0.889–0.902; Portuguese: DNN 0.915–0.925 vs rule 0.896.
- **Evidence:** `results/subject_comparison.json`; figures `1_dataset/`.
- **Follow-up:** "Why not merge both?" → 382 students are in both files with no ID (leakage risk) and the subjects are different targets.
- **Don't claim:** that Maths gave a worse F1 (its F1 is higher because a third of students fail).

**K2. Which model did you use?**
- **Say:** "A Keras feed-forward network, 5 → 16 → 8 → 1: ReLU hidden layers with He initialisation and 40% dropout, a sigmoid output, 241 parameters. Adam with learning rate 0.01, binary cross-entropy, batch 32, early stopping. I also built a regression version with a linear output and MSE loss."
- **Deeper:** Compared against logistic regression, decision tree, random forest, SVM (classification) and linear regression (regression).
- **Maths:** 5×16+16 = 96, 16×8+8 = 136, 8+1 = 9.
- **Evidence:** notebook sections 6, 11.
- **Follow-up:** "Is it better than the others?" → statistically tied (McNemar p ≥ 0.34).
- **Don't claim:** that the DNN is the best model.

**K3. Did you implement both regression and classification?**
- **Say:** "Yes. Classification predicts pass / at risk and powers the app: 93.1% test accuracy. Regression predicts the mark G3 with the same network, but a linear output and MSE loss: on the test students it's off by 1.21 marks on average with R² 0.76. Linear regression does better (CV MAE 0.80 vs 1.10), because G3 is nearly a straight line of G2."
- **Deeper:** Read as pass/fail, the regression catches 19 of 20 at-risk students but with precision 0.49, so classification is the better tool for a warning system.
- **Maths:** MAE = mean |y − ŷ|; RMSE = √mean (y − ŷ)²; R² = 1 − SSE/SST.
- **Evidence:** EXPERIMENTS_AND_RESULTS.md section 11.2; `6_evaluation/regression.png`.
- **Follow-up:** "Why is the DNN worse at regression?" → its settings were tuned for classification, and the relationship is almost linear.
- **Don't claim:** that the regression network beats linear regression.

**K4. What do the graphs tell?**
- **Say:** "The grade distribution shows only 15.4% fail, so the data is imbalanced. The G2-vs-G3 scatter shows G2 almost decides the final grade (r = 0.92). The information-score chart picks G2, G1, failures, school and higher-education plans. The learning curve shows the best epoch 36 of 56, and training loss above validation loss because of dropout. The confusion matrix: 106 correct passes, 15 of 20 caught, 4 false alarms, 5 missed. The comparison and ROC graphs show all models are about equal (AUC 0.92–0.96)."
- **Deeper:** Permutation importance confirms the model relies on G2 then G1.
- **Evidence:** notebook sections 3–12; NOTEBOOK_EXPLAINED.md.
- **Follow-up:** "Which graph matters most?" → the confusion matrix, because it shows the real mistakes.
- **Don't claim:** that a graph shows causation.

**K5. Was the data balanced? How did you handle it?**
- **Say:** "No: 549 pass, 100 fail (84.6 / 15.4%). Always saying 'pass' already gets 84.6%. I handled it with a stratified split and stratified folds, choosing settings by F1 instead of accuracy, and reporting precision, recall, macro-F1 and ROC-AUC. I also tested class weights (3.24 for at risk, 0.59 for pass); they tied with no weights and did not raise recall, so I kept the simpler model."
- **Deeper:** Class weight = n ÷ (2 × class size), so both classes contribute equally to the loss.
- **Evidence:** EXPERIMENTS_AND_RESULTS.md 11.1: F1 0.729 vs 0.738, recall 0.72 vs 0.735.
- **Follow-up:** "Why not SMOTE?" → only 80 failing training students; synthetic copies risk overfitting. Not tested.
- **Don't claim:** that you oversampled, or that class weights helped.

**K6. Did the dataset have missing or duplicated values?**
- **Say:** "I checked with pandas: 0 missing values and 0 duplicate rows, so nothing to impute or remove. I also checked outliers: 21 students have more than 15 absences, but they're real and fail more often (24% vs 15%), so I kept them and scaled the column."
- **Deeper:** The 15 students with G3 = 0 were also kept: they are real outcomes (likely dropouts), not errors.
- **Evidence:** `audit()` output, notebook section 4.1; `2_eda/outliers_absences.png`.
- **Follow-up:** "What would you do if there were missing values?" → median for numbers, most frequent for categories, fitted on training data only.
- **Don't claim:** that you removed outliers.

**K7. Why ReLU?**
- **Say:** "ReLU = max(0, z): cheap, and its gradient is 1 for positive values, so it doesn't vanish like sigmoid's. It pairs with He initialisation. It had the top CV F1 (0.767)."
- **Deeper:** Differences between ReLU, sigmoid and Leaky ReLU are within seed noise.
- **Maths:** ReLU′(z) = 1 if z > 0, else 0; sigmoid′(z) ≤ 0.25.
- **Evidence:** `5_experiments/design_checks.png`.
- **Follow-up:** "Any downside?" → dead neurons; we have 1 of 8 in layer 2.
- **Don't claim:** that ReLU was clearly the best.

**K8. Why not sigmoid or Leaky ReLU?**
- **Say:** "I tested both. Sigmoid in the hidden layers scored 0.762 vs 0.767, and Leaky ReLU 0.744 with seed 42, or 0.734 vs 0.738 averaged over 5 seeds: both ties. I kept ReLU as the simplest standard choice. Sigmoid is still used at the output, because it gives a 0–1 probability. Only tanh was clearly worse (0.684)."
- **Deeper:** Leaky ReLU keeps 0.2·z for negative z, which avoids dead neurons, but there was only one to fix.
- **Evidence:** EXPERIMENTS_AND_RESULTS.md 11.1; `leaky_relu_and_class_weights.png`.
- **Follow-up:** "So why not Leaky ReLU?" → no measurable gain, and ReLU is simpler.
- **Don't claim:** that sigmoid or Leaky ReLU are worse.

**K9. Did you use He (Kaiming) initialisation?**
- **Say:** "Yes, `kernel_initializer='he_normal'`: weights drawn from a normal distribution with standard deviation √(2 / inputs). It keeps the signal's size stable through ReLU layers, which zero half their inputs. All-zero weights would make every neuron identical."
- **Deeper:** ReLU outputs 0 for about half its inputs, so the variance is doubled at the start to compensate (Kaiming He et al., 2015).
- **Maths:** Var(w) = 2 / fan_in; for hidden layer 1, fan_in = 5 → std ≈ 0.63.
- **Evidence:** `src/model.py`.
- **Follow-up:** "Xavier/Glorot?" → suited to tanh/sigmoid (Var = 1 / fan_avg).
- **Don't claim:** that you compared initialisers (not tested).

**K10. Which validation did you use?**
- **Say:** "Stratified 5-fold cross-validation on the 519 training students for every choice: train on 4/5, score on 1/5, five times, average. The 130 test students were used once at the end. Inside training, early stopping uses a 15% validation split."
- **Deeper:** The fold-to-fold spread of F1 is large (about ±0.15), because each fold has only 16 failing students; that is why seeds were also compared.
- **Evidence:** `FOLDS` in `src/train.py`; all `cv_*` results.
- **Follow-up:** "Why stratified?" → each fold keeps 15% failing students.
- **Don't claim:** nested cross-validation.

**K11. What does the heatmap tell?**
- **Say:** "Correlations between the number columns on training students. G1 and G2 are strongly linked (0.86) and with G3 (0.83, 0.92); failures are negative with grades (about −0.40); mother's and father's education (0.64) and weekday/weekend alcohol (0.61) are related. The rest is weak."
- **Deeper:** Pearson correlation measures straight-line relationships only, so mutual information was used for feature selection.
- **Evidence:** `2_eda/correlation_heatmap.png`.
- **Follow-up:** "Does correlation mean it causes failing?" → no.
- **Don't claim:** causation.

**K12. Is there multicollinearity? Which column did you drop?**
- **Say:** "Some, between G1 and G2 (0.86). The VIF is 4.05 and 4.03, below the usual threshold of 5, and all others are under 2. So I dropped none for that reason. It affects interpreting weights, not prediction, and both help: shuffling G1 still drops test accuracy by 3.5 points. G3 isn't an input because it's the target."
- **Maths:** VIF = 1 / (1 − R²) of a column regressed on the others.
- **Evidence:** notebook section 3.5.
- **Follow-up:** "Why not drop G1?" → it still adds information.
- **Don't claim:** that there is no correlation.

**K13. How many records are there?**
- **Say:** "649 students, 33 columns: 32 inputs plus G3. 519 training and 130 test, with 80 and 20 failing students."
- **Deeper:** The 130 test students include only 20 at-risk ones, so each one moves recall by 5 points.
- **Evidence:** test "649 students, 32 inputs".
- **Follow-up:** "Is that enough for a DNN?" → only for a small one, which is why it has 241 parameters.
- **Don't claim:** that more data wasn't needed.

**K14. How many categorical columns (nominal and ordinal)?**
- **Say:** "17 nominal text columns: 13 binary (school, sex, address, famsize, Pstatus, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic) and 4 with several values (Mjob, Fjob, reason, guardian), all one-hot encoded. 10 ordinal columns already stored as ordered numbers (Medu, Fedu, traveltime, studytime, famrel, freetime, goout, Dalc, Walc, health), kept as numbers and scaled. 5 truly numeric: age, failures, absences, G1, G2."
- **Deeper:** One-hot uses `drop="if_binary"`: a yes/no column becomes a single 0/1 column; Mjob (5 values) becomes 5 columns.
- **Maths:** 17 + 10 + 5 = 32; after one-hot encoding there are 45 columns.
- **Evidence:** `CATEGORICAL` and `NUMERIC` in `src/data.py`.
- **Follow-up:** "Why not one-hot the ordinal ones?" → their order is meaningful, and one-hot would throw it away.
- **Don't claim:** that ordinal columns were one-hot encoded.

**K15. Why did you apply scaling?**
- **Say:** "The ranges differ: absences 0–32, grades 0–20, ratings 1–5, yes/no 0–1. Unscaled, big-range columns dominate the first gradient steps and training is slow and unstable. StandardScaler: (value − training mean) ÷ training standard deviation, fitted on training students only, so nothing leaks from the test set."
- **Deeper:** One-hot columns (0/1) are not scaled; only the 15 number columns are.
- **Maths:** z = (x − μ) / σ; e.g. G1 = 9 → (9 − 11.45) / 2.72 = −0.90.
- **Evidence:** test "scaler learned from training students only".
- **Follow-up:** "Why not min-max scaling?" → either works; standardising is the usual choice for networks and less affected by the absences tail.
- **Don't claim:** that scaling changes tree models (it doesn't matter for them).
