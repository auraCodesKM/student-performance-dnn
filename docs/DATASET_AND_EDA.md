# The dataset and exploratory data analysis (EDA)

All numbers were recalculated from the CSV files with `python -m src.eda`, which saves them to `results/eda_summary.json`. The graphs are drawn by `python -m src.figures` into `results/figures/`.

## 1. Source

- **Dataset:** *Student Performance*, UCI Machine Learning Repository, dataset 320. DOI 10.24432/C5TG7T, licence CC BY 4.0.
- **Paper:** P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance", FUBUTEC 2008.
- **Collected:** 2005–06 at two Portuguese secondary schools, Gabriel Pereira (**GP**) and Mousinho da Silveira (**MS**), from school reports and student questionnaires.
- **Why two files:** the same questionnaire was linked to two subjects' grades, Portuguese language (`student-por.csv`) and Mathematics (`student-mat.csv`). Each row is one student in one subject.

## 2. The 33 columns

| # | Column | Meaning (codebook) | Type | Group |
|---|---|---|---|---|
| 1 | school | GP = Gabriel Pereira, MS = Mousinho da Silveira | category | Academic |
| 2 | sex | F / M | category | Demographic |
| 3 | age | 15–22 | number | Demographic |
| 4 | address | U = urban, R = rural | category | Demographic |
| 5 | famsize | LE3 = 3 or fewer, GT3 = more than 3 | category | Demographic |
| 6 | Pstatus | parents T = living together, A = apart | category | Demographic |
| 7 | Medu | mother's education: 0 none, 1 primary (4th grade), 2 5th–9th grade, 3 secondary, 4 higher | number (ordered) | Demographic |
| 8 | Fedu | father's education (same scale) | number (ordered) | Demographic |
| 9 | Mjob | mother's job: teacher, health, services, at_home, other | category | Demographic |
| 10 | Fjob | father's job (same options) | category | Demographic |
| 11 | reason | reason for choosing the school: home, reputation, course, other | category | Academic |
| 12 | guardian | mother, father, other | category | Demographic |
| 13 | traveltime | 1 under 15 min, 2 15–30 min, 3 30 min–1 h, 4 over 1 h | number (ordered) | Academic |
| 14 | studytime | weekly: 1 under 2 h, 2 2–5 h, 3 5–10 h, 4 over 10 h | number (ordered) | Academic |
| 15 | failures | past class failures, 0–3 (3 means 3 or more) | number | Academic |
| 16 | schoolsup | extra educational support (yes/no) | category | Academic |
| 17 | famsup | family educational support (yes/no) | category | Academic |
| 18 | paid | extra paid classes in the subject (yes/no) | category | Academic |
| 19 | activities | extra-curricular activities (yes/no) | category | Social |
| 20 | nursery | attended nursery school (yes/no) | category | Academic |
| 21 | higher | wants to take higher education (yes/no) | category | Academic |
| 22 | internet | internet access at home (yes/no) | category | Social |
| 23 | romantic | in a romantic relationship (yes/no) | category | Social |
| 24 | famrel | quality of family relationships, 1 very bad – 5 excellent | number (ordered) | Social |
| 25 | freetime | free time after school, 1–5 | number (ordered) | Social |
| 26 | goout | going out with friends, 1–5 | number (ordered) | Social |
| 27 | Dalc | workday alcohol consumption, 1–5 | number (ordered) | Behavioural |
| 28 | Walc | weekend alcohol consumption, 1–5 | number (ordered) | Behavioural |
| 29 | health | current health, 1 very bad – 5 very good | number (ordered) | Behavioural |
| 30 | absences | number of school absences, 0–93 | number | Behavioural |
| 31 | G1 | 1st period grade, 0–20 | number | Academic |
| 32 | G2 | 2nd period grade, 0–20 | number | Academic |
| 33 | **G3** | **final grade, 0–20 (the target)** | number | – |

**In the code:**
- **17 categories:** `CATEGORICAL` in `src/data.py`, one-hot encoded.
- **15 numbers:** `NUMERIC`, standardised.
- **Target:** `at_risk = 1` if G3 < 10, else 0 (`load_data()` in `src/data.py`).

## 3. Portuguese vs Mathematics (recalculated)

| | Portuguese | Mathematics |
|---|---|---|
| Rows (students) × columns | **649 × 33** | 395 × 33 |
| Fail (G3 < 10) | 100 (**15.4%**) | 130 (32.9%) |
| G3 = 0 | **15** | 38 |
| ...of which have 0 absences | 15 (all) | 38 (all) |
| Missing values / duplicate rows | 0 / 0 | 0 / 0 |
| Students per school | GP 423, MS 226 | GP 349, MS 46 |
| Mean final grade | 11.91 | 10.42 |
| Accuracy of the rule "AT RISK if G2 < 10" | 89.7% | 91.9% |
| Correlation of G1, G2 with G3 | 0.83, 0.92 | 0.80, 0.91 |

![Portuguese vs Maths](../results/figures/1_dataset/dataset_comparison.png)

**Students in both files.**
- The dataset authors' R script matches students across the two files on 13 personal columns (school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, nursery, internet). This gives **382 matches**, which we reproduced.
- **Caveat:** the match is approximate. 12 Portuguese rows share their 13-column profile with another row, so a few matches may be different people with identical profiles.
- **The two grades disagree:** for these 382 students, the Portuguese and Maths final grades correlate only **0.48**. 23 fail both subjects, **104 fail Maths only**, and 9 fail Portuguese only.

**Why we used Portuguese:**
1. **More students** (649 vs 395). A neural network has many parameters and benefits from more examples.
2. **A bigger test set** (130 vs 79). One student is 0.8% of test accuracy instead of 1.3%.
3. **Fewer unexplained zeros** (15 vs 38). A grade of 0 together with 0 absences suggests the student dropped out or missed the exam, which no input can predict.
4. **More MS students** (226 vs 46), so the school effect can actually be learned.

5. **Tested with the model** (`python -m src.experiments subjects`, saved in `results/subject_comparison.json`). With the same code and settings on each file:
   - **On Maths** the one-line rule "AT RISK if G2 < 10" beats the network in cross-validation: accuracy 0.924 vs 0.889–0.902, F1 0.892 vs 0.834–0.859.
   - **On Portuguese** the network beats the rule on accuracy: 0.915–0.925 vs 0.896.
   - The reason: in Maths, 93.8% of the failing students already had G2 < 10 (89.0% in Portuguese), so there is little left for a model to learn.
   - Full reasoning: `WHY_PORTUGUESE.md`.

**Why we did not combine the files:**
1. **Different targets.** Passing Maths and passing Portuguese are different questions; 104 of the shared students fail one subject but pass the other.
2. **Leakage risk.** With no student ID, the same person could appear in training (as a Maths row) and in the test set (as a Portuguese row).
3. **What actually happens if you do it:** `EXPERIMENTS_AND_RESULTS.md`, section "Combining subjects", tests it with the overlapping students removed from training.

## 4. Data quality

| Check | Result | Decision |
|---|---|---|
| Missing values | 0 | Nothing to fill in |
| Duplicate rows | 0 | Nothing to remove |
| Values outside the codebook ranges | none | Nothing to fix |
| G3 = 0 (15 students, all with 0 absences) | Likely dropouts or missed final exam | **Kept**: they are real fails, and removing them would hide the hardest cases |
| Absences | Skewed (skew 2.0, max 32); 21 students above the 1.5 × IQR fence | **Kept**: real students, not errors. Standardised. (Not used by the final model anyway.) |
| Failures | 549 have 0, 70 have 1, 16 have 2, 14 have 3. The "outliers" by IQR are simply all non-zero values | Kept: it is a count, and non-zero values are exactly the informative ones |
| Age | 15–22; only 9 students older than 19 | Kept |

## 5. Class imbalance

- **15.4% fail:** 100 of 649 students; 80 of 519 in training and 20 of 130 in test.
- **Consequence:** a model that always says "pass" is 84.6% accurate but useless. So we compare models with **F1, precision and recall for the at-risk class**, not accuracy alone.
- **What we did:** stratified splitting, so every fold and the test set keep about 15% at risk, and choosing settings by F1.
- **What we did not do:** class weights or oversampling (SMOTE). The current model already reaches recall of about 0.7–0.8 in cross-validation, and keeping the training data unchanged is simpler to explain.
- **Limitation:** 20 at-risk test students is a small number; one student is 5% of recall.

## 6. Relationships with the target (training students)

**Correlation of each number column with at_risk (1 = fail):**

| Strongest | | Weak (between −0.1 and 0.1) |
|---|---|---|
| G2 −0.59, G1 −0.56, failures +0.38 | studytime −0.17, Fedu −0.15, Medu −0.14, Dalc +0.12, Walc +0.12, age +0.11 | absences, freetime, goout, traveltime, health, famrel |

**Fail rate by category:**

| Category | Fail rate |
|---|---|
| School | MS 31% vs GP 7% |
| Wants higher education | no 46% vs yes 12% |
| Address | rural 21% vs urban 13% |
| Internet at home | no 21% vs yes 14% |
| Sex | male 19% vs female 13% |

![Fail rate by category](../results/figures/2_eda/risk_by_category.png)

## 7. Relationships between inputs (multicollinearity)

| Pair | Correlation |
|---|---|
| G1 – G2 | **0.86** |
| Medu – Fedu | 0.65 |
| Dalc – Walc | 0.62 |

- **Variance inflation factor (VIF)** = 1 / (1 − R²) when one column is predicted from all the others. G1 4.05 and G2 4.03; every other column is below 2. All are below the common warning level of 5.
- **Meaning:** G1 and G2 carry overlapping information. For prediction this is not an error (the network can use both). It only means the effect of each one separately cannot be interpreted cleanly.

![Correlation heatmap](../results/figures/2_eda/correlation_heatmap.png)

## 8. Unexpected or important relationships

**School as a proxy.** Compared with GP students, MS students:
- are more often rural: 54% vs 20%;
- have mothers with less education on average: 2.13 vs 2.75 on the 0–4 scale;
- have internet at home less often: 63% vs 84%;
- fail more often: 31% vs 7%.

So "school" partly stands in for socioeconomic background and location. This matters ethically (see `LIMITATIONS.md`).

**Address disappears once G2 is known:**

| G2 | Rural fail rate (students) | Urban fail rate (students) |
|---|---|---|
| ≤ 8 | 92% | 91% |
| 9 | 36% | 29% |
| 10 | 15% | 10% |
| ≥ 11 | 0% | 0.4% |

Rural students mostly fail more because they have lower grades and more often attend MS. Formal tests are in `EXPERIMENTS_AND_RESULTS.md`.

**Absences and G3 = 0.** Every student with G3 = 0 has 0 absences. This is the opposite of what you would expect, and it suggests these students stopped attending and were not recorded, or missed only the final exam. This is a data-recording artefact, not a real effect of absences.
