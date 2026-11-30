# Why the Portuguese dataset and not Maths: full reasoning with proof

> **Context prompt for Claude** (paste this together with this PDF):
> "This PDF explains why my DNN project uses the Portuguese file of the UCI Student Performance dataset instead of the Maths file. Teach it to me in simple English, using the numbers in it. Then ask me 5 cross-questions the way a strict professor would ('why not Maths?', 'why not combine them?', 'did you test it?', 'isn't the Maths F1 higher?'), and correct my answers. Tell me what I must not claim."

All numbers below were calculated from the data files with the project's own code:
- `python -m src.eda` saves the dataset facts to `results/eda_summary.json`;
- `python -m src.experiments` saves the combining test to `results/experiments_extra.json`;
- `python -m src.experiments subjects` saves the model comparison to `results/subject_comparison.json`.

---

## 1. The short version (say this)

> "The dataset comes as two files, Portuguese and Maths. I chose Portuguese because it has more students (649 vs 395), so the network has more to learn from and the test set is bigger (130 vs 79). It also has far fewer students with an unexplained final grade of 0 (15 vs 38), which look like dropouts that no input can predict. I didn't merge the two files: 382 students appear in both with no ID, and the two subjects are really different targets.
> I also tested my exact model on the Maths file. There, a one-line rule, 'at risk if the 2nd-period grade is below 10', beats the neural network, so a network adds nothing. On Portuguese, the network is more accurate than that rule."

---

## 2. In plain words

**Two files, same students, different subject.** The researchers gave the same questionnaire to students and recorded their grades in two subjects. So there is one file for Portuguese class and one for Maths class.

**More students = better learning and a fairer test.**
- A neural network learns from examples. Portuguese has 649; Maths has 395.
- We also hide 20% of students to test the model at the end: 130 for Portuguese, but only 79 for Maths.
- With 79 test students, one prediction going right or wrong moves the score by 1.3%. With 130 it moves it by only 0.8%. So the Portuguese score is more trustworthy.

**Less "mystery" data.**
- Some students got a final grade of 0, and every one of them also has 0 absences. That doesn't fit a student who attended all year. They most likely dropped out or skipped the final exam, and no input in the data can predict that.
- Maths has 38 such students (29% of everyone who fails); Portuguese has 15.

**You can't just mix the files.**
- 382 students appear in both files, and there is no student ID to tell who's who.
- **Cheating risk:** the same student could end up in the training data (as a Maths row) and in the test data (as a Portuguese row).
- **Different targets:** passing Maths and passing Portuguese are different things. Of those 382 students, 104 fail Maths but pass Portuguese.

**The proof test.** There is a "dumb" baseline: *if the 2nd-term grade G2 is below 10, predict fail.* One line of code, no AI.
- **On Maths:** that rule is right about 92% of the time, and our network about 89–90%. The one-liner wins, so building a network there is pointless.
- **On Portuguese:** the rule is right about 90% of the time, and our network about 92–93%. The network actually adds something.

---

## 3. The dataset facts (both files, recalculated)

| | **Portuguese (used)** | **Maths** |
|---|---|---|
| Students (rows) | **649** | 395 |
| Columns | 33 (same columns in both) | 33 |
| Students who fail (G3 < 10) | 100 (**15.4%**) | 130 (32.9%) |
| Students with final grade 0 | **15** | 38 |
| ...of these with 0 absences | 15 (all) | 38 (all) |
| Share of the fails that are a mysterious 0 | 15% (15 of 100) | **29%** (38 of 130) |
| Missing values / duplicate rows | 0 / 0 | 0 / 0 |
| Students per school | GP 423, **MS 226** | GP 349, MS **46** |
| Mean final grade | 11.91 | 10.42 |
| Correlation of G1, G2 with G3 | 0.83, 0.92 | 0.80, 0.91 |
| Training / test students after the 80/20 split | **519 / 130** | 316 / 79 |
| At-risk students in the test set | 20 | 26 |
| One test student is worth | **0.8%** of accuracy | 1.3% |

**Why "students per school" matters:** school is one of our 5 inputs. With only 46 MS students, Maths gives the model little chance to learn anything about that school.

---

## 4. Why the two files cannot simply be combined

**How the overlap was found.** There is no student ID. The dataset authors' own R script matches students on 13 personal columns:

> school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, nursery, internet

We used the same method and got **382 matches**. The match is approximate: 12 Portuguese rows share their 13-column profile with another row.

**The same students, two different results:**

| For the 382 students in both files | Value |
|---|---|
| Correlation between their Portuguese and Maths final grades | **0.48** (only moderate) |
| Fail both subjects | 23 |
| **Fail Maths but pass Portuguese** | **104** |
| Fail Portuguese but pass Maths | 9 |

So "will this student fail?" has different answers in the two subjects. Merging would mix two different questions.

**What if we combine them anyway? (tested)**
- **Setup:** train on Portuguese training students plus Maths students, and test on the same 130 Portuguese test students.
- **Leakage removed first:** 71 Maths rows match a Portuguese test student, so they were removed. That leaves 843 training rows.

| Training data | Test accuracy | Recall | F1 | Inputs chosen |
|---|---|---|---|---|
| Portuguese only (the app) | 0.931 | 0.750 | 0.769 | school, higher, failures, G1, G2 |
| Portuguese + Maths | 0.931 | 0.850 | 0.791 | higher, failures, absences, G1, G2 |

- **Same accuracy.** Recall is 2 students better and precision 2 students worse. This is one run, within normal seed noise, so there is **no clear benefit**.
- **The model changes:** school is dropped for absences, and it now learns from two different targets.

---

## 5. The proof test: the same model on each file

**Setup:** for each file, the same code and the same settings (5 inputs chosen by mutual information, 5 → 16 → 8 → 1, ReLU, dropout 0.4, Adam with learning rate 0.01, early stopping). Each file gets:
- its own stratified 80/20 split;
- 5-fold cross-validation (CV) on its own training students;
- one final test.

**Cross-validation** (the fairer comparison; the DNN is shown for 3 random seeds):

| | **Portuguese** | **Maths** |
|---|---|---|
| DNN accuracy (seeds 42 / 0 / 1) | **0.925 / 0.915 / 0.923** | 0.902 / 0.889 / 0.896 |
| Rule "AT RISK if G2 < 10", accuracy | 0.896 | **0.924** |
| Logistic regression, accuracy | 0.929 | 0.908 |
| DNN F1 (seeds 42 / 0 / 1) | 0.767 / 0.718 / 0.731 | 0.859 / 0.839 / 0.834 |
| Rule, F1 | 0.730 | **0.892** |
| Logistic regression, F1 | 0.753 | 0.861 |
| **Does the DNN beat the one-line rule?** | **Yes, on accuracy** (about +2–3 points); a tie on F1 | **No**: the rule beats it on accuracy (0.924 vs at most 0.902) and on F1 (0.892 vs at most 0.859) |

**Test set** (each file's own held-out students, scored once):

| | **Portuguese** (130 students, 20 at risk) | **Maths** (79 students, 26 at risk) |
|---|---|---|
| DNN accuracy / F1 | **0.931** / 0.769 | 0.899 / 0.840 |
| Rule accuracy / F1 | 0.900 / 0.735 | 0.899 / 0.852 |
| Logistic regression accuracy / F1 | 0.923 / 0.750 | 0.911 / 0.857 |
| Always "pass", accuracy | 0.846 | 0.671 |

**Inputs the automatic selection picked:**
- **Portuguese:** school, higher education, failures, G1, G2.
- **Maths:** age, failures, absences, G1, G2. It is literally a different model.

**What this proves:**
1. **On Maths, the one-line rule is the best thing we tried.** In cross-validation it beats both the neural network and logistic regression. A DNN project on Maths could not justify using a DNN at all.
2. **On Portuguese, the network beats the rule on accuracy** (CV 0.92 vs 0.90; test 0.931 vs 0.900). That makes Portuguese the file where a neural network has something to contribute.
3. **Why is the rule so strong on Maths?** In Maths, **93.8% of the students who failed already had G2 below 10**; in Portuguese, 89.0% did. So in Portuguese more failing students (11%) are missed by the rule, and those are the cases where the other inputs (school, past failures, higher education) can help the network. In Maths almost everything is already decided by G2, so a model has little left to learn. *(Calculated from the data files.)*

---

## 6. What NOT to claim (traps)

| Don't say | Why | Say instead |
|---|---|---|
| "The Maths model was worse." | The Maths F1 numbers are actually *higher* (0.83–0.86 vs 0.72–0.77). That's because 33% of Maths students fail, which makes failing students easier to find. F1 can't be compared across files with different class balance. | "Within each file, I compared the network with the rule. On Maths the rule wins; on Portuguese the network wins on accuracy." |
| "On Portuguese the DNN beats the rule on everything." | On F1 it's roughly a tie (0.72–0.77 vs 0.73). | "It's more accurate than the rule; on F1 it's about the same." |
| "I tested Maths before choosing Portuguese." | The choice was made from the data facts (sections 3–4). The model test was done afterwards. | "I chose it for size, test-set size and data quality, and then confirmed it by testing the model on both files." |
| "Combining the files makes it worse." | The combining test gave the same accuracy. | "Combining gave no clear benefit and mixes two different targets, plus a leakage risk." |
| "Maths students are weaker." | Many are the same students; the data doesn't tell us *why* more fail Maths. | "Maths has a higher fail rate (33% vs 15%)." |

---

## 7. Professor's likely cross-questions

**Q: Why not Maths?**
- **A:** "Smaller (395 vs 649), a smaller test set (79 vs 130), and far more unexplained zero grades (38 vs 15). And when I trained the same model on Maths, the simple rule 'G2 below 10' beat it."

**Q: Maths has more failing students (130 vs 100). Isn't that better for learning the minority class?**
- **A:** "That's a fair trade-off; it's the one advantage of Maths. But 29% of its fails are mysterious zero grades that can't be predicted. The total size and the test-set size favour Portuguese. And the model test shows the network adds nothing on Maths."

**Q: Why not combine both files to get more data?**
- **A:** "382 students are in both files with no ID, so the same student could be in training and test, which is leakage. And the two subjects are different targets: 104 shared students fail Maths but pass Portuguese. I did test combining after removing the leaking rows: same accuracy, no clear benefit."

**Q: Did you actually test the Maths file?**
- **A:** "Yes, with exactly the same code and settings. On Maths the one-line rule beats the network in cross-validation, 0.924 vs about 0.90 accuracy. On Portuguese the network beats the rule, about 0.92 vs 0.90."

**Q: But the F1 on Maths is higher than your Portuguese F1. Why not use Maths?**
- **A:** "F1 depends on how many students fail. A third of Maths students fail versus 15% in Portuguese, so the Maths numbers look higher automatically. The fair comparison is network vs rule within each file, and on Maths the rule wins."

**Q: Did you choose Portuguese because it gave a better result?**
- **A:** "No. I chose it for size, test-set reliability and data quality before training anything. The model test afterwards confirmed it."

**Q: How do you know which students overlap?**
- **A:** "The same way the dataset authors did: by matching 13 personal columns such as school, sex, age, address and parents' education. It gives 382 matches, though it's approximate because a few profiles are identical."

**Q: Would your model work on the Maths students?**
- **A:** "Not as is. On Maths the feature selection picks different inputs (age and absences instead of school and higher education), so it would be a different model."

---

## 8. Where the evidence is

| Fact | File | Command |
|---|---|---|
| Sizes, fails, zero grades, schools, overlap, grade correlation | `results/eda_summary.json` → subjects | `python -m src.eda` |
| Combining test | `results/experiments_extra.json` → combine_subjects | `python -m src.experiments` |
| Same model on both files | `results/subject_comparison.json` | `python -m src.experiments subjects` |
| Graphs of both files and the proof test | `results/figures/1_dataset/` | `python -m src.figures` |

![Portuguese vs Maths](../results/figures/1_dataset/dataset_comparison.png)
