# Limitations and ethical considerations

Say these honestly in the viva. Knowing the limits of your own work is a strength.

## Data

1. **Small and old.** 649 students, 2 schools, one region of Portugal, one school year (2005–06). The results may not transfer to other schools, countries, years or universities without retraining on their data.
2. **Small test set.** 130 test students, of whom only 20 are at risk. One student changes accuracy by 0.8% and recall by 5%. The real accuracy could easily be a few points higher or lower.
3. **Unexplained zeros.** 15 students have a final grade of 0 and 0 absences, which suggests they dropped out or missed the exam. That is not predictable from the inputs.
4. **Self-reported answers.** Alcohol use, study time and family relations come from questionnaires and may not be accurate.

## Model

5. **It depends on the period grades.**
   - Without G1 and G2, no model is clearly better than always saying "pass": CV F1 0.26 for the DNN, 0.38 for logistic regression.
   - Permutation importance shows the app model relies almost entirely on G2 and G1.
   - So it is a **mid-year** warning system, not an admission-time one.
6. **It is not better than simpler models.** Logistic regression, a depth-2 decision tree, random forest and an SVM perform the same within noise. McNemar's test shows no significant differences. The DNN is used because the brief requires one.
7. **Luck of the starting weights.**
   - The settings were chosen using one random seed (42), which turned out to be the luckiest of 5 tried.
   - Averaged over seeds, CV F1 is 0.738 rather than 0.767.
   - Retraining with other seeds gives test accuracy between 90.0% and 93.8%.
8. **It misses at-risk students.** 5 of the 20 at-risk test students were missed (recall 75%). Four were borderline (final grade 8–9, mid-year grades 8–12); one had normal grades and then scored 1.
9. **Threshold and probabilities.** The decision threshold is fixed at 0.5 and not tuned. The probabilities were not checked for calibration (whether "60%" really means 6 in 10).
10. **Search was sequential.** Choices were made one after another (inputs, then grid, then activation, then optimizer), not all combinations together. Picking the best of many options on the same folds also makes the winning score slightly optimistic.
11. **Early-stopping validation is not stratified.** Keras uses the last 15% of the training rows, so its at-risk share varies a little.

## Reproducibility

12. **Retraining depends on library versions.**
    - The saved app model scores 93.1% everywhere.
    - **Retraining** reproduces exactly only with the same library versions (Python 3.12.2, torch 2.15.0, keras 3.15.1).
    - Kaggle's different versions gave 92.3% in an earlier run, within the seed range above.
    - Keras must run on the PyTorch backend (`KERAS_BACKEND=torch`); without it, Keras looks for TensorFlow, which is not installed.

## Ethics and fairness

13. **School is a proxy for background.** MS students are more often rural (54% vs 20%), have less-educated mothers on average, and less often have internet at home. The model uses school, so it partly uses socioeconomic background. A student could be flagged partly because of which school they attend.
14. **Sensitive inputs exist in the data.** Sex, address, family situation and alcohol use are in the dataset. The final model does not use them, but the app asks for them. Note that leaving a column out does not remove its influence if other inputs (like school) are correlated with it.
15. **Use.** The model should only **start a conversation** with a student (support, tutoring), never decide anything: no grading, no punishment, no labelling. Predictions are probabilities, not certainties. Both false alarms (4 on test) and missed students (5 on test) happen.
16. **Privacy.** Real deployment would need student consent and data protection, which are outside the scope of this project.

## What would improve it

- **More data:** more students, schools and years; attendance over time; homework and assignment marks (signals available before G1).
- **A more honest estimate:** nested cross-validation and several seeds for every comparison, plus a threshold tuned for the school's priority (catching more at-risk students vs fewer false alarms).
- **Fairness and calibration checks:** per school, per sex and per address group, plus a probability calibration curve.
