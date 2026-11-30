# Student Performance Prediction with a Neural Network

Predicts whether a secondary-school student will **PASS** (final grade G3 ≥ 10 out of 20) or is **AT RISK** of failing, using a Keras neural network. A Streamlit app shows the prediction with an explanation.

Course project for 24CAI0306 Deep Neural Networks (B.E. CSE-AIML, Semester 5).

| Read this | What it is |
|---|---|
| [`GUIDE.md`](docs/GUIDE.md) | **Start here.** Everything in plain words: data, choices and why, results, app, how to present, questions and answers |
| [`CODE_EXPLAINED.md`](docs/CODE_EXPLAINED.md) | Every line of code with a simple explanation |
| [`PROJECT_DEFENCE_REPORT.md`](docs/PROJECT_DEFENCE_REPORT.md) | Final report: summary, decisions, evidence, 10-minute script, revision sheet |
| [`VIVA_PREPARATION.md`](docs/VIVA_PREPARATION.md) | 144 viva questions with answers |
| [`DATASET_AND_EDA.md`](docs/DATASET_AND_EDA.md), [`MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md), [`MATHEMATICAL_EXPLANATION.md`](docs/MATHEMATICAL_EXPLANATION.md), [`EXPERIMENTS_AND_RESULTS.md`](docs/EXPERIMENTS_AND_RESULTS.md), [`LIMITATIONS.md`](docs/LIMITATIONS.md) | Detail for each topic |
| [`student_performance_dnn.ipynb`](student_performance_dnn.ipynb) | The notebook: 13 sections from dataset choice to conclusion (also on [Kaggle](https://www.kaggle.com/code/kavinthakurkm/student-performance-dnn)) |
| [`NOTEBOOK_EXPLAINED.md`](docs/NOTEBOOK_EXPLAINED.md) | The notebook section by section: every cell, figure and number |

## In short

| | |
|---|---|
| Data | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), Portuguese course: 649 students, 32 inputs (Cortez & Silva 2008, CC BY 4.0) |
| Split | 519 training students, 130 test students (kept aside until the end) |
| Inputs used | Top 5 by information score: G2, G1, past failures, school, wants higher education |
| Model | 5 inputs → Dense 16 (ReLU) → Dropout 0.4 → Dense 8 (ReLU) → Dropout 0.4 → Dense 1 (sigmoid) |
| Training | Adam (learning rate 0.01), binary cross-entropy, batch 32, early stopping |
| Choices | Number of inputs, layer sizes, dropout, learning rate, activation and optimizer chosen by 5-fold cross-validation |

## Results (130 test students)

| Model | Test accuracy | Test F1 | CV F1 | CV recall |
|---|---|---|---|---|
| **Neural network** | **0.931** | 0.769 | **0.767** | **0.812** |
| Logistic regression | 0.923 | 0.750 | 0.753 | 0.725 |
| Decision tree | 0.938 | 0.778 | 0.755 | 0.662 |
| Random forest | 0.900 | 0.711 | 0.751 | 0.725 |
| Always say "pass" | 0.846 | 0 | – | – |

Confusion matrix of the neural network: 106 passes correct, 15 of 20 failing students caught, 4 false alarms, 5 missed.

Also tested (the professor's checklist): **Leaky ReLU** and **class weights** tie with the app's settings; a **regression** version predicts the final grade within 1.21 marks on average (test R² 0.76), but linear regression is more accurate (see `docs/EXPERIMENTS_AND_RESULTS.md` section 11).

![DNN vs traditional ML](results/figures/6_evaluation/model_comparison.png)

![Confusion matrix and metrics](results/figures/6_evaluation/confusion_matrix.png)

**Honest comparison:** no model is significantly better than another (McNemar p ≥ 0.34 on test; cross-validation F1 0.75–0.77 for all trained models). Retraining the DNN with 10 random seeds gives 90.0–93.8% (average 92.3%). Without G1 and G2 no model beats always saying "pass".

**The app's model scores 93.1% on any computer.** On Kaggle (Keras 3.13, torch 2.11) a model *retrained* inside the notebook gets 92.3%. It differs from the laptop model on 7 borderline students, with the same test students (see `docs/EXPERIMENTS_AND_RESULTS.md` section 10).

## Run it

Needs Python 3.12.

```bash
git clone https://github.com/auraCodesKM/student-performance-dnn.git
cd student-performance-dnn
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                         # the app (uses the saved model)
jupyter lab student_performance_dnn.ipynb    # the notebook (13 sections, runs in about 30 seconds)
python -m src.train                          # redo all experiments and training (about 25 minutes)
python -m src.eda                            # data checks (+ results/eda_summary.json)
python -m src.experiments                    # NEW checks of every decision (about 10 minutes)
python -m src.experiments checklist          # Leaky ReLU, class weights, regression version (about 4 minutes)
python -m src.figures                        # redraw every graph from the saved results (about 1 minute)
python tests/test_project.py                 # 18 checks that the project does what the docs say
```

## Files

```
app.py                         Streamlit app (tabs: Predict, Results & graphs, Feature choices, About)
student_performance_dnn.ipynb  the notebook (same as on Kaggle)
requirements.txt               library versions
src/data.py                    load data, target, split, encoding + scaling + column selection
src/model.py                   the Keras neural network and its training
src/train.py                   experiments (cross-validation), final training, comparison
src/experiments.py             NEW experiments that test each decision
src/eda.py                     data checks, Portuguese vs Maths, correlations
src/figures.py                 every graph, one style, drawn from the saved results and model
src/reasons.py                 why each input is or isn't used (shown in the app)
tests/test_project.py          automated checks (target, split, leakage, parameters, 93.1%)
data/                          the UCI data files and codebook
models/                        saved preprocessor and network used by the app (+ dnn_weights.npz, a version-proof copy)
results/                       all scores (results.json, experiments_extra.json, eda_summary.json, training_history.json)
results/figures/               graphs by topic: 1_dataset, 2_eda, 3_features, 4_model, 5_experiments, 6_evaluation
docs/                          all explanations (guide, data, architecture, maths, experiments, code, viva, limitations, report)
docs/img/                      app screenshots
docs/final/                    everything as PDFs + the prompt for studying with Claude (start with 00_START_HERE)
```

