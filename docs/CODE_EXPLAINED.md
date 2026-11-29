# The code, explained line by line

Every line of the project's code, in the order it runs, with a plain explanation of each block.
Files: `src/data.py` (step 1, data) → `src/model.py` (step 2, network) → `src/train.py` (step 3, choices, training, comparison) → `src/eda.py` (data checks) → `src/experiments.py` (NEW checks) → `tests/test_project.py` (automated checks) → `app.py` (the app).

## `src/data.py` (76 lines)

*Step 1: load the data, create the target, split it, and prepare the inputs.*

**Line 1.** The file's description.

```python
  1  """Step 1: load the data, create the target (Pass / At risk), split it, and prepare the inputs for the models."""
```

**Lines 2–10.** Libraries used here. `pandas` reads tables. From scikit-learn: `ColumnTransformer` treats text and number columns differently; `SelectKBest` and `mutual_info_classif` choose the best columns; `train_test_split` makes the train/test split; `Pipeline` chains steps together; `OneHotEncoder` and `StandardScaler` encode and rescale.

```python
  2  import os
  3  import warnings
  4  
  5  import pandas as pd
  6  from sklearn.compose import ColumnTransformer
  7  from sklearn.feature_selection import SelectKBest, mutual_info_classif
  8  from sklearn.model_selection import train_test_split
  9  from sklearn.pipeline import Pipeline
 10  from sklearn.preprocessing import OneHotEncoder, StandardScaler
```

**Lines 12–13.** Where the data file is. Normally `data/student-por.csv`; on Kaggle the notebook switches it to Kaggle's copy of the same file.

```python
 12  # The UCI file in this repo. (On Kaggle the notebook points this at Kaggle's copy of the same file.)
 13  DATA_PATH = os.environ.get("STUDENT_DATA_PATH", "data/student-por.csv")
```

**Line 14.** A fixed random number, so every run gives exactly the same split and results.

```python
 14  SEED = 42  # fixed random seed, so every run gives the same result
```

**Lines 16–18.** The 17 text columns, which will be one-hot encoded.

```python
 16  # Text columns (categories). They become 0/1 columns ("one-hot encoding").
 17  CATEGORICAL = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian",
 18                 "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
```

**Lines 19–21.** The 15 number columns, which will be standardised. G1 and G2 are included.

```python
 19  # Number columns. They are rescaled to a similar range ("standardisation").
 20  NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout",
 21             "Dalc", "Walc", "health", "absences", "G1", "G2"]
```

**Line 22.** All 32 inputs. G3 is not in the list, because it is the answer we predict.

```python
 22  FEATURES = NUMERIC + CATEGORICAL  # all 32 inputs. G3 is NOT an input: it is what we predict.
```

**Lines 24–30.** The four groups from the project brief, used to lay out the app's form.

```python
 24  GROUPS = {  # the four groups named in the project brief
 25      "Demographic": ["sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "guardian"],
 26      "Academic": ["school", "reason", "G1", "G2", "failures", "studytime", "traveltime", "schoolsup", "famsup", "paid",
 27                   "nursery", "higher"],
 28      "Social": ["famrel", "freetime", "goout", "romantic", "activities", "internet"],
 29      "Behavioural": ["absences", "Dalc", "Walc", "health"],
 30  }
```

**Lines 31–43.** A readable name for every column (from the dataset's codebook), shown in the app.

```python
 31  DESCRIPTIONS = {  # readable names (from the dataset's codebook, data/student.txt)
 32      "school": "School (GP or MS)", "sex": "Sex", "age": "Age (15-22)", "address": "Home address (urban / rural)",
 33      "famsize": "Family size (<=3 / >3)", "Pstatus": "Parents together / apart", "Medu": "Mother's education (0-4)",
 34      "Fedu": "Father's education (0-4)", "Mjob": "Mother's job", "Fjob": "Father's job",
 35      "reason": "Reason for choosing school", "guardian": "Guardian", "traveltime": "Travel time to school (1-4)",
 36      "studytime": "Weekly study time (1-4)", "failures": "Past class failures (0-3)", "schoolsup": "Extra school support",
 37      "famsup": "Family educational support", "paid": "Extra paid classes", "activities": "Extra-curricular activities",
 38      "nursery": "Attended nursery school", "higher": "Wants higher education", "internet": "Internet at home",
 39      "romantic": "In a relationship", "famrel": "Family relationship quality (1-5)",
 40      "freetime": "Free time after school (1-5)", "goout": "Going out with friends (1-5)",
 41      "Dalc": "Workday alcohol use (1-5)", "Walc": "Weekend alcohol use (1-5)", "health": "Current health (1-5)",
 42      "absences": "School absences", "G1": "1st period grade (0-20)", "G2": "2nd period grade (0-20)",
 43  }
```

**Lines 46–48.** Reads the CSV file. `sep=None` lets pandas detect whether the file uses ';' or ','.

```python
 46  def load_data(path=DATA_PATH):
 47      """Read the CSV and add the target column: at_risk = 1 if the final grade G3 is below 10, else 0."""
 48      df = pd.read_csv(path, sep=None, engine="python")  # works with ";" (UCI file) or "," (Kaggle copy)
```

**Lines 49–50.** Creates the target: 1 (AT RISK) if the final grade is below 10, otherwise 0 (PASS).

```python
 49      df["at_risk"] = (df["G3"] < 10).astype(int)
 50      return df
```

**Lines 53–55.** Puts 20% of students (130) aside as the test set and keeps 80% (519) for training. `stratify` keeps about 15% failing students in both parts; `random_state=SEED` makes the split the same every time.

```python
 53  def split(df):
 54      """80% of students for training, 20% kept aside as the test set. 'stratify' keeps 15% at-risk in both parts."""
 55      return train_test_split(df, test_size=0.2, stratify=df["at_risk"], random_state=SEED)
```

**Lines 58–62.** Scores each column by mutual information: how much knowing it tells us about pass / at risk (0 = nothing). `discrete_features=True` because all our values are whole numbers or categories. The warning filter just hides a harmless message.

```python
 58  def information_score(X, y):
 59      """How much each column tells us about pass / at risk (mutual information). 0 = nothing."""
 60      with warnings.catch_warnings():
 61          warnings.simplefilter("ignore")
 62          return mutual_info_classif(X, y, discrete_features=True)  # all our columns are whole numbers or categories
```

**Lines 65–71.** Builds the preparation steps. They are learned from training students only. `numeric` and `categorical` default to all columns; experiments can pass shorter lists (for example, leaving out G1 and G2).

```python
 65  def make_preprocessor(k=10, numeric=NUMERIC, categorical=CATEGORICAL):
 66      """Turns the raw student table into the numbers the models use. Fitted on training students only.
 67  
 68      1. One-hot encode the text columns and standardise the number columns  -> 45 columns
 69      2. Keep the k columns with the highest information score                 -> k columns
 70      `numeric` / `categorical` can be narrowed for experiments (e.g. leaving out G1 and G2); the app uses the defaults.
 71      """
```

**Lines 72–75.** Step 1: `OneHotEncoder` turns each text column into 0/1 columns (`drop="if_binary"` keeps one column for yes/no; `handle_unknown="ignore"` means a new value doesn't crash). `StandardScaler` rescales each number column: (value − average) ÷ spread. Result: 45 columns with readable names.

```python
 72      encode = ColumnTransformer([
 73          ("text", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), categorical),
 74          ("numbers", StandardScaler(), numeric),
 75      ], verbose_feature_names_out=False).set_output(transform="pandas")
```

**Line 76.** Step 2: `SelectKBest` keeps the k columns with the highest information score (k = 5 in the final model). Both steps are returned together as one `Pipeline`.

```python
 76      return Pipeline([("encode", encode), ("select", SelectKBest(information_score, k=k))])
```

## `src/model.py` (33 lines)

*Step 2: the neural network, built with Keras.*

**Line 1.** The file's description.

```python
  1  """Step 2: the deep neural network (DNN), built with Keras."""
```

**Lines 2–4.** Tells Keras to run on top of PyTorch, so TensorFlow is not needed. This must happen before Keras is imported.

```python
  2  import os
  3  
  4  os.environ.setdefault("KERAS_BACKEND", "torch")  # Keras runs on top of PyTorch here (no TensorFlow needed)
```

**Lines 6–7.** Imports Keras and its layers.

```python
  6  import keras
  7  from keras import layers
```

**Lines 10–11.** Builds the network. Settings: number of inputs, hidden layer sizes, dropout rate, learning rate, activation function and optimizer.

```python
 10  def build_model(n_inputs, hidden=(16, 8), dropout=0.3, learning_rate=0.001, activation="relu", optimizer="adam", seed=42):
 11      """inputs -> hidden layers (each: Dense + Dropout) -> 1 output with sigmoid = probability of being at risk."""
```

**Line 12.** Fixes the random starting weights (seed 42 by default), so the same settings always give the same network on the same library versions. Experiments pass other seeds to measure how much luck matters.

```python
 12      keras.utils.set_random_seed(seed)  # same starting weights every time, so results are repeatable
```

**Line 13.** A Sequential model is a stack of layers, one after another. The first item says how many inputs there are.

```python
 13      model = keras.Sequential([keras.Input(shape=(n_inputs,))])
```

**Lines 14–15.** For each hidden layer (16, then 8): a `Dense` layer, where every neuron is connected to every input, with the chosen activation (ReLU) and He initialisation (good starting weights for ReLU).

```python
 14      for units in hidden:
 15          model.add(layers.Dense(units, activation=activation, kernel_initializer="he_normal"))
```

**Line 16.** After each hidden layer, `Dropout` switches off 40% of the neurons at random during training, so the network can't memorise the training students.

```python
 16          model.add(layers.Dropout(dropout))  # randomly switches off neurons while training, to avoid overfitting
```

**Line 17.** The output layer: 1 neuron with sigmoid, giving a number between 0 and 1, the chance of failing.

```python
 17      model.add(layers.Dense(1, activation="sigmoid"))  # output between 0 and 1
```

**Lines 18–20.** Chooses the optimizer, the method that updates the weights: Adam (adjusts each weight's step size; the app uses this), SGD (fixed step size), SGD with momentum 0.9, or RMSprop. `learning_rate` is the step size.

```python
 18      opt = {"adam": keras.optimizers.Adam, "sgd": keras.optimizers.SGD, "rmsprop": keras.optimizers.RMSprop,
 19             "sgd_momentum": lambda learning_rate: keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9),
 20             }[optimizer](learning_rate=learning_rate)
```

**Lines 21–22.** Prepares the model for training: the optimizer, the loss (binary cross-entropy, the standard loss for yes/no answers) and accuracy as an extra measure.

```python
 21      model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
 22      return model
```

**Lines 25–26.** Trains the network.

```python
 25  def train_model(model, X, y):
 26      """Train with early stopping: stop when the validation loss hasn't improved for 20 epochs, keep the best weights."""
```

**Line 27.** Early stopping: watches the validation loss and stops when it hasn't improved for 20 epochs, then restores the best weights.

```python
 27      stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
```

**Line 28.** Training: 15% of the training students are held back as the validation set; at most 300 epochs; batches of 32 students; `verbose=0` hides the progress bar. It returns the history of the losses (used for the learning curve).

```python
 28      return model.fit(X, y, validation_split=0.15, epochs=300, batch_size=32, callbacks=[stop], verbose=0)
```

**Lines 31–33.** Returns each student's chance of failing (the sigmoid output).

```python
 31  def predict_at_risk(model, X):
 32      """Probability of being at risk for each student."""
 33      return model.predict(X, verbose=0)[:, 0]
```

## `src/train.py` (173 lines)

*Step 3: choose every setting with cross-validation, train the final network, compare with traditional ML, save everything.*

**Lines 1–7.** The file's description: how choices are made, and that the test students are used only once.

```python
  1  """Step 3: make every choice with cross-validation, train the final DNN, compare it with traditional ML, save everything.
  2  
  3  Run:  python -m src.train        (about 8 minutes on a laptop)
  4  
  5  How choices are made: 5-fold cross-validation on the 519 training students (train on 4/5, check on 1/5, five times).
  6  The 130 test students are used only once, at the very end, to report the final scores.
  7  """
```

**Lines 8–10.** Keras runs on PyTorch.

```python
  8  import os
  9  
 10  os.environ.setdefault("KERAS_BACKEND", "torch")
```

**Lines 12–25.** Libraries: `json` and `joblib` save results and the preprocessor; `matplotlib` draws graphs (Agg = save to file); `numpy`; the three traditional models; the metrics; `GridSearchCV` and `StratifiedKFold` for cross-validation; `Pipeline`.

```python
 12  import json
 13  
 14  import joblib
 15  import matplotlib
 16  
 17  matplotlib.use("Agg")
 18  import matplotlib.pyplot as plt
 19  import numpy as np
 20  from sklearn.ensemble import RandomForestClassifier
 21  from sklearn.linear_model import LogisticRegression
 22  from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
 23  from sklearn.model_selection import GridSearchCV, StratifiedKFold
 24  from sklearn.pipeline import Pipeline
 25  from sklearn.tree import DecisionTreeClassifier
```

**Lines 27–28.** Our own functions from steps 1 and 2.

```python
 27  from src.data import SEED, load_data, make_preprocessor, split
 28  from src.model import build_model, predict_at_risk, train_model
```

**Line 30.** The 5 cross-validation folds (the same for every experiment, so comparisons are fair).

```python
 30  FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # the same 5 folds for every experiment
```

**Line 31.** The starting settings, before any tuning.

```python
 31  START = {"hidden": (16, 8), "dropout": 0.3, "learning_rate": 0.001, "activation": "relu", "optimizer": "adam"}
```

**Lines 32–33.** Where graphs are saved, and the two colours used.

```python
 32  FIG = "results/figures"
 33  GREEN, GREY = "#16a34a", "#a1a1aa"
```

**Lines 36–38.** Calculates accuracy, precision, recall and F1 for a set of predictions.

```python
 36  def scores(y_true, y_pred):
 37      return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
 38              "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}
```

**Lines 41–43.** 5-fold cross-validation of the neural network with given settings.

```python
 41  def cv_dnn(train, k, settings):
 42      """5-fold cross-validation of the DNN. Scaling and feature selection are re-learned inside each fold (no leakage)."""
 43      folds = []
```

**Lines 44–49.** For each of the 5 folds: learn the preprocessing from the 4 training parts only (no leakage), build and train the network, predict the 5th part (AT RISK if chance ≥ 0.5) and score it.

```python
 44      for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
 45          part, check = train.iloc[fit_rows], train.iloc[check_rows]
 46          prep = make_preprocessor(k).fit(part, part.at_risk)
 47          model = build_model(prep.transform(part).shape[1], **settings)
 48          train_model(model, prep.transform(part), part.at_risk.to_numpy())
 49          folds.append(scores(check.at_risk, predict_at_risk(model, prep.transform(check)) >= 0.5))
```

**Lines 50–52.** Averages the 5 fold scores, prints them and returns them.

```python
 50      result = {m: float(np.mean([f[m] for f in folds])) for m in folds[0]}
 51      print(f"  k={k!s:>3} {settings} -> CV accuracy {result['accuracy']:.3f}, F1 {result['f1']:.3f}", flush=True)
 52      return result
```

**Lines 55–56.** Picks the option with the highest F1.

```python
 55  def best_by_f1(options):
 56      return max(options, key=lambda name: options[name]["f1"])
```

**Line 59.** Runs everything.

```python
 59  def main():
```

**Lines 60–61.** Loads the data, makes the split and gets the answers (0/1) for both parts.

```python
 60      train, test = split(load_data())
 61      y_train, y_test = train.at_risk.to_numpy(), test.at_risk.to_numpy()
```

**Lines 63–67.** Experiment A: cross-validate with 5, 10, 20 and all columns, and keep the best number (5 won).

```python
 63      # A. How many input columns to keep?
 64      print("A. number of features")
 65      features = {str(k): cv_dnn(train, k, START) for k in [5, 10, 20, "all"]}
 66      k = best_by_f1(features)
 67      k = k if k == "all" else int(k)
```

**Lines 69–74.** Experiment B (grid search): 2 layer sizes × 2 dropout rates × 2 learning rates = 8 combinations, each cross-validated; keep the best (16-8, dropout 0.4, learning rate 0.01).

```python
 69      # B. Grid search: 2 layer sizes x 2 dropout rates x 2 learning rates = 8 combinations
 70      print("B. grid search")
 71      grid = {f"{h[0]}-{h[1]} | dropout {d} | lr {lr}": START | {"hidden": h, "dropout": d, "learning_rate": lr}
 72              for h in [(16, 8), (32, 16)] for d in [0.2, 0.4] for lr in [0.001, 0.01]}
 73      grid_scores = {name: cv_dnn(train, k, s) for name, s in grid.items()}
 74      settings = grid[best_by_f1(grid_scores)]
```

**Lines 76–81.** Experiments C and D: test ReLU vs tanh vs sigmoid (ReLU won), then Adam vs SGD (Adam won). Each time the winner is kept.

```python
 76      # C. Which activation function?  D. Which optimizer?
 77      print("C. activation"); activation = {a: cv_dnn(train, k, settings | {"activation": a}) for a in ["relu", "tanh", "sigmoid"]}
 78      settings = settings | {"activation": best_by_f1(activation)}
 79      print("D. optimizer"); optimizer = {o: cv_dnn(train, k, settings | {"optimizer": o}) for o in ["adam", "sgd"]}
 80      settings = settings | {"optimizer": best_by_f1(optimizer)}
 81      print("final settings:", k, settings)
```

**Lines 83–88.** Train the final network on all 519 training students: learn the preprocessing, build the network with the chosen settings, train it, then predict the 130 test students once.

```python
 83      # E. Train the final DNN on all 519 training students, then test once on the 130 test students
 84      prep = make_preprocessor(k).fit(train, y_train)
 85      X_train, X_test = prep.transform(train), prep.transform(test)
 86      dnn = build_model(X_train.shape[1], **settings)
 87      history = train_model(dnn, X_train, y_train)
 88      dnn_pred = (predict_at_risk(dnn, X_test) >= 0.5).astype(int)
```

**Lines 89–90.** The network's cross-validation score is the score from experiment D for the chosen optimizer (exactly the final settings), plus its test scores.

```python
 89      # The last experiment (D) already cross-validated exactly these final settings, so that is the DNN's CV score.
 90      results = {"DNN (neural network)": {"cv": optimizer[settings["optimizer"]], "test": scores(y_test, dnn_pred)}}
```

**Lines 92–97.** The three traditional models, each with a small grid of its main setting: logistic regression (C: regularisation strength), decision tree (max depth), random forest (300 trees, max depth).

```python
 92      # F. Traditional machine learning: same inputs, same folds, each with a small grid search of its main setting
 93      traditional = {
 94          "Logistic regression": (LogisticRegression(max_iter=2000), {"model__C": [0.01, 0.1, 1, 10]}),
 95          "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [2, 3, 5, 8]}),
 96          "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED), {"model__max_depth": [3, 6, None]}),
 97      }
```

**Lines 98–103.** For each: put the same preprocessing in front, run a grid search with the same 5 folds (choosing by F1), record its cross-validation scores, and score it on the test students.

```python
 98      for name, (model, grid_ml) in traditional.items():
 99          search = GridSearchCV(Pipeline([("prep", make_preprocessor(k)), ("model", model)]), grid_ml, cv=FOLDS,
100                                scoring=["accuracy", "precision", "recall", "f1"], refit="f1").fit(train, y_train)
101          i = search.best_index_
102          results[name] = {"cv": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in ["accuracy", "precision", "recall", "f1"]},
103                           "test": scores(y_test, search.predict(test)), "setting": str(search.best_params_)}
```

**Line 104.** The simplest baseline: always say PASS (84.6% accuracy, but it finds no failing students).

```python
104      results["Always predict 'pass'"] = {"cv": None, "test": scores(y_test, np.zeros_like(y_test))}
```

**Lines 106–122.** Saves the preprocessor and the network (used by the app), plus the network's weights as plain NumPy arrays (`dnn_weights.npz`), which any Keras version can load (Kaggle's older Keras cannot open the .keras file). Then saves the chosen columns, their information scores, every experiment, all model scores, the confusion matrix and the epochs into `results/results.json`, and draws the graphs.

```python
106      # G. Save the model, the results and the graphs
107      os.makedirs("models", exist_ok=True)
108      joblib.dump(prep, "models/preprocessor.joblib")
109      dnn.save("models/dnn.keras")
110      # The same weights as plain NumPy arrays: any Keras version can rebuild the network with build_model() and load them
111      # (a .keras file saved by Keras 3.15 cannot be opened by older Keras versions, e.g. 3.13 on Kaggle).
112      np.savez("models/dnn_weights.npz", **{f"w{i}": w for i, w in enumerate(dnn.get_weights())})
113      kept = list(prep.named_steps["select"].get_feature_names_out())
114      info = dict(zip(prep.named_steps["select"].feature_names_in_, prep.named_steps["select"].scores_))
115      report = {"k": k, "settings": settings, "kept_columns": kept, "info_scores": info,
116                "experiments": {"features": features, "grid": grid_scores, "activation": activation, "optimizer": optimizer},
117                "models": results, "confusion_matrix": confusion_matrix(y_test, dnn_pred).tolist(),
118                "epochs_trained": len(history.history["loss"]), "best_epoch": int(np.argmin(history.history["val_loss"])) + 1}
119      with open("results/results.json", "w") as f:
120          json.dump(report, f, indent=2, default=float)
121      draw_graphs(report, history, y_test, dnn_pred)
122      print("test scores:", {n: round(r["test"]["accuracy"], 3) for n, r in results.items()})
```

**Line 125.** Draws the five graphs used in the notebook, app and guide.

```python
125  def draw_graphs(report, history, y_test, dnn_pred):
```

**Lines 126–129.** Graph 1: the confusion matrix of the network on the test students.

```python
126      # 1. Confusion matrix of the DNN on the test students
127      fig, ax = plt.subplots(figsize=(4.2, 4))
128      ConfusionMatrixDisplay.from_predictions(y_test, dnn_pred, display_labels=["Pass", "At risk"], cmap="Greens", colorbar=False, ax=ax)
129      ax.set_title("DNN on the 130 test students"); fig.tight_layout(); fig.savefig(f"{FIG}/confusion.png", dpi=150); plt.close(fig)
```

**Lines 131–137.** Graph 2: training and validation loss per epoch, with the best epoch marked.

```python
131      # 2. Learning curve: loss per epoch
132      fig, ax = plt.subplots(figsize=(6, 3.5))
133      ax.plot(history.history["loss"], color=GREY, label="training loss")
134      ax.plot(history.history["val_loss"], color=GREEN, label="validation loss")
135      ax.axvline(report["best_epoch"] - 1, color="black", ls="--", lw=1, label=f"best epoch ({report['best_epoch']}), weights kept")
136      ax.set(xlabel="epoch", ylabel="binary cross-entropy loss", title="How the DNN learned"); ax.legend()
137      fig.tight_layout(); fig.savefig(f"{FIG}/learning_curve.png", dpi=150); plt.close(fig)
```

**Lines 139–148.** Graph 3: test accuracy and test F1 of every model (the network in green).

```python
139      # 3. DNN vs traditional ML on the test students
140      names = list(report["models"])
141      fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
142      for ax, metric, title in [(axes[0], "accuracy", "Test accuracy"), (axes[1], "f1", "Test F1 (finding at-risk students)")]:
143          values = [report["models"][n]["test"][metric] for n in names]
144          ax.barh(names, values, color=[GREEN if n.startswith("DNN") else GREY for n in names])
145          for y, v in enumerate(values):
146              ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9)
147          ax.set(xlim=(0, 1.1), title=title)
148      axes[0].invert_yaxis(); fig.tight_layout(); fig.savefig(f"{FIG}/comparison.png", dpi=150); plt.close(fig)
```

**Lines 150–162.** Graph 4: cross-validation F1 for the number of columns, the activation function and the optimizer (the chosen one in green).

```python
150      # 4. Why these choices: number of features, activation, optimizer (cross-validation F1)
151      exp = report["experiments"]
152      fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
153      for ax, key, title, chosen in [(axes[0], "features", "Number of features kept", str(report["k"])),
154                                     (axes[1], "activation", "Activation function", report["settings"]["activation"]),
155                                     (axes[2], "optimizer", "Optimizer", report["settings"]["optimizer"])]:
156          names = list(exp[key]); values = [exp[key][n]["f1"] for n in names]
157          ax.bar(names, values, color=[GREEN if n == chosen else GREY for n in names])
158          for x, v in enumerate(values):
159              ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
160          ax.set(ylim=(0, 1), title=title, ylabel="cross-validation F1")
161      fig.suptitle("Why these choices (green = chosen, best cross-validation F1)"); fig.tight_layout()
162      fig.savefig(f"{FIG}/choices.png", dpi=150); plt.close(fig)
```

**Lines 164–169.** Graph 5: the information score of the top 20 columns (the kept ones in green).

```python
164      # 5. Information score of every column (top 20); green = kept
165      info = sorted(report["info_scores"].items(), key=lambda kv: kv[1])[-20:]
166      fig, ax = plt.subplots(figsize=(6, 5.5))
167      ax.barh([c for c, _ in info], [v for _, v in info], color=[GREEN if c in report["kept_columns"] else GREY for c, _ in info])
168      ax.set(xlabel="information score (mutual information with pass / at risk)", title="Which columns tell us most (green = kept)")
169      fig.tight_layout(); fig.savefig(f"{FIG}/feature_scores.png", dpi=150); plt.close(fig)
```

**Lines 172–173.** Runs `main()` when you type `python -m src.train`.

```python
172  if __name__ == "__main__":
173      main()
```

## `src/eda.py` (138 lines)

*Exploratory data analysis: checks the data and saves 5 graphs.*

**Lines 1–4.** The file's description.

```python
  1  """Exploratory data analysis (EDA): checks the data and saves 5 graphs to results/figures/.
  2  
  3  Run:  python -m src.eda
  4  """
```

**Lines 5–17.** Graph library (Agg = save graphs to files), json, numpy, pandas and our data functions.

```python
  5  import matplotlib
  6  
  7  matplotlib.use("Agg")
  8  import matplotlib.pyplot as plt
  9  
 10  import json
 11  
 12  import numpy as np
 13  import pandas as pd
 14  
 15  from src.data import CATEGORICAL, NUMERIC, load_data, split
 16  
 17  FIG = "results/figures"
```

**Lines 20–30.** Prints the checks: size, missing values, duplicates, the share of failing students, the students with G3 = 0, how closely G1 and G2 follow G3, how accurate the simple rule 'pass if G2 ≥ 10' is, and how skewed absences are.

```python
 20  def audit(df):
 21      print("Shape:", df.shape)
 22      print("Missing values:", int(df.isna().sum().sum()))
 23      print("Duplicate rows:", int(df.duplicated().sum()))
 24      print("At-risk (G3 < 10) share:", f"{df.at_risk.mean():.1%}", "-> majority-class accuracy would be", f"{1 - df.at_risk.mean():.1%}")
 25      zero = df[df.G3 == 0]
 26      print(f"G3 == 0: {len(zero)} students; with zero absences: {(zero.absences == 0).sum()} "
 27            f"(vs {(df.absences == 0).mean():.1%} of all students) -> likely dropped out / missed the final exam")
 28      print("Correlation with G3:", df[["G1", "G2"]].corrwith(df.G3).round(3).to_dict())
 29      print("'Pass if G2 >= 10' rule accuracy:", f"{((df.G2 < 10) == df.at_risk).mean():.1%}")
 30      print("Absences skew:", round(df.absences.skew(), 2), "max:", df.absences.max())
```

**Lines 33–71.** Draws 5 graphs: (1) how many students got each final grade, (2) G2 against G3, (3) correlation of each number column with G3, (4) fail rate by category, (5) absences.

```python
 33  def figures(df):
 34      # 1. Target: G3 distribution with pass threshold
 35      fig, ax = plt.subplots(figsize=(7, 4))
 36      ax.bar(*zip(*df.G3.value_counts().sort_index().items()), color=["#eb6834" if g < 10 else "#2a78d6" for g in sorted(df.G3.unique())])
 37      ax.axvline(9.5, color="grey", ls="--")
 38      ax.set(xlabel="Final grade G3 (0-20)", ylabel="Students", title="G3 distribution (orange = at risk, G3 < 10)")
 39      fig.tight_layout(); fig.savefig(f"{FIG}/g3_distribution.png", dpi=150); plt.close(fig)
 40  
 41      # 2. G2 vs G3: the 2nd period grade almost decides the final grade
 42      fig, ax = plt.subplots(figsize=(5, 5))
 43      ax.scatter(df.G2, df.G3, alpha=0.3, s=15, color="#2a78d6")
 44      zero = df[df.G3 == 0]
 45      ax.scatter(zero.G2, zero.G3, s=25, color="#eb6834", label="G3 = 0 (likely dropout)")
 46      ax.set(xlabel="G2 (second period)", ylabel="G3 (final)", title=f"G2 vs G3, r = {df.G2.corr(df.G3):.2f}")
 47      ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/g2_vs_g3.png", dpi=150); plt.close(fig)
 48  
 49      # 3. Spearman correlation of every numeric feature with G3 (rank-based, fine for ordinal scales)
 50      corr = df[NUMERIC].corrwith(df.G3, method="spearman").sort_values()
 51      fig, ax = plt.subplots(figsize=(6, 5))
 52      ax.barh(corr.index, corr.values, color=["#eb6834" if v < 0 else "#2a78d6" for v in corr.values])
 53      ax.set(xlabel="Spearman correlation with G3", title="Numeric features vs final grade")
 54      fig.tight_layout(); fig.savefig(f"{FIG}/correlations.png", dpi=150); plt.close(fig)
 55  
 56      # 4. At-risk rate for each categorical feature (largest gaps first)
 57      gaps = {c: df.groupby(c).at_risk.mean() for c in CATEGORICAL}
 58      order = sorted(gaps, key=lambda c: gaps[c].max() - gaps[c].min(), reverse=True)[:8]
 59      fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
 60      for ax, c in zip(axes.flat, order):
 61          ax.bar(gaps[c].index.astype(str), gaps[c].values * 100, color="#2a78d6")
 62          ax.set_title(c); ax.tick_params(axis="x", rotation=45)
 63      axes[0, 0].set_ylabel("% at risk"); axes[1, 0].set_ylabel("% at risk")
 64      fig.suptitle("At-risk rate by category (8 largest gaps)"); fig.tight_layout()
 65      fig.savefig(f"{FIG}/risk_by_category.png", dpi=150); plt.close(fig)
 66  
 67      # 5. Absences: heavy right tail, but real students, so kept
 68      fig, ax = plt.subplots(figsize=(6, 3.5))
 69      ax.hist(df.absences, bins=32, color="#2a78d6")
 70      ax.set(xlabel="Absences", ylabel="Students", title=f"Absences (skew {df.absences.skew():.1f})")
 71      fig.tight_layout(); fig.savefig(f"{FIG}/absences.png", dpi=150); plt.close(fig)
```

**Lines 74–76.** The 13 personal columns used to find students who appear in both the Portuguese and Maths files (the same method as the dataset authors' R script).

```python
 74  # The 13 columns the dataset authors' R script uses to match students who appear in both subject files.
 75  ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
 76                "nursery", "internet"]
```

**Lines 79–103.** Portuguese vs Maths: rows, failing students, G3 = 0, missing values, duplicates, how good the G2 rule is, students per school. Then the overlap: merge the two files on the 13 columns (382 matches), how well the same students' two final grades agree (correlation 0.48), and who fails which subject. Saves the side-by-side grade graph.

```python
 79  def compare_subjects(por, mat):
 80      """Portuguese vs Maths: sizes, failure rates, zero grades, overlap. Saves a figure and returns the numbers."""
 81      summary = {}
 82      for name, d in [("Portuguese", por), ("Maths", mat)]:
 83          summary[name] = {"rows": len(d), "columns": d.shape[1] - 1, "at_risk": int(d.at_risk.sum()),
 84                           "at_risk_share": float(d.at_risk.mean()), "G3_zero": int((d.G3 == 0).sum()),
 85                           "G3_zero_with_zero_absences": int(((d.G3 == 0) & (d.absences == 0)).sum()),
 86                           "missing_values": int(d.isna().sum().sum()), "duplicate_rows": int(d.duplicated().sum()),
 87                           "G2_rule_accuracy": float(((d.G2 < 10) == d.at_risk).mean()),
 88                           "students_per_school": d.school.value_counts().to_dict(), "G3_mean": float(d.G3.mean())}
 89      both = por.merge(mat, on=ID_COLUMNS, suffixes=("_por", "_mat"))
 90      summary["overlap"] = {"students_in_both_files": len(both),
 91                            "correlation_of_their_two_final_grades": float(both.G3_por.corr(both.G3_mat)),
 92                            "fail_both": int(((both.G3_por < 10) & (both.G3_mat < 10)).sum()),
 93                            "fail_maths_only": int(((both.G3_por >= 10) & (both.G3_mat < 10)).sum()),
 94                            "fail_portuguese_only": int(((both.G3_por < 10) & (both.G3_mat >= 10)).sum())}
 95      fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
 96      for ax, (name, d, colour) in zip(axes, [("Portuguese", por, "#16a34a"), ("Maths", mat, "#a1a1aa")]):
 97          counts = d.G3.value_counts().sort_index()
 98          ax.bar(counts.index, counts.values, color=["#ea580c" if g < 10 else colour for g in counts.index])
 99          ax.axvline(9.5, color="black", ls="--", lw=1)
100          ax.set(title=f"{name}: {len(d)} students, {d.at_risk.mean():.0%} fail, {(d.G3 == 0).sum()} with G3 = 0",
101                 xlabel="final grade G3 (orange = at risk)", ylabel="students")
102      fig.tight_layout(); fig.savefig(f"{FIG}/eda_subjects.png", dpi=150); plt.close(fig)
103      return summary
```

**Lines 106–128.** On the training students: a correlation heatmap of the number columns, the variance inflation factor (VIF = 1 / (1 − R²), from the diagonal of the inverse correlation matrix), strongly correlated pairs, each column's correlation with failing, the address-by-G2 table, and the school profile (rural share, mother's education, internet, fail rate).

```python
106  def relationships(train):
107      """Correlations between the number columns, and the variance inflation factor (VIF) for multicollinearity."""
108      corr = train[NUMERIC + ["G3"]].corr()
109      fig, ax = plt.subplots(figsize=(8, 7))
110      im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
111      ax.set_xticks(range(len(corr)), corr.columns, rotation=90); ax.set_yticks(range(len(corr)), corr.columns)
112      for i in range(len(corr)):
113          for j in range(len(corr)):
114              if abs(corr.iloc[i, j]) >= 0.4 and i != j:
115                  ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
116      fig.colorbar(im, shrink=0.7); ax.set_title("Correlation between number columns (training students)")
117      fig.tight_layout(); fig.savefig(f"{FIG}/eda_correlations_heatmap.png", dpi=150); plt.close(fig)
118      vif = np.diag(np.linalg.inv(train[NUMERIC].corr().to_numpy()))  # VIF = 1 / (1 - R^2) for each column
119      return {"vif": dict(zip(NUMERIC, vif.tolist())),
120              "strong_pairs": [[a, b, float(corr.loc[a, b])] for i, a in enumerate(NUMERIC) for b in NUMERIC[i + 1:]
121                               if abs(corr.loc[a, b]) >= 0.4],
122              "correlation_with_at_risk": train[NUMERIC].corrwith(train.at_risk).to_dict(),
123              "address_same_G2": train.pivot_table(index=pd.cut(train.G2, [-1, 8, 9, 10, 20]).astype(str), columns="address",
124                                                   values="at_risk", aggfunc="mean", observed=True).to_dict(),
125              "school_profile": {"rural_share": train.groupby("school").address.apply(lambda a: (a == "R").mean()).to_dict(),
126                                 "mother_education_mean": train.groupby("school").Medu.mean().to_dict(),
127                                 "internet_share": train.groupby("school").internet.apply(lambda a: (a == "yes").mean()).to_dict(),
128                                 "at_risk_share": train.groupby("school").at_risk.mean().to_dict()}}
```

**Lines 131–138.** Runs everything when you type `python -m src.eda` and saves the numbers to `results/eda_summary.json`.

```python
131  if __name__ == "__main__":
132      data = load_data()
133      audit(data)
134      figures(data)
135      summary = {"subjects": compare_subjects(data, load_data("data/student-mat.csv")), **relationships(split(data)[0])}
136      with open("results/eda_summary.json", "w") as f:
137          json.dump(summary, f, indent=2, default=float)
138      print(f"Figures saved to {FIG}/, numbers to results/eda_summary.json")
```

## `src/experiments.py` (323 lines)

*NEW experiments that check whether each decision is justified (same folds and students as src/train.py).*

**Lines 1–10.** The file's description and protocol: same 519 training students, same 5 folds, test students only in the final-test section.

```python
  1  """NEW experiments (added after the simplified version) that check whether each design decision is justified.
  2  
  3  Run:  python -m src.experiments            (about 10 minutes on a laptop)
  4        python -m src.experiments subjects   (Portuguese vs Maths with the same pipeline, about 3 minutes)
  5  Writes results/experiments_extra.json and results/figures/extra_*.png.
  6  
  7  Protocol (identical to src/train.py): the same 519 training students and the same 5 stratified folds (FOLDS, seed 42)
  8  for every comparison; preprocessing is re-fitted inside every fold. The 130 test students are used only in the
  9  "final test" section at the end, after all choices are made, and nothing here changes the app's model.
 10  """
```

**Lines 11–38.** Keras on PyTorch, then the libraries: scipy for the statistical tests (binomial test for McNemar, chi-squared for the likelihood-ratio test), the traditional models including an SVM, and our own functions.

```python
 11  import os
 12  
 13  os.environ.setdefault("KERAS_BACKEND", "torch")
 14  
 15  import json
 16  import time
 17  
 18  import joblib
 19  import keras
 20  import matplotlib
 21  
 22  matplotlib.use("Agg")
 23  import matplotlib.pyplot as plt
 24  import numpy as np
 25  import pandas as pd
 26  from scipy.stats import binomtest, chi2
 27  from sklearn.dummy import DummyClassifier
 28  from sklearn.ensemble import RandomForestClassifier
 29  from sklearn.linear_model import LogisticRegression
 30  from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
 31  from sklearn.model_selection import GridSearchCV
 32  from sklearn.pipeline import Pipeline
 33  from sklearn.svm import SVC
 34  from sklearn.tree import DecisionTreeClassifier
 35  
 36  from src.data import CATEGORICAL, FEATURES, NUMERIC, SEED, load_data, make_preprocessor, split
 37  from src.model import build_model, predict_at_risk, train_model
 38  from src.train import FOLDS
```

**Lines 40–45.** Constants: graph folder and colours, the number columns without G1/G2 (for the no-grades test), and the 13 columns used to match students across the two subject files.

```python
 40  FIG = "results/figures"
 41  GREEN, GREY = "#16a34a", "#a1a1aa"
 42  NO_GRADES = [c for c in NUMERIC if c not in ("G1", "G2")]
 43  # The same 13 columns the dataset authors' R script uses to find students who appear in both subject files.
 44  ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
 45                "nursery", "internet"]
```

**Lines 48–53.** All metrics from true labels and probabilities: accuracy, precision, recall, F1, macro-F1 (average F1 of both classes) and ROC-AUC (how well probabilities rank failing students above passing ones).

```python
 48  def all_scores(y, p):
 49      """Scores from true labels y and predicted probabilities p (AT RISK if p >= 0.5)."""
 50      yhat = (np.asarray(p) >= 0.5).astype(int)
 51      return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
 52              "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
 53              "roc_auc": roc_auc_score(y, p)}
```

**Lines 56–58.** Mean and standard deviation of each metric over the 5 folds.

```python
 56  def summarise(folds):
 57      df = pd.DataFrame(folds)
 58      return {"mean": df.mean().to_dict(), "std": df.std(ddof=1).to_dict()}
```

**Lines 61–73.** 5-fold cross-validation of the network with all metrics; preprocessing re-fitted in every fold; optional column lists for the no-grades test.

```python
 61  def cv_dnn(train, settings, k=5, numeric=NUMERIC, categorical=CATEGORICAL):
 62      """5-fold CV of the Keras network with all metrics (mean and standard deviation over the folds)."""
 63      folds = []
 64      for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
 65          part, check = train.iloc[fit_rows], train.iloc[check_rows]
 66          prep = make_preprocessor(k, numeric, categorical).fit(part, part.at_risk)
 67          net = build_model(prep.transform(part).shape[1], **settings)
 68          train_model(net, prep.transform(part), part.at_risk.to_numpy())
 69          folds.append(all_scores(check.at_risk, predict_at_risk(net, prep.transform(check))))
 70      out = summarise(folds)
 71      print(f"  {settings} k={k} -> CV F1 {out['mean']['f1']:.3f} ± {out['std']['f1']:.3f}, "
 72            f"acc {out['mean']['accuracy']:.3f}, recall {out['mean']['recall']:.3f}", flush=True)
 73      return out
```

**Lines 76–78.** The same, but with a fixed list of input columns and no selection step: used to add one excluded input to the 5 and compare exactly.

```python
 76  def cv_fixed(train, settings, numeric, categorical):
 77      """CV with a FIXED list of input columns (no selection step): used for the add-one-feature checks."""
 78      return cv_dnn(train, settings, "all", numeric, categorical)
```

**Lines 81–94.** The traditional models with their small grids (same as src/train.py), plus an SVM with an RBF kernel (new). Each is a grid search over the same folds, choosing by F1.

```python
 81  def traditional(k, numeric=NUMERIC, categorical=CATEGORICAL):
 82      """The traditional models with the same small grids as src/train.py, plus an SVM (new)."""
 83      def pipe(model):
 84          return Pipeline([("prep", make_preprocessor(k, numeric, categorical)), ("model", model)])
 85      return {
 86          "Logistic regression": GridSearchCV(pipe(LogisticRegression(max_iter=2000)), {"model__C": [0.01, 0.1, 1, 10]},
 87                                              cv=FOLDS, scoring=SCORING, refit="f1"),
 88          "Decision tree": GridSearchCV(pipe(DecisionTreeClassifier(random_state=SEED)), {"model__max_depth": [2, 3, 5, 8]},
 89                                        cv=FOLDS, scoring=SCORING, refit="f1"),
 90          "Random forest": GridSearchCV(pipe(RandomForestClassifier(n_estimators=300, random_state=SEED)),
 91                                        {"model__max_depth": [3, 6, None]}, cv=FOLDS, scoring=SCORING, refit="f1"),
 92          "SVM (RBF kernel)": GridSearchCV(pipe(SVC(probability=True, random_state=SEED)), {"model__C": [0.1, 1, 10]},
 93                                           cv=FOLDS, scoring=SCORING, refit="f1"),
 94      }
```

**Lines 97–98.** The six metrics the grid searches record.

```python
 97  SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "macro_f1": "f1_macro",
 98             "roc_auc": "roc_auc"}
```

**Lines 101–105.** Reads the cross-validation scores of the best setting from a finished grid search.

```python
101  def search_cv(search):
102      i = search.best_index_
103      return {"mean": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in SCORING},
104              "std": {m: float(search.cv_results_[f"std_test_{m}"][i]) for m in SCORING},
105              "setting": str(search.best_params_)}
```

**Lines 108–110.** A score for the one-line rule 'AT RISK if G2 < 10': at least 0.5 exactly when G2 < 10, and higher for lower G2, so ROC-AUC can be computed.

```python
108  def rule_score(g2):
109      """A score for the rule: 0.5 or more exactly when G2 < 10, and higher for lower G2 (so ROC-AUC can be computed)."""
110      return np.clip((19.5 - np.asarray(g2, dtype=float)) / 19.5, 0, 1)
```

**Lines 113–116.** Scores the rule on the same folds (it learns nothing).

```python
113  def rule_cv(train):
114      """The one-line rule 'AT RISK if G2 < 10', scored on the same folds (it learns nothing)."""
115      folds = [all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c])) for _, c in FOLDS.split(train, train.at_risk)]
116      return summarise(folds)
```

**Lines 119–123.** Exact McNemar test: counts the students only the DNN gets right and only the other model gets right. If the models were equally good, each such student is a coin flip, so p comes from a two-sided binomial test.

```python
119  def mcnemar(y, a, b):
120      """Exact McNemar test: on how many students is only A right, and only B right? p < 0.05 = real difference."""
121      a_only, b_only = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
122      p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
123      return {"only_dnn_right": a_only, "only_other_right": b_only, "p_value": p}
```

**Lines 126–129.** Fits an unpenalised logistic regression and returns its log-likelihood: how probable the true labels are under the model.

```python
126  def log_likelihood(X, y):
127      model = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
128      p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
129      return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
```

**Lines 132–138.** Likelihood-ratio test: does adding `extra` columns (e.g. address) make a logistic model fit significantly better? Statistic = 2 × (log-likelihood with − without), compared with a chi-squared distribution.

```python
132  def likelihood_ratio(train, base, extra):
133      """Does adding `extra` columns improve a logistic model that already has `base`? (likelihood-ratio test)"""
134      X0 = pd.get_dummies(train[base], drop_first=True).astype(float)
135      X1 = pd.get_dummies(train[base + extra], drop_first=True).astype(float)
136      stat = 2 * (log_likelihood(X1, train.at_risk) - log_likelihood(X0, train.at_risk))
137      dof = X1.shape[1] - X0.shape[1]
138      return {"statistic": stat, "extra_parameters": dof, "p_value": float(chi2.sf(stat, dof))}
```

**Lines 141–146.** Runs every experiment and saves the results.

```python
141  def main():
142      start = time.time()
143      train, test = split(load_data())
144      report = json.load(open("results/results.json"))
145      final = report["settings"] | {"hidden": tuple(report["settings"]["hidden"])}
146      out = {"protocol": "5-fold stratified CV (seed 42) on the 519 training students; test set only in 'final_test'."}
```

**Lines 148–149.** 1. Reproduce the app's settings with seed 42 (CV F1 0.767), then 4 more seeds to measure luck (average 0.738 ± 0.022).

```python
148      print("1. reproduce the chosen network, then 4 more random seeds (how much is just luck?)")
149      out["seeds"] = {str(s): cv_dnn(train, final | {"seed": s}) for s in [42, 0, 1, 2, 3]}
```

**Lines 151–164.** 2–6. Change one setting at a time from the app's settings: dropout (0, 0.2, 0.6), hidden layers (8; 16; 32-16; 64-32; 16-8-4), optimizer (SGD, SGD with momentum, RMSprop), activation (tanh, sigmoid), number of inputs (10, 20, all).

```python
151      print("2. dropout"); out["dropout"] = {"0.4": out["seeds"]["42"]}
152      out["dropout"] |= {str(d): cv_dnn(train, final | {"dropout": d}) for d in [0.0, 0.2, 0.6]}
153  
154      print("3. hidden layers"); out["hidden"] = {"16-8": out["seeds"]["42"]}
155      out["hidden"] |= {"-".join(map(str, h)): cv_dnn(train, final | {"hidden": h}) for h in [(8,), (16,), (32, 16), (64, 32), (16, 8, 4)]}
156  
157      print("4. optimizers"); out["optimizer"] = {"adam": out["seeds"]["42"]}
158      out["optimizer"] |= {o: cv_dnn(train, final | {"optimizer": o}) for o in ["sgd", "sgd_momentum", "rmsprop"]}
159  
160      print("5. activations"); out["activation"] = {"relu": out["seeds"]["42"]}
161      out["activation"] |= {a: cv_dnn(train, final | {"activation": a}) for a in ["tanh", "sigmoid"]}
162  
163      print("6. number of inputs, with the final settings"); out["features"] = {"5": out["seeds"]["42"]}
164      out["features"] |= {str(k): cv_dnn(train, final, k) for k in [10, 20, "all"]}
```

**Lines 166–173.** 7. Without G1 and G2: the network with the top 5 or all non-grade inputs, logistic regression and random forest on all non-grade inputs, and always-pass.

```python
166      print("7. without the grades G1 and G2")
167      out["no_grades"] = {"DNN, top 5 non-grade inputs": cv_dnn(train, final, 5, NO_GRADES, CATEGORICAL),
168                          "DNN, all non-grade inputs": cv_dnn(train, final, "all", NO_GRADES, CATEGORICAL)}
169      for name, search in traditional("all", NO_GRADES, CATEGORICAL).items():
170          if name in ("Logistic regression", "Random forest"):
171              out["no_grades"][f"{name}, all non-grade inputs"] = search_cv(search.fit(train, train.at_risk))
172      out["no_grades"]["Always 'pass'"] = summarise([all_scores(train.at_risk.iloc[c], np.zeros(len(c)))
173                                                      for _, c in FOLDS.split(train, train.at_risk)])
```

**Lines 175–180.** 8. The 5 inputs as a fixed list, then the 5 plus address, absences, studytime or sex.

```python
175      print("8. add one excluded input to the 5 (fixed columns, no selection step)")
176      base_num, base_cat = ["G1", "G2", "failures"], ["school", "higher"]
177      out["add_one"] = {"the 5 inputs": cv_fixed(train, final, base_num, base_cat)}
178      for f in ["address", "absences", "studytime", "sex"]:
179          num, cat = (base_num + [f], base_cat) if f in NUMERIC else (base_num, base_cat + [f])
180          out["add_one"][f"+ {f}"] = cv_fixed(train, final, num, cat)
```

**Lines 182–188.** 9. Address tests on the training students: raw fail rates, likelihood-ratio tests next to G2 alone and next to the 5 inputs, share of rural students at MS, mean G2 by address.

```python
182      print("9. address: does it add anything once grades are known? (likelihood-ratio tests on training students)")
183      out["address_tests"] = {
184          "raw at-risk rate": train.groupby("address").at_risk.mean().to_dict(),
185          "G2 alone + address": likelihood_ratio(train, ["G2"], ["address"]),
186          "the 5 inputs + address": likelihood_ratio(train, ["G1", "G2", "failures", "school", "higher"], ["address"]),
187          "share of rural students at MS": float((train[train.address == "R"].school == "MS").mean()),
188          "mean G2 rural / urban": train.groupby("address").G2.mean().to_dict()}
```

**Lines 190–195.** 10. Cross-validation of every model on the same folds: the DNN, the G2 rule, logistic regression, decision tree, random forest, SVM, always-pass.

```python
190      print("10. cross-validation of every model (same folds)")
191      out["models_cv"] = {"DNN (app settings)": out["seeds"]["42"], "Rule: AT RISK if G2 < 10": rule_cv(train)}
192      searches = traditional(report["k"])
193      for name, search in searches.items():
194          out["models_cv"][name] = search_cv(search.fit(train, train.at_risk))
195      out["models_cv"]["Always 'pass'"] = out["no_grades"]["Always 'pass'"]
```

**Lines 197–210.** 11. Final test (130 students): the saved app model, the rule and every traditional model, each with a confusion matrix and a McNemar test against the DNN.

```python
197      print("11. final test: every model once on the 130 test students")
198      prep = joblib.load("models/preprocessor.joblib")
199      app_net = keras.models.load_model("models/dnn.keras")
200      y = test.at_risk.to_numpy()
201      p_dnn = predict_at_risk(app_net, prep.transform(test[FEATURES]))
202      dnn_pred = (p_dnn >= 0.5).astype(int)
203      out["final_test"] = {"DNN (saved app model)": all_scores(y, p_dnn) | {"confusion": confusion_matrix(y, dnn_pred).tolist()}}
204      p_rule = rule_score(test.G2)
205      out["final_test"]["Rule: AT RISK if G2 < 10"] = all_scores(y, p_rule) | {"mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p_rule >= 0.5).astype(int))}
206      for name, search in searches.items():
207          p = search.predict_proba(test)[:, 1]
208          out["final_test"][name] = all_scores(y, p) | {"confusion": confusion_matrix(y, (p >= 0.5).astype(int)).tolist(),
209                                                        "mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p >= 0.5).astype(int))}
210      out["final_test"]["Always 'pass'"] = all_scores(y, np.zeros(len(y)))
```

**Lines 212–219.** 12. The final network retrained on all 519 training students with 10 different seeds, each tested: how much does the test score depend on luck? (0.900–0.938).

```python
212      print("12. the same final network retrained with 10 different seeds (luck of the starting weights)")
213      X_train, X_test = prep.transform(train), prep.transform(test)
214      runs = []
215      for s in range(10):
216          net = build_model(X_train.shape[1], **(final | {"seed": s}))
217          h = train_model(net, X_train, train.at_risk.to_numpy())
218          runs.append(all_scores(y, predict_at_risk(net, X_test)) | {"seed": s, "epochs": len(h.history["loss"])})
219      out["final_seeds"] = runs
```

**Lines 221–230.** 13. Permutation importance: shuffle one input 50 times among the test students and measure the average drop in accuracy and ROC-AUC (G2 and G1 matter; the others barely).

```python
221      print("13. which of the 5 inputs does the app model rely on? (permutation importance on the test students)")
222      rng, base_acc, base_auc, imp = np.random.default_rng(SEED), all_scores(y, p_dnn)["accuracy"], all_scores(y, p_dnn)["roc_auc"], {}
223      for f in ["G2", "G1", "failures", "school", "higher"]:
224          drops = []
225          for _ in range(50):
226              shuffled = test.copy(); shuffled[f] = rng.permutation(shuffled[f].to_numpy())
227              p = predict_at_risk(app_net, prep.transform(shuffled[FEATURES]))
228              s = all_scores(y, p); drops.append((base_acc - s["accuracy"], base_auc - s["roc_auc"]))
229          imp[f] = {"accuracy_drop": float(np.mean([d[0] for d in drops])), "auc_drop": float(np.mean([d[1] for d in drops]))}
230      out["permutation_importance"] = imp
```

**Lines 232–239.** 14. Combining with the Maths students (next function), then save everything to `results/experiments_extra.json` and draw the graphs.

```python
232      print("14. what if we added the Maths students to training?")
233      out["combine_subjects"] = combine_subjects(train, test, final)
234  
235      out["minutes"] = (time.time() - start) / 60
236      with open("results/experiments_extra.json", "w") as f:
237          json.dump(out, f, indent=2, default=float)
238      draw(out)
239      print(f"done in {out['minutes']:.1f} min")
```

**Lines 242–257.** Trains on Portuguese training students plus the Maths students, after removing the 71 Maths rows that match a Portuguese TEST student (otherwise leakage), and tests on the same Portuguese test students.

```python
242  def combine_subjects(train, test, final):
243      """Train on Portuguese training students + Maths students, test on the same Portuguese test students.
244      Maths students who are the same person as a Portuguese TEST student are removed first (otherwise leakage)."""
245      maths = load_data("data/student-mat.csv")
246      in_test = maths.merge(test[ID_COLUMNS].drop_duplicates(), on=ID_COLUMNS, how="left", indicator=True)["_merge"] == "both"
247      combined = pd.concat([train, maths[~in_test.to_numpy()]], ignore_index=True)
248      y = test.at_risk.to_numpy()
249      result = {"maths_students": len(maths), "maths_students_matching_a_portuguese_test_student": int(in_test.sum()),
250                "training_students_after_combining": len(combined)}
251      for name, data in [("Portuguese only", train), ("Portuguese + Maths", combined)]:
252          prep = make_preprocessor(5).fit(data, data.at_risk)
253          net = build_model(5, **final)
254          train_model(net, prep.transform(data), data.at_risk.to_numpy())
255          result[name] = all_scores(y, predict_at_risk(net, prep.transform(test))) | {
256              "inputs_kept": list(prep.named_steps["select"].get_feature_names_out())}
257      return result
```

**Lines 260–287.** Portuguese vs Maths with the same pipeline and settings: each file gets its own 80/20 split; the network is cross-validated with 3 seeds, alongside the rule 'G2 < 10' and logistic regression; then each is scored once on that file's test students. Result: on Maths the rule beats the network (CV accuracy 0.924 vs about 0.90); on Portuguese the network beats the rule. Saved to `results/subject_comparison.json`.

```python
260  def compare_subjects_models():
261      """Same pipeline and settings on each subject file: does the DNN beat the one-line rule 'G2 < 10'?
262      Each file gets its own stratified 80/20 split and 5-fold CV on its own training students."""
263      final = {"hidden": (16, 8), "dropout": 0.4, "learning_rate": 0.01, "activation": "relu", "optimizer": "adam"}
264      out = {}
265      for name, path in [("Portuguese", "data/student-por.csv"), ("Maths", "data/student-mat.csv")]:
266          df = load_data(path)
267          train, test = split(df)
268          y = test.at_risk.to_numpy()
269          r = {"students": len(df), "train": len(train), "test": len(test), "test_at_risk": int(y.sum()),
270               "at_risk_share": float(df.at_risk.mean()), "always_pass_test_accuracy": float((y == 0).mean())}
271          r["dnn_cv_by_seed"] = {str(s): cv_dnn(train, final | {"seed": s})["mean"] for s in [42, 0, 1]}
272          r["rule_cv"] = summarise([all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c]))
273                                    for _, c in FOLDS.split(train, train.at_risk)])["mean"]
274          lr = GridSearchCV(Pipeline([("prep", make_preprocessor(5)), ("model", LogisticRegression(max_iter=2000))]),
275                            {"model__C": [0.01, 0.1, 1, 10]}, cv=FOLDS, scoring=SCORING, refit="f1").fit(train, train.at_risk)
276          r["logistic_regression_cv"] = search_cv(lr)["mean"]
277          prep = make_preprocessor(5).fit(train, train.at_risk)
278          net = build_model(5, **final)
279          train_model(net, prep.transform(train), train.at_risk.to_numpy())
280          r["inputs_kept"] = list(prep.named_steps["select"].get_feature_names_out())
281          r["test"] = {"DNN": all_scores(y, predict_at_risk(net, prep.transform(test))),
282                       "Rule: G2 < 10": all_scores(y, rule_score(test.G2)),
283                       "Logistic regression": all_scores(y, lr.predict_proba(test)[:, 1])}
284          out[name] = r
285      with open("results/subject_comparison.json", "w") as f:
286          json.dump(out, f, indent=2, default=float)
287      return out
```

**Lines 290–315.** Graphs: CV F1 (mean ± fold spread) for each experiment, the no-grades comparison, and the permutation importance.

```python
290  def draw(out):
291      # Panels of cross-validation F1 (mean ± std over folds) for each experiment; green = the app's choice
292      panels = [("dropout", "Dropout rate", "0.4"), ("hidden", "Hidden layers", "16-8"), ("optimizer", "Optimizer", "adam"),
293                ("activation", "Activation", "relu"), ("features", "Inputs kept", "5"), ("seeds", "Random seed (same settings)", "42")]
294      fig, axes = plt.subplots(2, 3, figsize=(14, 7))
295      for ax, (key, title, chosen) in zip(axes.flat, panels):
296          names = list(out[key]); m = [out[key][n]["mean"]["f1"] for n in names]; s = [out[key][n]["std"]["f1"] for n in names]
297          ax.bar(names, m, yerr=s, capsize=3, color=[GREEN if n == chosen else GREY for n in names])
298          for x, v in enumerate(m):
299              ax.text(x, 0.05, f"{v:.3f}", ha="center", fontsize=8, color="white")
300          ax.set(ylim=(0, 1), title=title, ylabel="CV F1 (mean ± std)"); ax.tick_params(axis="x", rotation=30)
301      fig.suptitle("NEW experiments: cross-validation F1 on the training students (error bar = spread over the 5 folds)")
302      fig.tight_layout(); fig.savefig(f"{FIG}/extra_experiments.png", dpi=150); plt.close(fig)
303  
304      ng = out["no_grades"]; names = list(ng)
305      fig, ax = plt.subplots(figsize=(8, 3.6))
306      ax.barh(names, [ng[n]["mean"]["f1"] for n in names], color=GREY)
307      ax.axvline(out["seeds"]["42"]["mean"]["f1"], color=GREEN, ls="--", label="DNN with the grades (app)")
308      ax.set(xlim=(0, 1), xlabel="CV F1", title="Without G1 and G2"); ax.legend(); ax.invert_yaxis()
309      fig.tight_layout(); fig.savefig(f"{FIG}/extra_no_grades.png", dpi=150); plt.close(fig)
310  
311      imp = out["permutation_importance"]
312      fig, ax = plt.subplots(figsize=(6, 3.2))
313      ax.barh(list(imp), [imp[f]["accuracy_drop"] for f in imp], color=GREEN)
314      ax.set(xlabel="drop in test accuracy when this input is shuffled", title="What the app model relies on"); ax.invert_yaxis()
315      fig.tight_layout(); fig.savefig(f"{FIG}/extra_importance.png", dpi=150); plt.close(fig)
```

**Lines 318–323.** `python -m src.experiments` runs `main()`; `python -m src.experiments subjects` runs only the Portuguese vs Maths comparison.

```python
318  if __name__ == "__main__":
319      import sys
320      if sys.argv[1:] == ["subjects"]:  # python -m src.experiments subjects   (about 3 minutes)
321          compare_subjects_models()
322      else:
323          main()
```

## `tests/test_project.py` (65 lines)

*Automated checks that the project does what the documentation says.*

**Lines 1–4.** The file's description: each check prints PASS or stops with an error.

```python
  1  """Checks that the project does what the documentation says. Run:  python tests/test_project.py
  2  
  3  Each check prints PASS or stops with an AssertionError explaining what is wrong.
  4  """
```

**Lines 5–17.** Imports; Keras on PyTorch; the project folder on the import path.

```python
  5  import hashlib
  6  import os
  7  import sys
  8  
  9  os.environ.setdefault("KERAS_BACKEND", "torch")
 10  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 11  
 12  import joblib
 13  import keras
 14  import numpy as np
 15  
 16  from src.data import FEATURES, load_data, split
 17  from src.model import predict_at_risk
```

**Lines 19–22.** Loads the data, makes the split, and loads the saved preprocessor and network (the app's model).

```python
 19  df = load_data()
 20  train, test = split(df)
 21  prep = joblib.load("models/preprocessor.joblib")
 22  net = keras.models.load_model("models/dnn.keras")
```

**Lines 25–27.** A helper: stop with a clear message if the condition is false, otherwise print PASS.

```python
 25  def check(name, condition, detail=""):
 26      assert condition, f"FAILED: {name} {detail}"
 27      print("PASS", name)
```

**Lines 30–36.** Data checks: 649 students and 32 inputs; the target is exactly G3 < 10; G3 is not an input; the split is 519/130 with 80/20 at risk; the test students are always the same (fingerprint 49d3d9447142); no student is in both parts.

```python
 30  check("649 students, 32 inputs", df.shape[0] == 649 and len(FEATURES) == 32)
 31  check("target: at_risk = 1 exactly when G3 < 10", ((df.G3 < 10).astype(int) == df.at_risk).all())
 32  check("G3 is not an input", "G3" not in FEATURES and "at_risk" not in FEATURES)
 33  check("split: 519 train / 130 test, 80 / 20 at risk", (len(train), len(test), train.at_risk.sum(), test.at_risk.sum()) == (519, 130, 80, 20))
 34  fingerprint = hashlib.md5(",".join(map(str, sorted(test.index))).encode()).hexdigest()[:12]
 35  check("the same 130 test students every run", fingerprint == "49d3d9447142", fingerprint)
 36  check("no train/test overlap", set(train.index).isdisjoint(test.index))
```

**Lines 38–42.** Leakage check: the scaler's G2 average equals the training students' average, not the full data's. Then checks that exactly the 5 expected columns are kept.

```python
 38  scaler = prep.named_steps["encode"].named_transformers_["numbers"]
 39  g2 = list(scaler.feature_names_in_).index("G2")
 40  check("scaler learned from training students only (no leakage)", abs(scaler.mean_[g2] - train.G2.mean()) < 1e-9)
 41  kept = list(prep.named_steps["select"].get_feature_names_out())
 42  check("the 5 inputs kept", sorted(kept) == sorted(["G2", "G1", "failures", "school_MS", "higher_yes"]), kept)
```

**Lines 44–49.** Model checks: 241 parameters; probabilities between 0 and 1; 121 of 130 test students correct (93.1%); 15 of 20 at-risk caught.

```python
 44  check("241 trainable parameters (5x16+16, 16x8+8, 8x1+1)", net.count_params() == 241, net.count_params())
 45  p = predict_at_risk(net, prep.transform(test[FEATURES]))
 46  pred = (p >= 0.5).astype(int)
 47  check("probabilities are between 0 and 1", ((p >= 0) & (p <= 1)).all())
 48  check("saved app model: 121 of 130 test students correct (93.1%)", (pred == test.at_risk.to_numpy()).sum() == 121)
 49  check("saved app model: 15 of 20 at-risk students caught", int(((pred == 1) & (test.at_risk == 1)).sum()) == 15)
```

**Lines 51–56.** App checks: the prediction doesn't depend on the order of the input columns, and a single student can be predicted on its own.

```python
 51  shuffled = test[FEATURES[::-1]]  # same students, columns in reverse order
 52  p2 = predict_at_risk(net, prep.transform(shuffled[FEATURES]))
 53  check("prediction does not depend on input column order (app reorders to FEATURES)", np.allclose(p, p2))
 54  one = test.iloc[[0]][FEATURES]
 55  check("a single student can be predicted on its own (as in the app)",
 56        np.isclose(predict_at_risk(net, prep.transform(one))[0], p[0], atol=1e-6))
```

**Lines 57–65.** Portability check: rebuilding the network from `dnn_weights.npz` and refitting the preprocessor gives identical predictions.

```python
 57  from src.data import make_preprocessor
 58  from src.model import build_model
 59  weights = np.load("models/dnn_weights.npz")
 60  rebuilt = build_model(5, hidden=(16, 8), dropout=0.4, learning_rate=0.01)
 61  rebuilt.set_weights([weights[f"w{i}"] for i in range(len(weights.files))])
 62  refit = make_preprocessor(5).fit(train, train.at_risk)
 63  check("portable copy (refitted preprocessor + dnn_weights.npz) gives identical predictions",
 64        np.allclose(predict_at_risk(rebuilt, refit.transform(test[FEATURES])), p, atol=1e-6))
 65  print("all checks passed")
```

## `app.py` (283 lines)

*The Streamlit web app.*

**Lines 1–6.** The file's description: the app only loads the saved model; it never trains.

```python
  1  """Streamlit app: enter a student's details and the neural network predicts PASS or AT RISK.
  2  
  3  Run:  streamlit run app.py
  4  The app does not train anything. It loads the saved preprocessor (models/preprocessor.joblib) and the saved
  5  network (models/dnn.keras) created by `python -m src.train`.
  6  """
```

**Lines 7–19.** Keras runs on PyTorch; then the libraries and our own data, names and reasons.

```python
  7  import os
  8  
  9  os.environ.setdefault("KERAS_BACKEND", "torch")
 10  
 11  import json
 12  
 13  import joblib
 14  import keras
 15  import pandas as pd
 16  import streamlit as st
 17  
 18  from src.data import CATEGORICAL, DESCRIPTIONS, FEATURES, GROUPS, load_data, split
 19  from src.reasons import REASONS
```

**Line 21.** AT RISK if the chance of failing is 50% or more.

```python
 21  THRESHOLD = 0.5  # probability of failing at or above 50% -> AT RISK
```

**Lines 22–33.** Readable labels for coded values (for example GP → Gabriel Pereira, 1 → '< 2 h / week').

```python
 22  LEVEL_1_5 = {1: "1 · very low", 2: "2 · low", 3: "3 · medium", 4: "4 · high", 5: "5 · very high"}
 23  CHOICES = {  # readable labels for the coded values in the dataset
 24      "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}, "sex": {"F": "Female", "M": "Male"},
 25      "address": {"U": "Urban", "R": "Rural"}, "famsize": {"LE3": "3 or fewer", "GT3": "More than 3"},
 26      "Pstatus": {"T": "Living together", "A": "Apart"},
 27      "Medu": {0: "None", 1: "Primary (4th grade)", 2: "5th–9th grade", 3: "Secondary", 4: "Higher education"},
 28      "traveltime": {1: "< 15 min", 2: "15–30 min", 3: "30 min – 1 h", 4: "> 1 h"},
 29      "studytime": {1: "< 2 h / week", 2: "2–5 h / week", 3: "5–10 h / week", 4: "> 10 h / week"},
 30      "famrel": LEVEL_1_5, "freetime": LEVEL_1_5, "goout": LEVEL_1_5, "Dalc": LEVEL_1_5, "Walc": LEVEL_1_5,
 31      "health": {1: "1 · very bad", 2: "2 · bad", 3: "3 · fair", 4: "4 · good", 5: "5 · very good"},
 32  }
 33  CHOICES["Fedu"] = CHOICES["Medu"]
```

**Line 34.** Inputs shown as sliders, with the allowed ranges from the codebook. This is input validation: impossible values can't be entered.

```python
 34  SLIDERS = {"age": (15, 22), "G1": (0, 20), "G2": (0, 20), "failures": (0, 3)}  # allowed ranges from the codebook
```

**Lines 36–46.** Page title, wide layout and a little styling: the green PASS and red AT RISK badges, and the result panel staying in view.

```python
 36  st.set_page_config(page_title="Student Performance Predictor", layout="wide")
 37  st.markdown("""<style>
 38    .block-container {padding-top: 2rem; max-width: 1200px;}
 39    h1 {font-weight: 650; letter-spacing: -0.02em;}
 40    .badge {display: inline-block; padding: 0.35rem 0.8rem; border-radius: 6px; font-weight: 650; font-size: 1.6rem;}
 41    .pass {background: #dcfce7; color: #166534;}
 42    .risk {background: #fee2e2; color: #991b1b;}
 43    .muted {color: #71717a; font-size: 0.9rem;}
 44    @media (min-width: 900px) {div[data-testid="stColumn"]:has(.result-anchor) {position: sticky; top: 3.5rem; align-self: flex-start;}}
 45    @media (max-width: 899px) {div[data-testid="stHorizontalBlock"]:has(.result-anchor) {flex-direction: column-reverse;}}
 46  </style>""", unsafe_allow_html=True)
```

**Lines 49–51.** Loads the saved preprocessor and network once (cached), so they are not reloaded on every click.

```python
 49  @st.cache_resource
 50  def load_models():
 51      return joblib.load("models/preprocessor.joblib"), keras.models.load_model("models/dnn.keras")
```

**Lines 54–61.** Loads the training students (for typical values and fail rates), `results/results.json` (all scores) and `results/experiments_extra.json` (the NEW checks).

```python
 54  @st.cache_data
 55  def load_reference():
 56      train, _ = split(load_data())  # the same 519 training students the model learned from
 57      with open("results/results.json") as f:
 58          report = json.load(f)
 59      with open("results/experiments_extra.json") as f:  # NEW checks from `python -m src.experiments`
 60          extra = json.load(f)
 61      return train, report, extra
```

**Lines 64–69.** Runs the loaders (also `results/experiments_extra.json`, the NEW checks). `used` = the 5 inputs the model uses. `typical` = the most common value of each input, used as the defaults.

```python
 64  prep, net = load_models()
 65  train, report, extra = load_reference()
 66  kept = report["kept_columns"]
 67  # Which of the 32 inputs the model uses (a kept column like "school_MS" belongs to the input "school")
 68  used = [c for c in FEATURES if any(k == c or k.startswith(c + "_") for k in kept)]
 69  typical = {c: train[c].mode()[0] if c in CATEGORICAL else int(train[c].median()) for c in FEATURES}
```

**Lines 72–75.** THE PREDICTION: put the inputs in the training order, apply the same preprocessing as in training, and ask the network for the chance of failing.

```python
 72  def risk(students):
 73      """Probability of being at risk, using exactly the same preprocessing as in training."""
 74      X = prep.transform(pd.DataFrame(students)[FEATURES])
 75      return net.predict(X, verbose=0)[:, 0]
```

**Lines 78–88.** Draws one input: its label ('used by model' if used), its (?) tooltip with the reason, and a slider, number box or dropdown.

```python
 78  def field(name):
 79      label = DESCRIPTIONS[name] + (" · used by model" if name in used else "")
 80      why = ("Used by the model. " if name in used else "Not used by the model. ") + REASONS[name]
 81      if name in SLIDERS:
 82          return st.slider(label, *SLIDERS[name], typical[name], key=name, help=why)
 83      if name == "absences":
 84          return st.number_input(label, 0, 93, typical[name], key=name, help=why)
 85      options = sorted(train[name].unique())
 86      fmt = CHOICES.get(name, {}).get
 87      return st.selectbox(label, options, index=options.index(typical[name]), key=name, help=why,
 88                          format_func=lambda v: fmt(v) or str(v).replace("_", " ").capitalize())
```

**Lines 91–96.** The title, the subtitle and the four tabs.

```python
 91  st.title("Student Performance Predictor")
 92  st.markdown('<p class="muted">A deep neural network predicts whether a Portuguese secondary-school student will '
 93              '<b>pass</b> (final grade G3 ≥ 10 out of 20) or is <b>at risk</b> of failing.</p>', unsafe_allow_html=True)
 94  
 95  tab_predict, tab_results, tab_features, tab_about = st.tabs(
 96      ["1 · Predict", "2 · Results & graphs", "3 · Feature choices", "4 · About"])
```

**Lines 98–108.** Tab 1: the form in four boxes (one per group), every answer stored in `student`.

```python
 98  # ---------------------------------------------------------------- 1. Predict
 99  with tab_predict:
100      form_col, result_col = st.columns([3, 2], gap="large")
101      student = {}
102      with form_col:
103          boxes = [*st.columns(2), *st.columns(2)]
104          for box, (group, cols) in zip(boxes, GROUPS.items()):
105              with box.container(border=True):
106                  st.markdown(f"**{group}**")
107                  for c in cols:
108                      student[c] = field(c)
```

**Lines 110–124.** The result panel: calculate the chance of failing and show PASS or AT RISK, the percentage, an 'uncertain' note near 50%, a progress bar, and a warning for unusually high absences.

```python
110      with result_col:
111          st.markdown('<div class="result-anchor"></div>', unsafe_allow_html=True)
112          p = float(risk([student])[0])
113          with st.container(border=True):
114              st.markdown("Prediction")
115              st.markdown(f'<span class="badge {"risk" if p >= THRESHOLD else "pass"}">'
116                          f'{"AT RISK" if p >= THRESHOLD else "PASS"}</span>', unsafe_allow_html=True)
117              st.markdown(f"Chance of failing: **{p:.0%}**  \n<span class='muted'>AT RISK if 50% or more."
118                          f"{' Close to 50%, so treat it as uncertain.' if abs(p - THRESHOLD) < 0.15 else ''}</span>",
119                          unsafe_allow_html=True)
120              st.progress(p)
121              if student["absences"] > train["absences"].max():
122                  st.warning(f"No training student had more than {train['absences'].max()} absences, so this is less reliable.")
123  
124          with st.container(border=True):
```

**Lines 125–137.** The explanation: for each used input that differs from typical, put it back to typical, predict again, and show how much the chance changed (largest effects first).

```python
125              st.markdown("**What pushed this result**")
126              # For each input the model uses: set it back to a typical value and see how much the chance changes.
127              changed = [c for c in used if student[c] != typical[c]]
128              effects = dict(zip(changed, p - risk([student | {c: typical[c]} for c in changed]))) if changed else {}
129              shown = [(c, d) for c, d in sorted(effects.items(), key=lambda kv: -abs(kv[1])) if abs(d) >= 0.01][:4]
130              if not shown:
131                  st.markdown("This student looks like a typical student on everything the model uses.")
132              for c, d in shown:
133                  st.markdown(f"- **{DESCRIPTIONS[c]}** = {student[c]} (typical: {typical[c]}) "
134                              f"{'raises' if d > 0 else 'lowers'} the chance of failing by {abs(d):.0%}")
135              st.markdown("<span class='muted'>Each line sets one input back to a typical value and measures the change.</span>",
136                          unsafe_allow_html=True)
137          st.caption(f"The model uses {len(used)} of the 32 inputs: {', '.join(used)}.")
```

**Lines 138–150.** A fold-out explanation: the 3 steps from answers to probability, what the percentage means, and why it is not a guarantee (the model missed 5 of 20 failing test students and raised 4 false alarms).

```python
138          with st.expander("How is this prediction made?"):
139              st.markdown("""
140  1. Your 32 answers go through **exactly the same preparation as in training**: text answers become 0/1 columns, numbers are
141     rescaled with the training students' averages, and the 5 chosen columns are kept.
142  2. The 5 numbers go through the network: **5 → 16 neurons (ReLU) → 8 neurons (ReLU) → 1 neuron (sigmoid)**.
143     Each neuron computes a weighted sum of its inputs plus a bias, then its activation function.
144  3. The sigmoid output is a number between 0 and 1: the model's **estimated chance of failing** (G3 below 10).
145     **50% or more → AT RISK**, otherwise PASS.
146  
147  **What the percentage means:** it is an estimate, not a guarantee. On the 130 test students the model was right 93% of the
148  time, but it still missed 5 of 20 failing students and raised 4 false alarms. Use it to decide who to **talk to**, never to
149  decide anything about a student.
150  """)
```

**Lines 152–156.** Tab 2: the test scores (accuracy, precision, recall, F1), a note on why accuracy alone is not enough, the confusion matrix in words, the comparison graph and table, the choices graph, the learning curve, and a table of the final settings.

```python
152  # ---------------------------------------------------------------- 2. Results & graphs
153  with tab_results:
154      dnn = report["models"]["DNN (neural network)"]["test"]
155      (tn, fp), (fn, tp) = report["confusion_matrix"]
156      st.markdown("**Final scores on the 130 test students** (kept aside; the model never saw them while learning or choosing settings)")
```

**Lines 157–184.** Adds ROC-AUC for the same app model (from the NEW checks), and a note with the 10-seed retraining range (90.0–93.8%), which explains why a computer that retrains the model can show a slightly different score.

```python
157      full = extra["final_test"]["DNN (saved app model)"]  # the same app model, with extra metrics
158      c = st.columns(5)
159      c[0].metric("Accuracy", f"{dnn['accuracy']:.1%}", help="Share of all students predicted correctly (121 of 130)")
160      c[1].metric("Precision", f"{dnn['precision']:.1%}", help="Of the students we flagged AT RISK, how many really failed")
161      c[2].metric("Recall", f"{dnn['recall']:.1%}", help="Of the students who really failed, how many we flagged")
162      c[3].metric("F1 score", f"{dnn['f1']:.3f}", help="Balance of precision and recall")
163      c[4].metric("ROC-AUC", f"{full['roc_auc']:.3f}", help="How well the probabilities rank failing students above passing ones (1 = perfect, 0.5 = guessing)")
164      seeds = [r["accuracy"] for r in extra["final_seeds"]]
165      st.caption(f"These are the scores of the model this app uses. Retraining the same network with other random starting "
166                 f"weights gives {min(seeds):.1%}–{max(seeds):.1%} (average {sum(seeds) / len(seeds):.1%}), which is why another "
167                 "computer that retrains it (for example Kaggle) can show a slightly different number.")
168      st.info("Only 15% of students fail, so a model that always says 'pass' already gets 84.6% accuracy. "
169              "That is why we also look at recall and F1: they check that we actually find the failing students.")
170  
171      left, right = st.columns([2, 3])
172      left.image("results/figures/confusion.png", width=340)
173      right.markdown(f"""**Confusion matrix, in words**
174  - **{tn}** passing students correctly predicted PASS
175  - **{tp}** failing students correctly flagged AT RISK
176  - **{fp}** false alarms (flagged AT RISK but passed)
177  - **{fn}** missed (predicted PASS but failed)""")
178  
179      st.markdown("**DNN vs traditional machine learning** (same students, same inputs, same 5-fold cross-validation)")
180      st.image("results/figures/comparison.png")
181      rows = {name: {"CV accuracy": r["cv"]["accuracy"] if r["cv"] else float("nan"), "CV F1": r["cv"]["f1"] if r["cv"] else float("nan"),
182                     "Test accuracy": r["test"]["accuracy"], "Test precision": r["test"]["precision"],
183                     "Test recall": r["test"]["recall"], "Test F1": r["test"]["f1"]} for name, r in report["models"].items()}
184      st.dataframe(pd.DataFrame(rows).T.style.format("{:.3f}", na_rep="–"), width="stretch")
```

**Lines 185–206.** The honest reading of the comparison: McNemar's test finds no significant difference between the DNN and any other model (smallest p = 0.34), so the DNN matches the traditional models rather than beating them.

```python
185      mc = {n: r["mcnemar_vs_dnn"]["p_value"] for n, r in extra["final_test"].items() if "mcnemar_vs_dnn" in r}
186      st.warning("**Honest reading:** no model is significantly better than another. On the test students, McNemar's test "
187                 f"gives p ≥ {min(mc.values()):.2f} for every comparison with the DNN (p < 0.05 would mean a real difference), and in "
188                 "cross-validation all trained models have F1 between 0.75 and 0.77. The DNN matches the traditional models; it is "
189                 "used because the project is about deep neural networks, not because it wins.")
190  
191      st.markdown("**Why these choices** (each tested with 5-fold cross-validation on the training students; green = chosen)")
192      st.image("results/figures/choices.png")
193      st.markdown("**How the network learned**")
194      st.image("results/figures/learning_curve.png", width=620)
195      s = report["settings"]
196      st.markdown(f"""**The final network**
197  | Part | Choice | Why |
198  |---|---|---|
199  | Inputs | {len(kept)} columns | Feature selection (tab 3) |
200  | Hidden layers | {s['hidden'][0]} then {s['hidden'][1]} neurons | Best of the grid search |
201  | Activation | {s['activation']} | Best in the activation test (graph above) |
202  | Dropout | {s['dropout']} | Best of the grid search; stops the network memorising |
203  | Output | 1 neuron, sigmoid | Gives a probability between 0 and 1 |
204  | Loss | binary cross-entropy | Standard loss for yes/no predictions |
205  | Optimizer | {s['optimizer']}, learning rate {s['learning_rate']} | Best in the optimizer test and grid search |
206  | Early stopping | stop after 20 epochs without improvement | Trained {report['epochs_trained']} epochs, kept epoch {report['best_epoch']} |""")
```

**Lines 208–218.** Tab 3: how the inputs were chosen, the 5 / 10 / 20 / all results, and the information-score graph.

```python
208  # ---------------------------------------------------------------- 3. Feature choices
209  with tab_features:
210      exp = report["experiments"]["features"]
211      st.markdown(f"""**How we chose the inputs**
212  1. All **32** inputs were considered. Text columns become 0/1 columns, so there are 45 columns in total.
213  2. Each column gets an **information score**: how much it tells us about pass / at risk (mutual information), calculated on the training students only.
214  3. We kept the **top {len(kept)}**. We tested keeping 5, 10, 20 or all 45 columns with cross-validation, and {report['k']} gave the best F1:
215  """)
216      st.table(pd.DataFrame({k: {"CV accuracy": f"{v['accuracy']:.3f}", "CV F1": f"{v['f1']:.3f}"} for k, v in exp.items()}).T
217               .rename_axis("Columns kept"))
218      st.image("results/figures/feature_scores.png", width=560)
```

**Lines 219–231.** Evidence that the input choice is right: without G1 and G2 the network is no better than always saying 'pass'; adding any one excluded input never helped; and the likelihood-ratio tests found no evidence that address adds anything.

```python
219      ng, add = extra["no_grades"], extra["add_one"]
220      st.markdown(f"""**Checks that the choice is right** (cross-validation F1 on the training students)
221  - **Without G1 and G2** the network scores only {ng['DNN, top 5 non-grade inputs']['mean']['f1']:.2f} F1 and
222    {ng['DNN, top 5 non-grade inputs']['mean']['accuracy']:.1%} accuracy, about the same as always saying "pass" (84.6%).
223    The grades carry almost all the information.
224  - **Adding one more input to the 5 never helped:** """ + ", ".join(f"{n} {r['mean']['f1']:.3f}" for n, r in add.items()) + f""".
225  - **Address, tested formally:** a likelihood-ratio test finds no evidence that address improves a model that already knows
226    G2 (p = {extra['address_tests']['G2 alone + address']['p_value']:.2f}) or the 5 inputs
227    (p = {extra['address_tests']['the 5 inputs + address']['p_value']:.2f}).
228  """)
229  
230      info = report["info_scores"]
231      ranked = sorted(info, key=info.get, reverse=True)
```

**Lines 233–236.** Finds an input's best information score and its rank out of 45.

```python
233      def evidence(f):
234          cols = [c for c in info if c == f or c.startswith(f + "_")]
235          best = max(cols, key=info.get)
236          return info[best], ranked.index(best) + 1
```

**Lines 238–249.** The lookup box: shows whether the input is used, its reason, score and rank, and the fail rate for each of its values.

```python
238      pick = st.selectbox("Ask about any input", FEATURES, index=FEATURES.index("address"),
239                          format_func=lambda f: f"{DESCRIPTIONS[f]} ({f})")
240      score, rank = evidence(pick)
241      with st.container(border=True):
242          st.markdown(f"**{DESCRIPTIONS[pick]}** is **{'USED' if pick in used else 'NOT USED'}** by the model.  \n{REASONS[pick]}")
243          a, b = st.columns(2)
244          a.metric("Information score", f"{score:.3f}")
245          b.metric("Rank", f"{rank} of 45", help=f"The top {len(kept)} are kept")
246          if train[pick].nunique() <= 6:
247              rates = train.groupby(pick).at_risk.agg(["mean", "size"])
248              st.table(pd.DataFrame({"At-risk rate": rates["mean"].map("{:.0%}".format), "Students": rates["size"]})
249                       .rename(index=lambda v: CHOICES.get(pick, {}).get(v, v)))
```

**Lines 251–254.** A table of all 32 inputs: used or not, rank, and reason.

```python
251      st.markdown("**All 32 inputs**")
252      table = pd.DataFrame([{"Input": DESCRIPTIONS[f], "Used": "yes" if f in used else "no", "Rank": evidence(f)[1],
253                             "Why": REASONS[f]} for f in FEATURES]).sort_values("Rank").set_index("Input")
254      st.table(table)
```

**Lines 256–283.** Tab 4: project, data source, method and a responsible-use note.

```python
256  # ---------------------------------------------------------------- 4. About
257  with tab_about:
258      st.markdown("""
259  **Project.** Student Academic Performance Prediction using Deep Neural Networks · 24CAI0306 Deep Neural Networks ·
260  B.E. CSE-AIML, Semester 5 · Kavin Thakur.
261  
262  **Data.** UCI Student Performance dataset (Portuguese course): 649 students from two schools in Portugal, 2005–06
263  (P. Cortez and A. Silva, 2008, CC BY 4.0). AT RISK means a final grade G3 below 10 out of 20.
264  
265  **Method.** 80% of students for training, 20% kept aside for testing. Text columns one-hot encoded, numbers standardised,
266  top columns chosen by information score. A Keras neural network (Dense + Dropout layers, sigmoid output) chosen by
267  grid search with 5-fold cross-validation, and compared with logistic regression, a decision tree and a random forest.
268  
269  **Why the Portuguese data?** More students (649 vs 395 in Maths), a bigger test set (130 vs 79), and fewer unexplained
270  zero grades (15 vs 38). The two files can't be safely combined: 382 students appear in both, without an ID.
271  
272  **How good is it?** The app's model is right for 93.1% of the 130 test students and catches 15 of 20 failing students.
273  Logistic regression, a decision tree, random forest and an SVM do equally well (no significant difference).
274  
275  **Limitations.**
276  - It relies almost entirely on the period grades G1 and G2, so it is a mid-year warning, not an admission-time one.
277  - 649 students from two schools in one year.
278  - "School" partly reflects background (rural, parents' education).
279  
280  **Use responsibly.** Use it to start a conversation with a student, never to decide something about them.
281  
282  Code: github.com/auraCodesKM/student-performance-dnn
283  """)
```
