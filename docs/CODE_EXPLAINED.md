# The code, explained line by line

Every line of the project's code, in the order it runs, with a plain explanation of each block.
Files: `src/data.py` (step 1, data) → `src/model.py` (step 2, network) → `src/train.py` (step 3, choices, training, comparison) → `src/eda.py` (data checks) → `src/experiments.py` (NEW checks) → `src/figures.py` (all graphs) → `tests/test_project.py` (automated checks) → `app.py` (the app).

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

## `src/model.py` (43 lines)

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

**Lines 10–13.** Builds the network. Settings: number of inputs, hidden layer sizes, dropout rate, learning rate, activation function, optimizer, and `task` (classification for the app; regression for the version that predicts the mark G3).

```python
 10  def build_model(n_inputs, hidden=(16, 8), dropout=0.3, learning_rate=0.001, activation="relu", optimizer="adam", seed=42,
 11                  task="classification"):
 12      """inputs -> hidden layers (each: Dense + Dropout) -> 1 output with sigmoid = probability of being at risk.
 13      task="regression": the same network, but the output is the predicted final grade G3 (linear output, MSE loss)."""
```

**Line 14.** Fixes the random starting weights (seed 42 by default), so the same settings always give the same network on the same library versions. Experiments pass other seeds to measure how much luck matters.

```python
 14      keras.utils.set_random_seed(seed)  # same starting weights every time, so results are repeatable
```

**Line 15.** A Sequential model is a stack of layers, one after another. The first item says how many inputs there are.

```python
 15      model = keras.Sequential([keras.Input(shape=(n_inputs,))])
```

**Lines 16–17.** For each hidden layer (16, then 8): a `Dense` layer, where every neuron is connected to every input, with the chosen activation (ReLU) and He initialisation (good starting weights for ReLU).

```python
 16      for units in hidden:
 17          model.add(layers.Dense(units, activation=activation, kernel_initializer="he_normal"))
```

**Line 18.** After each hidden layer, `Dropout` switches off 40% of the neurons at random during training, so the network can't memorise the training students.

```python
 18          model.add(layers.Dropout(dropout))  # randomly switches off neurons while training, to avoid overfitting
```

**Lines 19–22.** The output layer: 1 neuron. Classification (the app): sigmoid, giving a number between 0 and 1, the chance of failing. Regression: no activation (linear), so it can output any number, the predicted grade.

```python
 19      if task == "regression":
 20          model.add(layers.Dense(1))  # linear output: any number (the predicted grade)
 21      else:
 22          model.add(layers.Dense(1, activation="sigmoid"))  # output between 0 and 1
```

**Lines 23–25.** Chooses the optimizer, the method that updates the weights: Adam (adjusts each weight's step size; the app uses this), SGD (fixed step size), SGD with momentum 0.9, or RMSprop. `learning_rate` is the step size.

```python
 23      opt = {"adam": keras.optimizers.Adam, "sgd": keras.optimizers.SGD, "rmsprop": keras.optimizers.RMSprop,
 24             "sgd_momentum": lambda learning_rate: keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9),
 25             }[optimizer](learning_rate=learning_rate)
```

**Lines 26–30.** Prepares the model for training: the optimizer and the loss. Classification: binary cross-entropy (the standard loss for yes/no answers) with accuracy as an extra measure. Regression: mean squared error, with MAE (average error in marks).

```python
 26      if task == "regression":
 27          model.compile(optimizer=opt, loss="mse", metrics=["mae"])  # mean squared error; MAE = average error in marks
 28      else:
 29          model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
 30      return model
```

**Lines 33–35.** Trains the network. Optional `class_weight` makes mistakes on one class count more (used only in the class-weight experiment).

```python
 33  def train_model(model, X, y, class_weight=None):
 34      """Train with early stopping: stop when the validation loss hasn't improved for 20 epochs, keep the best weights.
 35      class_weight (optional, e.g. {0: 0.59, 1: 3.24}) makes mistakes on the rarer class count more in the loss."""
```

**Line 36.** Early stopping: watches the validation loss and stops when it hasn't improved for 20 epochs, then restores the best weights.

```python
 36      stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
```

**Lines 37–38.** Training (class weights, if given, are passed on): 15% of the training students are held back as the validation set; at most 300 epochs; batches of 32 students; `verbose=0` hides the progress bar. It returns the history of the losses (used for the learning curve).

```python
 37      return model.fit(X, y, validation_split=0.15, epochs=300, batch_size=32, callbacks=[stop], verbose=0,
 38                       class_weight=class_weight)
```

**Lines 41–43.** Returns each student's chance of failing (the sigmoid output).

```python
 41  def predict_at_risk(model, X):
 42      """Probability of being at risk for each student."""
 43      return model.predict(X, verbose=0)[:, 0]
```

## `src/train.py` (121 lines)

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

**Lines 12–21.** Libraries: `json` and `joblib` save results and the preprocessor; `numpy`; the three traditional models; the metrics; `GridSearchCV` and `StratifiedKFold` for cross-validation; `Pipeline`.

```python
 12  import json
 13  
 14  import joblib
 15  import numpy as np
 16  from sklearn.ensemble import RandomForestClassifier
 17  from sklearn.linear_model import LogisticRegression
 18  from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
 19  from sklearn.model_selection import GridSearchCV, StratifiedKFold
 20  from sklearn.pipeline import Pipeline
 21  from sklearn.tree import DecisionTreeClassifier
```

**Lines 23–24.** Our own functions from steps 1 and 2.

```python
 23  from src.data import SEED, load_data, make_preprocessor, split
 24  from src.model import build_model, predict_at_risk, train_model
```

**Line 26.** The 5 cross-validation folds (the same for every experiment, so comparisons are fair).

```python
 26  FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # the same 5 folds for every experiment
```

**Line 27.** The starting settings, before any tuning.

```python
 27  START = {"hidden": (16, 8), "dropout": 0.3, "learning_rate": 0.001, "activation": "relu", "optimizer": "adam"}
```

**Lines 30–32.** Calculates accuracy, precision, recall and F1 for a set of predictions.

```python
 30  def scores(y_true, y_pred):
 31      return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
 32              "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}
```

**Lines 35–37.** 5-fold cross-validation of the neural network with given settings.

```python
 35  def cv_dnn(train, k, settings):
 36      """5-fold cross-validation of the DNN. Scaling and feature selection are re-learned inside each fold (no leakage)."""
 37      folds = []
```

**Lines 38–43.** For each of the 5 folds: learn the preprocessing from the 4 training parts only (no leakage), build and train the network, predict the 5th part (AT RISK if chance ≥ 0.5) and score it.

```python
 38      for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
 39          part, check = train.iloc[fit_rows], train.iloc[check_rows]
 40          prep = make_preprocessor(k).fit(part, part.at_risk)
 41          model = build_model(prep.transform(part).shape[1], **settings)
 42          train_model(model, prep.transform(part), part.at_risk.to_numpy())
 43          folds.append(scores(check.at_risk, predict_at_risk(model, prep.transform(check)) >= 0.5))
```

**Lines 44–46.** Averages the 5 fold scores, prints them and returns them.

```python
 44      result = {m: float(np.mean([f[m] for f in folds])) for m in folds[0]}
 45      print(f"  k={k!s:>3} {settings} -> CV accuracy {result['accuracy']:.3f}, F1 {result['f1']:.3f}", flush=True)
 46      return result
```

**Lines 49–50.** Picks the option with the highest F1.

```python
 49  def best_by_f1(options):
 50      return max(options, key=lambda name: options[name]["f1"])
```

**Line 53.** Runs everything.

```python
 53  def main():
```

**Lines 54–55.** Loads the data, makes the split and gets the answers (0/1) for both parts.

```python
 54      train, test = split(load_data())
 55      y_train, y_test = train.at_risk.to_numpy(), test.at_risk.to_numpy()
```

**Lines 57–61.** Experiment A: cross-validate with 5, 10, 20 and all columns, and keep the best number (5 won).

```python
 57      # A. How many input columns to keep?
 58      print("A. number of features")
 59      features = {str(k): cv_dnn(train, k, START) for k in [5, 10, 20, "all"]}
 60      k = best_by_f1(features)
 61      k = k if k == "all" else int(k)
```

**Lines 63–68.** Experiment B (grid search): 2 layer sizes × 2 dropout rates × 2 learning rates = 8 combinations, each cross-validated; keep the best (16-8, dropout 0.4, learning rate 0.01).

```python
 63      # B. Grid search: 2 layer sizes x 2 dropout rates x 2 learning rates = 8 combinations
 64      print("B. grid search")
 65      grid = {f"{h[0]}-{h[1]} | dropout {d} | lr {lr}": START | {"hidden": h, "dropout": d, "learning_rate": lr}
 66              for h in [(16, 8), (32, 16)] for d in [0.2, 0.4] for lr in [0.001, 0.01]}
 67      grid_scores = {name: cv_dnn(train, k, s) for name, s in grid.items()}
 68      settings = grid[best_by_f1(grid_scores)]
```

**Lines 70–75.** Experiments C and D: test ReLU vs tanh vs sigmoid (ReLU won), then Adam vs SGD (Adam won). Each time the winner is kept.

```python
 70      # C. Which activation function?  D. Which optimizer?
 71      print("C. activation"); activation = {a: cv_dnn(train, k, settings | {"activation": a}) for a in ["relu", "tanh", "sigmoid"]}
 72      settings = settings | {"activation": best_by_f1(activation)}
 73      print("D. optimizer"); optimizer = {o: cv_dnn(train, k, settings | {"optimizer": o}) for o in ["adam", "sgd"]}
 74      settings = settings | {"optimizer": best_by_f1(optimizer)}
 75      print("final settings:", k, settings)
```

**Lines 77–82.** Train the final network on all 519 training students: learn the preprocessing, build the network with the chosen settings, train it, then predict the 130 test students once.

```python
 77      # E. Train the final DNN on all 519 training students, then test once on the 130 test students
 78      prep = make_preprocessor(k).fit(train, y_train)
 79      X_train, X_test = prep.transform(train), prep.transform(test)
 80      dnn = build_model(X_train.shape[1], **settings)
 81      history = train_model(dnn, X_train, y_train)
 82      dnn_pred = (predict_at_risk(dnn, X_test) >= 0.5).astype(int)
```

**Lines 83–84.** The network's cross-validation score is the score from experiment D for the chosen optimizer (exactly the final settings), plus its test scores.

```python
 83      # The last experiment (D) already cross-validated exactly these final settings, so that is the DNN's CV score.
 84      results = {"DNN (neural network)": {"cv": optimizer[settings["optimizer"]], "test": scores(y_test, dnn_pred)}}
```

**Lines 86–91.** The three traditional models, each with a small grid of its main setting: logistic regression (C: regularisation strength), decision tree (max depth), random forest (300 trees, max depth).

```python
 86      # F. Traditional machine learning: same inputs, same folds, each with a small grid search of its main setting
 87      traditional = {
 88          "Logistic regression": (LogisticRegression(max_iter=2000), {"model__C": [0.01, 0.1, 1, 10]}),
 89          "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [2, 3, 5, 8]}),
 90          "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED), {"model__max_depth": [3, 6, None]}),
 91      }
```

**Lines 92–97.** For each: put the same preprocessing in front, run a grid search with the same 5 folds (choosing by F1), record its cross-validation scores, and score it on the test students.

```python
 92      for name, (model, grid_ml) in traditional.items():
 93          search = GridSearchCV(Pipeline([("prep", make_preprocessor(k)), ("model", model)]), grid_ml, cv=FOLDS,
 94                                scoring=["accuracy", "precision", "recall", "f1"], refit="f1").fit(train, y_train)
 95          i = search.best_index_
 96          results[name] = {"cv": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in ["accuracy", "precision", "recall", "f1"]},
 97                           "test": scores(y_test, search.predict(test)), "setting": str(search.best_params_)}
```

**Line 98.** The simplest baseline: always say PASS (84.6% accuracy, but it finds no failing students).

```python
 98      results["Always predict 'pass'"] = {"cv": None, "test": scores(y_test, np.zeros_like(y_test))}
```

**Lines 100–117.** Saves the preprocessor and the network (used by the app), plus the network's weights as plain NumPy arrays (`dnn_weights.npz`), which any Keras version can load (Kaggle's older Keras cannot open the .keras file). Then saves the chosen columns, their information scores, every experiment, all model scores, the confusion matrix and the epochs into `results/results.json`, and the loss/accuracy of every epoch into `results/training_history.json` (for the learning-curve graph). All graphs are drawn separately by `src/figures.py`.

```python
100      # G. Save the model and the results (all figures: python -m src.figures)
101      os.makedirs("models", exist_ok=True)
102      joblib.dump(prep, "models/preprocessor.joblib")
103      dnn.save("models/dnn.keras")
104      # The same weights as plain NumPy arrays: any Keras version can rebuild the network with build_model() and load them
105      # (a .keras file saved by Keras 3.15 cannot be opened by older Keras versions, e.g. 3.13 on Kaggle).
106      np.savez("models/dnn_weights.npz", **{f"w{i}": w for i, w in enumerate(dnn.get_weights())})
107      kept = list(prep.named_steps["select"].get_feature_names_out())
108      info = dict(zip(prep.named_steps["select"].feature_names_in_, prep.named_steps["select"].scores_))
109      report = {"k": k, "settings": settings, "kept_columns": kept, "info_scores": info,
110                "experiments": {"features": features, "grid": grid_scores, "activation": activation, "optimizer": optimizer},
111                "models": results, "confusion_matrix": confusion_matrix(y_test, dnn_pred).tolist(),
112                "epochs_trained": len(history.history["loss"]), "best_epoch": int(np.argmin(history.history["val_loss"])) + 1}
113      with open("results/results.json", "w") as f:
114          json.dump(report, f, indent=2, default=float)
115      with open("results/training_history.json", "w") as f:  # loss/accuracy per epoch, for the learning-curve figure
116          json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=1)
117      print("test scores:", {n: round(r["test"]["accuracy"], 3) for n, r in results.items()})
```

**Lines 120–121.** Runs `main()` when you type `python -m src.train`.

```python
120  if __name__ == "__main__":
121      main()
```

## `src/eda.py` (73 lines)

*Exploratory data analysis: checks the data and saves the numbers (graphs are in src/figures.py).*

**Lines 1–5.** The file's description.

```python
  1  """Exploratory data analysis (EDA): checks the data and saves the numbers to results/eda_summary.json.
  2  (All graphs are drawn by src/figures.py.)
  3  
  4  Run:  python -m src.eda
  5  """
```

**Lines 6–11.** Libraries: json, numpy, pandas and our data functions.

```python
  6  import json
  7  
  8  import numpy as np
  9  import pandas as pd
 10  
 11  from src.data import NUMERIC, load_data, split
```

**Lines 14–24.** Prints the checks: size, missing values, duplicates, the share of failing students, the students with G3 = 0, how closely G1 and G2 follow G3, how accurate the simple rule 'pass if G2 ≥ 10' is, and how skewed absences are.

```python
 14  def audit(df):
 15      print("Shape:", df.shape)
 16      print("Missing values:", int(df.isna().sum().sum()))
 17      print("Duplicate rows:", int(df.duplicated().sum()))
 18      print("At-risk (G3 < 10) share:", f"{df.at_risk.mean():.1%}", "-> majority-class accuracy would be", f"{1 - df.at_risk.mean():.1%}")
 19      zero = df[df.G3 == 0]
 20      print(f"G3 == 0: {len(zero)} students; with zero absences: {(zero.absences == 0).sum()} "
 21            f"(vs {(df.absences == 0).mean():.1%} of all students) -> likely dropped out / missed the final exam")
 22      print("Correlation with G3:", df[["G1", "G2"]].corrwith(df.G3).round(3).to_dict())
 23      print("'Pass if G2 >= 10' rule accuracy:", f"{((df.G2 < 10) == df.at_risk).mean():.1%}")
 24      print("Absences skew:", round(df.absences.skew(), 2), "max:", df.absences.max())
```

**Lines 27–29.** The 13 personal columns used to find students who appear in both the Portuguese and Maths files (the same method as the dataset authors' R script).

```python
 27  # The 13 columns the dataset authors' R script uses to match students who appear in both subject files.
 28  ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
 29                "nursery", "internet"]
```

**Lines 32–48.** Portuguese vs Maths: rows, failing students, G3 = 0, missing values, duplicates, how good the G2 rule is, students per school. Then the overlap: merge the two files on the 13 columns (382 matches), how well the same students' two final grades agree (correlation 0.48), and who fails which subject.

```python
 32  def compare_subjects(por, mat):
 33      """Portuguese vs Maths: sizes, failure rates, zero grades, overlap. Returns the numbers."""
 34      summary = {}
 35      for name, d in [("Portuguese", por), ("Maths", mat)]:
 36          summary[name] = {"rows": len(d), "columns": d.shape[1] - 1, "at_risk": int(d.at_risk.sum()),
 37                           "at_risk_share": float(d.at_risk.mean()), "G3_zero": int((d.G3 == 0).sum()),
 38                           "G3_zero_with_zero_absences": int(((d.G3 == 0) & (d.absences == 0)).sum()),
 39                           "missing_values": int(d.isna().sum().sum()), "duplicate_rows": int(d.duplicated().sum()),
 40                           "G2_rule_accuracy": float(((d.G2 < 10) == d.at_risk).mean()),
 41                           "students_per_school": d.school.value_counts().to_dict(), "G3_mean": float(d.G3.mean())}
 42      both = por.merge(mat, on=ID_COLUMNS, suffixes=("_por", "_mat"))
 43      summary["overlap"] = {"students_in_both_files": len(both),
 44                            "correlation_of_their_two_final_grades": float(both.G3_por.corr(both.G3_mat)),
 45                            "fail_both": int(((both.G3_por < 10) & (both.G3_mat < 10)).sum()),
 46                            "fail_maths_only": int(((both.G3_por >= 10) & (both.G3_mat < 10)).sum()),
 47                            "fail_portuguese_only": int(((both.G3_por < 10) & (both.G3_mat >= 10)).sum())}
 48      return summary
```

**Lines 51–64.** On the training students: the correlation matrix of the number columns, the variance inflation factor (VIF = 1 / (1 − R²), from the diagonal of the inverse correlation matrix), strongly correlated pairs, each column's correlation with failing, the address-by-G2 table, and the school profile (rural share, mother's education, internet, fail rate).

```python
 51  def relationships(train):
 52      """Correlations between the number columns, and the variance inflation factor (VIF) for multicollinearity."""
 53      corr = train[NUMERIC + ["G3"]].corr()
 54      vif = np.diag(np.linalg.inv(train[NUMERIC].corr().to_numpy()))  # VIF = 1 / (1 - R^2) for each column
 55      return {"vif": dict(zip(NUMERIC, vif.tolist())),
 56              "strong_pairs": [[a, b, float(corr.loc[a, b])] for i, a in enumerate(NUMERIC) for b in NUMERIC[i + 1:]
 57                               if abs(corr.loc[a, b]) >= 0.4],
 58              "correlation_with_at_risk": train[NUMERIC].corrwith(train.at_risk).to_dict(),
 59              "address_same_G2": train.pivot_table(index=pd.cut(train.G2, [-1, 8, 9, 10, 20]).astype(str), columns="address",
 60                                                   values="at_risk", aggfunc="mean", observed=True).to_dict(),
 61              "school_profile": {"rural_share": train.groupby("school").address.apply(lambda a: (a == "R").mean()).to_dict(),
 62                                 "mother_education_mean": train.groupby("school").Medu.mean().to_dict(),
 63                                 "internet_share": train.groupby("school").internet.apply(lambda a: (a == "yes").mean()).to_dict(),
 64                                 "at_risk_share": train.groupby("school").at_risk.mean().to_dict()}}
```

**Lines 67–73.** Runs everything when you type `python -m src.eda` and saves the numbers to `results/eda_summary.json`.

```python
 67  if __name__ == "__main__":
 68      data = load_data()
 69      audit(data)
 70      summary = {"subjects": compare_subjects(data, load_data("data/student-mat.csv")), **relationships(split(data)[0])}
 71      with open("results/eda_summary.json", "w") as f:
 72          json.dump(summary, f, indent=2, default=float)
 73      print("Numbers saved to results/eda_summary.json")
```

## `src/experiments.py` (377 lines)

*NEW experiments that check whether each decision is justified (same folds and students as src/train.py).*

**Lines 1–11.** The file's description and protocol: same 519 training students, same 5 folds, test students only in the final-test section.

```python
  1  """NEW experiments (added after the simplified version) that check whether each design decision is justified.
  2  
  3  Run:  python -m src.experiments            (about 10 minutes on a laptop)
  4        python -m src.experiments subjects   (Portuguese vs Maths with the same pipeline, about 3 minutes)
  5        python -m src.experiments checklist  (Leaky ReLU, class weights, regression; writes results/checklist_experiments.json)
  6  Writes results/experiments_extra.json (figures: python -m src.figures).
  7  
  8  Protocol (identical to src/train.py): the same 519 training students and the same 5 stratified folds (FOLDS, seed 42)
  9  for every comparison; preprocessing is re-fitted inside every fold. The 130 test students are used only in the
 10  "final test" section at the end, after all choices are made, and nothing here changes the app's model.
 11  """
```

**Lines 12–35.** Keras on PyTorch, then the libraries: scipy for the statistical tests (binomial test for McNemar, chi-squared for the likelihood-ratio test), the traditional models including an SVM, and our own functions.

```python
 12  import os
 13  
 14  os.environ.setdefault("KERAS_BACKEND", "torch")
 15  
 16  import json
 17  import time
 18  
 19  import joblib
 20  import keras
 21  import numpy as np
 22  import pandas as pd
 23  from scipy.stats import binomtest, chi2
 24  from sklearn.dummy import DummyClassifier
 25  from sklearn.ensemble import RandomForestClassifier
 26  from sklearn.linear_model import LogisticRegression
 27  from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
 28  from sklearn.model_selection import GridSearchCV
 29  from sklearn.pipeline import Pipeline
 30  from sklearn.svm import SVC
 31  from sklearn.tree import DecisionTreeClassifier
 32  
 33  from src.data import CATEGORICAL, FEATURES, NUMERIC, SEED, load_data, make_preprocessor, split
 34  from src.model import build_model, predict_at_risk, train_model
 35  from src.train import FOLDS
```

**Lines 37–40.** Constants: the number columns without G1/G2 (for the no-grades test), and the 13 columns used to match students across the two subject files.

```python
 37  NO_GRADES = [c for c in NUMERIC if c not in ("G1", "G2")]
 38  # The same 13 columns the dataset authors' R script uses to find students who appear in both subject files.
 39  ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
 40                "nursery", "internet"]
```

**Lines 43–48.** All metrics from true labels and probabilities: accuracy, precision, recall, F1, macro-F1 (average F1 of both classes) and ROC-AUC (how well probabilities rank failing students above passing ones).

```python
 43  def all_scores(y, p):
 44      """Scores from true labels y and predicted probabilities p (AT RISK if p >= 0.5)."""
 45      yhat = (np.asarray(p) >= 0.5).astype(int)
 46      return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
 47              "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
 48              "roc_auc": roc_auc_score(y, p)}
```

**Lines 51–53.** Mean and standard deviation of each metric over the 5 folds.

```python
 51  def summarise(folds):
 52      df = pd.DataFrame(folds)
 53      return {"mean": df.mean().to_dict(), "std": df.std(ddof=1).to_dict()}
```

**Lines 56–70.** 5-fold cross-validation of the network with all metrics; preprocessing re-fitted in every fold; optional column lists for the no-grades test; `balance=True` trains with class weights.

```python
 56  def cv_dnn(train, settings, k=5, numeric=NUMERIC, categorical=CATEGORICAL, balance=False):
 57      """5-fold CV of the Keras network with all metrics (mean and standard deviation over the folds).
 58      balance=True trains with class weights (see balanced_weights)."""
 59      folds = []
 60      for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
 61          part, check = train.iloc[fit_rows], train.iloc[check_rows]
 62          prep = make_preprocessor(k, numeric, categorical).fit(part, part.at_risk)
 63          net = build_model(prep.transform(part).shape[1], **settings)
 64          y_part = part.at_risk.to_numpy()
 65          train_model(net, prep.transform(part), y_part, balanced_weights(y_part) if balance else None)
 66          folds.append(all_scores(check.at_risk, predict_at_risk(net, prep.transform(check))))
 67      out = summarise(folds)
 68      print(f"  {settings} k={k} -> CV F1 {out['mean']['f1']:.3f} ± {out['std']['f1']:.3f}, "
 69            f"acc {out['mean']['accuracy']:.3f}, recall {out['mean']['recall']:.3f}", flush=True)
 70      return out
```

**Lines 73–77.** Class weights for the imbalance: n ÷ (2 × students in the class), so both classes count equally in the loss. For the 519 training students: pass 0.59, at risk 3.24.

```python
 73  def balanced_weights(y):
 74      """Class weights that make both classes count equally in the loss: n / (2 x students in that class).
 75      For the 519 training students (439 pass, 80 at risk): pass 0.59, at risk 3.24."""
 76      n, pos = len(y), int(np.sum(y))
 77      return {0: n / (2 * (n - pos)), 1: n / (2 * pos)}
```

**Lines 80–82.** The same, but with a fixed list of input columns and no selection step: used to add one excluded input to the 5 and compare exactly.

```python
 80  def cv_fixed(train, settings, numeric, categorical):
 81      """CV with a FIXED list of input columns (no selection step): used for the add-one-feature checks."""
 82      return cv_dnn(train, settings, "all", numeric, categorical)
```

**Lines 85–98.** The traditional models with their small grids (same as src/train.py), plus an SVM with an RBF kernel (new). Each is a grid search over the same folds, choosing by F1.

```python
 85  def traditional(k, numeric=NUMERIC, categorical=CATEGORICAL):
 86      """The traditional models with the same small grids as src/train.py, plus an SVM (new)."""
 87      def pipe(model):
 88          return Pipeline([("prep", make_preprocessor(k, numeric, categorical)), ("model", model)])
 89      return {
 90          "Logistic regression": GridSearchCV(pipe(LogisticRegression(max_iter=2000)), {"model__C": [0.01, 0.1, 1, 10]},
 91                                              cv=FOLDS, scoring=SCORING, refit="f1"),
 92          "Decision tree": GridSearchCV(pipe(DecisionTreeClassifier(random_state=SEED)), {"model__max_depth": [2, 3, 5, 8]},
 93                                        cv=FOLDS, scoring=SCORING, refit="f1"),
 94          "Random forest": GridSearchCV(pipe(RandomForestClassifier(n_estimators=300, random_state=SEED)),
 95                                        {"model__max_depth": [3, 6, None]}, cv=FOLDS, scoring=SCORING, refit="f1"),
 96          "SVM (RBF kernel)": GridSearchCV(pipe(SVC(probability=True, random_state=SEED)), {"model__C": [0.1, 1, 10]},
 97                                           cv=FOLDS, scoring=SCORING, refit="f1"),
 98      }
```

**Lines 101–102.** The six metrics the grid searches record.

```python
101  SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "macro_f1": "f1_macro",
102             "roc_auc": "roc_auc"}
```

**Lines 105–109.** Reads the cross-validation scores of the best setting from a finished grid search.

```python
105  def search_cv(search):
106      i = search.best_index_
107      return {"mean": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in SCORING},
108              "std": {m: float(search.cv_results_[f"std_test_{m}"][i]) for m in SCORING},
109              "setting": str(search.best_params_)}
```

**Lines 112–114.** A score for the one-line rule 'AT RISK if G2 < 10': at least 0.5 exactly when G2 < 10, and higher for lower G2, so ROC-AUC can be computed.

```python
112  def rule_score(g2):
113      """A score for the rule: 0.5 or more exactly when G2 < 10, and higher for lower G2 (so ROC-AUC can be computed)."""
114      return np.clip((19.5 - np.asarray(g2, dtype=float)) / 19.5, 0, 1)
```

**Lines 117–120.** Scores the rule on the same folds (it learns nothing).

```python
117  def rule_cv(train):
118      """The one-line rule 'AT RISK if G2 < 10', scored on the same folds (it learns nothing)."""
119      folds = [all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c])) for _, c in FOLDS.split(train, train.at_risk)]
120      return summarise(folds)
```

**Lines 123–127.** Exact McNemar test: counts the students only the DNN gets right and only the other model gets right. If the models were equally good, each such student is a coin flip, so p comes from a two-sided binomial test.

```python
123  def mcnemar(y, a, b):
124      """Exact McNemar test: on how many students is only A right, and only B right? p < 0.05 = real difference."""
125      a_only, b_only = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
126      p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
127      return {"only_dnn_right": a_only, "only_other_right": b_only, "p_value": p}
```

**Lines 130–133.** Fits an unpenalised logistic regression and returns its log-likelihood: how probable the true labels are under the model.

```python
130  def log_likelihood(X, y):
131      model = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
132      p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
133      return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
```

**Lines 136–142.** Likelihood-ratio test: does adding `extra` columns (e.g. address) make a logistic model fit significantly better? Statistic = 2 × (log-likelihood with − without), compared with a chi-squared distribution.

```python
136  def likelihood_ratio(train, base, extra):
137      """Does adding `extra` columns improve a logistic model that already has `base`? (likelihood-ratio test)"""
138      X0 = pd.get_dummies(train[base], drop_first=True).astype(float)
139      X1 = pd.get_dummies(train[base + extra], drop_first=True).astype(float)
140      stat = 2 * (log_likelihood(X1, train.at_risk) - log_likelihood(X0, train.at_risk))
141      dof = X1.shape[1] - X0.shape[1]
142      return {"statistic": stat, "extra_parameters": dof, "p_value": float(chi2.sf(stat, dof))}
```

**Lines 145–150.** Runs every experiment and saves the results.

```python
145  def main():
146      start = time.time()
147      train, test = split(load_data())
148      report = json.load(open("results/results.json"))
149      final = report["settings"] | {"hidden": tuple(report["settings"]["hidden"])}
150      out = {"protocol": "5-fold stratified CV (seed 42) on the 519 training students; test set only in 'final_test'."}
```

**Lines 152–153.** 1. Reproduce the app's settings with seed 42 (CV F1 0.767), then 4 more seeds to measure luck (average 0.738 ± 0.022).

```python
152      print("1. reproduce the chosen network, then 4 more random seeds (how much is just luck?)")
153      out["seeds"] = {str(s): cv_dnn(train, final | {"seed": s}) for s in [42, 0, 1, 2, 3]}
```

**Lines 155–168.** 2–6. Change one setting at a time from the app's settings: dropout (0, 0.2, 0.6), hidden layers (8; 16; 32-16; 64-32; 16-8-4), optimizer (SGD, SGD with momentum, RMSprop), activation (tanh, sigmoid), number of inputs (10, 20, all).

```python
155      print("2. dropout"); out["dropout"] = {"0.4": out["seeds"]["42"]}
156      out["dropout"] |= {str(d): cv_dnn(train, final | {"dropout": d}) for d in [0.0, 0.2, 0.6]}
157  
158      print("3. hidden layers"); out["hidden"] = {"16-8": out["seeds"]["42"]}
159      out["hidden"] |= {"-".join(map(str, h)): cv_dnn(train, final | {"hidden": h}) for h in [(8,), (16,), (32, 16), (64, 32), (16, 8, 4)]}
160  
161      print("4. optimizers"); out["optimizer"] = {"adam": out["seeds"]["42"]}
162      out["optimizer"] |= {o: cv_dnn(train, final | {"optimizer": o}) for o in ["sgd", "sgd_momentum", "rmsprop"]}
163  
164      print("5. activations"); out["activation"] = {"relu": out["seeds"]["42"]}
165      out["activation"] |= {a: cv_dnn(train, final | {"activation": a}) for a in ["tanh", "sigmoid"]}
166  
167      print("6. number of inputs, with the final settings"); out["features"] = {"5": out["seeds"]["42"]}
168      out["features"] |= {str(k): cv_dnn(train, final, k) for k in [10, 20, "all"]}
```

**Lines 170–177.** 7. Without G1 and G2: the network with the top 5 or all non-grade inputs, logistic regression and random forest on all non-grade inputs, and always-pass.

```python
170      print("7. without the grades G1 and G2")
171      out["no_grades"] = {"DNN, top 5 non-grade inputs": cv_dnn(train, final, 5, NO_GRADES, CATEGORICAL),
172                          "DNN, all non-grade inputs": cv_dnn(train, final, "all", NO_GRADES, CATEGORICAL)}
173      for name, search in traditional("all", NO_GRADES, CATEGORICAL).items():
174          if name in ("Logistic regression", "Random forest"):
175              out["no_grades"][f"{name}, all non-grade inputs"] = search_cv(search.fit(train, train.at_risk))
176      out["no_grades"]["Always 'pass'"] = summarise([all_scores(train.at_risk.iloc[c], np.zeros(len(c)))
177                                                      for _, c in FOLDS.split(train, train.at_risk)])
```

**Lines 179–184.** 8. The 5 inputs as a fixed list, then the 5 plus address, absences, studytime or sex.

```python
179      print("8. add one excluded input to the 5 (fixed columns, no selection step)")
180      base_num, base_cat = ["G1", "G2", "failures"], ["school", "higher"]
181      out["add_one"] = {"the 5 inputs": cv_fixed(train, final, base_num, base_cat)}
182      for f in ["address", "absences", "studytime", "sex"]:
183          num, cat = (base_num + [f], base_cat) if f in NUMERIC else (base_num, base_cat + [f])
184          out["add_one"][f"+ {f}"] = cv_fixed(train, final, num, cat)
```

**Lines 186–192.** 9. Address tests on the training students: raw fail rates, likelihood-ratio tests next to G2 alone and next to the 5 inputs, share of rural students at MS, mean G2 by address.

```python
186      print("9. address: does it add anything once grades are known? (likelihood-ratio tests on training students)")
187      out["address_tests"] = {
188          "raw at-risk rate": train.groupby("address").at_risk.mean().to_dict(),
189          "G2 alone + address": likelihood_ratio(train, ["G2"], ["address"]),
190          "the 5 inputs + address": likelihood_ratio(train, ["G1", "G2", "failures", "school", "higher"], ["address"]),
191          "share of rural students at MS": float((train[train.address == "R"].school == "MS").mean()),
192          "mean G2 rural / urban": train.groupby("address").G2.mean().to_dict()}
```

**Lines 194–199.** 10. Cross-validation of every model on the same folds: the DNN, the G2 rule, logistic regression, decision tree, random forest, SVM, always-pass.

```python
194      print("10. cross-validation of every model (same folds)")
195      out["models_cv"] = {"DNN (app settings)": out["seeds"]["42"], "Rule: AT RISK if G2 < 10": rule_cv(train)}
196      searches = traditional(report["k"])
197      for name, search in searches.items():
198          out["models_cv"][name] = search_cv(search.fit(train, train.at_risk))
199      out["models_cv"]["Always 'pass'"] = out["no_grades"]["Always 'pass'"]
```

**Lines 201–214.** 11. Final test (130 students): the saved app model, the rule and every traditional model, each with a confusion matrix and a McNemar test against the DNN.

```python
201      print("11. final test: every model once on the 130 test students")
202      prep = joblib.load("models/preprocessor.joblib")
203      app_net = keras.models.load_model("models/dnn.keras")
204      y = test.at_risk.to_numpy()
205      p_dnn = predict_at_risk(app_net, prep.transform(test[FEATURES]))
206      dnn_pred = (p_dnn >= 0.5).astype(int)
207      out["final_test"] = {"DNN (saved app model)": all_scores(y, p_dnn) | {"confusion": confusion_matrix(y, dnn_pred).tolist()}}
208      p_rule = rule_score(test.G2)
209      out["final_test"]["Rule: AT RISK if G2 < 10"] = all_scores(y, p_rule) | {"mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p_rule >= 0.5).astype(int))}
210      for name, search in searches.items():
211          p = search.predict_proba(test)[:, 1]
212          out["final_test"][name] = all_scores(y, p) | {"confusion": confusion_matrix(y, (p >= 0.5).astype(int)).tolist(),
213                                                        "mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p >= 0.5).astype(int))}
214      out["final_test"]["Always 'pass'"] = all_scores(y, np.zeros(len(y)))
```

**Lines 216–223.** 12. The final network retrained on all 519 training students with 10 different seeds, each tested: how much does the test score depend on luck? (0.900–0.938).

```python
216      print("12. the same final network retrained with 10 different seeds (luck of the starting weights)")
217      X_train, X_test = prep.transform(train), prep.transform(test)
218      runs = []
219      for s in range(10):
220          net = build_model(X_train.shape[1], **(final | {"seed": s}))
221          h = train_model(net, X_train, train.at_risk.to_numpy())
222          runs.append(all_scores(y, predict_at_risk(net, X_test)) | {"seed": s, "epochs": len(h.history["loss"])})
223      out["final_seeds"] = runs
```

**Lines 225–234.** 13. Permutation importance: shuffle one input 50 times among the test students and measure the average drop in accuracy and ROC-AUC (G2 and G1 matter; the others barely).

```python
225      print("13. which of the 5 inputs does the app model rely on? (permutation importance on the test students)")
226      rng, base_acc, base_auc, imp = np.random.default_rng(SEED), all_scores(y, p_dnn)["accuracy"], all_scores(y, p_dnn)["roc_auc"], {}
227      for f in ["G2", "G1", "failures", "school", "higher"]:
228          drops = []
229          for _ in range(50):
230              shuffled = test.copy(); shuffled[f] = rng.permutation(shuffled[f].to_numpy())
231              p = predict_at_risk(app_net, prep.transform(shuffled[FEATURES]))
232              s = all_scores(y, p); drops.append((base_acc - s["accuracy"], base_auc - s["roc_auc"]))
233          imp[f] = {"accuracy_drop": float(np.mean([d[0] for d in drops])), "auc_drop": float(np.mean([d[1] for d in drops]))}
234      out["permutation_importance"] = imp
```

**Lines 236–242.** 14. Combining with the Maths students (next function), then save everything to `results/experiments_extra.json`.

```python
236      print("14. what if we added the Maths students to training?")
237      out["combine_subjects"] = combine_subjects(train, test, final)
238  
239      out["minutes"] = (time.time() - start) / 60
240      with open("results/experiments_extra.json", "w") as f:
241          json.dump(out, f, indent=2, default=float)
242      print(f"done in {out['minutes']:.1f} min")
```

**Lines 245–260.** Trains on Portuguese training students plus the Maths students, after removing the 71 Maths rows that match a Portuguese TEST student (otherwise leakage), and tests on the same Portuguese test students.

```python
245  def combine_subjects(train, test, final):
246      """Train on Portuguese training students + Maths students, test on the same Portuguese test students.
247      Maths students who are the same person as a Portuguese TEST student are removed first (otherwise leakage)."""
248      maths = load_data("data/student-mat.csv")
249      in_test = maths.merge(test[ID_COLUMNS].drop_duplicates(), on=ID_COLUMNS, how="left", indicator=True)["_merge"] == "both"
250      combined = pd.concat([train, maths[~in_test.to_numpy()]], ignore_index=True)
251      y = test.at_risk.to_numpy()
252      result = {"maths_students": len(maths), "maths_students_matching_a_portuguese_test_student": int(in_test.sum()),
253                "training_students_after_combining": len(combined)}
254      for name, data in [("Portuguese only", train), ("Portuguese + Maths", combined)]:
255          prep = make_preprocessor(5).fit(data, data.at_risk)
256          net = build_model(5, **final)
257          train_model(net, prep.transform(data), data.at_risk.to_numpy())
258          result[name] = all_scores(y, predict_at_risk(net, prep.transform(test))) | {
259              "inputs_kept": list(prep.named_steps["select"].get_feature_names_out())}
260      return result
```

**Lines 263–290.** Portuguese vs Maths with the same pipeline and settings: each file gets its own 80/20 split; the network is cross-validated with 3 seeds, alongside the rule 'G2 < 10' and logistic regression; then each is scored once on that file's test students. Result: on Maths the rule beats the network (CV accuracy 0.924 vs about 0.90); on Portuguese the network beats the rule. Saved to `results/subject_comparison.json`.

```python
263  def compare_subjects_models():
264      """Same pipeline and settings on each subject file: does the DNN beat the one-line rule 'G2 < 10'?
265      Each file gets its own stratified 80/20 split and 5-fold CV on its own training students."""
266      final = {"hidden": (16, 8), "dropout": 0.4, "learning_rate": 0.01, "activation": "relu", "optimizer": "adam"}
267      out = {}
268      for name, path in [("Portuguese", "data/student-por.csv"), ("Maths", "data/student-mat.csv")]:
269          df = load_data(path)
270          train, test = split(df)
271          y = test.at_risk.to_numpy()
272          r = {"students": len(df), "train": len(train), "test": len(test), "test_at_risk": int(y.sum()),
273               "at_risk_share": float(df.at_risk.mean()), "always_pass_test_accuracy": float((y == 0).mean())}
274          r["dnn_cv_by_seed"] = {str(s): cv_dnn(train, final | {"seed": s})["mean"] for s in [42, 0, 1]}
275          r["rule_cv"] = summarise([all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c]))
276                                    for _, c in FOLDS.split(train, train.at_risk)])["mean"]
277          lr = GridSearchCV(Pipeline([("prep", make_preprocessor(5)), ("model", LogisticRegression(max_iter=2000))]),
278                            {"model__C": [0.01, 0.1, 1, 10]}, cv=FOLDS, scoring=SCORING, refit="f1").fit(train, train.at_risk)
279          r["logistic_regression_cv"] = search_cv(lr)["mean"]
280          prep = make_preprocessor(5).fit(train, train.at_risk)
281          net = build_model(5, **final)
282          train_model(net, prep.transform(train), train.at_risk.to_numpy())
283          r["inputs_kept"] = list(prep.named_steps["select"].get_feature_names_out())
284          r["test"] = {"DNN": all_scores(y, predict_at_risk(net, prep.transform(test))),
285                       "Rule: G2 < 10": all_scores(y, rule_score(test.G2)),
286                       "Logistic regression": all_scores(y, lr.predict_proba(test)[:, 1])}
287          out[name] = r
288      with open("results/subject_comparison.json", "w") as f:
289          json.dump(out, f, indent=2, default=float)
290      return out
```

**Lines 293–299.** Regression metrics: MAE (average error in marks), RMSE (punishes big errors more) and R² (share of grade variation explained). Also reads the predicted mark as pass/fail (AT RISK if 10 or less) and scores that like a classifier.

```python
293  def regression_scores(g3, pred):
294      """Regression metrics for predicted final grades, plus the same predictions read as a class (AT RISK if < 10)."""
295      from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
296      g3, pred = np.asarray(g3, dtype=float), np.asarray(pred, dtype=float)
297      as_class = all_scores((g3 < 10).astype(int), 1 / (1 + np.exp(pred - 10)))  # >= 0.5 exactly when pred <= 10
298      return {"mae": mean_absolute_error(g3, pred), "rmse": float(np.sqrt(mean_squared_error(g3, pred))),
299              "r2": r2_score(g3, pred), **{f"class_{m}": v for m, v in as_class.items()}}
```

**Lines 302–312.** Fits the regression models on one set of students and predicts G3 for another: the DNN regression (same network, linear output), linear regression, the rule G3 = G2, and always the average grade. All use the same 5 inputs as the classifier.

```python
302  def regression_models(part, check, settings, seed=42):
303      """Fit every regression model on `part` and predict G3 for `check`. Same 5 inputs as the classifier."""
304      from sklearn.linear_model import LinearRegression
305      prep = make_preprocessor(5).fit(part, part.at_risk)  # the same 5 columns the classification model uses
306      Xp, Xc = prep.transform(part), prep.transform(check)
307      net = build_model(5, **settings | {"seed": seed}, task="regression")
308      train_model(net, Xp, part.G3.to_numpy(dtype=float))
309      return {"DNN regression": net.predict(Xc, verbose=0)[:, 0],
310              "Linear regression": LinearRegression().fit(Xp, part.G3).predict(Xc),
311              "Rule: G3 = G2": check.G2.to_numpy(dtype=float),
312              "Always the average grade": np.full(len(check), part.G3.mean())}
```

**Lines 315–367.** The professor's checklist: Leaky ReLU and class weights (each with the same 5 seeds as ReLU), the regression version (5-fold CV, then the test set once), and test scores for information. Saves `results/checklist_experiments.json`. The app model is unchanged.

```python
315  def checklist():
316      """The professor's checklist items that were missing: Leaky ReLU, handling imbalance with class weights, and a
317      regression version (predict the final grade G3). Same 519 training students, same 5 folds, same settings.
318      Nothing here changes the app's model. Writes results/checklist_experiments.json (about 3 minutes)."""
319      start = time.time()
320      report = json.load(open("results/results.json"))
321      final = report["settings"] | {"hidden": tuple(report["settings"]["hidden"])}
322      train, test = split(load_data())
323      seeds = [42, 0, 1, 2, 3]
324      out = {"protocol": "5-fold CV on the 519 training students (same folds as src/train.py), 5 seeds each; "
325                         "test = the 130 test students, scored once, for information only (the app model is unchanged)"}
326  
327      print("1. Leaky ReLU (Keras default slope 0.2 for negative inputs) vs ReLU, 5 seeds each")
328      out["leaky_relu"] = {str(sd): cv_dnn(train, final | {"activation": "leaky_relu", "seed": sd}) for sd in seeds}
329  
330      print("2. class weights (balanced) vs none, 5 seeds each")
331      out["class_weights"] = {str(sd): cv_dnn(train, final | {"seed": sd}, balance=True) for sd in seeds}
332      out["class_weight_values"] = balanced_weights(train.at_risk.to_numpy())
333  
334      print("3. regression: predict G3")
335      folds = {}
336      for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
337          part, check = train.iloc[fit_rows], train.iloc[check_rows]
338          for sd in seeds:
339              preds = regression_models(part, check, final, sd)
340              for name, pred in preds.items():
341                  if name == "DNN regression" or sd == 42:  # only the network depends on the seed
342                      key = name if name != "DNN regression" else f"DNN regression (seed {sd})"
343                      folds.setdefault(key, []).append(regression_scores(check.G3, pred))
344      out["regression_cv"] = {n: summarise(f) for n, f in folds.items()}
345      for n, r in out["regression_cv"].items():
346          print(f"  {n}: MAE {r['mean']['mae']:.2f}, RMSE {r['mean']['rmse']:.2f}, R2 {r['mean']['r2']:.3f}, "
347                f"as class: acc {r['mean']['class_accuracy']:.3f} F1 {r['mean']['class_f1']:.3f}")
348  
349      print("4. final test (130 students), for information")
350      preds = regression_models(train, test, final)
351      out["regression_test"] = {n: regression_scores(test.G3, p) for n, p in preds.items()}
352      out["regression_test_predictions"] = {"G3": test.G3.tolist(), "DNN regression": preds["DNN regression"].tolist(),
353                                            "index": test.index.tolist()}
354      prep = make_preprocessor(5).fit(train, train.at_risk)
355      y = train.at_risk.to_numpy()
356      tests = {}
357      for name, act, w in [("Leaky ReLU", "leaky_relu", None), ("ReLU + class weights", "relu", balanced_weights(y))]:
358          net = build_model(5, **final | {"activation": act})
359          train_model(net, prep.transform(train), y, w)
360          tests[name] = all_scores(test.at_risk, predict_at_risk(net, prep.transform(test[FEATURES])))
361      out["classification_test"] = tests
362      for n, r in {**out["regression_test"], **tests}.items():
363          print(f"  {n}: {({m: round(v, 3) for m, v in r.items()})}")
364      out["minutes"] = (time.time() - start) / 60
365      with open("results/checklist_experiments.json", "w") as f:
366          json.dump(out, f, indent=2, default=float)
367      print(f"done in {out['minutes']:.1f} min")
```

**Lines 370–377.** `python -m src.experiments` runs `main()`; `python -m src.experiments subjects` runs only the Portuguese vs Maths comparison; `python -m src.experiments checklist` runs the checklist experiments.

```python
370  if __name__ == "__main__":
371      import sys
372      if sys.argv[1:] == ["subjects"]:  # python -m src.experiments subjects   (about 3 minutes)
373          compare_subjects_models()
374      elif sys.argv[1:] == ["checklist"]:  # python -m src.experiments checklist  (Leaky ReLU, class weights, regression)
375          checklist()
376      else:
377          main()
```

## `src/figures.py` (601 lines)

*Every graph in the project, drawn in one consistent style from the saved results and the saved app model (nothing is retrained).*

**Lines 1–7.** The file's description: run `python -m src.figures`; every number drawn comes from the saved files, and `check_numbers()` stops the run if anything disagrees.

```python
  1  """All project figures, in one consistent style, drawn ONLY from saved results and the saved app model.
  2  
  3  Run:  python -m src.figures        (about 1 minute; trains nothing new)
  4  Reads results/*.json, data/*.csv and models/; writes results/figures/<topic>/*.png.
  5  Every number drawn comes from those files; check_numbers() stops the run if a re-computed value
  6  (e.g. a model's test accuracy) differs from the saved result.
  7  """
```

**Lines 8–21.** Keras on PyTorch, then the libraries: json, warnings, joblib, keras, matplotlib, numpy, and the scikit-learn metrics for the confusion matrix and ROC curve.

```python
  8  import os
  9  
 10  os.environ.setdefault("KERAS_BACKEND", "torch")
 11  
 12  import json
 13  import warnings
 14  
 15  import joblib
 16  import keras
 17  import matplotlib.pyplot as plt
 18  import numpy as np
 19  import pandas as pd
 20  from matplotlib.patches import Circle
 21  from sklearn.metrics import confusion_matrix, roc_curve
```

**Lines 23–24.** Our own data and model functions.

```python
 23  from src.data import FEATURES, NUMERIC, load_data, make_preprocessor, split
 24  from src.model import build_model, predict_at_risk
```

**Lines 26–33.** Output folder, the six colours (green = our model / chosen setting, orange = at risk, grey = others), and one shared style for every graph: fonts, no top/right border, light grid, left-aligned bold titles.

```python
 26  OUT = "results/figures"
 27  GREEN, ORANGE, GREY, DARK, LIGHT, BLUE = "#15803d", "#ea580c", "#a1a1aa", "#18181b", "#e4e4e7", "#2563eb"
 28  plt.rcParams.update({
 29      "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 12,
 30      "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10, "xtick.labelsize": 9,
 31      "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False,
 32      "axes.spines.right": False, "axes.edgecolor": "#52525b", "axes.grid": True, "grid.color": LIGHT,
 33      "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": DARK, "axes.labelcolor": DARK})
```

**Lines 36–54.** Loads everything the graphs need: the data and the same split, the five saved result files, and the saved app model. If this computer's Keras or scikit-learn cannot open the saved files (e.g. Kaggle), it rebuilds the identical model from `dnn_weights.npz`. Then it predicts the 130 test students once.

```python
 36  def load():
 37      """Everything the figures need: data, split, saved results, saved model and its test probabilities."""
 38      df = load_data()
 39      train, test = split(df)
 40      res = {name: json.load(open(f"results/{name}.json")) for name in
 41             ["results", "experiments_extra", "subject_comparison", "eda_summary", "training_history",
 42                              "checklist_experiments"]}
 43      try:
 44          with warnings.catch_warnings():  # other scikit-learn versions warn when unpickling; Keras then fails anyway
 45              warnings.simplefilter("ignore")
 46              prep, net = joblib.load("models/preprocessor.joblib"), keras.models.load_model("models/dnn.keras")
 47      except Exception:  # other Keras/scikit-learn versions (e.g. Kaggle) cannot open these files: rebuild the same model
 48          s, w = res["results"]["settings"], np.load("models/dnn_weights.npz")
 49          prep = make_preprocessor(res["results"]["k"]).fit(train, train.at_risk)  # deterministic: same as the saved one
 50          net = build_model(res["results"]["k"], hidden=tuple(s["hidden"]), dropout=s["dropout"],
 51                            learning_rate=s["learning_rate"], activation=s["activation"], optimizer=s["optimizer"])
 52          net.set_weights([w[f"w{i}"] for i in range(len(w.files))])
 53      p_dnn = predict_at_risk(net, prep.transform(test[FEATURES]))
 54      return {"df": df, "train": train, "test": test, "p_dnn": p_dnn, "prep": prep, "net": net, **res}
```

**Lines 57–62.** Safety check: the model's test accuracy and confusion matrix must equal `results/results.json`, otherwise stop.

```python
 57  def check_numbers(d):
 58      """Stop if the saved app model no longer gives the saved test results (so no figure can show a stale number)."""
 59      y, pred = d["test"].at_risk.to_numpy(), (d["p_dnn"] >= 0.5).astype(int)
 60      saved = d["results"]["models"]["DNN (neural network)"]["test"]
 61      assert abs((pred == y).mean() - saved["accuracy"]) < 1e-9, "app model accuracy differs from results.json"
 62      assert confusion_matrix(y, pred).tolist() == d["results"]["confusion_matrix"], "confusion matrix differs"
```

**Lines 65–68.** Saves a graph into its topic folder, e.g. `results/figures/6_evaluation/metrics.png`.

```python
 65  def save(fig, topic, name):
 66      os.makedirs(f"{OUT}/{topic}", exist_ok=True)
 67      fig.savefig(f"{OUT}/{topic}/{name}.png")
 68      return fig
```

**Lines 71–78.** Writes the value on top of each bar.

```python
 71  def bar_labels(ax, bars, fmt="{:.3f}", inside=False):
 72      for b in bars:
 73          v = b.get_height()
 74          ax.text(b.get_x() + b.get_width() / 2, v - 0.06 if inside else v + 0.012, fmt.format(v), ha="center",
 75                  va="top" if inside else "bottom", fontsize=8.5, color="white" if inside else DARK)
 76  
 77  
 78  # ---------------------------------------------------------------------------------------------- 1. dataset
```

**Lines 79–95.** 1_dataset: Portuguese vs Maths side by side: students, fail rate, final grade 0, students at MS.

```python
 79  def dataset_comparison(d):
 80      s = d["eda_summary"]["subjects"]
 81      por, mat = s["Portuguese"], s["Maths"]
 82      panels = [("Students", [por["rows"], mat["rows"]], "{:.0f}"),
 83                ("Students who fail (G3 < 10)", [por["at_risk_share"] * 100, mat["at_risk_share"] * 100], "{:.1f}%"),
 84                ("Final grade of 0 (likely dropouts)", [por["G3_zero"], mat["G3_zero"]], "{:.0f}"),
 85                ("Students at school MS", [por["students_per_school"]["MS"], mat["students_per_school"]["MS"]], "{:.0f}")]
 86      fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
 87      for ax, (title, vals, fmt) in zip(axes, panels):
 88          bars = ax.bar(["Portuguese", "Maths"], vals, color=[GREEN, GREY], width=0.6)
 89          for b, v in zip(bars, vals):
 90              ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
 91          ax.set_title(title, fontsize=10.5); ax.set_ylim(0, max(vals) * 1.22); ax.grid(axis="x", visible=False)
 92      fig.suptitle("Portuguese vs Maths: the two files of the UCI Student Performance dataset", x=0.01, ha="left",
 93                   fontweight="bold", fontsize=12)
 94      fig.tight_layout()
 95      return save(fig, "1_dataset", "dataset_comparison")
```

**Lines 98–120.** 1_dataset: the proof test: on each file, the network's CV accuracy for 3 seeds vs the rule 'G2 < 10' and logistic regression.

```python
 98  def rule_vs_model_by_subject(d):
 99      """Within each file: does our DNN beat the one-line rule 'G2 < 10'? (cross-validation accuracy)"""
100      s = d["subject_comparison"]
101      fig, ax = plt.subplots(figsize=(7.5, 3.4))
102      for i, subject in enumerate(["Portuguese", "Maths"]):
103          dnn = [v["accuracy"] for v in s[subject]["dnn_cv_by_seed"].values()]
104          rule, lr = s[subject]["rule_cv"]["accuracy"], s[subject]["logistic_regression_cv"]["accuracy"]
105          y = 1 - i
106          ax.plot([min(dnn), max(dnn)], [y + 0.12] * 2, color=GREEN, lw=6, solid_capstyle="round", alpha=0.85)
107          ax.scatter(dnn, [y + 0.12] * 3, color="white", edgecolor=GREEN, zorder=3, s=30)
108          ax.scatter([rule], [y - 0.12], marker="D", color=ORANGE, s=60, zorder=3)
109          ax.scatter([lr], [y - 0.12], marker="o", color=GREY, s=55, zorder=3)
110          ax.text(max(dnn) + 0.003, y + 0.12, f"DNN {min(dnn):.3f}–{max(dnn):.3f} (3 seeds)", va="center", fontsize=8.5, color=GREEN)
111          ax.text(max(rule, lr) + 0.003, y - 0.12, f"rule {rule:.3f} · logistic reg. {lr:.3f}", va="center", fontsize=8.5)
112      ax.set(yticks=[1, 0], yticklabels=["Portuguese", "Maths"], xlim=(0.87, 0.97), ylim=(-0.5, 1.5),
113             xlabel="5-fold cross-validation accuracy (training students)")
114      ax.grid(axis="y", visible=False)
115      ax.set_title("Same model, each file: rule 'G2 < 10' (◆) wins on Maths, DNN wins on Portuguese", fontsize=11)
116      fig.tight_layout()
117      return save(fig, "1_dataset", "rule_vs_model_by_subject")
118  
119  
120  # ---------------------------------------------------------------------------------------------- 2. EDA
```

**Lines 121–136.** 2_eda: how many students got each final grade (orange = at risk), and the class balance 549 vs 100.

```python
121  def target_distribution(d):
122      df = d["df"]
123      fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.4, 1]})
124      counts = df.G3.value_counts().sort_index()
125      a.bar(counts.index, counts.values, color=[ORANGE if g < 10 else GREEN for g in counts.index], width=0.8)
126      a.axvline(9.5, color=DARK, ls="--", lw=1); a.text(9.3, counts.max() * 0.95, "pass mark (10)", ha="right", fontsize=8.5)
127      a.annotate(f"{(df.G3 == 0).sum()} students with G3 = 0\n(all with 0 absences)", xy=(0, (df.G3 == 0).sum()),
128                 xytext=(1.5, counts.max() * 0.55), arrowprops={"arrowstyle": "->", "color": DARK}, fontsize=8.5)
129      a.set(xlabel="final grade G3 (0–20)", ylabel="students", title="Final grades: orange = AT RISK (G3 < 10)")
130      n_risk = int(df.at_risk.sum())
131      bars = b.bar(["PASS", "AT RISK"], [len(df) - n_risk, n_risk], color=[GREEN, ORANGE], width=0.6)
132      for bar, v in zip(bars, [len(df) - n_risk, n_risk]):
133          b.text(bar.get_x() + bar.get_width() / 2, v, f"{v}\n({v / len(df):.1%})", ha="center", va="bottom", fontsize=9.5)
134      b.set(ylim=(0, (len(df) - n_risk) * 1.25), title="Class balance (649 students)"); b.grid(axis="x", visible=False)
135      fig.tight_layout()
136      return save(fig, "2_eda", "target_distribution")
```

**Lines 139–151.** 2_eda: G2 against G3 for every student (with a little random jitter so identical points are visible).

```python
139  def g2_vs_g3(d):
140      df = d["df"]
141      rng = np.random.default_rng(0)
142      jitter = lambda s: s + rng.uniform(-0.25, 0.25, len(s))
143      fig, ax = plt.subplots(figsize=(5.6, 5))
144      for label, colour, mask in [("PASS", GREEN, df.at_risk == 0), ("AT RISK", ORANGE, df.at_risk == 1)]:
145          ax.scatter(jitter(df.G2[mask]), jitter(df.G3[mask]), s=12, alpha=0.55, color=colour, label=label, lw=0)
146      ax.axvline(9.5, color=DARK, ls="--", lw=0.8); ax.axhline(9.5, color=DARK, ls="--", lw=0.8)
147      ax.set(xlabel="G2 (2nd-period grade)", ylabel="G3 (final grade)",
148             title=f"G2 almost decides G3 (correlation {df.G2.corr(df.G3):.2f})")
149      ax.legend(loc="upper left")
150      fig.tight_layout()
151      return save(fig, "2_eda", "g2_vs_g3")
```

**Lines 154–169.** 2_eda: correlations between the number columns on the training students; only the lower triangle, values of 0.3 or more written in.

```python
154  def correlation_heatmap(d):
155      train = d["train"]
156      corr = train[NUMERIC + ["G3"]].corr()
157      mask = np.triu(np.ones_like(corr, dtype=bool))
158      fig, ax = plt.subplots(figsize=(8, 6.8))
159      im = ax.imshow(np.where(mask, np.nan, corr), cmap="RdBu_r", vmin=-1, vmax=1)
160      ax.set_xticks(range(len(corr)), corr.columns, rotation=90); ax.set_yticks(range(len(corr)), corr.columns)
161      for i in range(len(corr)):
162          for j in range(i):
163              v = corr.iloc[i, j]
164              if abs(v) >= 0.3:
165                  ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else DARK)
166      ax.grid(False); fig.colorbar(im, shrink=0.75, label="correlation")
167      ax.set_title("Correlations between number columns (training students; |r| ≥ 0.3 labelled)")
168      fig.tight_layout()
169      return save(fig, "2_eda", "correlation_heatmap")
```

**Lines 172–190.** 2_eda: fail rate for each value of six categories; the three the model uses in green.

```python
172  def risk_by_category(d):
173      df = d["df"]
174      rows = [("school", {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}), ("higher", {"yes": "wants higher ed.", "no": "no higher ed."}),
175              ("failures", {0: "0 past failures", 1: "1 past failure", 2: "2", 3: "3"}), ("address", {"U": "urban", "R": "rural"}),
176              ("internet", {"yes": "internet at home", "no": "no internet"}), ("sex", {"F": "female", "M": "male"})]
177      labels, rates, groups = [], [], []
178      for col, names in rows:
179          for v, rate in df.groupby(col).at_risk.mean().items():
180              labels.append(f"{col}: {names.get(v, v)}"); rates.append(rate); groups.append(col)
181      fig, ax = plt.subplots(figsize=(7.5, 5.2))
182      used = {"school", "higher", "failures"}
183      ax.barh(labels[::-1], np.array(rates[::-1]) * 100, color=[GREEN if g in used else GREY for g in groups[::-1]])
184      ax.axvline(df.at_risk.mean() * 100, color=ORANGE, ls="--", lw=1, label=f"overall {df.at_risk.mean():.1%}")
185      for y, r in enumerate(rates[::-1]):
186          ax.text(r * 100 + 0.8, y, f"{r:.0%}", va="center", fontsize=8.5)
187      ax.set(xlabel="% of students who fail", title="Fail rate by group (green = inputs the model uses)")
188      ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
189      fig.tight_layout()
190      return save(fig, "2_eda", "risk_by_category")
```

**Lines 193–211.** 2_eda: the absences histogram with the box-plot fence (Q3 + 1.5 × IQR), and the fail rate above vs below the fence.

```python
193  def outliers(d):
194      """Absences: long right tail (possible outliers). Checked, but these are real students, so nothing was removed."""
195      df = d["df"]
196      fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
197      a.hist(df.absences, bins=range(0, df.absences.max() + 2), color=GREY, edgecolor="white")
198      q1, q3 = df.absences.quantile([0.25, 0.75]); fence = q3 + 1.5 * (q3 - q1)
199      n_out = int((df.absences > fence).sum())
200      a.axvline(fence, color=ORANGE, ls="--", lw=1, label=f"box-plot fence ({fence:.0f}): {n_out} students above")
201      a.set(xlabel="absences", ylabel="students", title=f"Absences: long right tail (skew {df.absences.skew():.1f})"); a.legend()
202      rates = df.groupby(df.absences > fence).at_risk.mean() * 100
203      bars = b.bar([f"absences ≤ {fence:.0f}", f"absences > {fence:.0f}"], rates.values, color=[GREEN, ORANGE], width=0.6)
204      for bar, v in zip(bars, rates.values):
205          b.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.0f}%", ha="center", fontsize=9)
206      b.set(ylabel="% who fail", title="High-absence students fail more: real signal, kept"); b.grid(axis="x", visible=False)
207      fig.tight_layout()
208      return save(fig, "2_eda", "outliers_absences")
209  
210  
211  # ---------------------------------------------------------------------------------------------- 3. features
```

**Lines 212–222.** 3_features: the 15 highest information scores of the 45 columns; the 5 kept in green.

```python
212  def feature_scores(d):
213      info = d["results"]["info_scores"]
214      kept = d["results"]["kept_columns"]
215      top = sorted(info.items(), key=lambda kv: kv[1])[-15:]
216      fig, ax = plt.subplots(figsize=(7, 4.8))
217      ax.barh([c for c, _ in top], [v for _, v in top], color=[GREEN if c in kept else GREY for c, _ in top])
218      ax.set(xlabel="information score (mutual information with pass / at risk)",
219             title="Top 15 of 45 columns by information score (green = the 5 kept)")
220      ax.grid(axis="y", visible=False)
221      fig.tight_layout()
222      return save(fig, "3_features", "feature_scores")
```

**Lines 225–238.** 3_features: CV F1 for keeping 5, 10, 20 or all columns, with the starting and the final settings.

```python
225  def feature_count(d):
226      orig = d["results"]["experiments"]["features"]
227      new = d["experiments_extra"]["features"]
228      ks = ["5", "10", "20", "all"]
229      x = np.arange(len(ks))
230      fig, ax = plt.subplots(figsize=(7, 3.6))
231      b1 = ax.bar(x - 0.2, [orig[k]["f1"] for k in ks], 0.38, color=GREY, label="starting settings (original search)")
232      b2 = ax.bar(x + 0.2, [new[k]["mean"]["f1"] for k in ks], 0.38, color=GREEN, label="final settings (re-check)")
233      bar_labels(ax, b1); bar_labels(ax, b2)
234      ax.set(xticks=x, xticklabels=["5", "10", "20", "all 45"], ylim=(0, 1), xlabel="input columns kept",
235             ylabel="cross-validation F1", title="More inputs do not help: 5 columns are best")
236      ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
237      fig.tight_layout()
238      return save(fig, "3_features", "feature_count")
```

**Lines 241–253.** 3_features: CV F1 of the network with the 5 inputs vs every model without G1 and G2.

```python
241  def without_grades(d):
242      ng = d["experiments_extra"]["no_grades"]
243      rows = [("DNN with the 5 inputs (app)", d["experiments_extra"]["seeds"]["42"]["mean"]["f1"], GREEN)] + \
244             [(n, r["mean"]["f1"], GREY) for n, r in ng.items() if n != "Always 'pass'"]
245      fig, ax = plt.subplots(figsize=(8, 3.2))
246      bars = ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1])
247      for b in bars:
248          ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.5)
249      ax.set(xlim=(0, 1), xlabel="cross-validation F1 (finding at-risk students)",
250             title="Without G1 and G2 no model can find the at-risk students")
251      ax.grid(axis="y", visible=False)
252      fig.tight_layout()
253      return save(fig, "3_features", "without_grades")
```

**Lines 256–275.** 3_features: rural vs urban fail rate overall and inside each G2 band, with the likelihood-ratio p-value in the title.

```python
256  def address_check(d):
257      t = d["eda_summary"]["address_same_G2"]
258      order = ["(-1, 8]", "(8, 9]", "(9, 10]", "(10, 20]"]
259      labels = ["G2 ≤ 8", "G2 = 9", "G2 = 10", "G2 ≥ 11"]
260      raw = d["experiments_extra"]["address_tests"]["raw at-risk rate"]
261      x = np.arange(len(order) + 1)
262      rural = [raw["R"]] + [t["R"][k] for k in order]
263      urban = [raw["U"]] + [t["U"][k] for k in order]
264      fig, ax = plt.subplots(figsize=(8, 3.6))
265      b1 = ax.bar(x - 0.2, np.array(rural) * 100, 0.38, color=ORANGE, label="rural")
266      b2 = ax.bar(x + 0.2, np.array(urban) * 100, 0.38, color=BLUE, label="urban")
267      for b in list(b1) + list(b2):
268          ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}%", ha="center", fontsize=8)
269      ax.axvline(0.5, color=DARK, lw=0.8, ls=":")
270      p = d["experiments_extra"]["address_tests"]["G2 alone + address"]["p_value"]
271      ax.set(xticks=x, xticklabels=["all students\n(raw)"] + labels, ylabel="% who fail", ylim=(0, 105),
272             title=f"Address: big raw gap, but no gap among students with the same G2 (test p = {p:.2f})")
273      ax.legend(); ax.grid(axis="x", visible=False)
274      fig.tight_layout()
275      return save(fig, "3_features", "address_check")
```

**Lines 278–294.** 3_features: drop in test accuracy and ROC-AUC when each input is shuffled.

```python
278  def permutation_importance(d):
279      imp = d["experiments_extra"]["permutation_importance"]
280      names = list(imp)
281      fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
282      for ax, key, title in [(axes[0], "accuracy_drop", "drop in test accuracy"), (axes[1], "auc_drop", "drop in test ROC-AUC")]:
283          vals = [imp[n][key] for n in names]
284          ax.barh(names[::-1], vals[::-1], color=[GREEN if v > 0.02 else GREY for v in vals[::-1]])
285          for y, v in enumerate(vals[::-1]):
286              ax.text(max(v, 0) + 0.003, y, f"{v:.3f}", va="center", fontsize=8.5)
287          ax.set(xlabel=title); ax.grid(axis="y", visible=False)
288      fig.suptitle("What the app model relies on: shuffle one input on the test students (50 times)", x=0.01,
289                   ha="left", fontweight="bold", fontsize=12)
290      fig.tight_layout()
291      return save(fig, "3_features", "permutation_importance")
292  
293  
294  # ---------------------------------------------------------------------------------------------- 4. model
```

**Lines 295–323.** 4_model: the network drawn neuron by neuron (5 → 16 → 8 → 1) with the parameter count of every layer.

```python
295  def architecture(d):
296      layers = [("Input\n5 columns", 5, ["school_MS", "higher_yes", "failures", "G1", "G2"]),
297                ("Hidden 1\n16 neurons, ReLU\ndropout 0.4", 16, None),
298                ("Hidden 2\n8 neurons, ReLU\ndropout 0.4", 8, None), ("Output\n1 neuron\nsigmoid", 1, ["P(at risk)"])]
299      params = ["", "5×16 + 16 = 96", "16×8 + 8 = 136", "8×1 + 1 = 9"]
300      fig, ax = plt.subplots(figsize=(12, 6))
301      xs = [0, 3.6, 7.2, 10.8]
302      pos = []
303      for x, (name, n, labels) in zip(xs, layers):
304          ys = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * (0.55 if n > 8 else 0.9)
305          pos.append([(x, y) for y in ys])
306      for a, b in zip(pos[:-1], pos[1:]):
307          for p1 in a:
308              for p2 in b:
309                  ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=LIGHT, lw=0.5, zorder=1)
310      colours = [BLUE, GREEN, GREEN, ORANGE]
311      for (name, n, labels), layer_pos, colour, x, prm in zip(layers, pos, colours, xs, params):
312          for i, (px, py) in enumerate(layer_pos):
313              ax.add_patch(Circle((px, py), 0.2, color=colour, zorder=3))
314              if labels:
315                  ax.text(px - 0.35 if x == 0 else px + 0.35, py, labels[i], ha="right" if x == 0 else "left", va="center", fontsize=9)
316          ax.text(x, 4.9, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold", linespacing=1.3)
317          if prm:
318              ax.text(x - 1.8, -5.0, prm, ha="center", fontsize=9, color="#52525b")
319      ax.text(5.4, -5.9, "Total trainable parameters: 96 + 136 + 9 = 241", ha="center", fontsize=10.5, fontweight="bold")
320      ax.set(xlim=(-2.4, 13.2), ylim=(-6.4, 7.2)); ax.axis("off"); ax.set_aspect("equal")
321      ax.set_title("The network: 5 → 16 → 8 → 1 (Keras Sequential)")
322      fig.tight_layout()
323      return save(fig, "4_model", "architecture")
```

**Lines 326–346.** 4_model: training and validation loss and accuracy per epoch from `training_history.json`, best epoch marked.

```python
326  def learning_curve(d):
327      h = d["training_history"]
328      best = int(np.argmin(h["val_loss"])) + 1
329      epochs = np.arange(1, len(h["loss"]) + 1)
330      fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
331      a.plot(epochs, h["loss"], color=GREY, label="training loss (dropout on)")
332      a.plot(epochs, h["val_loss"], color=GREEN, lw=2, label="validation loss")
333      b.plot(epochs, h["accuracy"], color=GREY, label="training accuracy")
334      b.plot(epochs, h["val_accuracy"], color=GREEN, lw=2, label="validation accuracy")
335      for ax in (a, b):
336          ax.axvline(best, color=DARK, ls="--", lw=1)
337          ax.text(best - 0.8, 0.5, f"best epoch {best}\n(weights kept)", transform=ax.get_xaxis_transform(),
338                  ha="right", va="center", fontsize=8.5)
339          ax.set(xlabel="epoch"); ax.legend(loc="upper right" if ax is a else "lower right")
340      a.set(ylabel="binary cross-entropy", title=f"Loss: trained {len(epochs)} epochs, early stopping kept epoch {best}")
341      b.set(ylabel="accuracy", title="Accuracy during training")
342      fig.tight_layout()
343      return save(fig, "4_model", "learning_curve")
344  
345  
346  # ---------------------------------------------------------------------------------------------- 5. experiments
```

**Lines 347–358.** 5_experiments: the 8 grid-search combinations ranked by CV F1.

```python
347  def grid_search(d):
348      g = d["results"]["experiments"]["grid"]
349      items = sorted(g.items(), key=lambda kv: kv[1]["f1"])
350      fig, ax = plt.subplots(figsize=(8, 3.8))
351      best = max(g, key=lambda k: g[k]["f1"])
352      bars = ax.barh([k for k, _ in items], [v["f1"] for _, v in items], color=[GREEN if k == best else GREY for k, _ in items])
353      for b in bars:
354          ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.5)
355      ax.set(xlim=(0.6, 0.8), xlabel="cross-validation F1", title="Grid search: 2 layer sizes × 2 dropouts × 2 learning rates")
356      ax.grid(axis="y", visible=False)
357      fig.tight_layout()
358      return save(fig, "5_experiments", "grid_search")
```

**Lines 361–383.** 5_experiments: activation (including Leaky ReLU), optimizer, dropout and hidden layers re-tested; the grey band is the seed-to-seed range.

```python
361  def design_checks(d):
362      e = d["experiments_extra"]
363      seeds = [r["mean"]["f1"] for r in e["seeds"].values()]
364      lo, hi = min(seeds), max(seeds)
365      panels = [("activation", "Activation", "relu", {"relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid", "leaky_relu": "Leaky ReLU"}),
366                ("optimizer", "Optimizer", "adam", {"adam": "Adam", "sgd": "SGD", "sgd_momentum": "SGD+mom.", "rmsprop": "RMSprop"}),
367                ("dropout", "Dropout rate", "0.4", {}),
368                ("hidden", "Hidden layers", "16-8", {})]
369      fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
370      for ax, (key, title, chosen, names) in zip(axes, panels):
371          keys = sorted(e[key], key=lambda k: float(k) if key == "dropout" else 0) if key == "dropout" else list(e[key])
372          vals = [e[key][k]["mean"]["f1"] for k in keys]
373          if key == "activation":  # Leaky ReLU, added later (results/checklist_experiments.json, seed 42 like the rest)
374              keys, vals = keys + ["leaky_relu"], vals + [d["checklist_experiments"]["leaky_relu"]["42"]["mean"]["f1"]]
375          ax.axhspan(lo, hi, color=LIGHT, alpha=0.9, zorder=0, label="seed-to-seed range")
376          bars = ax.bar([names.get(k, k) for k in keys], vals, color=[GREEN if k == chosen else GREY for k in keys], width=0.65)
377          bar_labels(ax, bars)
378          ax.set(title=title, ylim=(0.5, 0.85)); ax.tick_params(axis="x", rotation=20); ax.grid(axis="x", visible=False)
379      axes[0].set_ylabel("cross-validation F1")
380      fig.suptitle("Each choice re-tested (green = the app's). The grey band = what changing only the random seed does.",
381                   x=0.01, ha="left", fontweight="bold", fontsize=12)
382      fig.tight_layout()
383      return save(fig, "5_experiments", "design_checks")
```

**Lines 386–405.** 5_experiments: CV F1 for 5 seeds, and test accuracy of the final network retrained with 10 seeds vs the app model.

```python
386  def seed_variation(d):
387      e = d["experiments_extra"]
388      cv = {k: v["mean"]["f1"] for k, v in e["seeds"].items()}
389      test = [(r["seed"], r["accuracy"]) for r in e["final_seeds"]]
390      app = d["results"]["models"]["DNN (neural network)"]["test"]["accuracy"]
391      fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.4))
392      bars = a.bar([f"seed {k}" for k in cv], list(cv.values()), color=[GREEN if k == "42" else GREY for k in cv], width=0.6)
393      bar_labels(a, bars)
394      a.axhline(np.mean(list(cv.values())), color=DARK, ls="--", lw=1, label=f"average {np.mean(list(cv.values())):.3f}")
395      a.set(ylim=(0.5, 0.85), ylabel="cross-validation F1", title="Same settings, different seed (CV)"); a.legend(); a.grid(axis="x", visible=False)
396      b.scatter([s for s, _ in test], [v for _, v in test], color=GREY, s=45, zorder=3, label="retrained, seeds 0–9")
397      b.axhline(app, color=GREEN, lw=2, label=f"app model (seed 42): {app:.3f}")
398      b.axhline(np.mean([v for _, v in test]), color=DARK, ls="--", lw=1, label=f"average {np.mean([v for _, v in test]):.3f}")
399      b.set(ylim=(0.88, 0.95), xlabel="seed", ylabel="test accuracy", xticks=range(10),
400            title="Final model retrained with 10 seeds (test set)"); b.legend(loc="lower right", fontsize=8)
401      fig.tight_layout()
402      return save(fig, "5_experiments", "seed_variation")
403  
404  
405  # ---------------------------------------------------------------------------------------------- 6. evaluation
```

**Lines 406–420.** 6_evaluation: the confusion matrix with each box explained in words.

```python
406  def confusion(d):
407      (tn, fp), (fn, tp) = d["results"]["confusion_matrix"]
408      m = np.array([[tn, fp], [fn, tp]])
409      fig, ax = plt.subplots(figsize=(5, 4.4))
410      ax.imshow([[0.9, 0.35], [0.35, 0.9]], cmap="Greens", vmin=0, vmax=1)
411      text = [[f"{tn}\ncorrect PASS", f"{fp}\nfalse alarms"], [f"{fn}\nmissed", f"{tp}\ncaught AT RISK"]]
412      for i in range(2):
413          for j in range(2):
414              ax.text(j, i, text[i][j], ha="center", va="center", fontsize=12, fontweight="bold",
415                      color="white" if i == j else DARK)
416      ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["PASS", "AT RISK"], yticklabels=["PASS (110)", "AT RISK (20)"],
417             xlabel="predicted", ylabel="actual"); ax.grid(False)
418      ax.set_title(f"App model on 130 test students: {tn + tp} correct ({(tn + tp) / m.sum():.1%})")
419      fig.tight_layout()
420      return save(fig, "6_evaluation", "confusion_matrix")
```

**Lines 423–435.** 6_evaluation: the six test metrics as bars, with the always-pass accuracy as a dashed line.

```python
423  def metrics(d):
424      t = d["experiments_extra"]["final_test"]["DNN (saved app model)"]
425      names = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"]
426      labels = ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "ROC-AUC"]
427      fig, ax = plt.subplots(figsize=(8, 3.4))
428      bars = ax.bar(labels, [t[n] for n in names], color=GREEN, width=0.6)
429      bar_labels(ax, bars)
430      base = d["experiments_extra"]["final_test"]["Always 'pass'"]["accuracy"]
431      ax.axhline(base, color=ORANGE, ls="--", lw=1, label=f"always 'pass' accuracy {base:.3f}")
432      ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
433      ax.set(ylim=(0, 1.08), title="App model on the 130 test students"); ax.grid(axis="x", visible=False)
434      fig.tight_layout()
435      return save(fig, "6_evaluation", "metrics")
```

**Lines 438–456.** 6_evaluation: the predicted chance of failing for the 130 test students, coloured by what really happened; shows that most mistakes are near 0.5.

```python
438  def probability_distribution(d):
439      y, p = d["test"].at_risk.to_numpy(), d["p_dnn"]
440      wrong = (p >= 0.5) != (y == 1)
441      near = int((wrong & (p > 0.35) & (p < 0.7)).sum())
442      fig, ax = plt.subplots(figsize=(8, 3.6))
443      ax.axvspan(0.35, 0.65, color=LIGHT, zorder=0, label="'uncertain' band in the app (0.35–0.65)")
444      counts, _, _ = ax.hist([p[y == 0], p[y == 1]], bins=np.linspace(0, 1, 21), stacked=True, color=[GREEN, ORANGE],
445                             label=[f"actually PASS ({(y == 0).sum()})", f"actually AT RISK ({(y == 1).sum()})"], edgecolor="white")
446      top = 25
447      ax.set_ylim(0, top)
448      n_pass, n_risk = int(counts[0][0]), int(counts[-1][0] - counts[0][0])
449      ax.text(0.06, top * 0.93, f"← {n_pass + n_risk} students in this bar: {n_pass} pass,\n   {n_risk} at risk (axis cut at {top})",
450              fontsize=8.5, va="top")
451      ax.axvline(0.5, color=DARK, ls="--", lw=1)
452      ax.set(xlabel="predicted chance of failing (app model)", ylabel="test students",
453             title=f"{near} of {int(wrong.sum())} mistakes lie close to the 0.5 threshold; 2 misses were confident")
454      ax.legend(loc="upper right")
455      fig.tight_layout()
456      return save(fig, "6_evaluation", "probability_distribution")
```

**Line 459.** Where the traditional models' test probabilities are saved.

```python
459  PROBS = "results/test_probabilities.csv"
```

**Lines 462–481.** The four traditional models' chance of failing for each test student. Made once on the laptop by refitting them exactly as in `src/experiments.py`; each one's test accuracy and ROC-AUC must equal the saved result. Saved to a file, so other scikit-learn versions (Kaggle) read it instead of refitting (their random forest comes out slightly different).

```python
462  def test_probabilities(d):
463      """Each traditional model's chance of failing for the 130 test students. Made once on the original laptop by
464      refitting the models exactly as in src/experiments.py, checked against the saved accuracy and ROC-AUC, and saved,
465      so other scikit-learn versions (e.g. Kaggle) draw the same curves without refitting."""
466      if os.path.exists(PROBS):
467          return pd.read_csv(PROBS, index_col=0)
468      from src.experiments import traditional
469      from sklearn.metrics import accuracy_score, roc_auc_score
470      train, test, saved = d["train"], d["test"], d["experiments_extra"]["final_test"]
471      y, probs = test.at_risk.to_numpy(), {}
472      for name, search in traditional(d["results"]["k"]).items():
473          with warnings.catch_warnings():  # scikit-learn 1.9 FutureWarning about SVC(probability=True); result unchanged
474              warnings.simplefilter("ignore", FutureWarning)
475              p = search.fit(train, train.at_risk).predict_proba(test)[:, 1]
476          assert abs(accuracy_score(y, p >= 0.5) - saved[name]["accuracy"]) < 1e-9, f"{name} differs from saved result"
477          assert abs(roc_auc_score(y, p) - saved[name]["roc_auc"]) < 1e-9, f"{name} ROC-AUC differs from saved result"
478          probs[name] = p
479      out = pd.DataFrame(probs, index=test.index)
480      out.to_csv(PROBS)
481      return out
```

**Lines 484–503.** 6_evaluation: ROC curves of the app model, the rule and the four traditional models (from the saved probabilities).

```python
484  def roc_curves(d):
485      """ROC of the app model, the G2 rule and the traditional models on the test students."""
486      from src.experiments import rule_score
487      from sklearn.metrics import roc_auc_score
488      test = d["test"]
489      y = test.at_risk.to_numpy()
490      probs = test_probabilities(d).loc[test.index]
491      curves = {"DNN (app model)": d["p_dnn"], "Rule: G2 < 10": rule_score(test.G2), **{n: probs[n].to_numpy() for n in probs}}
492      fig, ax = plt.subplots(figsize=(5.8, 5.2))
493      colours = {"DNN (app model)": GREEN, "Rule: G2 < 10": ORANGE}
494      for name, p in curves.items():
495          fpr, tpr, _ = roc_curve(y, p)
496          ax.plot(fpr, tpr, lw=2.4 if name.startswith("DNN") else 1.2, color=colours.get(name),
497                  label=f"{name} (AUC {roc_auc_score(y, p):.3f})", alpha=1 if name in colours else 0.8)
498      ax.plot([0, 1], [0, 1], color=GREY, ls=":", lw=1)
499      ax.set(xlabel="false-positive rate (passing students flagged)", ylabel="true-positive rate (at-risk students caught)",
500             title="ROC curves on the 130 test students", xlim=(0, 1), ylim=(0, 1.02))
501      ax.legend(loc="lower right", fontsize=8)
502      fig.tight_layout()
503      return save(fig, "6_evaluation", "roc_curves")
```

**Lines 506–529.** 6_evaluation: CV F1 (mean ± fold spread) and test accuracy / F1 of every model.

```python
506  def model_comparison(d):
507      cv, test = d["experiments_extra"]["models_cv"], d["experiments_extra"]["final_test"]
508      order = ["DNN (app settings)", "SVM (RBF kernel)", "Decision tree", "Logistic regression", "Random forest",
509               "Rule: AT RISK if G2 < 10", "Always 'pass'"]
510      test_name = {"DNN (app settings)": "DNN (saved app model)", "Rule: AT RISK if G2 < 10": "Rule: AT RISK if G2 < 10"}
511      seeds = [r["mean"]["f1"] for r in d["experiments_extra"]["seeds"].values()]
512      fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
513      for i, n in enumerate(order[::-1]):
514          m, s = cv[n]["mean"]["f1"], cv[n]["std"]["f1"]
515          colour = GREEN if n.startswith("DNN") else GREY
516          a.errorbar(m, i, xerr=s, fmt="o", color=colour, ecolor=colour, capsize=3, ms=7)
517          a.text(m + s + 0.015, i, f"{m:.3f}", va="center", fontsize=8.5)
518          t = test[test_name.get(n, n)]
519          b.scatter(t["accuracy"], i, marker="o", color=colour, s=50, zorder=3)
520          b.scatter(t["f1"], i, marker="s", color=colour, s=40, zorder=3, alpha=0.6)
521          b.text(max(t["accuracy"], t["f1"]) + 0.04, i, f"acc {t['accuracy']:.3f} · F1 {t['f1']:.3f}", va="center", fontsize=8.5)
522      a.axvspan(min(seeds), max(seeds), color=LIGHT, zorder=0, label="DNN seed range")
523      a.set(yticks=range(len(order)), yticklabels=[o.replace("DNN (app settings)", "DNN (app)") for o in order[::-1]],
524            xlim=(-0.02, 1.08), xlabel="cross-validation F1 (mean ± spread over 5 folds)", title="Cross-validation")
525      a.legend(loc="lower right"); b.set(xlim=(-0.02, 1.4), xlabel="test score (● accuracy, ■ F1)", title="130 test students")
526      fig.suptitle("DNN vs traditional ML: statistically tied (McNemar p ≥ 0.34 on test)", x=0.01, ha="left",
527                   fontweight="bold", fontsize=12)
528      fig.tight_layout()
529      return save(fig, "6_evaluation", "model_comparison")
```

**Lines 532–553.** 5_experiments: CV F1 of ReLU, Leaky ReLU and ReLU + class weights (one dot per seed, line = mean), and their mean precision and recall.

```python
532  def leaky_and_class_weights(d):
533      """ReLU vs Leaky ReLU vs ReLU + class weights, each with the same 5 seeds (cross-validation)."""
534      e, c = d["experiments_extra"], d["checklist_experiments"]
535      runs = {"ReLU\n(app)": e["seeds"], "Leaky ReLU": c["leaky_relu"], "ReLU +\nclass weights": c["class_weights"]}
536      fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
537      for i, (name, block) in enumerate(runs.items()):
538          f1 = [r["mean"]["f1"] for r in block.values()]
539          colour = GREEN if i == 0 else GREY
540          a.scatter(i + np.linspace(-0.12, 0.12, len(f1)), f1, color=colour, s=40, zorder=3, alpha=0.8)
541          a.hlines(np.mean(f1), i - 0.25, i + 0.25, color=DARK, lw=2)
542          a.text(i + 0.3, np.mean(f1), f"mean {np.mean(f1):.3f}", va="center", fontsize=8.5)
543          for j, m in enumerate(["precision", "recall"]):
544              v = np.mean([r["mean"][m] for r in block.values()])
545              b.bar(i + (j - 0.5) * 0.36, v, 0.34, color=["#52525b", ORANGE][j], label=m if i == 0 else None)
546              b.text(i + (j - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5)
547      a.set(xticks=range(3), xticklabels=list(runs), ylabel="cross-validation F1 (each dot = one seed)", ylim=(0.68, 0.79),
548            xlim=(-0.5, 2.9), title="Same 5 seeds each: all three are a tie")
549      b.set(xticks=range(3), xticklabels=list(runs), ylabel="mean over the 5 seeds", ylim=(0, 1.12),
550            title="Class weights did not raise recall here")
551      b.legend(loc="upper center", ncol=2); a.grid(axis="x", visible=False); b.grid(axis="x", visible=False)
552      fig.tight_layout()
553      return save(fig, "5_experiments", "leaky_relu_and_class_weights")
```

**Lines 556–583.** 6_evaluation: the regression version: predicted vs actual G3 for the test students, and cross-validation MAE and R² of the four regression models.

```python
556  def regression(d):
557      """The regression version: predict the final grade G3 itself."""
558      c = d["checklist_experiments"]
559      t = c["regression_test_predictions"]
560      g3, pred = np.array(t["G3"]), np.array(t["DNN regression"])
561      fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
562      a.scatter(g3 + np.random.default_rng(0).uniform(-0.2, 0.2, len(g3)), pred, s=16, alpha=0.6,
563                color=[ORANGE if v < 10 else GREEN for v in g3], lw=0)
564      a.plot([0, 20], [0, 20], color=GREY, ls=":", lw=1)
565      a.axvline(9.5, color=DARK, ls="--", lw=0.8); a.axhline(10, color=DARK, ls="--", lw=0.8)
566      r = c["regression_test"]["DNN regression"]
567      a.set(xlabel="actual final grade G3", ylabel="predicted G3 (DNN regression)", xlim=(-1, 20), ylim=(-1, 20),
568            title=f"Test students: MAE {r['mae']:.2f} marks, R² {r['r2']:.2f}")
569      cv = c["regression_cv"]
570      dnn = [v["mean"] for k, v in cv.items() if k.startswith("DNN")]
571      rows = [("Always the average", cv["Always the average grade"]["mean"]), ("Rule: G3 = G2", cv["Rule: G3 = G2"]["mean"]),
572              ("Linear regression", cv["Linear regression"]["mean"]), ("DNN regression\n(mean of 5 seeds)",
573              {m: np.mean([x[m] for x in dnn]) for m in ["mae", "r2"]})]
574      x = np.arange(len(rows))
575      bars = b.bar(x, [m["mae"] for _, m in rows], 0.6, color=[GREY, GREY, GREY, GREEN])
576      for bar, (_, m) in zip(bars, rows):
577          b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04, f"MAE {m['mae']:.2f}\nR² {round(m['r2'], 2) + 0.0:.2f}",
578                 ha="center", fontsize=8.5)
579      b.set(xticks=x, xticklabels=[n for n, _ in rows], ylabel="cross-validation MAE (marks, lower = better)",
580            ylim=(0, 2.9), title="Linear regression beats the DNN at predicting the exact mark")
581      b.grid(axis="x", visible=False)
582      fig.tight_layout()
583      return save(fig, "6_evaluation", "regression")
```

**Lines 586–588.** The list of all graphs, in the order of the notebook.

```python
586  ALL = [dataset_comparison, rule_vs_model_by_subject, target_distribution, g2_vs_g3, correlation_heatmap, risk_by_category, outliers,
587         feature_scores, feature_count, without_grades, address_check, permutation_importance, architecture, learning_curve,
588         grid_search, design_checks, leaky_and_class_weights, seed_variation, confusion, metrics, probability_distribution, roc_curves, model_comparison, regression]
```

**Lines 591–597.** Draws every graph to files (Agg = no window), after the safety check.

```python
591  def main():
592      plt.switch_backend("Agg")
593      d = load()
594      check_numbers(d)
595      for f in ALL:
596          plt.close(f(d))
597          print("drew", f.__name__)
```

**Lines 600–601.** Runs `main()` when you type `python -m src.figures`.

```python
600  if __name__ == "__main__":
601      main()
```

## `tests/test_project.py` (78 lines)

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
 65  import json
```

**Lines 66–78.** Figure and regression checks: the model the figures use reproduces `results/results.json`; the saved training history has the app model's 56 epochs with the best at 36; the saved test probabilities of the traditional models give their saved test accuracies; and the regression network has the same 241 parameters with a linear output and MSE loss.

```python
 66  from src import figures
 67  figures.check_numbers(figures.load())  # raises if the figures' model/results disagree with results/results.json
 68  h, r = json.load(open("results/training_history.json")), json.load(open("results/results.json"))
 69  check("figures: saved training history matches the app model (56 epochs, best 36)",
 70        (len(h["loss"]), int(np.argmin(h["val_loss"])) + 1) == (r["epochs_trained"], r["best_epoch"]))
 71  import pandas as pd
 72  probs, saved = pd.read_csv("results/test_probabilities.csv", index_col=0), json.load(open("results/experiments_extra.json"))["final_test"]
 73  check("figures: saved test probabilities of the traditional models give their saved test accuracy",
 74        all(abs(((probs[n] >= 0.5).astype(int) == test.at_risk.loc[probs.index]).mean() - saved[n]["accuracy"]) < 1e-9 for n in probs))
 75  reg = build_model(5, hidden=(16, 8), dropout=0.4, learning_rate=0.01, task="regression")
 76  check("regression version: same 241 parameters, linear output, MSE loss",
 77        reg.count_params() == 241 and reg.layers[-1].activation.__name__ == "linear" and reg.loss == "mse")
 78  print("all checks passed")
```

## `app.py` (306 lines)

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

**Lines 152–156.** Tab 2: the test scores (accuracy, precision, recall, F1), a note on why accuracy alone is not enough, the confusion matrix (graph and in words), the DNN vs traditional ML graph and table, the ROC curves, the grid search, the design checks and seed-variation graphs, the network diagram, the learning curve, and a table of the final settings.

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
172      left.image("results/figures/6_evaluation/confusion_matrix.png", width=360)
173      right.markdown(f"""**Confusion matrix, in words**
174  - **{tn}** passing students correctly predicted PASS
175  - **{tp}** failing students correctly flagged AT RISK
176  - **{fp}** false alarms (flagged AT RISK but passed)
177  - **{fn}** missed (predicted PASS but failed)""")
178  
179      st.markdown("**DNN vs traditional machine learning** (same students, same inputs, same 5-fold cross-validation)")
180      st.image("results/figures/6_evaluation/model_comparison.png")
181      rows = {name: {"CV accuracy": r["cv"]["accuracy"] if r["cv"] else float("nan"), "CV F1": r["cv"]["f1"] if r["cv"] else float("nan"),
182                     "Test accuracy": r["test"]["accuracy"], "Test precision": r["test"]["precision"],
183                     "Test recall": r["test"]["recall"], "Test F1": r["test"]["f1"]} for name, r in report["models"].items()}
184      st.dataframe(pd.DataFrame(rows).T.style.format("{:.3f}", na_rep="–"), width="stretch")
```

**Lines 185–221.** The honest reading of the comparison: McNemar's test finds no significant difference between the DNN and any other model (smallest p = 0.34), so the DNN matches the traditional models rather than beating them.

```python
185      mc = {n: r["mcnemar_vs_dnn"]["p_value"] for n, r in extra["final_test"].items() if "mcnemar_vs_dnn" in r}
186      st.warning("**Honest reading:** no model is significantly better than another. On the test students, McNemar's test "
187                 f"gives p ≥ {min(mc.values()):.2f} for every comparison with the DNN (p < 0.05 would mean a real difference), and in "
188                 "cross-validation all trained models have F1 between 0.75 and 0.77. The DNN matches the traditional models; it is "
189                 "used because the project is about deep neural networks, not because it wins.")
190  
191      st.image("results/figures/6_evaluation/roc_curves.png", width=480,
192               caption="ROC curves: every model ranks students almost equally well (AUC 0.92–0.96).")
193  
194      st.markdown("**Why these choices** (each tested with 5-fold cross-validation on the training students; green = chosen)")
195      st.image("results/figures/5_experiments/grid_search.png")
196      st.image("results/figures/5_experiments/design_checks.png",
197               caption="Grey band = how much the score moves when only the random seed changes. Bars inside it are a tie.")
198      st.image("results/figures/5_experiments/leaky_relu_and_class_weights.png",
199               caption="Leaky ReLU and class weights (for the imbalance), each with the same 5 seeds: both tie with the app's choice.")
200      st.image("results/figures/5_experiments/seed_variation.png")
201      st.markdown("**Regression version: predicting the exact final grade** (same network, linear output, MSE loss)")
202      st.image("results/figures/6_evaluation/regression.png",
203               caption="The network predicts G3 within about 1.2 marks on average, but plain linear regression is more accurate. "
204                       "For the pass / at-risk warning, the classification model above is the better tool.")
205      st.markdown("**The network and how it learned**")
206      st.image("results/figures/4_model/architecture.png", width=620)
207      st.image("results/figures/4_model/learning_curve.png",
208               caption="Training loss sits above validation loss because dropout is on only during training.")
209      s = report["settings"]
210      st.markdown(f"""**The final network**
211  | Part | Choice | Why |
212  |---|---|---|
213  | Inputs | {len(kept)} columns | Feature selection (tab 3) |
214  | Hidden layers | {s['hidden'][0]} then {s['hidden'][1]} neurons | Best of the grid search |
215  | Activation | {s['activation']} | Top of the activation test; sigmoid and Leaky ReLU about the same, tanh worse (graph above) |
216  | Initialisation | He (Kaiming) normal | Starting weights scaled for ReLU layers |
217  | Dropout | {s['dropout']} | Best of the grid search; stops the network memorising |
218  | Output | 1 neuron, sigmoid | Gives a probability between 0 and 1 |
219  | Loss | binary cross-entropy | Standard loss for yes/no predictions |
220  | Optimizer | {s['optimizer']}, learning rate {s['learning_rate']} | Best in the optimizer test and grid search |
221  | Early stopping | stop after 20 epochs without improvement | Trained {report['epochs_trained']} epochs, kept epoch {report['best_epoch']} |""")
```

**Lines 223–238.** Tab 3: how the inputs were chosen, the 5 / 10 / 20 / all results, and the graphs: information scores, number of inputs, permutation importance, without the grades, and the address check.

```python
223  # ---------------------------------------------------------------- 3. Feature choices
224  with tab_features:
225      exp = report["experiments"]["features"]
226      st.markdown(f"""**How we chose the inputs**
227  1. All **32** inputs were considered. Text columns become 0/1 columns, so there are 45 columns in total.
228  2. Each column gets an **information score**: how much it tells us about pass / at risk (mutual information), calculated on the training students only.
229  3. We kept the **top {len(kept)}**. We tested keeping 5, 10, 20 or all 45 columns with cross-validation, and {report['k']} gave the best F1:
230  """)
231      st.table(pd.DataFrame({k: {"CV accuracy": f"{v['accuracy']:.3f}", "CV F1": f"{v['f1']:.3f}"} for k, v in exp.items()}).T
232               .rename_axis("Columns kept"))
233      st.image("results/figures/3_features/feature_scores.png", width=560)
234      st.image("results/figures/3_features/feature_count.png", width=560)
235      st.image("results/figures/3_features/permutation_importance.png",
236               caption="Shuffling G2 or G1 hurts the model; shuffling the other three barely matters.")
237      st.image("results/figures/3_features/without_grades.png")
238      st.image("results/figures/3_features/address_check.png")
```

**Lines 239–251.** Evidence that the input choice is right: without G1 and G2 the network is no better than always saying 'pass'; adding any one excluded input never helped; and the likelihood-ratio tests found no evidence that address adds anything.

```python
239      ng, add = extra["no_grades"], extra["add_one"]
240      st.markdown(f"""**Checks that the choice is right** (cross-validation F1 on the training students)
241  - **Without G1 and G2** the network scores only {ng['DNN, top 5 non-grade inputs']['mean']['f1']:.2f} F1 and
242    {ng['DNN, top 5 non-grade inputs']['mean']['accuracy']:.1%} accuracy, about the same as always saying "pass" (84.6%).
243    The grades carry almost all the information.
244  - **Adding one more input to the 5 never helped:** """ + ", ".join(f"{n} {r['mean']['f1']:.3f}" for n, r in add.items()) + f""".
245  - **Address, tested formally:** a likelihood-ratio test finds no evidence that address improves a model that already knows
246    G2 (p = {extra['address_tests']['G2 alone + address']['p_value']:.2f}) or the 5 inputs
247    (p = {extra['address_tests']['the 5 inputs + address']['p_value']:.2f}).
248  """)
249  
250      info = report["info_scores"]
251      ranked = sorted(info, key=info.get, reverse=True)
```

**Lines 253–256.** Finds an input's best information score and its rank out of 45.

```python
253      def evidence(f):
254          cols = [c for c in info if c == f or c.startswith(f + "_")]
255          best = max(cols, key=info.get)
256          return info[best], ranked.index(best) + 1
```

**Lines 258–269.** The lookup box: shows whether the input is used, its reason, score and rank, and the fail rate for each of its values.

```python
258      pick = st.selectbox("Ask about any input", FEATURES, index=FEATURES.index("address"),
259                          format_func=lambda f: f"{DESCRIPTIONS[f]} ({f})")
260      score, rank = evidence(pick)
261      with st.container(border=True):
262          st.markdown(f"**{DESCRIPTIONS[pick]}** is **{'USED' if pick in used else 'NOT USED'}** by the model.  \n{REASONS[pick]}")
263          a, b = st.columns(2)
264          a.metric("Information score", f"{score:.3f}")
265          b.metric("Rank", f"{rank} of 45", help=f"The top {len(kept)} are kept")
266          if train[pick].nunique() <= 6:
267              rates = train.groupby(pick).at_risk.agg(["mean", "size"])
268              st.table(pd.DataFrame({"At-risk rate": rates["mean"].map("{:.0%}".format), "Students": rates["size"]})
269                       .rename(index=lambda v: CHOICES.get(pick, {}).get(v, v)))
```

**Lines 271–274.** A table of all 32 inputs: used or not, rank, and reason.

```python
271      st.markdown("**All 32 inputs**")
272      table = pd.DataFrame([{"Input": DESCRIPTIONS[f], "Used": "yes" if f in used else "no", "Rank": evidence(f)[1],
273                             "Why": REASONS[f]} for f in FEATURES]).sort_values("Rank").set_index("Input")
274      st.table(table)
```

**Lines 276–306.** Tab 4: project, data source, method, why Portuguese (with the two dataset graphs), limitations and a responsible-use note.

```python
276  # ---------------------------------------------------------------- 4. About
277  with tab_about:
278      st.markdown("""
279  **Project.** Student Academic Performance Prediction using Deep Neural Networks · 24CAI0306 Deep Neural Networks ·
280  B.E. CSE-AIML, Semester 5 · Kavin Thakur.
281  
282  **Data.** UCI Student Performance dataset (Portuguese course): 649 students from two schools in Portugal, 2005–06
283  (P. Cortez and A. Silva, 2008, CC BY 4.0). AT RISK means a final grade G3 below 10 out of 20.
284  
285  **Method.** 80% of students for training, 20% kept aside for testing. Text columns one-hot encoded, numbers standardised,
286  top columns chosen by information score. A Keras neural network (Dense + Dropout layers, sigmoid output) chosen by
287  grid search with 5-fold cross-validation, and compared with logistic regression, a decision tree and a random forest.
288  
289  **Why the Portuguese data?** More students (649 vs 395 in Maths), a bigger test set (130 vs 79), and fewer unexplained
290  zero grades (15 vs 38). The two files can't be safely combined: 382 students appear in both, without an ID.
291  On Maths the one-line rule "G2 < 10" beats the same network; on Portuguese the network beats the rule.
292  
293  **How good is it?** The app's model is right for 93.1% of the 130 test students and catches 15 of 20 failing students.
294  Logistic regression, a decision tree, random forest and an SVM do equally well (no significant difference).
295  
296  **Limitations.**
297  - It relies almost entirely on the period grades G1 and G2, so it is a mid-year warning, not an admission-time one.
298  - 649 students from two schools in one year.
299  - "School" partly reflects background (rural, parents' education).
300  
301  **Use responsibly.** Use it to start a conversation with a student, never to decide something about them.
302  
303  Code: github.com/auraCodesKM/student-performance-dnn
304  """)
305      st.image("results/figures/1_dataset/dataset_comparison.png")
306      st.image("results/figures/1_dataset/rule_vs_model_by_subject.png")
```
