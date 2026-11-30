"""Checks that the project does what the documentation says. Run:  python tests/test_project.py

Each check prints PASS or stops with an AssertionError explaining what is wrong.
"""
import hashlib
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import keras
import numpy as np

from src.data import FEATURES, load_data, split
from src.model import predict_at_risk

df = load_data()
train, test = split(df)
prep = joblib.load("models/preprocessor.joblib")
net = keras.models.load_model("models/dnn.keras")


def check(name, condition, detail=""):
    assert condition, f"FAILED: {name} {detail}"
    print("PASS", name)


check("649 students, 32 inputs", df.shape[0] == 649 and len(FEATURES) == 32)
check("target: at_risk = 1 exactly when G3 < 10", ((df.G3 < 10).astype(int) == df.at_risk).all())
check("G3 is not an input", "G3" not in FEATURES and "at_risk" not in FEATURES)
check("split: 519 train / 130 test, 80 / 20 at risk", (len(train), len(test), train.at_risk.sum(), test.at_risk.sum()) == (519, 130, 80, 20))
fingerprint = hashlib.md5(",".join(map(str, sorted(test.index))).encode()).hexdigest()[:12]
check("the same 130 test students every run", fingerprint == "49d3d9447142", fingerprint)
check("no train/test overlap", set(train.index).isdisjoint(test.index))

scaler = prep.named_steps["encode"].named_transformers_["numbers"]
g2 = list(scaler.feature_names_in_).index("G2")
check("scaler learned from training students only (no leakage)", abs(scaler.mean_[g2] - train.G2.mean()) < 1e-9)
kept = list(prep.named_steps["select"].get_feature_names_out())
check("the 5 inputs kept", sorted(kept) == sorted(["G2", "G1", "failures", "school_MS", "higher_yes"]), kept)

check("241 trainable parameters (5x16+16, 16x8+8, 8x1+1)", net.count_params() == 241, net.count_params())
p = predict_at_risk(net, prep.transform(test[FEATURES]))
pred = (p >= 0.5).astype(int)
check("probabilities are between 0 and 1", ((p >= 0) & (p <= 1)).all())
check("saved app model: 121 of 130 test students correct (93.1%)", (pred == test.at_risk.to_numpy()).sum() == 121)
check("saved app model: 15 of 20 at-risk students caught", int(((pred == 1) & (test.at_risk == 1)).sum()) == 15)

shuffled = test[FEATURES[::-1]]  # same students, columns in reverse order
p2 = predict_at_risk(net, prep.transform(shuffled[FEATURES]))
check("prediction does not depend on input column order (app reorders to FEATURES)", np.allclose(p, p2))
one = test.iloc[[0]][FEATURES]
check("a single student can be predicted on its own (as in the app)",
      np.isclose(predict_at_risk(net, prep.transform(one))[0], p[0], atol=1e-6))
from src.data import make_preprocessor
from src.model import build_model
weights = np.load("models/dnn_weights.npz")
rebuilt = build_model(5, hidden=(16, 8), dropout=0.4, learning_rate=0.01)
rebuilt.set_weights([weights[f"w{i}"] for i in range(len(weights.files))])
refit = make_preprocessor(5).fit(train, train.at_risk)
check("portable copy (refitted preprocessor + dnn_weights.npz) gives identical predictions",
      np.allclose(predict_at_risk(rebuilt, refit.transform(test[FEATURES])), p, atol=1e-6))
import json
from src import figures
figures.check_numbers(figures.load())  # raises if the figures' model/results disagree with results/results.json
h, r = json.load(open("results/training_history.json")), json.load(open("results/results.json"))
check("figures: saved training history matches the app model (56 epochs, best 36)",
      (len(h["loss"]), int(np.argmin(h["val_loss"])) + 1) == (r["epochs_trained"], r["best_epoch"]))
import pandas as pd
probs, saved = pd.read_csv("results/test_probabilities.csv", index_col=0), json.load(open("results/experiments_extra.json"))["final_test"]
check("figures: saved test probabilities of the traditional models give their saved test accuracy",
      all(abs(((probs[n] >= 0.5).astype(int) == test.at_risk.loc[probs.index]).mean() - saved[n]["accuracy"]) < 1e-9 for n in probs))
reg = build_model(5, hidden=(16, 8), dropout=0.4, learning_rate=0.01, task="regression")
check("regression version: same 241 parameters, linear output, MSE loss",
      reg.count_params() == 241 and reg.layers[-1].activation.__name__ == "linear" and reg.loss == "mse")
print("all checks passed")
