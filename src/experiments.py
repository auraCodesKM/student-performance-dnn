"""NEW experiments (added after the simplified version) that check whether each design decision is justified.

Run:  python -m src.experiments            (about 10 minutes on a laptop)
      python -m src.experiments subjects   (Portuguese vs Maths with the same pipeline, about 3 minutes)
Writes results/experiments_extra.json and results/figures/extra_*.png.

Protocol (identical to src/train.py): the same 519 training students and the same 5 stratified folds (FOLDS, seed 42)
for every comparison; preprocessing is re-fitted inside every fold. The 130 test students are used only in the
"final test" section at the end, after all choices are made, and nothing here changes the app's model.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import time

import joblib
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data import CATEGORICAL, FEATURES, NUMERIC, SEED, load_data, make_preprocessor, split
from src.model import build_model, predict_at_risk, train_model
from src.train import FOLDS

FIG = "results/figures"
GREEN, GREY = "#16a34a", "#a1a1aa"
NO_GRADES = [c for c in NUMERIC if c not in ("G1", "G2")]
# The same 13 columns the dataset authors' R script uses to find students who appear in both subject files.
ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
              "nursery", "internet"]


def all_scores(y, p):
    """Scores from true labels y and predicted probabilities p (AT RISK if p >= 0.5)."""
    yhat = (np.asarray(p) >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
            "roc_auc": roc_auc_score(y, p)}


def summarise(folds):
    df = pd.DataFrame(folds)
    return {"mean": df.mean().to_dict(), "std": df.std(ddof=1).to_dict()}


def cv_dnn(train, settings, k=5, numeric=NUMERIC, categorical=CATEGORICAL):
    """5-fold CV of the Keras network with all metrics (mean and standard deviation over the folds)."""
    folds = []
    for fit_rows, check_rows in FOLDS.split(train, train.at_risk):
        part, check = train.iloc[fit_rows], train.iloc[check_rows]
        prep = make_preprocessor(k, numeric, categorical).fit(part, part.at_risk)
        net = build_model(prep.transform(part).shape[1], **settings)
        train_model(net, prep.transform(part), part.at_risk.to_numpy())
        folds.append(all_scores(check.at_risk, predict_at_risk(net, prep.transform(check))))
    out = summarise(folds)
    print(f"  {settings} k={k} -> CV F1 {out['mean']['f1']:.3f} ± {out['std']['f1']:.3f}, "
          f"acc {out['mean']['accuracy']:.3f}, recall {out['mean']['recall']:.3f}", flush=True)
    return out


def cv_fixed(train, settings, numeric, categorical):
    """CV with a FIXED list of input columns (no selection step): used for the add-one-feature checks."""
    return cv_dnn(train, settings, "all", numeric, categorical)


def traditional(k, numeric=NUMERIC, categorical=CATEGORICAL):
    """The traditional models with the same small grids as src/train.py, plus an SVM (new)."""
    def pipe(model):
        return Pipeline([("prep", make_preprocessor(k, numeric, categorical)), ("model", model)])
    return {
        "Logistic regression": GridSearchCV(pipe(LogisticRegression(max_iter=2000)), {"model__C": [0.01, 0.1, 1, 10]},
                                            cv=FOLDS, scoring=SCORING, refit="f1"),
        "Decision tree": GridSearchCV(pipe(DecisionTreeClassifier(random_state=SEED)), {"model__max_depth": [2, 3, 5, 8]},
                                      cv=FOLDS, scoring=SCORING, refit="f1"),
        "Random forest": GridSearchCV(pipe(RandomForestClassifier(n_estimators=300, random_state=SEED)),
                                      {"model__max_depth": [3, 6, None]}, cv=FOLDS, scoring=SCORING, refit="f1"),
        "SVM (RBF kernel)": GridSearchCV(pipe(SVC(probability=True, random_state=SEED)), {"model__C": [0.1, 1, 10]},
                                         cv=FOLDS, scoring=SCORING, refit="f1"),
    }


SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "macro_f1": "f1_macro",
           "roc_auc": "roc_auc"}


def search_cv(search):
    i = search.best_index_
    return {"mean": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in SCORING},
            "std": {m: float(search.cv_results_[f"std_test_{m}"][i]) for m in SCORING},
            "setting": str(search.best_params_)}


def rule_score(g2):
    """A score for the rule: 0.5 or more exactly when G2 < 10, and higher for lower G2 (so ROC-AUC can be computed)."""
    return np.clip((19.5 - np.asarray(g2, dtype=float)) / 19.5, 0, 1)


def rule_cv(train):
    """The one-line rule 'AT RISK if G2 < 10', scored on the same folds (it learns nothing)."""
    folds = [all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c])) for _, c in FOLDS.split(train, train.at_risk)]
    return summarise(folds)


def mcnemar(y, a, b):
    """Exact McNemar test: on how many students is only A right, and only B right? p < 0.05 = real difference."""
    a_only, b_only = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"only_dnn_right": a_only, "only_other_right": b_only, "p_value": p}


def log_likelihood(X, y):
    model = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def likelihood_ratio(train, base, extra):
    """Does adding `extra` columns improve a logistic model that already has `base`? (likelihood-ratio test)"""
    X0 = pd.get_dummies(train[base], drop_first=True).astype(float)
    X1 = pd.get_dummies(train[base + extra], drop_first=True).astype(float)
    stat = 2 * (log_likelihood(X1, train.at_risk) - log_likelihood(X0, train.at_risk))
    dof = X1.shape[1] - X0.shape[1]
    return {"statistic": stat, "extra_parameters": dof, "p_value": float(chi2.sf(stat, dof))}


def main():
    start = time.time()
    train, test = split(load_data())
    report = json.load(open("results/results.json"))
    final = report["settings"] | {"hidden": tuple(report["settings"]["hidden"])}
    out = {"protocol": "5-fold stratified CV (seed 42) on the 519 training students; test set only in 'final_test'."}

    print("1. reproduce the chosen network, then 4 more random seeds (how much is just luck?)")
    out["seeds"] = {str(s): cv_dnn(train, final | {"seed": s}) for s in [42, 0, 1, 2, 3]}

    print("2. dropout"); out["dropout"] = {"0.4": out["seeds"]["42"]}
    out["dropout"] |= {str(d): cv_dnn(train, final | {"dropout": d}) for d in [0.0, 0.2, 0.6]}

    print("3. hidden layers"); out["hidden"] = {"16-8": out["seeds"]["42"]}
    out["hidden"] |= {"-".join(map(str, h)): cv_dnn(train, final | {"hidden": h}) for h in [(8,), (16,), (32, 16), (64, 32), (16, 8, 4)]}

    print("4. optimizers"); out["optimizer"] = {"adam": out["seeds"]["42"]}
    out["optimizer"] |= {o: cv_dnn(train, final | {"optimizer": o}) for o in ["sgd", "sgd_momentum", "rmsprop"]}

    print("5. activations"); out["activation"] = {"relu": out["seeds"]["42"]}
    out["activation"] |= {a: cv_dnn(train, final | {"activation": a}) for a in ["tanh", "sigmoid"]}

    print("6. number of inputs, with the final settings"); out["features"] = {"5": out["seeds"]["42"]}
    out["features"] |= {str(k): cv_dnn(train, final, k) for k in [10, 20, "all"]}

    print("7. without the grades G1 and G2")
    out["no_grades"] = {"DNN, top 5 non-grade inputs": cv_dnn(train, final, 5, NO_GRADES, CATEGORICAL),
                        "DNN, all non-grade inputs": cv_dnn(train, final, "all", NO_GRADES, CATEGORICAL)}
    for name, search in traditional("all", NO_GRADES, CATEGORICAL).items():
        if name in ("Logistic regression", "Random forest"):
            out["no_grades"][f"{name}, all non-grade inputs"] = search_cv(search.fit(train, train.at_risk))
    out["no_grades"]["Always 'pass'"] = summarise([all_scores(train.at_risk.iloc[c], np.zeros(len(c)))
                                                    for _, c in FOLDS.split(train, train.at_risk)])

    print("8. add one excluded input to the 5 (fixed columns, no selection step)")
    base_num, base_cat = ["G1", "G2", "failures"], ["school", "higher"]
    out["add_one"] = {"the 5 inputs": cv_fixed(train, final, base_num, base_cat)}
    for f in ["address", "absences", "studytime", "sex"]:
        num, cat = (base_num + [f], base_cat) if f in NUMERIC else (base_num, base_cat + [f])
        out["add_one"][f"+ {f}"] = cv_fixed(train, final, num, cat)

    print("9. address: does it add anything once grades are known? (likelihood-ratio tests on training students)")
    out["address_tests"] = {
        "raw at-risk rate": train.groupby("address").at_risk.mean().to_dict(),
        "G2 alone + address": likelihood_ratio(train, ["G2"], ["address"]),
        "the 5 inputs + address": likelihood_ratio(train, ["G1", "G2", "failures", "school", "higher"], ["address"]),
        "share of rural students at MS": float((train[train.address == "R"].school == "MS").mean()),
        "mean G2 rural / urban": train.groupby("address").G2.mean().to_dict()}

    print("10. cross-validation of every model (same folds)")
    out["models_cv"] = {"DNN (app settings)": out["seeds"]["42"], "Rule: AT RISK if G2 < 10": rule_cv(train)}
    searches = traditional(report["k"])
    for name, search in searches.items():
        out["models_cv"][name] = search_cv(search.fit(train, train.at_risk))
    out["models_cv"]["Always 'pass'"] = out["no_grades"]["Always 'pass'"]

    print("11. final test: every model once on the 130 test students")
    prep = joblib.load("models/preprocessor.joblib")
    app_net = keras.models.load_model("models/dnn.keras")
    y = test.at_risk.to_numpy()
    p_dnn = predict_at_risk(app_net, prep.transform(test[FEATURES]))
    dnn_pred = (p_dnn >= 0.5).astype(int)
    out["final_test"] = {"DNN (saved app model)": all_scores(y, p_dnn) | {"confusion": confusion_matrix(y, dnn_pred).tolist()}}
    p_rule = rule_score(test.G2)
    out["final_test"]["Rule: AT RISK if G2 < 10"] = all_scores(y, p_rule) | {"mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p_rule >= 0.5).astype(int))}
    for name, search in searches.items():
        p = search.predict_proba(test)[:, 1]
        out["final_test"][name] = all_scores(y, p) | {"confusion": confusion_matrix(y, (p >= 0.5).astype(int)).tolist(),
                                                      "mcnemar_vs_dnn": mcnemar(y, dnn_pred, (p >= 0.5).astype(int))}
    out["final_test"]["Always 'pass'"] = all_scores(y, np.zeros(len(y)))

    print("12. the same final network retrained with 10 different seeds (luck of the starting weights)")
    X_train, X_test = prep.transform(train), prep.transform(test)
    runs = []
    for s in range(10):
        net = build_model(X_train.shape[1], **(final | {"seed": s}))
        h = train_model(net, X_train, train.at_risk.to_numpy())
        runs.append(all_scores(y, predict_at_risk(net, X_test)) | {"seed": s, "epochs": len(h.history["loss"])})
    out["final_seeds"] = runs

    print("13. which of the 5 inputs does the app model rely on? (permutation importance on the test students)")
    rng, base_acc, base_auc, imp = np.random.default_rng(SEED), all_scores(y, p_dnn)["accuracy"], all_scores(y, p_dnn)["roc_auc"], {}
    for f in ["G2", "G1", "failures", "school", "higher"]:
        drops = []
        for _ in range(50):
            shuffled = test.copy(); shuffled[f] = rng.permutation(shuffled[f].to_numpy())
            p = predict_at_risk(app_net, prep.transform(shuffled[FEATURES]))
            s = all_scores(y, p); drops.append((base_acc - s["accuracy"], base_auc - s["roc_auc"]))
        imp[f] = {"accuracy_drop": float(np.mean([d[0] for d in drops])), "auc_drop": float(np.mean([d[1] for d in drops]))}
    out["permutation_importance"] = imp

    print("14. what if we added the Maths students to training?")
    out["combine_subjects"] = combine_subjects(train, test, final)

    out["minutes"] = (time.time() - start) / 60
    with open("results/experiments_extra.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    draw(out)
    print(f"done in {out['minutes']:.1f} min")


def combine_subjects(train, test, final):
    """Train on Portuguese training students + Maths students, test on the same Portuguese test students.
    Maths students who are the same person as a Portuguese TEST student are removed first (otherwise leakage)."""
    maths = load_data("data/student-mat.csv")
    in_test = maths.merge(test[ID_COLUMNS].drop_duplicates(), on=ID_COLUMNS, how="left", indicator=True)["_merge"] == "both"
    combined = pd.concat([train, maths[~in_test.to_numpy()]], ignore_index=True)
    y = test.at_risk.to_numpy()
    result = {"maths_students": len(maths), "maths_students_matching_a_portuguese_test_student": int(in_test.sum()),
              "training_students_after_combining": len(combined)}
    for name, data in [("Portuguese only", train), ("Portuguese + Maths", combined)]:
        prep = make_preprocessor(5).fit(data, data.at_risk)
        net = build_model(5, **final)
        train_model(net, prep.transform(data), data.at_risk.to_numpy())
        result[name] = all_scores(y, predict_at_risk(net, prep.transform(test))) | {
            "inputs_kept": list(prep.named_steps["select"].get_feature_names_out())}
    return result


def compare_subjects_models():
    """Same pipeline and settings on each subject file: does the DNN beat the one-line rule 'G2 < 10'?
    Each file gets its own stratified 80/20 split and 5-fold CV on its own training students."""
    final = {"hidden": (16, 8), "dropout": 0.4, "learning_rate": 0.01, "activation": "relu", "optimizer": "adam"}
    out = {}
    for name, path in [("Portuguese", "data/student-por.csv"), ("Maths", "data/student-mat.csv")]:
        df = load_data(path)
        train, test = split(df)
        y = test.at_risk.to_numpy()
        r = {"students": len(df), "train": len(train), "test": len(test), "test_at_risk": int(y.sum()),
             "at_risk_share": float(df.at_risk.mean()), "always_pass_test_accuracy": float((y == 0).mean())}
        r["dnn_cv_by_seed"] = {str(s): cv_dnn(train, final | {"seed": s})["mean"] for s in [42, 0, 1]}
        r["rule_cv"] = summarise([all_scores(train.at_risk.iloc[c], rule_score(train.G2.iloc[c]))
                                  for _, c in FOLDS.split(train, train.at_risk)])["mean"]
        lr = GridSearchCV(Pipeline([("prep", make_preprocessor(5)), ("model", LogisticRegression(max_iter=2000))]),
                          {"model__C": [0.01, 0.1, 1, 10]}, cv=FOLDS, scoring=SCORING, refit="f1").fit(train, train.at_risk)
        r["logistic_regression_cv"] = search_cv(lr)["mean"]
        prep = make_preprocessor(5).fit(train, train.at_risk)
        net = build_model(5, **final)
        train_model(net, prep.transform(train), train.at_risk.to_numpy())
        r["inputs_kept"] = list(prep.named_steps["select"].get_feature_names_out())
        r["test"] = {"DNN": all_scores(y, predict_at_risk(net, prep.transform(test))),
                     "Rule: G2 < 10": all_scores(y, rule_score(test.G2)),
                     "Logistic regression": all_scores(y, lr.predict_proba(test)[:, 1])}
        out[name] = r
    with open("results/subject_comparison.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out


def draw(out):
    # Panels of cross-validation F1 (mean ± std over folds) for each experiment; green = the app's choice
    panels = [("dropout", "Dropout rate", "0.4"), ("hidden", "Hidden layers", "16-8"), ("optimizer", "Optimizer", "adam"),
              ("activation", "Activation", "relu"), ("features", "Inputs kept", "5"), ("seeds", "Random seed (same settings)", "42")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (key, title, chosen) in zip(axes.flat, panels):
        names = list(out[key]); m = [out[key][n]["mean"]["f1"] for n in names]; s = [out[key][n]["std"]["f1"] for n in names]
        ax.bar(names, m, yerr=s, capsize=3, color=[GREEN if n == chosen else GREY for n in names])
        for x, v in enumerate(m):
            ax.text(x, 0.05, f"{v:.3f}", ha="center", fontsize=8, color="white")
        ax.set(ylim=(0, 1), title=title, ylabel="CV F1 (mean ± std)"); ax.tick_params(axis="x", rotation=30)
    fig.suptitle("NEW experiments: cross-validation F1 on the training students (error bar = spread over the 5 folds)")
    fig.tight_layout(); fig.savefig(f"{FIG}/extra_experiments.png", dpi=150); plt.close(fig)

    ng = out["no_grades"]; names = list(ng)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(names, [ng[n]["mean"]["f1"] for n in names], color=GREY)
    ax.axvline(out["seeds"]["42"]["mean"]["f1"], color=GREEN, ls="--", label="DNN with the grades (app)")
    ax.set(xlim=(0, 1), xlabel="CV F1", title="Without G1 and G2"); ax.legend(); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(f"{FIG}/extra_no_grades.png", dpi=150); plt.close(fig)

    imp = out["permutation_importance"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(list(imp), [imp[f]["accuracy_drop"] for f in imp], color=GREEN)
    ax.set(xlabel="drop in test accuracy when this input is shuffled", title="What the app model relies on"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(f"{FIG}/extra_importance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["subjects"]:  # python -m src.experiments subjects   (about 3 minutes)
        compare_subjects_models()
    else:
        main()
