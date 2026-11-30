"""All project figures, in one consistent style, drawn ONLY from saved results and the saved app model.

Run:  python -m src.figures        (about 1 minute; trains nothing new)
Reads results/*.json, data/*.csv and models/; writes results/figures/<topic>/*.png.
Every number drawn comes from those files; check_numbers() stops the run if a re-computed value
(e.g. a model's test accuracy) differs from the saved result.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import warnings

import joblib
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from sklearn.metrics import confusion_matrix, roc_curve

from src.data import FEATURES, NUMERIC, load_data, make_preprocessor, split
from src.model import build_model, predict_at_risk

OUT = "results/figures"
GREEN, ORANGE, GREY, DARK, LIGHT, BLUE = "#15803d", "#ea580c", "#a1a1aa", "#18181b", "#e4e4e7", "#2563eb"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#52525b", "axes.grid": True, "grid.color": LIGHT,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": DARK, "axes.labelcolor": DARK})


def load():
    """Everything the figures need: data, split, saved results, saved model and its test probabilities."""
    df = load_data()
    train, test = split(df)
    res = {name: json.load(open(f"results/{name}.json")) for name in
           ["results", "experiments_extra", "subject_comparison", "eda_summary", "training_history",
                            "checklist_experiments"]}
    try:
        with warnings.catch_warnings():  # other scikit-learn versions warn when unpickling; Keras then fails anyway
            warnings.simplefilter("ignore")
            prep, net = joblib.load("models/preprocessor.joblib"), keras.models.load_model("models/dnn.keras")
    except Exception:  # other Keras/scikit-learn versions (e.g. Kaggle) cannot open these files: rebuild the same model
        s, w = res["results"]["settings"], np.load("models/dnn_weights.npz")
        prep = make_preprocessor(res["results"]["k"]).fit(train, train.at_risk)  # deterministic: same as the saved one
        net = build_model(res["results"]["k"], hidden=tuple(s["hidden"]), dropout=s["dropout"],
                          learning_rate=s["learning_rate"], activation=s["activation"], optimizer=s["optimizer"])
        net.set_weights([w[f"w{i}"] for i in range(len(w.files))])
    p_dnn = predict_at_risk(net, prep.transform(test[FEATURES]))
    return {"df": df, "train": train, "test": test, "p_dnn": p_dnn, "prep": prep, "net": net, **res}


def check_numbers(d):
    """Stop if the saved app model no longer gives the saved test results (so no figure can show a stale number)."""
    y, pred = d["test"].at_risk.to_numpy(), (d["p_dnn"] >= 0.5).astype(int)
    saved = d["results"]["models"]["DNN (neural network)"]["test"]
    assert abs((pred == y).mean() - saved["accuracy"]) < 1e-9, "app model accuracy differs from results.json"
    assert confusion_matrix(y, pred).tolist() == d["results"]["confusion_matrix"], "confusion matrix differs"


def save(fig, topic, name):
    os.makedirs(f"{OUT}/{topic}", exist_ok=True)
    fig.savefig(f"{OUT}/{topic}/{name}.png")
    return fig


def bar_labels(ax, bars, fmt="{:.3f}", inside=False):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v - 0.06 if inside else v + 0.012, fmt.format(v), ha="center",
                va="top" if inside else "bottom", fontsize=8.5, color="white" if inside else DARK)


# ---------------------------------------------------------------------------------------------- 1. dataset
def dataset_comparison(d):
    s = d["eda_summary"]["subjects"]
    por, mat = s["Portuguese"], s["Maths"]
    panels = [("Students", [por["rows"], mat["rows"]], "{:.0f}"),
              ("Students who fail (G3 < 10)", [por["at_risk_share"] * 100, mat["at_risk_share"] * 100], "{:.1f}%"),
              ("Final grade of 0 (likely dropouts)", [por["G3_zero"], mat["G3_zero"]], "{:.0f}"),
              ("Students at school MS", [por["students_per_school"]["MS"], mat["students_per_school"]["MS"]], "{:.0f}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (title, vals, fmt) in zip(axes, panels):
        bars = ax.bar(["Portuguese", "Maths"], vals, color=[GREEN, GREY], width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.5); ax.set_ylim(0, max(vals) * 1.22); ax.grid(axis="x", visible=False)
    fig.suptitle("Portuguese vs Maths: the two files of the UCI Student Performance dataset", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return save(fig, "1_dataset", "dataset_comparison")


def rule_vs_model_by_subject(d):
    """Within each file: does our DNN beat the one-line rule 'G2 < 10'? (cross-validation accuracy)"""
    s = d["subject_comparison"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, subject in enumerate(["Portuguese", "Maths"]):
        dnn = [v["accuracy"] for v in s[subject]["dnn_cv_by_seed"].values()]
        rule, lr = s[subject]["rule_cv"]["accuracy"], s[subject]["logistic_regression_cv"]["accuracy"]
        y = 1 - i
        ax.plot([min(dnn), max(dnn)], [y + 0.12] * 2, color=GREEN, lw=6, solid_capstyle="round", alpha=0.85)
        ax.scatter(dnn, [y + 0.12] * 3, color="white", edgecolor=GREEN, zorder=3, s=30)
        ax.scatter([rule], [y - 0.12], marker="D", color=ORANGE, s=60, zorder=3)
        ax.scatter([lr], [y - 0.12], marker="o", color=GREY, s=55, zorder=3)
        ax.text(max(dnn) + 0.003, y + 0.12, f"DNN {min(dnn):.3f}–{max(dnn):.3f} (3 seeds)", va="center", fontsize=8.5, color=GREEN)
        ax.text(max(rule, lr) + 0.003, y - 0.12, f"rule {rule:.3f} · logistic reg. {lr:.3f}", va="center", fontsize=8.5)
    ax.set(yticks=[1, 0], yticklabels=["Portuguese", "Maths"], xlim=(0.87, 0.97), ylim=(-0.5, 1.5),
           xlabel="5-fold cross-validation accuracy (training students)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Same model, each file: rule 'G2 < 10' (◆) wins on Maths, DNN wins on Portuguese", fontsize=11)
    fig.tight_layout()
    return save(fig, "1_dataset", "rule_vs_model_by_subject")


# ---------------------------------------------------------------------------------------------- 2. EDA
def target_distribution(d):
    df = d["df"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.4, 1]})
    counts = df.G3.value_counts().sort_index()
    a.bar(counts.index, counts.values, color=[ORANGE if g < 10 else GREEN for g in counts.index], width=0.8)
    a.axvline(9.5, color=DARK, ls="--", lw=1); a.text(9.3, counts.max() * 0.95, "pass mark (10)", ha="right", fontsize=8.5)
    a.annotate(f"{(df.G3 == 0).sum()} students with G3 = 0\n(all with 0 absences)", xy=(0, (df.G3 == 0).sum()),
               xytext=(1.5, counts.max() * 0.55), arrowprops={"arrowstyle": "->", "color": DARK}, fontsize=8.5)
    a.set(xlabel="final grade G3 (0–20)", ylabel="students", title="Final grades: orange = AT RISK (G3 < 10)")
    n_risk = int(df.at_risk.sum())
    bars = b.bar(["PASS", "AT RISK"], [len(df) - n_risk, n_risk], color=[GREEN, ORANGE], width=0.6)
    for bar, v in zip(bars, [len(df) - n_risk, n_risk]):
        b.text(bar.get_x() + bar.get_width() / 2, v, f"{v}\n({v / len(df):.1%})", ha="center", va="bottom", fontsize=9.5)
    b.set(ylim=(0, (len(df) - n_risk) * 1.25), title="Class balance (649 students)"); b.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "2_eda", "target_distribution")


def g2_vs_g3(d):
    df = d["df"]
    rng = np.random.default_rng(0)
    jitter = lambda s: s + rng.uniform(-0.25, 0.25, len(s))
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for label, colour, mask in [("PASS", GREEN, df.at_risk == 0), ("AT RISK", ORANGE, df.at_risk == 1)]:
        ax.scatter(jitter(df.G2[mask]), jitter(df.G3[mask]), s=12, alpha=0.55, color=colour, label=label, lw=0)
    ax.axvline(9.5, color=DARK, ls="--", lw=0.8); ax.axhline(9.5, color=DARK, ls="--", lw=0.8)
    ax.set(xlabel="G2 (2nd-period grade)", ylabel="G3 (final grade)",
           title=f"G2 almost decides G3 (correlation {df.G2.corr(df.G3):.2f})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save(fig, "2_eda", "g2_vs_g3")


def correlation_heatmap(d):
    train = d["train"]
    corr = train[NUMERIC + ["G3"]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(np.where(mask, np.nan, corr), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90); ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(i):
            v = corr.iloc[i, j]
            if abs(v) >= 0.3:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else DARK)
    ax.grid(False); fig.colorbar(im, shrink=0.75, label="correlation")
    ax.set_title("Correlations between number columns (training students; |r| ≥ 0.3 labelled)")
    fig.tight_layout()
    return save(fig, "2_eda", "correlation_heatmap")


def risk_by_category(d):
    df = d["df"]
    rows = [("school", {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}), ("higher", {"yes": "wants higher ed.", "no": "no higher ed."}),
            ("failures", {0: "0 past failures", 1: "1 past failure", 2: "2", 3: "3"}), ("address", {"U": "urban", "R": "rural"}),
            ("internet", {"yes": "internet at home", "no": "no internet"}), ("sex", {"F": "female", "M": "male"})]
    labels, rates, groups = [], [], []
    for col, names in rows:
        for v, rate in df.groupby(col).at_risk.mean().items():
            labels.append(f"{col}: {names.get(v, v)}"); rates.append(rate); groups.append(col)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    used = {"school", "higher", "failures"}
    ax.barh(labels[::-1], np.array(rates[::-1]) * 100, color=[GREEN if g in used else GREY for g in groups[::-1]])
    ax.axvline(df.at_risk.mean() * 100, color=ORANGE, ls="--", lw=1, label=f"overall {df.at_risk.mean():.1%}")
    for y, r in enumerate(rates[::-1]):
        ax.text(r * 100 + 0.8, y, f"{r:.0%}", va="center", fontsize=8.5)
    ax.set(xlabel="% of students who fail", title="Fail rate by group (green = inputs the model uses)")
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "2_eda", "risk_by_category")


def outliers(d):
    """Absences: long right tail (possible outliers). Checked, but these are real students, so nothing was removed."""
    df = d["df"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    a.hist(df.absences, bins=range(0, df.absences.max() + 2), color=GREY, edgecolor="white")
    q1, q3 = df.absences.quantile([0.25, 0.75]); fence = q3 + 1.5 * (q3 - q1)
    n_out = int((df.absences > fence).sum())
    a.axvline(fence, color=ORANGE, ls="--", lw=1, label=f"box-plot fence ({fence:.0f}): {n_out} students above")
    a.set(xlabel="absences", ylabel="students", title=f"Absences: long right tail (skew {df.absences.skew():.1f})"); a.legend()
    rates = df.groupby(df.absences > fence).at_risk.mean() * 100
    bars = b.bar([f"absences ≤ {fence:.0f}", f"absences > {fence:.0f}"], rates.values, color=[GREEN, ORANGE], width=0.6)
    for bar, v in zip(bars, rates.values):
        b.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.0f}%", ha="center", fontsize=9)
    b.set(ylabel="% who fail", title="High-absence students fail more: real signal, kept"); b.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "2_eda", "outliers_absences")


# ---------------------------------------------------------------------------------------------- 3. features
def feature_scores(d):
    info = d["results"]["info_scores"]
    kept = d["results"]["kept_columns"]
    top = sorted(info.items(), key=lambda kv: kv[1])[-15:]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh([c for c, _ in top], [v for _, v in top], color=[GREEN if c in kept else GREY for c, _ in top])
    ax.set(xlabel="information score (mutual information with pass / at risk)",
           title="Top 15 of 45 columns by information score (green = the 5 kept)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "3_features", "feature_scores")


def feature_count(d):
    orig = d["results"]["experiments"]["features"]
    new = d["experiments_extra"]["features"]
    ks = ["5", "10", "20", "all"]
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b1 = ax.bar(x - 0.2, [orig[k]["f1"] for k in ks], 0.38, color=GREY, label="starting settings (original search)")
    b2 = ax.bar(x + 0.2, [new[k]["mean"]["f1"] for k in ks], 0.38, color=GREEN, label="final settings (re-check)")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set(xticks=x, xticklabels=["5", "10", "20", "all 45"], ylim=(0, 1), xlabel="input columns kept",
           ylabel="cross-validation F1", title="More inputs do not help: 5 columns are best")
    ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "3_features", "feature_count")


def without_grades(d):
    ng = d["experiments_extra"]["no_grades"]
    rows = [("DNN with the 5 inputs (app)", d["experiments_extra"]["seeds"]["42"]["mean"]["f1"], GREEN)] + \
           [(n, r["mean"]["f1"], GREY) for n, r in ng.items() if n != "Always 'pass'"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1])
    for b in bars:
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.5)
    ax.set(xlim=(0, 1), xlabel="cross-validation F1 (finding at-risk students)",
           title="Without G1 and G2 no model can find the at-risk students")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "3_features", "without_grades")


def address_check(d):
    t = d["eda_summary"]["address_same_G2"]
    order = ["(-1, 8]", "(8, 9]", "(9, 10]", "(10, 20]"]
    labels = ["G2 ≤ 8", "G2 = 9", "G2 = 10", "G2 ≥ 11"]
    raw = d["experiments_extra"]["address_tests"]["raw at-risk rate"]
    x = np.arange(len(order) + 1)
    rural = [raw["R"]] + [t["R"][k] for k in order]
    urban = [raw["U"]] + [t["U"][k] for k in order]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    b1 = ax.bar(x - 0.2, np.array(rural) * 100, 0.38, color=ORANGE, label="rural")
    b2 = ax.bar(x + 0.2, np.array(urban) * 100, 0.38, color=BLUE, label="urban")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}%", ha="center", fontsize=8)
    ax.axvline(0.5, color=DARK, lw=0.8, ls=":")
    p = d["experiments_extra"]["address_tests"]["G2 alone + address"]["p_value"]
    ax.set(xticks=x, xticklabels=["all students\n(raw)"] + labels, ylabel="% who fail", ylim=(0, 105),
           title=f"Address: big raw gap, but no gap among students with the same G2 (test p = {p:.2f})")
    ax.legend(); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "3_features", "address_check")


def permutation_importance(d):
    imp = d["experiments_extra"]["permutation_importance"]
    names = list(imp)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, key, title in [(axes[0], "accuracy_drop", "drop in test accuracy"), (axes[1], "auc_drop", "drop in test ROC-AUC")]:
        vals = [imp[n][key] for n in names]
        ax.barh(names[::-1], vals[::-1], color=[GREEN if v > 0.02 else GREY for v in vals[::-1]])
        for y, v in enumerate(vals[::-1]):
            ax.text(max(v, 0) + 0.003, y, f"{v:.3f}", va="center", fontsize=8.5)
        ax.set(xlabel=title); ax.grid(axis="y", visible=False)
    fig.suptitle("What the app model relies on: shuffle one input on the test students (50 times)", x=0.01,
                 ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    return save(fig, "3_features", "permutation_importance")


# ---------------------------------------------------------------------------------------------- 4. model
def architecture(d):
    layers = [("Input\n5 columns", 5, ["school_MS", "higher_yes", "failures", "G1", "G2"]),
              ("Hidden 1\n16 neurons, ReLU\ndropout 0.4", 16, None),
              ("Hidden 2\n8 neurons, ReLU\ndropout 0.4", 8, None), ("Output\n1 neuron\nsigmoid", 1, ["P(at risk)"])]
    params = ["", "5×16 + 16 = 96", "16×8 + 8 = 136", "8×1 + 1 = 9"]
    fig, ax = plt.subplots(figsize=(12, 6))
    xs = [0, 3.6, 7.2, 10.8]
    pos = []
    for x, (name, n, labels) in zip(xs, layers):
        ys = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * (0.55 if n > 8 else 0.9)
        pos.append([(x, y) for y in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for p1 in a:
            for p2 in b:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=LIGHT, lw=0.5, zorder=1)
    colours = [BLUE, GREEN, GREEN, ORANGE]
    for (name, n, labels), layer_pos, colour, x, prm in zip(layers, pos, colours, xs, params):
        for i, (px, py) in enumerate(layer_pos):
            ax.add_patch(Circle((px, py), 0.2, color=colour, zorder=3))
            if labels:
                ax.text(px - 0.35 if x == 0 else px + 0.35, py, labels[i], ha="right" if x == 0 else "left", va="center", fontsize=9)
        ax.text(x, 4.9, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold", linespacing=1.3)
        if prm:
            ax.text(x - 1.8, -5.0, prm, ha="center", fontsize=9, color="#52525b")
    ax.text(5.4, -5.9, "Total trainable parameters: 96 + 136 + 9 = 241", ha="center", fontsize=10.5, fontweight="bold")
    ax.set(xlim=(-2.4, 13.2), ylim=(-6.4, 7.2)); ax.axis("off"); ax.set_aspect("equal")
    ax.set_title("The network: 5 → 16 → 8 → 1 (Keras Sequential)")
    fig.tight_layout()
    return save(fig, "4_model", "architecture")


def learning_curve(d):
    h = d["training_history"]
    best = int(np.argmin(h["val_loss"])) + 1
    epochs = np.arange(1, len(h["loss"]) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
    a.plot(epochs, h["loss"], color=GREY, label="training loss (dropout on)")
    a.plot(epochs, h["val_loss"], color=GREEN, lw=2, label="validation loss")
    b.plot(epochs, h["accuracy"], color=GREY, label="training accuracy")
    b.plot(epochs, h["val_accuracy"], color=GREEN, lw=2, label="validation accuracy")
    for ax in (a, b):
        ax.axvline(best, color=DARK, ls="--", lw=1)
        ax.text(best - 0.8, 0.5, f"best epoch {best}\n(weights kept)", transform=ax.get_xaxis_transform(),
                ha="right", va="center", fontsize=8.5)
        ax.set(xlabel="epoch"); ax.legend(loc="upper right" if ax is a else "lower right")
    a.set(ylabel="binary cross-entropy", title=f"Loss: trained {len(epochs)} epochs, early stopping kept epoch {best}")
    b.set(ylabel="accuracy", title="Accuracy during training")
    fig.tight_layout()
    return save(fig, "4_model", "learning_curve")


# ---------------------------------------------------------------------------------------------- 5. experiments
def grid_search(d):
    g = d["results"]["experiments"]["grid"]
    items = sorted(g.items(), key=lambda kv: kv[1]["f1"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    best = max(g, key=lambda k: g[k]["f1"])
    bars = ax.barh([k for k, _ in items], [v["f1"] for _, v in items], color=[GREEN if k == best else GREY for k, _ in items])
    for b in bars:
        ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.5)
    ax.set(xlim=(0.6, 0.8), xlabel="cross-validation F1", title="Grid search: 2 layer sizes × 2 dropouts × 2 learning rates")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "5_experiments", "grid_search")


def design_checks(d):
    e = d["experiments_extra"]
    seeds = [r["mean"]["f1"] for r in e["seeds"].values()]
    lo, hi = min(seeds), max(seeds)
    panels = [("activation", "Activation", "relu", {"relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid", "leaky_relu": "Leaky ReLU"}),
              ("optimizer", "Optimizer", "adam", {"adam": "Adam", "sgd": "SGD", "sgd_momentum": "SGD+mom.", "rmsprop": "RMSprop"}),
              ("dropout", "Dropout rate", "0.4", {}),
              ("hidden", "Hidden layers", "16-8", {})]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (key, title, chosen, names) in zip(axes, panels):
        keys = sorted(e[key], key=lambda k: float(k) if key == "dropout" else 0) if key == "dropout" else list(e[key])
        vals = [e[key][k]["mean"]["f1"] for k in keys]
        if key == "activation":  # Leaky ReLU, added later (results/checklist_experiments.json, seed 42 like the rest)
            keys, vals = keys + ["leaky_relu"], vals + [d["checklist_experiments"]["leaky_relu"]["42"]["mean"]["f1"]]
        ax.axhspan(lo, hi, color=LIGHT, alpha=0.9, zorder=0, label="seed-to-seed range")
        bars = ax.bar([names.get(k, k) for k in keys], vals, color=[GREEN if k == chosen else GREY for k in keys], width=0.65)
        bar_labels(ax, bars)
        ax.set(title=title, ylim=(0.5, 0.85)); ax.tick_params(axis="x", rotation=20); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("cross-validation F1")
    fig.suptitle("Each choice re-tested (green = the app's). The grey band = what changing only the random seed does.",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    return save(fig, "5_experiments", "design_checks")


def seed_variation(d):
    e = d["experiments_extra"]
    cv = {k: v["mean"]["f1"] for k, v in e["seeds"].items()}
    test = [(r["seed"], r["accuracy"]) for r in e["final_seeds"]]
    app = d["results"]["models"]["DNN (neural network)"]["test"]["accuracy"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.4))
    bars = a.bar([f"seed {k}" for k in cv], list(cv.values()), color=[GREEN if k == "42" else GREY for k in cv], width=0.6)
    bar_labels(a, bars)
    a.axhline(np.mean(list(cv.values())), color=DARK, ls="--", lw=1, label=f"average {np.mean(list(cv.values())):.3f}")
    a.set(ylim=(0.5, 0.85), ylabel="cross-validation F1", title="Same settings, different seed (CV)"); a.legend(); a.grid(axis="x", visible=False)
    b.scatter([s for s, _ in test], [v for _, v in test], color=GREY, s=45, zorder=3, label="retrained, seeds 0–9")
    b.axhline(app, color=GREEN, lw=2, label=f"app model (seed 42): {app:.3f}")
    b.axhline(np.mean([v for _, v in test]), color=DARK, ls="--", lw=1, label=f"average {np.mean([v for _, v in test]):.3f}")
    b.set(ylim=(0.88, 0.95), xlabel="seed", ylabel="test accuracy", xticks=range(10),
          title="Final model retrained with 10 seeds (test set)"); b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return save(fig, "5_experiments", "seed_variation")


# ---------------------------------------------------------------------------------------------- 6. evaluation
def confusion(d):
    (tn, fp), (fn, tp) = d["results"]["confusion_matrix"]
    m = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow([[0.9, 0.35], [0.35, 0.9]], cmap="Greens", vmin=0, vmax=1)
    text = [[f"{tn}\ncorrect PASS", f"{fp}\nfalse alarms"], [f"{fn}\nmissed", f"{tp}\ncaught AT RISK"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, text[i][j], ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if i == j else DARK)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["PASS", "AT RISK"], yticklabels=["PASS (110)", "AT RISK (20)"],
           xlabel="predicted", ylabel="actual"); ax.grid(False)
    ax.set_title(f"App model on 130 test students: {tn + tp} correct ({(tn + tp) / m.sum():.1%})")
    fig.tight_layout()
    return save(fig, "6_evaluation", "confusion_matrix")


def metrics(d):
    t = d["experiments_extra"]["final_test"]["DNN (saved app model)"]
    names = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = ax.bar(labels, [t[n] for n in names], color=GREEN, width=0.6)
    bar_labels(ax, bars)
    base = d["experiments_extra"]["final_test"]["Always 'pass'"]["accuracy"]
    ax.axhline(base, color=ORANGE, ls="--", lw=1, label=f"always 'pass' accuracy {base:.3f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set(ylim=(0, 1.08), title="App model on the 130 test students"); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "6_evaluation", "metrics")


def probability_distribution(d):
    y, p = d["test"].at_risk.to_numpy(), d["p_dnn"]
    wrong = (p >= 0.5) != (y == 1)
    near = int((wrong & (p > 0.35) & (p < 0.7)).sum())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(0.35, 0.65, color=LIGHT, zorder=0, label="'uncertain' band in the app (0.35–0.65)")
    counts, _, _ = ax.hist([p[y == 0], p[y == 1]], bins=np.linspace(0, 1, 21), stacked=True, color=[GREEN, ORANGE],
                           label=[f"actually PASS ({(y == 0).sum()})", f"actually AT RISK ({(y == 1).sum()})"], edgecolor="white")
    top = 25
    ax.set_ylim(0, top)
    n_pass, n_risk = int(counts[0][0]), int(counts[-1][0] - counts[0][0])
    ax.text(0.06, top * 0.93, f"← {n_pass + n_risk} students in this bar: {n_pass} pass,\n   {n_risk} at risk (axis cut at {top})",
            fontsize=8.5, va="top")
    ax.axvline(0.5, color=DARK, ls="--", lw=1)
    ax.set(xlabel="predicted chance of failing (app model)", ylabel="test students",
           title=f"{near} of {int(wrong.sum())} mistakes lie close to the 0.5 threshold; 2 misses were confident")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save(fig, "6_evaluation", "probability_distribution")


PROBS = "results/test_probabilities.csv"


def test_probabilities(d):
    """Each traditional model's chance of failing for the 130 test students. Made once on the original laptop by
    refitting the models exactly as in src/experiments.py, checked against the saved accuracy and ROC-AUC, and saved,
    so other scikit-learn versions (e.g. Kaggle) draw the same curves without refitting."""
    if os.path.exists(PROBS):
        return pd.read_csv(PROBS, index_col=0)
    from src.experiments import traditional
    from sklearn.metrics import accuracy_score, roc_auc_score
    train, test, saved = d["train"], d["test"], d["experiments_extra"]["final_test"]
    y, probs = test.at_risk.to_numpy(), {}
    for name, search in traditional(d["results"]["k"]).items():
        with warnings.catch_warnings():  # scikit-learn 1.9 FutureWarning about SVC(probability=True); result unchanged
            warnings.simplefilter("ignore", FutureWarning)
            p = search.fit(train, train.at_risk).predict_proba(test)[:, 1]
        assert abs(accuracy_score(y, p >= 0.5) - saved[name]["accuracy"]) < 1e-9, f"{name} differs from saved result"
        assert abs(roc_auc_score(y, p) - saved[name]["roc_auc"]) < 1e-9, f"{name} ROC-AUC differs from saved result"
        probs[name] = p
    out = pd.DataFrame(probs, index=test.index)
    out.to_csv(PROBS)
    return out


def roc_curves(d):
    """ROC of the app model, the G2 rule and the traditional models on the test students."""
    from src.experiments import rule_score
    from sklearn.metrics import roc_auc_score
    test = d["test"]
    y = test.at_risk.to_numpy()
    probs = test_probabilities(d).loc[test.index]
    curves = {"DNN (app model)": d["p_dnn"], "Rule: G2 < 10": rule_score(test.G2), **{n: probs[n].to_numpy() for n in probs}}
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    colours = {"DNN (app model)": GREEN, "Rule: G2 < 10": ORANGE}
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2.4 if name.startswith("DNN") else 1.2, color=colours.get(name),
                label=f"{name} (AUC {roc_auc_score(y, p):.3f})", alpha=1 if name in colours else 0.8)
    ax.plot([0, 1], [0, 1], color=GREY, ls=":", lw=1)
    ax.set(xlabel="false-positive rate (passing students flagged)", ylabel="true-positive rate (at-risk students caught)",
           title="ROC curves on the 130 test students", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return save(fig, "6_evaluation", "roc_curves")


def model_comparison(d):
    cv, test = d["experiments_extra"]["models_cv"], d["experiments_extra"]["final_test"]
    order = ["DNN (app settings)", "SVM (RBF kernel)", "Decision tree", "Logistic regression", "Random forest",
             "Rule: AT RISK if G2 < 10", "Always 'pass'"]
    test_name = {"DNN (app settings)": "DNN (saved app model)", "Rule: AT RISK if G2 < 10": "Rule: AT RISK if G2 < 10"}
    seeds = [r["mean"]["f1"] for r in d["experiments_extra"]["seeds"].values()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for i, n in enumerate(order[::-1]):
        m, s = cv[n]["mean"]["f1"], cv[n]["std"]["f1"]
        colour = GREEN if n.startswith("DNN") else GREY
        a.errorbar(m, i, xerr=s, fmt="o", color=colour, ecolor=colour, capsize=3, ms=7)
        a.text(m + s + 0.015, i, f"{m:.3f}", va="center", fontsize=8.5)
        t = test[test_name.get(n, n)]
        b.scatter(t["accuracy"], i, marker="o", color=colour, s=50, zorder=3)
        b.scatter(t["f1"], i, marker="s", color=colour, s=40, zorder=3, alpha=0.6)
        b.text(max(t["accuracy"], t["f1"]) + 0.04, i, f"acc {t['accuracy']:.3f} · F1 {t['f1']:.3f}", va="center", fontsize=8.5)
    a.axvspan(min(seeds), max(seeds), color=LIGHT, zorder=0, label="DNN seed range")
    a.set(yticks=range(len(order)), yticklabels=[o.replace("DNN (app settings)", "DNN (app)") for o in order[::-1]],
          xlim=(-0.02, 1.08), xlabel="cross-validation F1 (mean ± spread over 5 folds)", title="Cross-validation")
    a.legend(loc="lower right"); b.set(xlim=(-0.02, 1.4), xlabel="test score (● accuracy, ■ F1)", title="130 test students")
    fig.suptitle("DNN vs traditional ML: statistically tied (McNemar p ≥ 0.34 on test)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return save(fig, "6_evaluation", "model_comparison")


def leaky_and_class_weights(d):
    """ReLU vs Leaky ReLU vs ReLU + class weights, each with the same 5 seeds (cross-validation)."""
    e, c = d["experiments_extra"], d["checklist_experiments"]
    runs = {"ReLU\n(app)": e["seeds"], "Leaky ReLU": c["leaky_relu"], "ReLU +\nclass weights": c["class_weights"]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
    for i, (name, block) in enumerate(runs.items()):
        f1 = [r["mean"]["f1"] for r in block.values()]
        colour = GREEN if i == 0 else GREY
        a.scatter(i + np.linspace(-0.12, 0.12, len(f1)), f1, color=colour, s=40, zorder=3, alpha=0.8)
        a.hlines(np.mean(f1), i - 0.25, i + 0.25, color=DARK, lw=2)
        a.text(i + 0.3, np.mean(f1), f"mean {np.mean(f1):.3f}", va="center", fontsize=8.5)
        for j, m in enumerate(["precision", "recall"]):
            v = np.mean([r["mean"][m] for r in block.values()])
            b.bar(i + (j - 0.5) * 0.36, v, 0.34, color=["#52525b", ORANGE][j], label=m if i == 0 else None)
            b.text(i + (j - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5)
    a.set(xticks=range(3), xticklabels=list(runs), ylabel="cross-validation F1 (each dot = one seed)", ylim=(0.68, 0.79),
          xlim=(-0.5, 2.9), title="Same 5 seeds each: all three are a tie")
    b.set(xticks=range(3), xticklabels=list(runs), ylabel="mean over the 5 seeds", ylim=(0, 1.12),
          title="Class weights did not raise recall here")
    b.legend(loc="upper center", ncol=2); a.grid(axis="x", visible=False); b.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "5_experiments", "leaky_relu_and_class_weights")


def regression(d):
    """The regression version: predict the final grade G3 itself."""
    c = d["checklist_experiments"]
    t = c["regression_test_predictions"]
    g3, pred = np.array(t["G3"]), np.array(t["DNN regression"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    a.scatter(g3 + np.random.default_rng(0).uniform(-0.2, 0.2, len(g3)), pred, s=16, alpha=0.6,
              color=[ORANGE if v < 10 else GREEN for v in g3], lw=0)
    a.plot([0, 20], [0, 20], color=GREY, ls=":", lw=1)
    a.axvline(9.5, color=DARK, ls="--", lw=0.8); a.axhline(10, color=DARK, ls="--", lw=0.8)
    r = c["regression_test"]["DNN regression"]
    a.set(xlabel="actual final grade G3", ylabel="predicted G3 (DNN regression)", xlim=(-1, 20), ylim=(-1, 20),
          title=f"Test students: MAE {r['mae']:.2f} marks, R² {r['r2']:.2f}")
    cv = c["regression_cv"]
    dnn = [v["mean"] for k, v in cv.items() if k.startswith("DNN")]
    rows = [("Always the average", cv["Always the average grade"]["mean"]), ("Rule: G3 = G2", cv["Rule: G3 = G2"]["mean"]),
            ("Linear regression", cv["Linear regression"]["mean"]), ("DNN regression\n(mean of 5 seeds)",
            {m: np.mean([x[m] for x in dnn]) for m in ["mae", "r2"]})]
    x = np.arange(len(rows))
    bars = b.bar(x, [m["mae"] for _, m in rows], 0.6, color=[GREY, GREY, GREY, GREEN])
    for bar, (_, m) in zip(bars, rows):
        b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04, f"MAE {m['mae']:.2f}\nR² {round(m['r2'], 2) + 0.0:.2f}",
               ha="center", fontsize=8.5)
    b.set(xticks=x, xticklabels=[n for n, _ in rows], ylabel="cross-validation MAE (marks, lower = better)",
          ylim=(0, 2.9), title="Linear regression beats the DNN at predicting the exact mark")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "6_evaluation", "regression")


ALL = [dataset_comparison, rule_vs_model_by_subject, target_distribution, g2_vs_g3, correlation_heatmap, risk_by_category, outliers,
       feature_scores, feature_count, without_grades, address_check, permutation_importance, architecture, learning_curve,
       grid_search, design_checks, leaky_and_class_weights, seed_variation, confusion, metrics, probability_distribution, roc_curves, model_comparison, regression]


def main():
    plt.switch_backend("Agg")
    d = load()
    check_numbers(d)
    for f in ALL:
        plt.close(f(d))
        print("drew", f.__name__)


if __name__ == "__main__":
    main()
