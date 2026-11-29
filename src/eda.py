"""Exploratory data analysis (EDA): checks the data and saves 5 graphs to results/figures/.

Run:  python -m src.eda
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import json

import numpy as np
import pandas as pd

from src.data import CATEGORICAL, NUMERIC, load_data, split

FIG = "results/figures"


def audit(df):
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("At-risk (G3 < 10) share:", f"{df.at_risk.mean():.1%}", "-> majority-class accuracy would be", f"{1 - df.at_risk.mean():.1%}")
    zero = df[df.G3 == 0]
    print(f"G3 == 0: {len(zero)} students; with zero absences: {(zero.absences == 0).sum()} "
          f"(vs {(df.absences == 0).mean():.1%} of all students) -> likely dropped out / missed the final exam")
    print("Correlation with G3:", df[["G1", "G2"]].corrwith(df.G3).round(3).to_dict())
    print("'Pass if G2 >= 10' rule accuracy:", f"{((df.G2 < 10) == df.at_risk).mean():.1%}")
    print("Absences skew:", round(df.absences.skew(), 2), "max:", df.absences.max())


def figures(df):
    # 1. Target: G3 distribution with pass threshold
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(*zip(*df.G3.value_counts().sort_index().items()), color=["#eb6834" if g < 10 else "#2a78d6" for g in sorted(df.G3.unique())])
    ax.axvline(9.5, color="grey", ls="--")
    ax.set(xlabel="Final grade G3 (0-20)", ylabel="Students", title="G3 distribution (orange = at risk, G3 < 10)")
    fig.tight_layout(); fig.savefig(f"{FIG}/g3_distribution.png", dpi=150); plt.close(fig)

    # 2. G2 vs G3: the 2nd period grade almost decides the final grade
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df.G2, df.G3, alpha=0.3, s=15, color="#2a78d6")
    zero = df[df.G3 == 0]
    ax.scatter(zero.G2, zero.G3, s=25, color="#eb6834", label="G3 = 0 (likely dropout)")
    ax.set(xlabel="G2 (second period)", ylabel="G3 (final)", title=f"G2 vs G3, r = {df.G2.corr(df.G3):.2f}")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/g2_vs_g3.png", dpi=150); plt.close(fig)

    # 3. Spearman correlation of every numeric feature with G3 (rank-based, fine for ordinal scales)
    corr = df[NUMERIC].corrwith(df.G3, method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(corr.index, corr.values, color=["#eb6834" if v < 0 else "#2a78d6" for v in corr.values])
    ax.set(xlabel="Spearman correlation with G3", title="Numeric features vs final grade")
    fig.tight_layout(); fig.savefig(f"{FIG}/correlations.png", dpi=150); plt.close(fig)

    # 4. At-risk rate for each categorical feature (largest gaps first)
    gaps = {c: df.groupby(c).at_risk.mean() for c in CATEGORICAL}
    order = sorted(gaps, key=lambda c: gaps[c].max() - gaps[c].min(), reverse=True)[:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
    for ax, c in zip(axes.flat, order):
        ax.bar(gaps[c].index.astype(str), gaps[c].values * 100, color="#2a78d6")
        ax.set_title(c); ax.tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylabel("% at risk"); axes[1, 0].set_ylabel("% at risk")
    fig.suptitle("At-risk rate by category (8 largest gaps)"); fig.tight_layout()
    fig.savefig(f"{FIG}/risk_by_category.png", dpi=150); plt.close(fig)

    # 5. Absences: heavy right tail, but real students, so kept
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(df.absences, bins=32, color="#2a78d6")
    ax.set(xlabel="Absences", ylabel="Students", title=f"Absences (skew {df.absences.skew():.1f})")
    fig.tight_layout(); fig.savefig(f"{FIG}/absences.png", dpi=150); plt.close(fig)


# The 13 columns the dataset authors' R script uses to match students who appear in both subject files.
ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
              "nursery", "internet"]


def compare_subjects(por, mat):
    """Portuguese vs Maths: sizes, failure rates, zero grades, overlap. Saves a figure and returns the numbers."""
    summary = {}
    for name, d in [("Portuguese", por), ("Maths", mat)]:
        summary[name] = {"rows": len(d), "columns": d.shape[1] - 1, "at_risk": int(d.at_risk.sum()),
                         "at_risk_share": float(d.at_risk.mean()), "G3_zero": int((d.G3 == 0).sum()),
                         "G3_zero_with_zero_absences": int(((d.G3 == 0) & (d.absences == 0)).sum()),
                         "missing_values": int(d.isna().sum().sum()), "duplicate_rows": int(d.duplicated().sum()),
                         "G2_rule_accuracy": float(((d.G2 < 10) == d.at_risk).mean()),
                         "students_per_school": d.school.value_counts().to_dict(), "G3_mean": float(d.G3.mean())}
    both = por.merge(mat, on=ID_COLUMNS, suffixes=("_por", "_mat"))
    summary["overlap"] = {"students_in_both_files": len(both),
                          "correlation_of_their_two_final_grades": float(both.G3_por.corr(both.G3_mat)),
                          "fail_both": int(((both.G3_por < 10) & (both.G3_mat < 10)).sum()),
                          "fail_maths_only": int(((both.G3_por >= 10) & (both.G3_mat < 10)).sum()),
                          "fail_portuguese_only": int(((both.G3_por < 10) & (both.G3_mat >= 10)).sum())}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (name, d, colour) in zip(axes, [("Portuguese", por, "#16a34a"), ("Maths", mat, "#a1a1aa")]):
        counts = d.G3.value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=["#ea580c" if g < 10 else colour for g in counts.index])
        ax.axvline(9.5, color="black", ls="--", lw=1)
        ax.set(title=f"{name}: {len(d)} students, {d.at_risk.mean():.0%} fail, {(d.G3 == 0).sum()} with G3 = 0",
               xlabel="final grade G3 (orange = at risk)", ylabel="students")
    fig.tight_layout(); fig.savefig(f"{FIG}/eda_subjects.png", dpi=150); plt.close(fig)
    return summary


def relationships(train):
    """Correlations between the number columns, and the variance inflation factor (VIF) for multicollinearity."""
    corr = train[NUMERIC + ["G3"]].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90); ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if abs(corr.iloc[i, j]) >= 0.4 and i != j:
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, shrink=0.7); ax.set_title("Correlation between number columns (training students)")
    fig.tight_layout(); fig.savefig(f"{FIG}/eda_correlations_heatmap.png", dpi=150); plt.close(fig)
    vif = np.diag(np.linalg.inv(train[NUMERIC].corr().to_numpy()))  # VIF = 1 / (1 - R^2) for each column
    return {"vif": dict(zip(NUMERIC, vif.tolist())),
            "strong_pairs": [[a, b, float(corr.loc[a, b])] for i, a in enumerate(NUMERIC) for b in NUMERIC[i + 1:]
                             if abs(corr.loc[a, b]) >= 0.4],
            "correlation_with_at_risk": train[NUMERIC].corrwith(train.at_risk).to_dict(),
            "address_same_G2": train.pivot_table(index=pd.cut(train.G2, [-1, 8, 9, 10, 20]).astype(str), columns="address",
                                                 values="at_risk", aggfunc="mean", observed=True).to_dict(),
            "school_profile": {"rural_share": train.groupby("school").address.apply(lambda a: (a == "R").mean()).to_dict(),
                               "mother_education_mean": train.groupby("school").Medu.mean().to_dict(),
                               "internet_share": train.groupby("school").internet.apply(lambda a: (a == "yes").mean()).to_dict(),
                               "at_risk_share": train.groupby("school").at_risk.mean().to_dict()}}


if __name__ == "__main__":
    data = load_data()
    audit(data)
    figures(data)
    summary = {"subjects": compare_subjects(data, load_data("data/student-mat.csv")), **relationships(split(data)[0])}
    with open("results/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"Figures saved to {FIG}/, numbers to results/eda_summary.json")
