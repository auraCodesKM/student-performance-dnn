"""Exploratory data analysis (EDA): checks the data and saves the numbers to results/eda_summary.json.
(All graphs are drawn by src/figures.py.)

Run:  python -m src.eda
"""
import json

import numpy as np
import pandas as pd

from src.data import NUMERIC, load_data, split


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


# The 13 columns the dataset authors' R script uses to match students who appear in both subject files.
ID_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
              "nursery", "internet"]


def compare_subjects(por, mat):
    """Portuguese vs Maths: sizes, failure rates, zero grades, overlap. Returns the numbers."""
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
    return summary


def relationships(train):
    """Correlations between the number columns, and the variance inflation factor (VIF) for multicollinearity."""
    corr = train[NUMERIC + ["G3"]].corr()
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
    summary = {"subjects": compare_subjects(data, load_data("data/student-mat.csv")), **relationships(split(data)[0])}
    with open("results/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("Numbers saved to results/eda_summary.json")
