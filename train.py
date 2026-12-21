"""Train and evaluate a 10-year heart-disease (CHD) risk model on the Framingham data.

Story: on imbalanced data, accuracy hides failure. A model that predicts "no disease"
for everyone is about 85% accurate and catches nobody at risk.

Usage: put the dataset at data/DB_CHD.csv, then run  python train.py
Outputs: model/chd_model.joblib, images/*.png, results.json, and the Results section of README.md
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "TenYearCHD"
SEED = 42

df = pd.read_csv("data/DB_CHD.csv")
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def pipeline(balanced):
    # Imputation and scaling are fit inside each training fold only, so no test data leaks in.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced" if balanced else None, max_iter=1000))


models = {
    "Always predict 'no disease'": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": pipeline(balanced=False),
    "Logistic Regression, class-weighted": pipeline(balanced=True),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
rows = {}
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
    rows[name] = {m: float(np.mean(scores[f"test_{m}"])) for m in scoring}

# Final check on the untouched 20% test set, done once
final = models["Logistic Regression, class-weighted"].fit(X_train, y_train)
proba = final.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
test = {
    "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, proba),
    "share_flagged": float(pred.mean()), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
}
joblib.dump({"model": final, "features": list(X.columns), "X_reference": X_train}, "model/chd_model.joblib")

# Confusion matrix
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow([[tn, fp], [fn, tp]], cmap="Blues")
for (i, j), v in np.ndenumerate([[tn, fp], [fn, tp]]):
    ax.text(j, i, v, ha="center", va="center", fontsize=14)
ax.set_xticks([0, 1], ["Predicted no", "Predicted at risk"]); ax.set_yticks([0, 1], ["No CHD", "CHD"])
ax.set_title("Test set (20% held out)")
plt.tight_layout(); plt.savefig("images/confusion_matrix.png", dpi=150); plt.close()

# Accuracy vs. recall: the trap in one picture
names = list(rows)
fig, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(len(names)); w = 0.38
b1 = ax.bar(xs - w / 2, [rows[n]["accuracy"] for n in names], w, label="Accuracy", color="#9aa5b1")
b2 = ax.bar(xs + w / 2, [rows[n]["recall"] for n in names], w, label="At-risk patients caught (recall)", color="#d1495b")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.0%}", ha="center", fontsize=10)
ax.set_xticks(xs, [n.replace(", ", ",\n") for n in names]); ax.set_ylim(0, 1.1); ax.set_yticks([])
ax.legend(frameon=False, loc="upper center", ncol=2)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_title("High accuracy, few patients caught (5-fold cross-validation)")
plt.tight_layout(); plt.savefig("images/accuracy_trap.png", dpi=150); plt.close()

# SHAP: which features push risk up or down
prep, clf = final[:-1], final[-1]
Xt_train = pd.DataFrame(prep.transform(X_train), columns=X.columns)
Xt_test = pd.DataFrame(prep.transform(X_test), columns=X.columns)
explainer = shap.LinearExplainer(clf, Xt_train)
sv = explainer(Xt_test)
shap.plots.beeswarm(sv, show=False, max_display=10)
plt.title("What drives predicted risk (SHAP)"); plt.tight_layout()
plt.savefig("images/shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
top = pd.Series(np.abs(sv.values).mean(0), index=X.columns).sort_values(ascending=False).head(5)

results = {"cross_validation": rows, "test": test, "top_features": top.round(4).to_dict(),
           "n_patients": int(len(df)), "positive_rate": float(y.mean())}
json.dump(results, open("results.json", "w"), indent=2)

# Write the Results section into README.md
def pct(v):
    return f"{v:.0%}"

table = "| Model | Accuracy | Precision | Recall | ROC-AUC |\n|---|---|---|---|---|\n"
for n, r in rows.items():
    auc = "n/a" if "Always" in n else f"{r['roc_auc']:.2f}"
    table += f"| {n} | {pct(r['accuracy'])} | {pct(r['precision'])} | **{pct(r['recall'])}** | {auc} |\n"
cw = rows["Logistic Regression, class-weighted"]
section = f"""<!-- RESULTS:START -->
Data: {len(df):,} patients, {y.mean():.0%} developed CHD within 10 years.

![Accuracy vs. recall](images/accuracy_trap.png)

**5-fold cross-validation on the training set (80%):**

{table}
**Final check on the held-out test set (20%, used once):** the class-weighted model caught **{test['tp']} of {test['tp'] + test['fn']}** at-risk patients (recall {pct(test['recall'])}) while flagging {pct(test['share_flagged'])} of all patients for follow-up. Precision was {pct(test['precision'])}: about {max(1, round(1 / max(test['precision'], 1e-9)))} flagged patients for every true case, which is a reasonable trade for a cheap screening step but not for a diagnosis. ROC-AUC {test['roc_auc']:.2f}.

![Confusion matrix](images/confusion_matrix.png)

**Main risk drivers (mean |SHAP|):** {", ".join(top.index[:5])}.

![SHAP summary](images/shap_summary.png)
<!-- RESULTS:END -->"""
readme = open("README.md").read()
start, end = readme.index("<!-- RESULTS:START -->"), readme.index("<!-- RESULTS:END -->") + len("<!-- RESULTS:END -->")
open("README.md", "w").write(readme[:start] + section + readme[end:])

print(json.dumps(results, indent=2))
print("\nUpdated README.md, saved model/chd_model.joblib and images/.")
print(f"Resume line: class-weighted Logistic Regression caught {pct(cw['recall'])} of at-risk patients "
      f"(cross-validated ROC-AUC {cw['roc_auc']:.2f}) vs. {pct(rows['Logistic Regression']['recall'])} for plain LR.")
