"""Trains the student-performance model used by CareerLens.
Dataset is synthetic (generated here) because real student records are private."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

rng = np.random.default_rng(42)
n = 1500
att = np.clip(rng.normal(78, 14, n), 30, 100)          # attendance %
marks = np.clip(rng.normal(65, 15, n), 15, 100)         # avg internal marks %
assign = np.clip(rng.normal(75, 18, n), 0, 100)         # assignment completion %
hours = np.clip(rng.normal(3.5, 1.6, n), 0, 10)         # study hours / day
back = rng.poisson(0.7, n)                               # backlogs
z = 0.05*(att-75) + 0.07*(marks-62) + 0.025*(assign-70) + 0.35*(hours-3.5) - 0.9*back + 0.9 + rng.normal(0, 1.0, n)
y = (z > 0).astype(int)                                  # 1 = pass with good standing
df = pd.DataFrame(dict(attendance=att.round(1), internal_marks=marks.round(1), assignments=assign.round(1),
                       study_hours=hours.round(1), backlogs=back, outcome=y))
df.to_csv("students_synthetic.csv", index=False)

X = df.drop(columns="outcome").values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
pred = clf.predict(sc.transform(Xte))
out = dict(features=list(df.columns[:-1]), mean=sc.mean_.round(4).tolist(), scale=sc.scale_.round(4).tolist(),
           coef=clf.coef_[0].round(4).tolist(), intercept=round(float(clf.intercept_[0]), 4),
           accuracy=round(accuracy_score(yte, pred), 3), f1=round(f1_score(yte, pred), 3), rows=n)
json.dump(out, open("model.json", "w"), indent=1)
print(json.dumps(out))
