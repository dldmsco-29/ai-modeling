"""5차시: 최종 판정. 저장소 전체에서 data/test.csv 를 읽는 곳은 이 파일 한 곳뿐이다.

- 4차시에 고른 랜덤 포레스트를 Train 으로 학습하고(Valid 로 고른 설정 그대로), Test 를 딱 한 번 채점한다.
- 출력: results/test_result.csv, results/test_errors.csv, figures/confusion_test.png
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

from common import (DATA, FIG, RANDOM_STATE, RESULTS, TARGET, CreditCleaner,
                    load_train_valid, precision_recall_at_k, top_k_mask)
from evaluate_plots import draw_cm

X_tr, y_tr, _, _ = load_train_valid()
model = Pipeline([
    ("clean", CreditCleaner()),
    ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE)),
]).fit(X_tr, y_tr)

test = pd.read_csv(DATA / "test.csv", index_col=0)   # ← 유일한 test.csv 읽기
X_te, y_te = test.drop(columns=TARGET), test[TARGET]

s = model.predict_proba(X_te)[:, 1]
p, r = precision_recall_at_k(y_te, s)
auc = roc_auc_score(y_te, s)
pick = top_k_mask(s)
cm = confusion_matrix(y_te, pick.astype(int))
base = y_te.mean()
res = pd.DataFrame([dict(model="random_forest", n=len(y_te), k=int(pick.sum()), tp=int(cm[1, 1]), fp=int(cm[0, 1]),
                         fn=int(cm[1, 0]), tn=int(cm[0, 0]), test_p5=round(p, 4), test_r5=round(r, 4),
                         test_auc=round(auc, 4), positive_rate=round(base, 4), lift=round(p / base, 2))])
res.to_csv(RESULTS / "test_result.csv", index=False)
print(res.T.to_string())
draw_cm(y_te, s, "[Test] 랜덤 포레스트, 상위 5% 판정 (1회)", FIG / "confusion_test.png")

# 틀린 사례: 가장 자신 있게 틀린 FP 1건, FN 1건
df = X_te.assign(y=y_te, score=s.round(4), picked=pick.astype(int))
fp = df[(df.picked == 1) & (df.y == 0)].sort_values("score", ascending=False).head(1).assign(case="FP")
fn = df[(df.picked == 0) & (df.y == 1)].sort_values("score").head(1).assign(case="FN")
err = pd.concat([fp, fn])
err.to_csv(RESULTS / "test_errors.csv")
print("\n틀린 사례:\n", err.T.to_string())
