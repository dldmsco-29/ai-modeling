"""4차시: 과적합 실험, 교차 검증, 임계값(예산) 이동, 순열 중요도.

출력
- figures/overfit_tree_depth.png : 결정 트리 max_depth 에 따른 Train·Valid Precision@5%
- results/cv_top3.csv            : 상위 3개 모델 Train 5겹 교차 검증
- figures/budget_curve.png       : 예산(상위 k%)을 옮길 때 정밀도·재현율 (Valid)
- figures/confusion_valid.png    : 상위 5%를 '연체'로 판정했을 때 혼동행렬 (Valid)
- results/importance.csv, figures/importance.png : 순열 중요도 (Valid)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (FIG, RANDOM_STATE, RESULTS, CreditCleaner, load_train_valid,
                    precision_recall_at_k, top_k_mask)
from plot_style import plt

X_tr, y_tr, X_va, y_va = load_train_valid()


def pipe(model, scale=False):
    steps = [("clean", CreditCleaner())] + ([("scale", StandardScaler())] if scale else []) + [("model", model)]
    return Pipeline(steps)


def p5(model, X, y):
    return precision_recall_at_k(y, model.predict_proba(X)[:, 1])[0]


# ---------- 1) 과적합 실험: 결정 트리 깊이
depths = list(range(2, 21, 2))
tr_s, va_s = [], []
for d in depths:
    m = pipe(DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)).fit(X_tr, y_tr)
    tr_s.append(p5(m, X_tr, y_tr)); va_s.append(p5(m, X_va, y_va))
ov = pd.DataFrame({"max_depth": depths, "train_p5": np.round(tr_s, 4), "valid_p5": np.round(va_s, 4)})
ov.to_csv(RESULTS / "overfit_tree_depth.csv", index=False)
print("과적합 실험:\n", ov.to_string(index=False))
best_d = int(ov.loc[ov["valid_p5"].idxmax(), "max_depth"])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(depths, np.array(tr_s) * 100, marker="o", label="Train")
ax.plot(depths, np.array(va_s) * 100, marker="s", label="Valid")
ax.axvline(best_d, color="gray", ls=":", lw=1)
ax.text(best_d + 0.3, min(va_s) * 100, f"Valid 최고\nmax_depth={best_d}", fontsize=8)
ax.set_xlabel("결정 트리 max_depth (나무 깊이)"); ax.set_ylabel("Precision@5% (%)")
ax.set_title("깊이가 커질수록 Train만 오르고 Valid는 떨어진다 (과적합)")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "overfit_tree_depth.png"); plt.close(fig)

# ---------- 2) 상위 3개 모델 교차 검증 (Train 안에서만, Valid 는 건드리지 않음)
TOP3 = {
    "random_forest": lambda: pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE)),
    "logistic_regression": lambda: pipe(LogisticRegression(max_iter=1000), scale=True),
    "hist_gradient_boosting": lambda: pipe(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for name, make in TOP3.items():
    fold = []
    for a, b in skf.split(X_tr, y_tr):
        m = make().fit(X_tr.iloc[a], y_tr.iloc[a])
        fold.append(p5(m, X_tr.iloc[b], y_tr.iloc[b]))
    cv_rows.append(dict(model=name, cv_mean_p5=round(np.mean(fold), 4), cv_std_p5=round(np.std(fold), 4),
                        folds=" ".join(f"{f:.3f}" for f in fold)))
cv = pd.DataFrame(cv_rows).sort_values("cv_mean_p5", ascending=False)
cv.to_csv(RESULTS / "cv_top3.csv", index=False)
print("\n5겹 교차 검증 (Train):\n", cv.to_string(index=False))

# ---------- 3) 최종 후보: 랜덤 포레스트 (선택 이유는 docs/model_choice.md)
final = TOP3["random_forest"]().fit(X_tr, y_tr)
s_va = final.predict_proba(X_va)[:, 1]
ks = np.arange(1, 21)
curve = [precision_recall_at_k(y_va, s_va, k / 100) for k in ks]
cur = pd.DataFrame({"top_k_pct": ks, "precision": [c[0] for c in curve], "recall": [c[1] for c in curve]}).round(4)
cur.to_csv(RESULTS / "budget_curve.csv", index=False)
print("\n예산 이동 (Valid):\n", cur[cur.top_k_pct.isin([1, 3, 5, 7, 10, 15, 20])].to_string(index=False))
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(ks, cur["precision"] * 100, marker="o", label="정밀도 (뽑은 사람 중 연체자)")
ax.plot(ks, cur["recall"] * 100, marker="s", label="재현율 (전체 연체자 중 잡은 비율)")
ax.axvline(5, color="gray", ls=":", lw=1); ax.text(5.3, 85, "예산 5%", fontsize=8)
ax.set_xlabel("정밀 재검토 대상 = 위험 점수 상위 k%"); ax.set_ylabel("%"); ax.set_ylim(0, 100)
ax.set_title("[Valid] 예산을 늘리면 재현율↑ 정밀도↓"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "budget_curve.png"); plt.close(fig)
thr = np.sort(s_va)[::-1][int(round(len(s_va) * 0.05)) - 1]
print(f"상위 5% 경계 점수(임계값) ≈ {thr:.4f}")


def draw_cm(y, scores, title, path):
    cm = confusion_matrix(y, top_k_mask(scores).astype(int))
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    lab = [["TN\n(정상→통과)", "FP\n(정상→재검토)"], ["FN\n(연체→놓침)", "TP\n(연체→잡음)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lab[i][j]}\n{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["통과(95%)", "재검토(상위 5%)"]); ax.set_yticks([0, 1], ["실제 정상", "실제 연체"])
    ax.set_title(title, fontsize=10); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return cm


cm = draw_cm(y_va, s_va, "[Valid] 랜덤 포레스트, 상위 5% 판정", FIG / "confusion_valid.png")
print("혼동행렬 (Valid) [[TN FP] [FN TP]]:", cm.tolist())

# ---------- 4) 순열 중요도 (Valid, AUC 가 얼마나 떨어지나)
pi = permutation_importance(final, X_va, y_va, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"feature": X_va.columns, "auc_drop": pi.importances_mean.round(4), "std": pi.importances_std.round(4)})
imp = imp.sort_values("auc_drop", ascending=False)
imp.to_csv(RESULTS / "importance.csv", index=False)
print("\n순열 중요도 (원본 열을 섞었을 때 Valid AUC 감소):\n", imp.to_string(index=False))
short = {"RevolvingUtilizationOfUnsecuredLines": "한도 사용률", "NumberOfTimes90DaysLate": "90일+ 연체 횟수",
         "NumberOfTime30-59DaysPastDueNotWorse": "30~59일 연체 횟수", "NumberOfTime60-89DaysPastDueNotWorse": "60~89일 연체 횟수",
         "age": "나이", "DebtRatio": "부채비율(DTI)", "MonthlyIncome": "월 소득", "NumberOfOpenCreditLinesAndLoans": "대출·카드 개수",
         "NumberRealEstateLoansOrLines": "부동산 대출 수", "NumberOfDependents": "부양가족 수"}
im = imp.iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh([short.get(f, f) for f in im["feature"]], im["auc_drop"], xerr=im["std"], color="#55A868")
ax.set_xlabel("이 열을 뒤섞었을 때 Valid AUC 감소량"); ax.set_title("랜덤 포레스트가 본 열 (순열 중요도)")
fig.tight_layout(); fig.savefig(FIG / "importance.png"); plt.close(fig)
