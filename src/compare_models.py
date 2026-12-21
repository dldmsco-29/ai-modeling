"""3차시: 기준선 2개 + 모델 4개를 같은 Valid 로 채점해 scoreboard.csv 에 기록한다.

scoreboard.csv 열: model, train_p5, valid_p5, valid_r5, memo   (CLAUDE.md 규칙)
results/valid_metrics.csv: 보고서 표용 F1·AUC 추가 (F1 은 상위 5%를 '연체'로 판정했을 때)
results/valid_scores.csv : 모델별 Valid 위험 점수 (5차시 검증에 사용)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (FIG, RANDOM_STATE, RESULTS, SCOREBOARD, CreditCleaner,
                    load_train_valid, precision_recall_at_k)
from plot_style import plt

X_tr, y_tr, X_va, y_va = load_train_valid()


# ---------------- 기준선 1: 아무것도 안 함 (무작위 점수)
def random_scores(n, seed):
    return np.random.default_rng(seed).random(n)


# ---------------- 기준선 2: 사람 규칙 (docs/topic_card.md 그대로)
class HumanRule:
    """'DTI(DebtRatio) > 0.5 이고 과거 연체 합 ≥ 1 이면 연체한다.'
    점수 = 조건 만족 여부 → 연체 합 → DebtRatio 순서로 크게 매긴다(사전식 정렬).
    조건 만족자가 5%보다 적으면, 남는 자리는 조건 밖 사람이 같은 순서로 채운다.
    전처리(96·98, 소득 결측 DebtRatio 고치기)는 Train 기준값을 쓰는 CreditCleaner 를 그대로 쓴다."""

    def fit(self, X, y=None):
        self.cleaner_ = CreditCleaner().fit(X)
        return self

    def score(self, X):
        Xc = self.cleaner_.transform(X)
        cond = ((Xc["DebtRatio"] > 0.5) & (Xc["late_sum"] >= 1)).astype(int)
        # late_sum 은 최대 수십, DebtRatio 는 상한 약 667 이므로 자릿수가 겹치지 않는다
        return (cond * 1e9 + Xc["late_sum"] * 1e4 + Xc["DebtRatio"]).to_numpy(), cond.mean()


def pipe(model, scale=False):
    steps = [("clean", CreditCleaner())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


MODELS = {
    "logistic_regression": (pipe(LogisticRegression(max_iter=1000), scale=True), "표준화 후 로지스틱 회귀"),
    "decision_tree": (pipe(DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE)), "max_depth=6"),
    "random_forest": (pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RANDOM_STATE)), "나무 300그루, 잎 최소 20명"),
    "hist_gradient_boosting": (pipe(HistGradientBoostingClassifier(random_state=RANDOM_STATE)), "sklearn 기본값"),
}

rows, extra, scores = [], [], {}


def record(name, s_tr, s_va, memo):
    p_tr, _ = precision_recall_at_k(y_tr, s_tr)
    p_va, r_va = precision_recall_at_k(y_va, s_va)
    f1 = 2 * p_va * r_va / (p_va + r_va)
    auc = roc_auc_score(y_va, s_va)
    rows.append(dict(model=name, train_p5=round(p_tr, 4), valid_p5=round(p_va, 4), valid_r5=round(r_va, 4), memo=memo))
    extra.append(dict(model=name, valid_p5=round(p_va, 4), valid_r5=round(r_va, 4), valid_f1=round(f1, 4), valid_auc=round(auc, 4)))
    scores[name] = s_va
    print(f"{name:24s} train P@5%={p_tr:.4f}  valid P@5%={p_va:.4f}  R@5%={r_va:.4f}  F1={f1:.4f}  AUC={auc:.4f}")


record("baseline_random", random_scores(len(y_tr), RANDOM_STATE), random_scores(len(y_va), RANDOM_STATE + 1), "기준선1: 무작위 5%")
rule = HumanRule().fit(X_tr)
s_tr_rule, _ = rule.score(X_tr)
s_va_rule, frac = rule.score(X_va)
record("baseline_human_rule", s_tr_rule, s_va_rule, f"기준선2: DTI>0.5 & 연체합>=1 (Valid 조건 만족 {frac*100:.2f}%, 남는 자리는 같은 순서로 채움)")

for name, (model, memo) in MODELS.items():
    model.fit(X_tr, y_tr)
    record(name, model.predict_proba(X_tr)[:, 1], model.predict_proba(X_va)[:, 1], memo)

board = pd.DataFrame(rows).sort_values("valid_p5", ascending=False, kind="stable")
board.to_csv(SCOREBOARD, index=False)
pd.DataFrame(extra).sort_values("valid_p5", ascending=False, kind="stable").to_csv(RESULTS / "valid_metrics.csv", index=False)
# 소수 10자리로 반올림: 병렬 계산 때문에 맨 끝 자리(1e-17)가 실행마다 달라지는 것을 없앤다(6차시 재현 확인에서 발견)
pd.DataFrame(scores, index=X_va.index).round(10).assign(y=y_va).to_csv(RESULTS / "valid_scores.csv")
print("\n순위표:\n", board.to_string(index=False))

# 순위표 막대그래프
b = board.iloc[::-1]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
colors = ["#999999" if m.startswith("baseline") else "#4C72B0" for m in b["model"]]
ax.barh(b["model"], b["valid_p5"] * 100, color=colors)
for i, v in enumerate(b["valid_p5"]):
    ax.text(v * 100 + 0.5, i, f"{v*100:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Valid Precision@5% (%)  — 뽑은 1,500명 중 실제 연체자 비율")
ax.set_title("모델 순위표 (회색 = 기준선)")
ax.set_xlim(0, b["valid_p5"].max() * 100 + 8)
fig.tight_layout(); fig.savefig(FIG / "scoreboard.png"); plt.close(fig)
