"""2차시: Train 만 보고 하는 탐색 + 누수 검사.

출력
- figures/eda1_late_sum.png : 과거 연체 횟수 합별 연체율
- figures/eda2_utilization.png : 신용한도 사용률 구간별 연체율
- results/leak_check.csv : 열 하나만으로 낸 AUC (지나치게 높으면 누수 의심)
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FIG, RESULTS, TARGET, CreditCleaner, load_train_valid
from plot_style import plt

X_tr, y_tr, _, _ = load_train_valid()
cleaner = CreditCleaner().fit(X_tr)          # 기준값은 Train 에서만
Xc = cleaner.transform(X_tr)
base = y_tr.mean()

print("Train 에서 구한 중앙값(결측 채움용):")
print(cleaner.medians_[["MonthlyIncome", "DebtRatio", "NumberOfDependents", "age"]].round(3).to_string())
print("Train 에서 구한 99% 상한:")
print(cleaner.uppers_.round(3).to_string())
print(f"96·98 코드 행 (Train): {Xc['late_code'].sum()}명, 그중 연체율 {y_tr[Xc['late_code']==1].mean()*100:.1f}%")
print(f"소득 결측 행 (Train): {Xc['income_missing'].sum():,}명, 연체율 {y_tr[Xc['income_missing']==1].mean()*100:.2f}% / 소득 있음 {y_tr[Xc['income_missing']==0].mean()*100:.2f}%")

# 그래프 1: 연체 횟수 합 구간별 연체율
bins = pd.cut(Xc["late_sum"], [-1, 0, 1, 2, 3, 5, 100], labels=["0", "1", "2", "3", "4~5", "6+"])
g = y_tr.groupby(bins, observed=True).agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(g.index.astype(str), g["mean"] * 100, color="#4C72B0")
ax.axhline(base * 100, color="gray", ls="--", lw=1, label=f"전체 평균 {base*100:.1f}%")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    ax.text(i, m * 100 + 1, f"{m*100:.0f}%\n({n:,}명)", ha="center", fontsize=8)
ax.set_xlabel("과거 연체 횟수 합 (30~59 + 60~89 + 90일 이상)")
ax.set_ylabel("2년 내 연체율 (%)")
ax.set_title("[Train] 과거에 연체한 횟수가 많을수록 다시 연체한다")
ax.set_ylim(0, g["mean"].max() * 100 + 12)
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "eda1_late_sum.png"); plt.close(fig)
print("\n연체 횟수 합별 연체율:\n", (g.assign(mean=lambda d: (d["mean"]*100).round(1))).to_string())

# 그래프 2: 신용한도 사용률 10분위별 연체율
q = pd.qcut(Xc["RevolvingUtilizationOfUnsecuredLines"], 10, duplicates="drop")
g2 = y_tr.groupby(q, observed=True).mean()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(range(1, len(g2) + 1), g2.values * 100, marker="o", color="#C44E52")
ax.axhline(base * 100, color="gray", ls="--", lw=1, label=f"전체 평균 {base*100:.1f}%")
ax.set_xticks(range(1, len(g2) + 1))
ax.set_xlabel("신용한도 사용률 10분위 (1 = 가장 적게 씀, 10 = 가장 많이 씀)")
ax.set_ylabel("2년 내 연체율 (%)")
ax.set_title("[Train] 한도를 꽉 채워 쓰는 사람일수록 연체율이 높다")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "eda2_utilization.png"); plt.close(fig)
print("\n사용률 10분위별 연체율(%):", (g2.values * 100).round(1).tolist())

# 누수 검사: 열 하나만으로 AUC
auc = {c: roc_auc_score(y_tr, Xc[c]) for c in Xc.columns}
auc = pd.Series(auc).apply(lambda a: max(a, 1 - a)).sort_values(ascending=False).round(3)
auc.rename("single_col_auc").to_csv(RESULTS / "leak_check.csv")
print("\n열 하나만으로 낸 AUC (0.5 = 쓸모없음, 0.95 이상이면 누수 의심):\n", auc.to_string())

# 사람 규칙 조건을 만족하는 비율 (Train, 전처리 후)
cond = (Xc["DebtRatio"] > 0.5) & (Xc["late_sum"] >= 1)
print(f"\n사람 규칙 조건 만족 (전처리 후 Train): {cond.mean()*100:.2f}%")
