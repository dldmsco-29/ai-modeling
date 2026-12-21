"""1차시: 데이터 크기·열·정답 비율을 '보기만' 한다.

주의: 여기서는 전체 데이터를 훑어보기만 하고, 어떤 기준값(중앙값, 상한 등)도 정하지 않는다.
      전처리 기준값은 2차시에 Train 을 나눈 뒤 Train 에서만 구한다.
"""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "cs-training.csv"
TARGET = "SeriousDlqin2yrs"
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

df = pd.read_csv(RAW, index_col=0)  # 첫 열은 이름 없는 ID(1~150000)라서 인덱스로 쓴다

print("=== 1. 크기 ===")
print(f"행 {df.shape[0]:,}개, 열 {df.shape[1]}개 (정답 열 1개 + 입력 열 {df.shape[1]-1}개)")

print("\n=== 2. 열 이름·자료형·결측 ===")
info = pd.DataFrame({
    "자료형": df.dtypes.astype(str),
    "결측 수": df.isna().sum(),
    "결측 비율(%)": (df.isna().mean() * 100).round(2),
})
print(info.to_string())

print("\n=== 3. 정답 비율 ===")
counts = df[TARGET].value_counts().sort_index()
for v, c in counts.items():
    print(f"{TARGET}={v}: {c:,}명 ({c/len(df)*100:.2f}%)")
pos_rate = df[TARGET].mean()
K_RATE = 0.05  # 예산: 위험 점수 상위 5%를 정밀 재검토
print(f"\n무작위 5% 선택(기준선1)의 기대 Precision@5% = 양성 비율 = {pos_rate*100:.2f}%")
print(f"Recall@5% 이론상 최댓값 = 5% / {pos_rate*100:.2f}% = {min(1, K_RATE/pos_rate)*100:.1f}% (연체율이 5%보다 커서 다 잡을 수는 없다)")

print("\n=== 4. 2차시에 처리할 이상값 (개수만 확인) ===")
for c in LATE_COLS:
    vc = df[c].value_counts()
    print(f"{c}: 96 → {vc.get(96, 0)}명, 98 → {vc.get(98, 0)}명, 최댓값(96·98 제외) {df.loc[~df[c].isin([96, 98]), c].max()}")
print(f"age == 0 인 행: {(df['age'] == 0).sum()}명")
inc_na = df["MonthlyIncome"].isna()
print(f"DebtRatio 중앙값: 소득 있음 {df.loc[~inc_na, 'DebtRatio'].median():.3f} / 소득 결측 {df.loc[inc_na, 'DebtRatio'].median():.1f}")
print(f"DebtRatio > 1 인 행: {(df['DebtRatio'] > 1).sum():,}명 (그중 소득 결측 {((df['DebtRatio'] > 1) & inc_na).sum():,}명)")
