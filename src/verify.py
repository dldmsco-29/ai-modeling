"""5차시: AI 가 낸 숫자 3개(+1)를 '다른 방법'으로 다시 계산한다.

원래 코드(pandas·sklearn·common.py 함수)를 쓰지 않고 파이썬 기본 기능(csv, sorted)으로만 계산한다.
test.csv 는 읽지 않는다 (Test 숫자는 혼동행렬 칸 수로 손계산).
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LATE = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ① Train 연체 비율 (AI 값: 6.68%) — 한 줄씩 세기
tr = rows(ROOT / "data" / "train.csv")
pos = sum(r["SeriousDlqin2yrs"] == "1" for r in tr)
print(f"① Train 연체 비율: {pos} / {len(tr)} = {pos/len(tr)*100:.2f}%")

# ② 랜덤 포레스트 Valid Precision@5% (AI 값: 0.4807) — 저장된 점수를 sorted 로 다시 줄 세우기
vs = rows(ROOT / "results" / "valid_scores.csv")
k = round(len(vs) * 0.05)
top = sorted(vs, key=lambda r: -float(r["random_forest"]))[:k]   # sorted 는 같은 점수면 원래 순서 유지
hit = sum(r["y"] == "1" for r in top)
print(f"② 랜덤 포레스트 Valid P@5%: {hit} / {k} = {hit/k:.4f}")

# ③ 사람 규칙 Valid Precision@5% (AI 값: 0.2700) — 규칙을 처음부터 다시 구현
#    (Train 중앙값: 연체 열 0, DebtRatio 0.296 → 소득 결측자는 DTI 0.296 이라 조건 불만족)
va = rows(ROOT / "data" / "valid.csv")


def rule_key(r):
    late = sum(0 if int(r[c]) in (96, 98) else int(r[c]) for c in LATE)
    debt = 0.296 if r["MonthlyIncome"] == "" else float(r["DebtRatio"])
    ok = debt > 0.5 and late >= 1
    return (ok, late, debt)


k = round(len(va) * 0.05)
top = sorted(va, key=rule_key, reverse=True)[:k]
hit = sum(r["SeriousDlqin2yrs"] == "1" for r in top)
print(f"③ 사람 규칙 Valid P@5%: {hit} / {k} = {hit/k:.4f}")

# ④ Test Precision@5% (AI 값: 0.4893) — 혼동행렬 칸 수로 손계산
t = rows(ROOT / "results" / "test_result.csv")[0]
tp, fp, fn = int(t["tp"]), int(t["fp"]), int(t["fn"])
print(f"④ Test P@5% = TP/(TP+FP) = {tp}/({tp}+{fp}) = {tp/(tp+fp):.4f},  R@5% = TP/(TP+FN) = {tp}/{tp+fn} = {tp/(tp+fn):.4f}")
