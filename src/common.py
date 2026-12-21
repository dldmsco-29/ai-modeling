"""여러 파일이 같이 쓰는 도구 모음.

- 경로·열 이름 상수
- Train / Valid 불러오기 (test.csv 는 여기서 절대 읽지 않는다 → src/final_test.py 한 곳에서만)
- 전처리 Transformer: 기준값(중앙값·상한)을 fit 할 때 받은 데이터(=Train)에서만 구한다
- Precision@5% / Recall@5% 계산 함수 (모든 모델·기준선이 이 함수 하나를 같이 쓴다)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "cs-training.csv"
FIG = ROOT / "figures"
RESULTS = ROOT / "results"
SCOREBOARD = ROOT / "scoreboard.csv"

RANDOM_STATE = 42
K_RATE = 0.05  # 예산: 위험 점수 상위 5%
TARGET = "SeriousDlqin2yrs"
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def load_train_valid():
    """Train 과 Valid 만 불러온다. (X_train, y_train, X_valid, y_valid)"""
    tr = pd.read_csv(DATA / "train.csv", index_col=0)
    va = pd.read_csv(DATA / "valid.csv", index_col=0)
    return tr.drop(columns=TARGET), tr[TARGET], va.drop(columns=TARGET), va[TARGET]


# ---------------------------------------------------------------- 지표
def top_k_mask(scores, k_rate=K_RATE):
    """위험 점수가 높은 순으로 위에서 k = round(행 수 × k_rate)명을 뽑는 True/False 배열.
    점수가 같으면 원래 행 순서대로 자른다(안정 정렬)."""
    scores = np.asarray(scores, dtype=float)
    k = int(round(len(scores) * k_rate))
    order = np.argsort(-scores, kind="stable")  # 큰 점수부터, 같으면 앞 행부터
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:k]] = True
    return mask


def precision_recall_at_k(y_true, scores, k_rate=K_RATE):
    """(Precision@k, Recall@k) 를 돌려준다."""
    y = np.asarray(y_true)
    m = top_k_mask(scores, k_rate)
    hit = y[m].sum()
    return hit / m.sum(), hit / y.sum()


# ---------------------------------------------------------------- 전처리
class CreditCleaner(BaseEstimator, TransformerMixin):
    """2차시에 정한 전처리 규칙. fit 에 들어온 데이터(Train)에서만 기준값을 구한다.

    1) 연체 3개 열의 96·98 → 기록 이상(코드값)이라 '모름'(결측)으로 바꾸고, 표시 열 late_code 를 만든다.
    2) MonthlyIncome 결측 → 표시 열 income_missing 을 만든다.
       이 사람들의 DebtRatio 는 '비율'이 아니라 '부채 금액'으로 보이므로(중앙값 1,159) 결측으로 바꾼다.
    3) age == 0 → 결측으로 바꾼다.
    4) 결측은 Train 중앙값으로 채운다.
    5) RevolvingUtilization, DebtRatio, MonthlyIncome 는 Train 99% 값으로 위를 자른다(극단값 완화).
    6) 파생 열 late_sum = 연체 3개 열의 합 (사람 규칙에서도 쓰는 값).
    """
    CLIP_COLS = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]

    def _clean(self, X):
        X = X.copy()
        code = X[LATE_COLS].isin([96, 98]).any(axis=1)
        X["late_code"] = code.astype(int)
        for c in LATE_COLS:
            X.loc[X[c].isin([96, 98]), c] = np.nan
        X["income_missing"] = X["MonthlyIncome"].isna().astype(int)
        X.loc[X["income_missing"] == 1, "DebtRatio"] = np.nan
        X.loc[X["age"] == 0, "age"] = np.nan
        return X

    def fit(self, X, y=None):
        Xc = self._clean(X)
        self.medians_ = Xc.median()            # Train 에서만 구한 중앙값
        self.uppers_ = Xc[self.CLIP_COLS].quantile(0.99)  # Train 에서만 구한 상한
        self.columns_ = list(Xc.columns) + ["late_sum"]
        return self

    def transform(self, X):
        Xc = self._clean(X).fillna(self.medians_)
        for c in self.CLIP_COLS:
            Xc[c] = Xc[c].clip(upper=self.uppers_[c])
        Xc["late_sum"] = Xc[LATE_COLS].sum(axis=1)
        return Xc[self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)
