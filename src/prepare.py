"""2차시: 원본을 Train / Valid / Test = 60 / 20 / 20 으로 나눠 data/ 에 저장한다.

- 정답 비율(6.68%)이 세 묶음에서 같도록 stratify 로 나눈다.
- 여기서는 '나누기만' 한다. 전처리 기준값은 src/common.py 의 CreditCleaner 가 Train 에서만 구한다.
- test.csv 는 저장만 하고 읽지 않는다.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import DATA, RAW, RANDOM_STATE, TARGET

df = pd.read_csv(RAW, index_col=0)
rest, test = train_test_split(df, test_size=0.20, stratify=df[TARGET], random_state=RANDOM_STATE)
train, valid = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=RANDOM_STATE)  # 0.8 × 0.25 = 0.2

for name, part in [("train", train), ("valid", valid), ("test", test)]:
    part.to_csv(DATA / f"{name}.csv")
    print(f"{name:5s}: {len(part):6,}행, 연체 비율 {part[TARGET].mean()*100:.2f}%")
