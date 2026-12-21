# 대출 신청자 연체 위험 선별: 정밀 재검토 상위 5%

인공지능 모델링 2학기 프로젝트, 유형 A. 분류 (이은채)

- 질문과 비용 정의: [docs/topic_card.md](docs/topic_card.md) / 데이터 카드: [docs/data_card.md](docs/data_card.md)
- 최종 모델 선택: [docs/model_choice.md](docs/model_choice.md) / 보고서 초안: [docs/report_draft.md](docs/report_draft.md)
- 프로젝트 규칙: [CLAUDE.md](CLAUDE.md) / AI 활용 기록: [ai_log.md](ai_log.md)

## 결과 한눈에
| | Precision@5% | 무작위 대비 |
| --- | --- | --- |
| 기준선 1: 무작위 (Valid) | 0.065 | 1.0배 |
| 기준선 2: 사람 규칙 (Valid) | 0.270 | 4.0배 |
| 최종 랜덤 포레스트 (Valid) | 0.481 | 7.2배 |
| **최종 랜덤 포레스트 (Test, 1회)** | **0.489 (734/1,500)** | **7.3배** |

## 실행 환경
- Python 3.10 이상, 라이브러리 버전은 `requirements.txt` (pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2, matplotlib 3.10.9)
- 전체 실행 약 2분 (4코어 기준)

## 데이터 넣기 (실행 전에 꼭)
- 출처: Kaggle [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) `cs-training.csv` (150,000행)
- Kaggle 규칙상 원본은 저장소에 포함하지 않는다. Kaggle에서 받거나 작성자에게 직접 전달받아 `data/raw/cs-training.csv`에 넣는다.

## 실행 방법 (이 순서대로)
```bash
pip install -r requirements.txt
python src/check_data.py      # 1차시: 크기·열·정답 비율 확인
cd src
python prepare.py             # 2차시: Train/Valid/Test 분할 → data/*.csv
python eda.py                 # 2차시: 탐색 그래프 2개 + 누수 검사
python compare_models.py      # 3차시: 기준선 2개 + 모델 4개 → scoreboard.csv
python evaluate.py            # 4차시: 과적합·교차 검증·예산 곡선·중요도 (약 1분)
python final_test.py          # 5차시: Test 최종 판정 (test.csv 를 읽는 유일한 파일)
python verify.py              # 5차시: 숫자 3개 다른 방법으로 검증
```

## 재현 확인 방법
실행 후 `verify.py` 출력이 아래와 같고, `git status`에서 `scoreboard.csv`·`results/*.csv`가 바뀌지 않았으면 보고서와 같은 숫자다.
```
① Train 연체 비율: 6016 / 90000 = 6.68%
② 랜덤 포레스트 Valid P@5%: 721 / 1500 = 0.4807
③ 사람 규칙 Valid P@5%: 405 / 1500 = 0.2700
④ Test P@5% = TP/(TP+FP) = 734/(734+766) = 0.4893,  R@5% = TP/(TP+FN) = 734/2005 = 0.3661
```

## 파일 지도
| 파일 | 하는 일 |
| --- | --- |
| `src/common.py` | 경로·상수, Train/Valid 불러오기, 전처리 `CreditCleaner`, Precision@5% 함수 |
| `src/plot_style.py`, `src/evaluate_plots.py` | 그래프 한글 글꼴, 혼동행렬 그림 |
| `scoreboard.csv` | 기준선 2개 + 모델 4개 Valid 순위표 |
| `results/` | 교차 검증, 과적합, 예산 곡선, 중요도, Test 결과, 틀린 사례 |
| `figures/` | 보고서 그림 (탐색 2, 순위표, 과적합, 혼동행렬, 예산 곡선, 중요도) |
