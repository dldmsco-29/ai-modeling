# 대출 신청자 연체 위험 선별: 정밀 재검토 상위 5%

인공지능 모델링 2학기 프로젝트, 유형 A. 분류

- 질문과 비용 정의: [docs/topic_card.md](docs/topic_card.md)
- 프로젝트 규칙: [CLAUDE.md](CLAUDE.md) / AI 활용 기록: [ai_log.md](ai_log.md)

## 실행 방법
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

## 데이터
- 출처: Kaggle [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) `cs-training.csv` (150,000행)
- Kaggle 규칙상 원본은 저장소에 포함하지 않는다.
- **실행 전에** 위 Kaggle 페이지에서 `cs-training.csv`를 받거나 작성자에게 직접 전달받아 `data/raw/cs-training.csv`에 넣는다.
