# 대출 신청자 연체 위험 선별: 정밀 재검토 상위 5%

인공지능 모델링 2학기 프로젝트, 유형 A. 분류

- 질문과 비용 정의: [docs/topic_card.md](docs/topic_card.md)
- 프로젝트 규칙: [CLAUDE.md](CLAUDE.md) / AI 활용 기록: [ai_log.md](ai_log.md)

## 실행 방법
```bash
pip install -r requirements.txt
python src/download_data.py   # 원본 데이터 받기 + SHA-256 확인
python src/check_data.py      # 1차시: 크기·열·정답 비율 확인
```

## 데이터
- 출처: Kaggle [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) `cs-training.csv` (150,000행)
- Kaggle 규칙상 원본은 저장소에 포함하지 않는다.
- `download_data.py`가 실패하면(내려받는 주소가 사라진 경우) Kaggle 대회 페이지에서 `cs-training.csv`를 직접 받아 `data/raw/`에 넣고 다시 실행한다. SHA-256이 맞으면 같은 파일이다.
