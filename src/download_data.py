"""원본 데이터(Kaggle 'Give Me Some Credit'의 cs-training.csv)를 받는다.
Kaggle 규칙상 데이터는 저장소에 올리지 않으므로, 이 파일을 실행해서 받는다."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/jalajthanaki/credit-risk-modelling/master/data/cs-training.csv"
SHA256 = "1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac"  # 내가 쓴 파일의 '지문'
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "cs-training.csv"

# 1. 파일이 없으면 받는다
DEST.parent.mkdir(parents=True, exist_ok=True)
if not DEST.exists():
    urllib.request.urlretrieve(URL, DEST)

# 2. 내가 쓴 파일과 똑같은지 지문(SHA-256)으로 확인한다
if hashlib.sha256(DEST.read_bytes()).hexdigest() != SHA256:
    raise SystemExit("파일이 다릅니다! Kaggle에서 cs-training.csv를 직접 받아 data/raw/에 넣으세요.")
print("확인 완료:", DEST)
