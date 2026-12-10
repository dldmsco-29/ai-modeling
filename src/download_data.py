"""원본 데이터(Give Me Some Credit, cs-training.csv)를 내려받는다.

- 원본 출처: Kaggle 'Give Me Some Credit' 대회 (https://www.kaggle.com/c/GiveMeSomeCredit)
- Kaggle 규칙상 원본 파일은 저장소에 올리지 않는다(.gitignore). 대신 이 스크립트로 받는다.
- 받은 파일이 수업 때 쓴 파일과 같은지 SHA-256 값으로 확인한다.
"""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/jalajthanaki/credit-risk-modelling/master/data/cs-training.csv"
SHA256 = "1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac"
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "cs-training.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        print(f"내려받는 중: {URL}")
        urllib.request.urlretrieve(URL, DEST)
    got = sha256(DEST)
    if got != SHA256:
        raise SystemExit(f"파일이 다릅니다! 기대값 {SHA256}, 실제값 {got}")
    print(f"확인 완료: {DEST} (SHA-256 일치)")


if __name__ == "__main__":
    main()
