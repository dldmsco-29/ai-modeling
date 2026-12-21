"""그래프 한글 글꼴 설정 (맥: AppleGothic, 윈도: Malgun Gothic, 그 밖: Noto/Nanum)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_have = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if _name in _have:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
