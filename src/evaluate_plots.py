"""혼동행렬 그림 (evaluate.py, final_test.py 가 같이 쓴다)."""
from sklearn.metrics import confusion_matrix

from common import top_k_mask
from plot_style import plt


def draw_cm(y, scores, title, path):
    cm = confusion_matrix(y, top_k_mask(scores).astype(int))
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    lab = [["TN\n(정상→통과)", "FP\n(정상→재검토)"], ["FN\n(연체→놓침)", "TP\n(연체→잡음)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lab[i][j]}\n{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks([0, 1], ["통과(95%)", "재검토(상위 5%)"]); ax.set_yticks([0, 1], ["실제 정상", "실제 연체"])
    ax.set_title(title, fontsize=10); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return cm
