"""모델 실험별 성능 추이 그래프 생성 스크립트.
submissions/ 의 Public LB AUC 와 Notion 실험 로그의 OOF AUC 를 정리해 시각화한다.
실행: python assets/make_perf_chart.py
"""
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["font.family"] = "AppleGothic"
mpl.rcParams["axes.unicode_minus"] = False

# (실험명, Public LB AUC, 한줄 설명) — 시간순
experiments = [
    ("CatBoost v1\n(baseline)",       0.7401, "04/23"),
    ("CatBoost Tuned\n(Optuna+Grid)", 0.7400, "04/24"),
    ("+ 파생변수\n(with features)",    0.7399, "04/25"),
    ("+ AE Latent",                   0.7398, "04/25"),
    ("Residual\nLearning",            0.7395, "04/25"),
    ("SMOTE",                         0.7395, "04/26"),
    ("Multi-Stream\nStacking v2",     0.7385, "04/27"),
    ("DI/IVF Split",                  0.7214, "04/28"),
    ("v2 Meta\nEnsemble",             0.73994, "04/29"),
]

labels = [e[0] for e in experiments]
aucs = [e[1] for e in experiments]
dates = [e[2] for e in experiments]
x = list(range(len(experiments)))

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(x, aucs, "-o", color="#2563eb", linewidth=2, markersize=8, zorder=3)

# 베이스라인 기준선
ax.axhline(0.7401, color="#9ca3af", linestyle="--", linewidth=1.2, zorder=1)
ax.text(len(x) - 0.5, 0.7403, "baseline 0.7401", color="#6b7280", fontsize=9, ha="right")

# 0.739 벽 영역 강조
ax.axhspan(0.7390, 0.7401, color="#fde68a", alpha=0.25, zorder=0)

for xi, auc, d in zip(x, aucs, dates):
    ax.annotate(f"{auc:.4f}", (xi, auc), textcoords="offset points",
                xytext=(0, 11), ha="center", fontsize=9, fontweight="bold",
                color="#1e3a8a")
    ax.annotate(d, (xi, auc), textcoords="offset points",
                xytext=(0, -16), ha="center", fontsize=8, color="#9ca3af")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Public LB AUC", fontsize=11)
ax.set_title("모델 실험별 성능 추이 (난임 임신 성공 예측)", fontsize=14, fontweight="bold", pad=14)
ax.set_ylim(0.715, 0.742)
ax.grid(axis="y", linestyle=":", alpha=0.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("assets/experiment_performance.png", dpi=130, bbox_inches="tight")
print("saved assets/experiment_performance.png")
