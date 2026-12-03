import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.2, "axes.labelsize": 7.2, "axes.linewidth": 0.6,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8})

calls = [10, 14, 17, 21, 26, 30]
reuse = [0.4613, 0.3399, 0.2747, 0.2077, 0.1176, 0.1016]
damped = [0.4348, 0.2585, 0.1870, 0.1325, 0.0933, 0.0844]

fig, ax = plt.subplots(figsize=(3.45, 2.05))
ax.plot(calls, reuse, "o-", color="#9aa4ad", ms=3.4, lw=1.1, label="plain reuse")
ax.plot(calls, damped, "s-", color="#c0504d", ms=3.4, lw=1.2, label="$\\alpha=0.5$")
ax.set_yscale("log")
ax.set_xlabel("exact transformer calls out of fifty")
ax.set_ylabel("LPIPS against the full run")
ax.set_xticks(calls)
ax.set_yticks([0.1, 0.15, 0.2, 0.3, 0.5])
ax.set_yticklabels(["0.10", "0.15", "0.20", "0.30", "0.50"])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylim(0.075, 0.55)
ax.legend(frameon=False, loc="upper right")
for x, a, b in zip(calls, reuse, damped):
    ax.annotate("", xy=(x, b), xytext=(x, a),
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#c0504d", alpha=0.55))
ax.axvspan(20, 23, color="#c0504d", alpha=0.06, lw=0)
ax.text(21.5, 0.49, "the paper's budget", fontsize=5.9, color="#c0504d", ha="center")
for ext in ("pdf", "png"):
    fig.savefig(f"figures/fig_frontier.{ext}", dpi=300, bbox_inches="tight")
print("wrote figures/fig_frontier.pdf")
