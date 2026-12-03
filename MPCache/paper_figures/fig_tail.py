import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json

d = json.load(open("/tmp/perp.json"))
plt.rcParams.update({"font.size": 7.2, "axes.labelsize": 7.2, "axes.linewidth": 0.6,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8})

fig, ax = plt.subplots(figsize=(3.1, 2.0))
for key, lab, col, ls in (("b21_reuse", "reuse, 21 calls", "#9aa4ad", "-"),
                          ("b21_e05", "damped, 21 calls", "#c0504d", "-"),
                          ("b26_reuse", "reuse, 26 calls", "#9aa4ad", (0, (3, 2))),
                          ("b26_e05", "damped, 26 calls", "#c0504d", (0, (3, 2)))):
    v = np.sort(np.array(d[key]))
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.1, linestyle=ls, label=lab)
ax.axvline(0.25, color="#555555", lw=0.6, ls=":")
ax.text(0.255, 0.93, "0.25", fontsize=6.0, color="#555555")
ax.set_xlabel("LPIPS against the full run, per prompt")
ax.set_ylabel("fraction of prompts")
ax.set_xlim(0.05, 0.45); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="lower right", fontsize=6.0)
for ext in ("pdf", "png"):
    fig.savefig(f"figures/fig_tail.{ext}", dpi=300, bbox_inches="tight")
print("wrote figures/fig_tail.pdf")
