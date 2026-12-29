"""Figures from the files n100.npz, n400.npz, n800.npz written by overlap_sim.py.

fig_max.pdf     distribution function of max O_ii / N^1.5 with the two candidate limits
fig_pair.pdf    distribution function of (overlap of the nearest neighbour) / (largest overlap)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                            "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.1})
data = {N: np.load("n%d.npz" % N)["rows"] for N in (100, 400, 800)}
styles = {100: (":", "0.55"), 400: ("--", "0.35"), 800: ("-.", "0.15")}

y = np.linspace(0.05, 2.0, 400)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for N, r in data.items():
    m = np.sort(r[:, 0])
    ls, col = styles[N]
    ax.plot(y, np.searchsorted(m, y, side="right") / m.size, ls=ls, color=col, label=r"$N=%d$" % N)
ax.plot(y, np.exp(-1 / (12 * y ** 2)), color="black", label=r"$e^{-1/(12y^2)}$")
ax.plot(y, np.exp(-1 / (6 * y ** 2)), color="black", lw=0.6, ls=(0, (6, 2)), label=r"$e^{-1/(6y^2)}$")
ax.set_xlabel(r"$y$")
ax.set_ylabel(r"$\mathbb{P}(M_N\leq yN^{3/2})$")
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_xlim(0, 2)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig("fig_max.pdf", metadata={"CreationDate": None})

fig, ax = plt.subplots(figsize=(5.2, 3.0))
t = np.linspace(0, 1, 400)
for N, r in data.items():
    q = np.sort(r[:, 1])
    ls, col = styles[N]
    ax.plot(t, np.searchsorted(q, t, side="right") / q.size, ls=ls, color=col, label=r"$N=%d$" % N)
ax.set_xlabel(r"$t$")
ax.set_ylabel("fraction of matrices with ratio at most $t$")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig("fig_pair.pdf", metadata={"CreationDate": None})

for N, r in data.items():
    m = r[:, 0]
    print("N", N, "samples", len(r))
    for v in (0.25, 0.5, 1.0, 2.0):
        print("  y %.2f  P(max<=y) %.4f  limit %.4f  independent %.4f" % (v, np.mean(m <= v), np.exp(-1 / (12 * v * v)), np.exp(-1 / (6 * v * v))))
    print("  partner ratio median %.3f  quartiles %.3f %.3f  share above 0.5: %.3f" % (np.median(r[:, 1]), *np.quantile(r[:, 1], [0.25, 0.75]), np.mean(r[:, 1] > 0.5)))
    print("  second largest is the neighbour: %.3f  median gap*N^.75 %.3f  median |lambda|^2 %.3f" % (np.mean(np.isclose(r[:, 1], r[:, 4])), np.median(r[:, 2]), np.median(r[:, 3])))
    big = r[m >= 1.0]
    print("  among max>=1: n %d, partner ratio median %.3f, median gap*N^.75 %.3f" % (len(big), np.median(big[:, 1]), np.median(big[:, 2])))
    print("  neighbour also above y, given max above y, for y = 0.25, 0.5, 1:", [round(float(np.mean(m[m > v] * r[m > v, 1] > v)), 3) for v in (0.25, 0.5, 1.0)])
