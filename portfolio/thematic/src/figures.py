"""Two figures for the thematic study. Run after thematic.py."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "output", "tables")
FIG = os.path.join(HERE, "..", "output", "figures")
SURF, INK2, GRID = "#fcfcfb", "#52514e", "#e4e3df"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9.5, "axes.titleweight": "bold", "legend.frameon": False})

RC = pd.read_csv(os.path.join(TAB, "candidates_theme_risk_contrib.csv"), index_col=0)
cols = ["Core", "AI platform", "AI compute", "ANT", "Security", "Power infra"]
RC = RC[cols] * 100
fig, ax = plt.subplots(figsize=(9, 3.6))
left = np.zeros(len(RC))
for c, col in zip(cols, PAL):
    ax.barh(RC.index, RC[c], left=left, color=col, edgecolor=SURF, lw=2, label=c)
    for i, v in enumerate(RC[c]):
        if v >= 6:
            ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="#0b0b0b")
    left += RC[c].values
ax.invert_yaxis()
ax.set_xlabel("Share of portfolio risk (%), model covariance incl. assumed ANT")
ax.set_title("Where the risk comes from, by theme")
ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.savefig(os.path.join(FIG, "theme_risk_contribution.png"), dpi=150, bbox_inches="tight")

WF = pd.read_csv(os.path.join(TAB, "walkforward_oos_2021q4_2026.csv"), index_col=0)
keep = ["Equal weight", "Risk parity (ERC)", "Min variance", "Max Sharpe, historical mean", "CIBR", "VTI", "QQQ", "ARKK"]
W = WF.loc[keep]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for i, (k, r) in enumerate(W.iterrows()):
    col = PAL[i % len(PAL)] if i < 4 else "#9a9893"
    ax.scatter(-r.MaxDD * 100, r.CAGR * 100, s=60, color=col, edgecolor=SURF, lw=1.5, zorder=3)
    ax.annotate(k, (-r.MaxDD * 100, r.CAGR * 100), xytext=(6, -3), textcoords="offset points", fontsize=8)
ax.set_xlabel("Max drawdown (%)")
ax.set_ylabel("CAGR (%)")
ax.set_title("Walk-forward 2021-10..2026-11: selection rules vs ETFs")
fig.savefig(os.path.join(FIG, "walkforward_rules.png"), dpi=150, bbox_inches="tight")
print("ok")
