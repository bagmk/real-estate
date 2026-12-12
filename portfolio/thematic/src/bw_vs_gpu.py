# Bandwidth (IP transit, 1998-2010) vs H100 rental price (2023-2026), indexed to 100 at series start.
# Two alignments: (1) years since series start, (2) years from the equipment-supplier stock peak
# (Cisco 2000-03-27 vs NVIDIA 2026-10-06). Data points are transcribed from the cited pages; no interpolation
# is plotted, only used for the correlation numbers.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "figures",
                   "bandwidth_vs_gpu_rental.png")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"

# DrPeering, US IP transit $/Mbps/month (table marked "historical and projected"; page last updated Aug 2010)
bw = pd.Series({1998: 1200, 1999: 800, 2000: 675, 2001: 400, 2002: 200, 2003: 120, 2004: 90,
                2005: 75, 2006: 50, 2007: 25, 2008: 12, 2009: 9.0, 2010: 5.0}, dtype=float)

# H100 $/GPU-hour
# SemiAnalysis one-year contract survey (range midpoints), as reported by rillor.com
contract = pd.Series({"2023-04-01": (2.70 + 3.40) / 2, "2024-11-15": (1.90 + 2.10) / 2,
                      "2025-10-15": 1.70, "2026-03-15": 2.35}, dtype=float)
# Silicon Data SDH100RT neocloud daily index (rillor.com narrative + silicondata.com 30-day table)
sdi = pd.Series({"2025-09-15": 2.13, "2025-12-09": 2.00, "2026-01-06": 2.20, "2026-04-08": 2.47,
                 "2026-05-30": 2.76, "2026-11-10": 3.06, "2026-12-03": 3.21, "2026-12-12": 3.17}, dtype=float)
contract.index = pd.to_datetime(contract.index)
sdi.index = pd.to_datetime(sdi.index)

BASE_GPU = contract.iloc[0]          # 2023 H1 contract midpoint = 100
T0_GPU = contract.index[0]
CISCO_PEAK = pd.Timestamp("2000-03-27")
NVDA_PEAK = pd.Timestamp("2026-10-06")


def yrs(d, ref):
    return (d - ref).days / 365.25


bw_idx = bw / bw.iloc[0] * 100
bw_mid = pd.to_datetime([f"{y}-07-01" for y in bw.index])  # annual figure placed mid-year
gpu_c = contract / BASE_GPU * 100
gpu_s = sdi / BASE_GPU * 100

# ---- correlations (log index), monthly grid, linear interpolation in log space
def interp(xs, ys, grid):
    return np.interp(grid, xs, np.log(ys))

# alignment 1: years since start (bandwidth t = year - 1998; GPU t from 2023-04-01)
comp = pd.concat([contract.loc[:"2025-10-31"], sdi.loc["2025-12-01":]])  # contract, then index
g_t = np.array([yrs(d, T0_GPU) for d in comp.index]); g_y = comp.values / BASE_GPU * 100
b_t = np.array(bw.index - 1998, dtype=float); b_y = bw_idx.values
grid = np.arange(0, g_t.max(), 1 / 12)
lg, lb = interp(g_t, g_y, grid), interp(b_t, b_y, grid)
r_level = np.corrcoef(lg, lb)[0, 1]
k = 12
r_chg = np.corrcoef(lg[k:] - lg[:-k], lb[k:] - lb[:-k])[0, 1]
# alignment 2: years from supplier peak, overlap window only
g_t2 = np.array([yrs(d, NVDA_PEAK) for d in comp.index])
b_t2 = np.array([yrs(d, CISCO_PEAK) for d in bw_mid])
lo, hi = max(g_t2.min(), b_t2.min()), min(g_t2.max(), b_t2.max())
grid2 = np.arange(lo, hi, 1 / 12)
r_level2 = np.corrcoef(interp(g_t2, g_y, grid2), interp(b_t2, b_y, grid2))[0, 1]
print(f"align-by-start: r(log level) {r_level:.2f} over {grid.max():.1f}y; r(12m change) {r_chg:.2f}")
print(f"align-by-peak: overlap {lo:.2f}..{hi:.2f}y, r(log level) {r_level2:.2f}")
print(f"bandwidth 1998->2002 CAGR {(bw[2002]/bw[1998])**(1/4)-1:.1%}; 2002->2010 {(bw[2010]/bw[2002])**(1/8)-1:.1%}")
t_tr = yrs(pd.Timestamp("2025-10-15"), T0_GPU)
print(f"GPU 2023H1->Oct2025 CAGR {(1.70/BASE_GPU)**(1/t_tr)-1:.1%}; contract trough->SDI Dec2026 (mixed measures) {(3.17/1.70)-1:+.1%} in "
      f"{yrs(pd.Timestamp('2026-12-12'), pd.Timestamp('2025-10-15')):.2f}y")

# ---- figure: two panels, shared log y (one axis each, no dual scales)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
fig.patch.set_facecolor("white")


def style(ax):
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks([5, 10, 20, 50, 100, 200])
    ax.set_ylim(4, 260)


def plot_all(ax, xb, xc, xs):
    ax.plot(xb, bw_idx.values, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    ax.plot(xc, gpu_c.values, color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=4)
    ax.plot(xs, gpu_s.values, color=ORANGE, lw=2, ls=(0, (4, 2)), marker="s", ms=6, mec="white", mew=1.5, zorder=4)


# panel 1: years since start
ax = axes[0]; style(ax)
xb = np.array(bw.index - 1998, dtype=float)
xc = np.array([yrs(d, T0_GPU) for d in contract.index]); xs = np.array([yrs(d, T0_GPU) for d in sdi.index])
plot_all(ax, xb, xc, xs)
ax.set_xlim(-0.3, 8.5)
ax.set_xlabel("Years since series start  (bandwidth: 1998 · GPU: 2023 H1)")
ax.set_ylabel("Price index (series start = 100, log scale)")
ax.set_title("A. Aligned by series start", loc="left", color=INK, fontsize=11.5, fontweight="bold")
ax.annotate("IP transit \\$/Mbps\n1998 \\$1,200 → 2010 \\$5", xy=(6, bw_idx[2004]), xytext=(5.2, 30),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=AXIS))
ax.annotate("H100 1-yr contract\n(SemiAnalysis survey)", xy=(xc[1], gpu_c.iloc[1]), xytext=(0.5, 150),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=AXIS))
ax.annotate("H100 neocloud index\n(Silicon Data)", xy=(xs[-1], gpu_s.iloc[-1]), xytext=(3.9, 150),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=AXIS))
ax.text(0.02, 0.03, f"Correlation of log levels over the shared 3.7 years: r = {r_level:.2f}\n"
                    f"Correlation of 12-month changes: r = {r_chg:.2f}",
        transform=ax.transAxes, fontsize=8.5, color=INK2)

# panel 2: years from the equipment-supplier stock peak
ax = axes[1]; style(ax)
xb2 = np.array([yrs(d, CISCO_PEAK) for d in bw_mid])
xc2 = np.array([yrs(d, NVDA_PEAK) for d in contract.index]); xs2 = np.array([yrs(d, NVDA_PEAK) for d in sdi.index])
plot_all(ax, xb2, xc2, xs2)
ax.axvline(0, color=INK2, lw=1, ls=":")
ax.text(0.06, 210, "Supplier stock peak\nCisco 2000-03 · NVIDIA 2026-10", color=INK2, fontsize=8.5, va="top")
ax.set_xlim(-3.8, 4.2)
ax.set_xlabel("Years from equipment-supplier stock peak")
ax.set_title("B. Aligned by Cisco / NVIDIA stock peak", loc="left", color=INK, fontsize=11.5, fontweight="bold")
ax.annotate("Bandwidth kept falling after the peak\n(−41% in 2001, −50% in 2002)", xy=(xb2[3], bw_idx[2001]), xytext=(1.7, 60),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=AXIS))
ax.annotate("Silicon Data H100 index\n+58% y/y: \\$2.00 → \\$3.17\n(Dec-2025 → Dec-2026)", xy=(xs2[-3], gpu_s.iloc[-3]), xytext=(-3.6, 14),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=AXIS))

handles = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", label="Bandwidth: US IP transit \\$/Mbps (DrPeering, annual)"),
           plt.Line2D([], [], color=ORANGE, lw=2, marker="o", label="GPU: H100 1-yr contract \\$/GPU-hr (SemiAnalysis, midpoints)"),
           plt.Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 2)), marker="s", label="GPU: H100 neocloud index \\$/GPU-hr (Silicon Data)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.8, labelcolor=INK2,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Bandwidth prices in the telecom bust vs H100 rental prices today", x=0.01, ha="left",
             color=INK, fontsize=13.5, fontweight="bold")
fig.text(0.01, 0.905, "Both indexed to 100 at series start (1998: \\$1,200/Mbps · 2023 H1: \\$3.05/GPU-hr). "
                      "Bandwidth placed mid-year in panel B. Post-2010 DrPeering values are projections and are omitted.",
         color=INK2, fontsize=8.8, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.9))
fig.savefig(OUT, dpi=200, facecolor="white")
print(f"SDI only Dec2025->Dec2026 {(3.17/2.00)-1:+.1%}")
print("saved", os.path.normpath(OUT))
