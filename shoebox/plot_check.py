"""Quality check of dataset.npz: produces four annotated figures (English labels and captions).

Usage:  python plot_check.py [dataset.npz] [SHOEBOX.DATA]

Outputs:
  fig1_permeability.png   input fields (what the surrogate gets as input)
  fig2_saturation.png     water saturation maps (a spatial output)
  fig3_pressure.png       reservoir pressure (a spatial output, summarised)
  fig4_wells.png          well curves (water cut, rates, bottom-hole pressure)

The base deck (default SHOEBOX.DATA, if found) is read to draw the well targets and
the injector BHP limit as dashed lines.
"""
import re
import sys
import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = sys.argv[1] if len(sys.argv) > 1 else "dataset.npz"
deck = sys.argv[2] if len(sys.argv) > 2 else "SHOEBOX.DATA"

d = np.load(f)
K = d["K"]                                     # K: (n, nz, ny, nx)
P = d["P"] if "P" in d.files else None          # P, SW: (n, nt, nz, ny, nx), absent if collected with --no-fields
SW = d["SW"] if "SW" in d.files else None
t = d["time_days"] / 365.25                    # years
n, nz, ny, nx = K.shape
many = n > 8                                   # with many runs: one color, transparent lines, no per-run legend
colors = [plt.cm.tab10(0)] * n if many else plt.cm.tab10(np.arange(n) % 10)
alpha = 0.4 if many else 1.0
m_show = min(n, 5)                             # number of map panels to draw
print({k: d[k].shape for k in d.files})

# ---- well targets from the base deck (optional) ----
inj_rate = inj_bhp = prod_rate = prod_bhp = None
if os.path.exists(deck):
    txt = open(deck).read()
    m = re.search(r"WCONINJE\s*\n\s*'?INJ'?\s+'?WATER'?\s+'?OPEN'?\s+'?RATE'?\s+(\S+)\s+\S+\s+(\S+)", txt)
    if m:
        inj_rate, inj_bhp = float(m.group(1)), float(m.group(2))
    m = re.search(r"WCONPROD\s*\n\s*'?PROD'?\s+'?OPEN'?\s+'?ORAT'?\s+(\S+)\s+\S+\s+(\S+)", txt)
    if m:
        prod_rate, prod_bhp = float(m.group(1)), float(m.group(2))
    print("targets from deck:", inj_rate, inj_bhp, prod_rate, prod_bhp)


def caption(fig, text, y=0.01):
    fig.text(0.01, y, textwrap.fill(text, 150), ha="left", va="bottom", fontsize=9, style="italic")


def mark_wells(ax):
    ax.plot(0, 0, marker="^", color="red", ms=9, mec="white", ls="")
    ax.plot(nx - 1, ny - 1, marker="v", color="black", ms=9, mec="white", ls="")


def tidx(year):
    return int(np.argmin(np.abs(t - year)))


# ===================== Figure 1: permeability =====================
fig, ax = plt.subplots(1, m_show, figsize=(3.4 * m_show, 4.6), squeeze=False, constrained_layout=False)
lk = np.log10(K).mean(axis=1)                 # layer average of log10 K: (n, ny, nx)
vmin, vmax = lk.min(), lk.max()
for i in range(m_show):
    im = ax[0, i].imshow(lk[i], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    mark_wells(ax[0, i])
    ax[0, i].set_title(f"Realization {i}", fontsize=11)
    ax[0, i].set_xlabel("Cell index in x")
    ax[0, i].set_ylabel("Cell index in y" if i == 0 else "")
fig.subplots_adjust(left=0.05, right=0.9, bottom=0.2, top=0.86)
cax = fig.add_axes([0.92, 0.3, 0.012, 0.45])
cb = fig.colorbar(im, cax=cax)
cb.set_label("log10 of permeability [mD], layer average")
fig.suptitle("Fig. 1  Input: random permeability fields (one per simulation run)", fontsize=13, y=0.98)
ax[0, 0].legend(handles=[plt.Line2D([], [], marker="^", color="red", ls="", label="Injector (cell 1,1)"),
                         plt.Line2D([], [], marker="v", color="black", ls="", label="Producer (cell 20,20)")],
                loc="upper left", fontsize=8, framealpha=0.9)
caption(fig, "Each panel is one random permeability realization. Bright areas are high permeability (fast flow paths), "
             "dark areas are low permeability (barriers). All realizations share the same mean and spatial correlation, "
             "but the pattern differs. The surrogate model learns the map from these fields to the outputs in Fig. 2-4. "
             f"(First {m_show} of {n} realizations shown.)",
        y=0.0)
fig.savefig("fig1_permeability.png", dpi=120)

# ===================== Figure 2: saturation maps =====================
if SW is not None:
    years = [t[-1] * 0.5, t[-1]]
    fig, ax = plt.subplots(len(years), m_show, figsize=(3.4 * m_show, 3.4 * len(years) + 1), squeeze=False)
    for r, yr in enumerate(years):
        k = tidx(yr)
        for i in range(m_show):
            im = ax[r, i].imshow(SW[i, k].mean(axis=0), origin="lower", cmap="Blues", vmin=0.2, vmax=0.8)
            mark_wells(ax[r, i])
            ax[r, i].set_title(f"Realization {i}, t = {t[k]:.1f} years", fontsize=10)
            ax[r, i].set_xlabel("Cell index in x" if r == len(years) - 1 else "")
            ax[r, i].set_ylabel("Cell index in y" if i == 0 else "")
    fig.subplots_adjust(left=0.05, right=0.9, bottom=0.12, top=0.9)
    cax = fig.add_axes([0.92, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Water saturation Sw [-], layer average")
    fig.suptitle("Fig. 2  Output: water saturation maps at mid and end time", fontsize=13, y=0.98)
    caption(fig, "Dark blue = mostly water (swept by the injected water), white = mostly oil (initial state, Sw close to 0.2). "
                 "The water front moves from the injector (red triangle) towards the producer (black triangle) and follows "
                 "the high-permeability paths in Fig. 1. When the front reaches the producer, water breakthrough occurs "
                 "(see water cut in Fig. 4). " f"(First {m_show} of {n} realizations shown.)", y=0.0)
    fig.savefig("fig2_saturation.png", dpi=120)

# ===================== Figure 3: pressure =====================
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
for i in range(n):
    lab = None if many else f"Realization {i}"
    if P is not None:
        ax[0].plot(t, P[i].mean(axis=(1, 2, 3)), color=colors[i], alpha=alpha, label=lab)
    if "S_FPR" in d.files:
        ax[1].plot(t, d["S_FPR"][i], color=colors[i], alpha=alpha, label=lab)
ax[0].set_title("Grid-average pressure from restart files", fontsize=11)
ax[1].set_title("Field average pressure (FPR) from summary file", fontsize=11)
for a in ax:
    a.set_xlabel("Time [years]")
    a.set_ylabel("Pressure [bar]")
    a.grid(alpha=0.3)
if not many and P is not None:
    ax[0].legend(fontsize=8)
fig.suptitle("Fig. 3  Output: reservoir pressure over time", fontsize=13, y=0.98)
caption(fig, "Average reservoir pressure for each realization. The two panels should agree: they are the same quantity "
             "from two different OPM output files (a consistency check on the data extraction). Pressure first drops because "
             "the producer starts, then rises or falls depending on how easily the injected water can flow. "
             "A sharp change in slope marks water breakthrough or a change of well control.", y=0.0)
fig.subplots_adjust(bottom=0.2, top=0.88)
fig.savefig("fig3_pressure.png", dpi=120)

# ===================== Figure 4: wells =====================
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
panels = [
    (ax[0, 0], "S_WWCT_PROD", "Water cut at producer", "Water cut [fraction]", None),
    (ax[0, 1], "S_WOPR_PROD", "Oil rate at producer", "Oil rate [sm3/day]", prod_rate),
    (ax[0, 2], "S_WWPR_PROD", "Water rate at producer", "Water rate [sm3/day]", None),
    (ax[1, 0], "S_WWIR_INJ", "Water injection rate at injector", "Injection rate [sm3/day]", inj_rate),
    (ax[1, 1], "S_WBHP_INJ", "Bottom-hole pressure at injector", "BHP [bar]", inj_bhp),
    (ax[1, 2], "S_WBHP_PROD", "Bottom-hole pressure at producer", "BHP [bar]", prod_bhp),
]
for a, key, title, ylab, ref in panels:
    if key not in d.files:
        a.set_visible(False)
        continue
    for i in range(n):
        a.plot(t, d[key][i], color=colors[i], alpha=alpha,
               label=None if many else f"Realization {i}")
    if ref is not None:
        a.axhline(ref, color="gray", ls="--", lw=1.2, label="Target / limit in deck")
    a.set_title(title, fontsize=11)
    a.set_xlabel("Time [years]")
    a.set_ylabel(ylab)
    a.grid(alpha=0.3)
    a.margins(y=0.12)                              # headroom so curves sitting on a limit are not glued to the frame
if not many:
    ax[0, 0].legend(fontsize=8)
else:
    fig.text(0.99, 0.985, f"{n} realizations (one line each)", ha="right", va="top", fontsize=9)
fig.suptitle("Fig. 4  Output: well curves (summary vectors)", fontsize=13, y=0.98)
caption(fig, "Water cut is the water fraction of produced liquid: zero until the water front reaches the producer, then rising. "
             "The oil and injection rates should sit on their dashed targets. If the injection rate falls below its target "
             "while the injector BHP sits at its dashed limit, the well has switched from rate control to pressure control "
             "and the target is no longer met. The producer works the same way with its minimum BHP. A rate or pressure can never go "
             "beyond its dashed line, so curves that sit exactly on it are limited by the well constraint, not clipped by the plot.", y=0.0)
fig.subplots_adjust(bottom=0.2, top=0.92, hspace=0.35, wspace=0.28)
fig.savefig("fig4_wells.png", dpi=120)

print("Saved fig1_permeability.png, fig2_saturation.png, fig3_pressure.png, fig4_wells.png")
