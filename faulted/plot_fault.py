#!/usr/bin/env python3
"""
plot_fault.py  |  Check plots for the fault ensemble.

    python plot_fault.py                      # reads dataset_fault.npz, writes fig_fault_*.png
    python plot_fault.py --data dataset_fault1000.npz --nshow 8
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_fault.npz")
ap.add_argument("--nshow", type=int, default=4)
a = ap.parse_args()

D = np.load(a.data)
t = D["time_days"] / 365.25
n = len(D["run_id"])
mult = D["mult"]
show = np.arange(min(a.nshow, n))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(show)))
print(f"{n} runs, {len(t)} time points, fault multiplier {mult.min():.4g}..{mult.max():.4g}")


def ax_plot(ax, key, title, unit):
    for c, i in zip(cols, show):
        ax.plot(t, D[f"S_{key}"][i], color=c, lw=1.4, label=f"run {D['run_id'][i]}  mult={mult[i]:.3g}")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(unit)
    ax.grid(alpha=0.3)
    ax.axvline(3, color="grey", ls=":", lw=1)      # INJ2 + PROD2 open
    ax.axvline(8, color="grey", ls=":", lw=1)      # PROD3 opens


# 1) producers
NAMES = {"WOPR": ("Oil rate", "Oil rate [sm3/day]"), "WWCT": ("Water cut", "Water cut [fraction]"),
         "WBHP": ("Bottom-hole pressure", "BHP [bar]")}
fig, axs = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
for r, v in enumerate(["WOPR", "WWCT", "WBHP"]):
    for c, w in enumerate(["PROD1", "PROD2", "PROD3"]):
        ax_plot(axs[r, c], f"{v}_{w}", f"{NAMES[v][0]} {w}", NAMES[v][1])
for ax in axs[-1]:
    ax.set_xlabel("Time [years]")
axs[0, 0].legend(fontsize=7)
fig.suptitle("Producers (dotted lines: new wells open at year 3 and year 8)")
fig.tight_layout()
fig.savefig("fig_fault_prod.png", dpi=130)

# 2) injectors and field
fig, axs = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
ax_plot(axs[0, 0], "WWIR_INJ", "Injection rate INJ", "Rate [sm3/day]")
ax_plot(axs[0, 1], "WWIR_INJ2", "Injection rate INJ2", "Rate [sm3/day]")
ax_plot(axs[0, 2], "FPR", "Field average pressure", "Pressure [bar]")
ax_plot(axs[1, 0], "WBHP_INJ", "Bottom-hole pressure INJ", "BHP [bar]")
ax_plot(axs[1, 1], "WBHP_INJ2", "Bottom-hole pressure INJ2", "BHP [bar]")
for c, i in zip(cols, show):
    tot = D["S_WOPR_PROD1"][i] + D["S_WOPR_PROD2"][i] + D["S_WOPR_PROD3"][i]
    axs[1, 2].plot(t, tot, color=c, lw=1.4)
axs[1, 2].set_title("Total oil rate (3 producers)", fontsize=10)
axs[1, 2].set_ylabel("Rate [sm3/day]"); axs[1, 2].grid(alpha=0.3)
for ax in axs[-1]:
    ax.set_xlabel("Time [years]")
fig.tight_layout()
fig.savefig("fig_fault_inj.png", dpi=130)

# 3) permeability per layer for the shown runs, with the fault as a red line
nz = D["K"].shape[1]
fig, axs = plt.subplots(len(show), nz, figsize=(2.6 * nz, 2.4 * len(show)), squeeze=False)
fi = int(D["fault_i"]) - 0.5
for r, i in enumerate(show):
    for k in range(nz):
        ax = axs[r, k]
        ax.imshow(np.log10(D["K"][i, k]), origin="lower", cmap="viridis")
        ax.axvline(fi, color="red", lw=1)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(f"Layer {k + 1}", fontsize=9)
    axs[r, 0].set_ylabel(f"run {D['run_id'][i]}\nmult={mult[i]:.3g}", fontsize=8)
fig.suptitle("log10 permeability (mD) per layer; red line = fault")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("fig_fault_K.png", dpi=130)

# 4) summary: cumulative oil per producer and final water cut
dt = np.diff(D["time_days"], prepend=0.0)
print("\nrun   mult      oil PROD1 / PROD2 / PROD3 (1e3 sm3)   final water cut PROD1")
for i in show:
    cum = [float((D[f"S_WOPR_{w}"][i] * dt).sum()) / 1e3 for w in ("PROD1", "PROD2", "PROD3")]
    print(f"{D['run_id'][i]:>3}  {mult[i]:.4f}   " + "  ".join(f"{c:9.0f}" for c in cum)
          + f"   {D['S_WWCT_PROD1'][i, -1]:.2f}")
print("\nSaved fig_fault_prod.png, fig_fault_inj.png, fig_fault_K.png")
