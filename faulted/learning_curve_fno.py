#!/usr/bin/env python3
"""
learning_curve_fno.py  |  How does the test error change with the number of training simulations?

Trains the FNO of train_fno_fault.py on 50, 100, 200, 400 and 800 training runs and compares it with the
ridge baseline for the same training subsets. The validation set (100 runs) and the test set (100 runs) are the
same for every training size, and they are the same as in train_fno_fault.py (same seed, same split).

Put this file in the same folder as train_fno_fault.py and dataset_fault1000.npz, then run:

    python learning_curve_fno.py --data dataset_fault1000.npz

Results are written after every training size, so an interrupted run can be resumed by running the same
command again (sizes that are already done are skipped).

Output:
    learning_curve.json         test errors for every training size (FNO and ridge)
    fig_learning_curve.png      error as a function of the number of training runs
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import torch

import train_fno_fault as T

TRIVIAL = ("S_WWIR_INJ", "S_WWIR_INJ2")      # injection rates sit on their target, so the relative error is tiny anyway


def summarize(pred, true, keys, t):
    """Mean relative L2 over curves (all curves and without the two injection rates) and breakthrough errors."""
    m = T.curve_metrics(pred, true, keys)
    rel = {k: m[k]["rel_L2"] for k in keys}
    out = {"rel_L2_all17": float(np.mean(list(rel.values()))),
           "rel_L2_15": float(np.mean([v for k, v in rel.items() if k not in TRIVIAL])),
           "per_curve": rel, "breakthrough_MAE_years": {}}
    for w in ("PROD1", "PROD2"):
        j = keys.index(f"S_WWCT_{w}")
        bt_true = T.breakthrough_times(true[:, j], t)
        out["breakthrough_MAE_years"][w] = float(np.mean(np.abs(T.breakthrough_times(pred[:, j], t) - bt_true)))
    return out


def make_figure(res, path):
    sizes = sorted(int(k) for k in res)
    fno = [res[str(n)]["fno"]["rel_L2_15"] for n in sizes]
    rdg = [res[str(n)]["ridge"]["rel_L2_15"] for n in sizes]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(sizes, fno, "o-", label="FNO")
    ax[0].plot(sizes, rdg, "s-", label="Ridge baseline")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xticks(sizes); ax[0].set_xticklabels(sizes); ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].set_xlabel("Number of training simulations"); ax[0].set_ylabel("Mean relative L2 error (test set)")
    ax[0].set_title("Mean over 15 production curves"); ax[0].grid(alpha=0.3, which="both"); ax[0].legend()
    for a, w in zip(ax[1:], ("PROD1", "PROD2")):
        a.plot(sizes, [res[str(n)]["fno"]["breakthrough_MAE_years"][w] for n in sizes], "o-", label="FNO")
        a.plot(sizes, [res[str(n)]["ridge"]["breakthrough_MAE_years"][w] for n in sizes], "s-", label="Ridge baseline")
        a.set_xscale("log"); a.set_xticks(sizes); a.set_xticklabels(sizes); a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel("Number of training simulations"); a.set_ylabel("Mean absolute error [years]")
        a.set_title(f"Water breakthrough time, {w}"); a.grid(alpha=0.3, which="both"); a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset_fault1000.npz")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400, 800])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=8)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="learning_curve.json")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = T.load_and_prepare(a.data, False, 20, a.seed)       # same split and same normalization as train_fno_fault.py
    n, nz, ny, nx = data["shape"]
    keys, t = data["keys"], data["t_years"]
    nk, nt = len(keys), len(t)
    full_train = np.array(data["train"])
    true = data["C"][data["test"]]
    print(f"runs: {n}  (train pool {len(full_train)}, val {len(data['val'])}, test {len(data['test'])})  device: {device}")

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for ntr in a.sizes:
        if str(ntr) in res:
            print(f"n_train = {ntr}: already done, skipping")
            continue
        if ntr > len(full_train):
            print(f"n_train = {ntr}: larger than the training pool ({len(full_train)}), skipping")
            continue
        t0 = time.time()
        print(f"\n===== n_train = {ntr} =====")
        d = dict(data)
        d["train"] = full_train[:ntr]                           # nested subsets: 50 is part of 100, and so on
        ridge_pred = T.ridge_baseline(d)

        torch.manual_seed(a.seed); np.random.seed(a.seed)
        model = T.FNOWells(d["X"].shape[1], nk * nt, ny, nx, 0, a.width, a.modes, a.layers, a.pad).to(device)
        args = SimpleNamespace(epochs=a.epochs, batch=a.batch, lr=a.lr, weight_decay=a.weight_decay,
                               patience=a.patience, aux_weight=0.5)
        hist = T.train(model, d, args, device)
        fno_pred, _ = T.predict(model, d, d["test"], device)

        res[str(ntr)] = {"fno": summarize(fno_pred, true, keys, t), "ridge": summarize(ridge_pred, true, keys, t),
                         "epochs_run": int(len(hist)), "minutes": round((time.time() - t0) / 60, 1)}
        json.dump(res, open(a.out, "w"), indent=2)
        r = res[str(ntr)]
        print(f"n_train = {ntr}:  FNO {r['fno']['rel_L2_15']:.4f}   ridge {r['ridge']['rel_L2_15']:.4f}   "
              f"(mean relative L2 over 15 curves)   [{r['minutes']} min, {r['epochs_run']} epochs]")
        make_figure(res, "fig_learning_curve.png")

    print("\nn_train   FNO relL2   ridge relL2   FNO bt PROD1/PROD2 [yr]   ridge bt PROD1/PROD2 [yr]")
    for k in sorted(res, key=int):
        r = res[k]
        print(f"{int(k):7d}   {r['fno']['rel_L2_15']:9.4f}   {r['ridge']['rel_L2_15']:11.4f}   "
              f"{r['fno']['breakthrough_MAE_years']['PROD1']:.3f} / {r['fno']['breakthrough_MAE_years']['PROD2']:.3f}"
              f"{'':14s}{r['ridge']['breakthrough_MAE_years']['PROD1']:.3f} / {r['ridge']['breakthrough_MAE_years']['PROD2']:.3f}")
    print("\nSaved learning_curve.json and fig_learning_curve.png")


if __name__ == "__main__":
    main()
