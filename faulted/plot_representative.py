import argparse
import importlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

TRIVIAL_PREFIX = "S_WWIR"

GROUPS = {
    "pressures": ("S_FPR", "S_WBHP"),
    "rates": ("S_WOPR", "S_WWCT"),
    "injection_water": ("S_WWIR", "S_WWPR"),
}


def per_run_errors(pred, true, keys):
    use = [j for j, k in enumerate(keys) if not k.startswith(TRIVIAL_PREFIX)]
    num = np.linalg.norm(pred[:, use] - true[:, use], axis=2)
    den = np.linalg.norm(true[:, use], axis=2) + 1e-12
    return (num / den).mean(axis=1)


def pick_runs(err):
    order = np.argsort(err)
    return {"best": int(order[0]), "median": int(order[len(order) // 2]), "worst": int(order[-1])}


def make_group_figure(path, title_prefix, keys, t, true, pred, picks, test_ids, label_fn, group_keys, ncol=2):
    sel = [j for j, k in enumerate(keys) if k.startswith(group_keys)]
    if not sel:
        return False
    ncol = min(ncol, len(sel))
    nrow = int(np.ceil(len(sel) / ncol))
    colors = {"best": "tab:green", "median": "tab:blue", "worst": "tab:red"}
    with plt.rc_context({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11}):
        fig, ax = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 2.9 * nrow + 0.9), squeeze=False)
        for n, j in enumerate(sel):
            a = ax[n // ncol, n % ncol]
            for name, r in picks.items():
                a.plot(t, true[r, j], color=colors[name], lw=2.0)
                a.plot(t, pred[r, j], color=colors[name], ls="--", lw=1.8)
            ttl, ylab = label_fn(keys[j])
            a.set_title(ttl); a.set_xlabel("Time [years]"); a.set_ylabel(ylab); a.grid(alpha=0.3)
        for n in range(len(sel), nrow * ncol):
            ax[n // ncol, n % ncol].set_visible(False)
        handles = []
        for name, r in picks.items():
            handles.append(plt.Line2D([], [], color=colors[name], lw=2.0, label=f"{name} (run {test_ids[r]})"))
        handles.append(plt.Line2D([], [], color="k", lw=2.0, label="OPM Flow"))
        handles.append(plt.Line2D([], [], color="k", lw=1.8, ls="--", label="FNO"))
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.1 if nrow > 1 else 0.2, 1, 1))
        fig.savefig(path, dpi=200)
        plt.close(fig)
    return True


def make_hist(path, err, picks):
    with plt.rc_context({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "legend.fontsize": 12}):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.hist(err, bins=20, color="0.7", edgecolor="k")
        for name, c in (("best", "tab:green"), ("median", "tab:blue"), ("worst", "tab:red")):
            ax.axvline(err[picks[name]], color=c, lw=2, label=name)
        ax.set_xlabel("Error of one test run"); ax.set_ylabel("Number of test runs"); ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset_fault1000.npz")
    ap.add_argument("--module", default="train_fno_fault", help="train_fno_fault (faulted model) or train_fno (shoebox)")
    ap.add_argument("--model", default="fno_fault_model.pt")
    ap.add_argument("--prefix", default="fault")
    a = ap.parse_args()

    T = importlib.import_module(a.module)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ck = torch.load(a.model, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(a.model, map_location=device)
    cfg = ck["config"]
    data = T.load_and_prepare(a.data, False, cfg.get("snap_step", 20), cfg.get("seed", 0))
    n, nz, ny, nx = data["shape"]
    keys, t = data["keys"], data["t_years"]
    model = T.FNOWells(data["X"].shape[1], len(keys) * len(t), ny, nx, 0, cfg["width"], cfg["modes"],
                       cfg["layers"], cfg["pad"]).to(device)
    model.load_state_dict(ck["state_dict"])
    test = np.array(data["test"])
    pred, _ = T.predict(model, data, test, device)
    true = data["C"][test]

    m = T.curve_metrics(pred, true, keys)
    use = [k for k in keys if not k.startswith(TRIVIAL_PREFIX)]
    print(f"Check: mean error over {len(use)} curves = {np.mean([m[k]['rel_L2'] for k in use]):.3f} "
          f"(mean of the pooled error over the test runs)")

    err = per_run_errors(pred, true, keys)
    picks = pick_runs(err)
    q = np.percentile(err, [10, 25, 50, 75, 90])
    lines = [f"Test runs: {len(err)}",
             f"Error of one run: best {err.min():.3f}, 10th percentile {q[0]:.3f}, 25th {q[1]:.3f}, median {q[2]:.3f}, "
             f"75th {q[3]:.3f}, 90th {q[4]:.3f}, worst {err.max():.3f}, mean {err.mean():.3f}",
             "Chosen runs (position in the test set / run number in the data set / error):"]
    for name, r in picks.items():
        lines.append(f"  {name:6s}  {r:3d} / {test[r]:4d} / {err[r]:.3f}")
    text = "\n".join(lines)
    print("\n" + text)
    open(f"{a.prefix}_error_summary.txt", "w").write(text + "\n")
    with open(f"{a.prefix}_per_run_errors.csv", "w") as f:
        f.write("test_position,run_number,error\n")
        for r in range(len(err)):
            f.write(f"{r},{test[r]},{err[r]:.5f}\n")

    make_hist(f"fig_{a.prefix}_error_distribution.png", err, picks)
    for gname, gkeys in GROUPS.items():
        ok = make_group_figure(f"fig_{a.prefix}_bmw_{gname}.png", "",
                               keys, t, true, pred, picks, test, (getattr(T, "label", None) or (lambda k: T.LABELS.get(k, (k, k)))), gkeys)
        if ok:
            print(f"Saved fig_{a.prefix}_bmw_{gname}.png")
    print(f"Saved fig_{a.prefix}_error_distribution.png, {a.prefix}_per_run_errors.csv, {a.prefix}_error_summary.txt")


if __name__ == "__main__":
    main()
