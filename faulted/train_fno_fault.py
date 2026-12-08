"""train_fno_fault.py: FNO surrogate for the FAULT case (COMPART_V3.DATA, 5 wells, 15 years).

Task:   permeability field (5 layers, 30 x 30) + fault transmissibility + grid geometry
        ->  17 well curves over time (oil rate, water cut, BHP for PROD1-3, BHP and rate for INJ/INJ2, field pressure).
        i.e. every S_* vector stored in dataset_fault.npz by ensemble_fault.py.

Input channels (11):  5 x standardized log10 K (one per layer, standardized per layer),
                      x and y (physical position, 0..1), dx and dy (cell sizes, standardized),
                      log10 of the fault multiplier (constant over the map),
                      a fault mask (1 in the two cell columns on each side of the fault).

Model:  2D FNO over (y, x), layers as channels.  Fourier layers extract features from the permeability
        map; a small head turns the feature map into the time series.  Optionally the same network also
        predicts Sw/P maps (--aux-fields) as an auxiliary task that can help it learn the physics.
        A ridge-regression baseline on the raw permeability values is trained and reported for comparison.

Install (inside your venv):   pip install torch matplotlib numpy
Usage:
    python train_fno_fault.py                                   # defaults: dataset_fault.npz, 300 epochs
    python train_fno_fault.py --data dataset_fault100.npz --epochs 100
    python train_fno_fault.py --help

Outputs:
    fno_fault_model.pt            weights + normalization statistics
    fno_fault_metrics.json        test errors (FNO and ridge baseline), per curve
    fig_fault_training.png        loss curves and per-curve test error, FNO vs baseline
    fig_fault_prediction.png      true vs predicted production profiles for test realizations
"""
import argparse
import json
import textwrap
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

VAR = {"WOPR": ("Oil rate", "Oil rate [sm3/day]"), "WWPR": ("Water rate", "Water rate [sm3/day]"),
       "WWCT": ("Water cut", "Water cut [fraction]"), "WBHP": ("BHP", "BHP [bar]"),
       "WWIR": ("Injection rate", "Injection rate [sm3/day]"), "FPR": ("Field pressure", "Pressure [bar]")}


def label(key):
    """S_WOPR_PROD1 -> ('Oil rate PROD1', 'Oil rate [sm3/day]')"""
    parts = key.replace("S_", "").split("_")
    ttl, yl = VAR.get(parts[0], (parts[0], parts[0]))
    return (ttl + " " + " ".join(parts[1:])).strip(), yl


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    """Fourier layer: FFT -> multiply the lowest (m1 x m2) modes by learned complex weights -> inverse FFT."""

    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.cout, self.m1, self.m2 = cout, m1, m2
        scale = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)                                  # (B, C, H, W//2+1)
        out = torch.zeros(B, self.cout, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.m1, H // 2)
        m2 = min(self.m2, W // 2 + 1)
        out[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(H, W))


class FNOWells(nn.Module):
    """FNO trunk + head for time series (and optionally a field head)."""

    def __init__(self, cin, n_curve, ny, nx, n_field=0, width=32, modes=8, nlayers=4, pad=4, hidden=256):
        super().__init__()
        self.pad = pad
        self.n_field = n_field
        self.lift = nn.Conv2d(cin, width, 1)                      # P: lifting
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(nlayers)])
        self.skip = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(nlayers)])   # W: local path
        self.reduce = nn.Conv2d(width, 8, 1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * ny * nx, hidden), nn.GELU(),
                                  nn.Linear(hidden, n_curve))     # feature map -> time series
        if n_field:
            self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, n_field, 1))

    def forward(self, x):
        x = self.lift(x)
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode="replicate")      # reduces wrap-around from the FFT
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + w(x)
            if i < len(self.spec) - 1:
                x = F.gelu(x)
        if self.pad:
            x = x[..., self.pad:-self.pad, self.pad:-self.pad]
        curves = self.head(F.gelu(self.reduce(x)))
        fields = self.proj(x) if self.n_field else None
        return curves, fields


# --------------------------------------------------------------------------
# Data (numpy only)
# --------------------------------------------------------------------------
def load_and_prepare(path, aux_fields, snap_step, seed):
    d = np.load(path)
    K = d["K"]                                    # (n, nz, ny, nx)
    n, nz, ny, nx = K.shape
    if n < 3:
        raise SystemExit(f"Need at least 3 runs to split into train/val/test, found {n}. "
                         "Generate more runs with ensemble.py first.")
    keys = sorted(k for k in d.files if k.startswith("S_"))
    C = np.stack([d[k] for k in keys], axis=1).astype(np.float32)       # (n, nkeys, nt)
    t_years = d["time_days"] / 365.25

    logk = np.log10(K).astype(np.float32)
    mult = d["mult"].astype(np.float32)
    dx, dy = d["dx"].astype(np.float32), d["dy"].astype(np.float32)
    fault_i = int(d["fault_i"])                                         # fault between cell fault_i and fault_i+1 (1-based)
    xc = (np.cumsum(dx) - dx / 2) / dx.sum()                            # physical cell centres, scaled to 0..1
    yc = (np.cumsum(dy) - dy / 2) / dy.sum()
    gx, gy = np.meshgrid(xc, yc, indexing="xy")                         # (ny, nx)
    ddx = np.broadcast_to(dx[None, :], (ny, nx)); ddy = np.broadcast_to(dy[:, None], (ny, nx))
    ddx = (ddx - ddx.mean()) / ddx.std(); ddy = (ddy - ddy.mean()) / ddy.std()
    fmask = np.zeros((ny, nx), dtype=np.float32); fmask[:, fault_i - 2:fault_i + 2] = 1.0
    geo = np.stack([gx, gy, ddx, ddy, fmask]).astype(np.float32)        # (5, ny, nx)
    lm = np.log10(mult)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(1, int(round(0.1 * n)))
    n_val = max(1, int(round(0.1 * n)))
    test, val, train = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]

    x_mean = logk[train].mean(axis=(0, 2, 3), keepdims=True)           # per layer: layers have different mean K
    x_std = logk[train].std(axis=(0, 2, 3), keepdims=True) + 1e-8
    m_mean, m_std = float(lm[train].mean()), float(lm[train].std() + 1e-8)
    mch = np.broadcast_to(((lm - m_mean) / m_std)[:, None, None, None], (n, 1, ny, nx))
    geo_b = np.broadcast_to(geo[None], (n,) + geo.shape)
    X = np.concatenate([(logk - x_mean) / x_std, geo_b[:, :2], geo_b[:, 2:4], mch, geo_b[:, 4:5]],
                       axis=1).astype(np.float32)                         # 5 + 2 + 2 + 1 + 1 = 11 channels

    c_mean = C[train].mean(axis=(0, 2))                                   # per curve (nkeys,)
    c_std = np.maximum(C[train].std(axis=(0, 2)), 1e-6)
    Cn = (C - c_mean[None, :, None]) / c_std[None, :, None]

    c_min, c_max = C[train].min(axis=(0, 2)), C[train].max(axis=(0, 2))     # physical range seen in training
    # (curve, time) pairs that are exactly zero in EVERY training run, e.g. a well that has not opened yet.
    # Predictions there are forced to zero (the schedule is known, so the surrogate should not guess).
    zero_mask = np.abs(C[train]).max(axis=0) == 0                           # (nkeys, nt)
    out = dict(X=X, C=C, Cn=Cn.reshape(n, -1), c_mean=c_mean, c_std=c_std, c_min=c_min, c_max=c_max, zero_mask=zero_mask,
               keys=keys, t_years=t_years,
               train=train, val=val, test=test, logk=logk, shape=(n, nz, ny, nx),
               x_mean=x_mean, x_std=x_std, m_mean=m_mean, m_std=m_std,
               lm=lm, aux=aux_fields)

    if aux_fields:
        SW, P = d["SW"], d["P"]
        nt = SW.shape[1]
        idx = list(range(snap_step, nt, snap_step))
        if (nt - 1) not in idx:
            idx.append(nt - 1)
        Y = np.stack([SW[:, idx], P[:, idx]], axis=1).reshape(n, 2 * len(idx) * nz, ny, nx).astype(np.float32)
        y_mean = Y[train].mean(axis=(0, 2, 3), keepdims=True)
        y_std = np.maximum(Y[train].std(axis=(0, 2, 3), keepdims=True), 1e-6)
        out.update(Y=Y, Yn=(Y - y_mean) / y_std, y_mean=y_mean, y_std=y_std,
                   snap_idx=idx, snap_years=t_years[idx])
    return out


def pooled_rel_l2(pred, true):
    """norm(pred - true) / norm(true), pooled over all test samples and times (robust to all-zero samples)."""
    return float(np.sqrt(((pred - true) ** 2).sum()) / (np.sqrt((true ** 2).sum()) + 1e-12))


def curve_metrics(pred, true, keys):
    """pred, true: (n_test, nkeys, nt) in physical units."""
    m = {}
    for j, k in enumerate(keys):
        m[k] = {"rel_L2": pooled_rel_l2(pred[:, j], true[:, j]),
                "RMSE": float(np.sqrt(np.mean((pred[:, j] - true[:, j]) ** 2)))}
    return m


def breakthrough_times(wcut, t, thr=0.05):
    """Time [years] when the water cut first exceeds thr (linear interpolation). wcut: (n, nt).
    Runs that never reach thr get the end time (censored)."""
    out = []
    for w in wcut:
        idx = np.where(w > thr)[0]
        if len(idx) == 0:
            out.append(t[-1])
        elif idx[0] == 0:
            out.append(t[0])
        else:
            i = idx[0]
            f = (thr - w[i - 1]) / max(w[i] - w[i - 1], 1e-12)
            out.append(t[i - 1] + f * (t[i] - t[i - 1]))
    return np.array(out)


def denorm_curves(flat, data, nk):
    arr = np.asarray(flat).reshape(len(flat), nk, -1)
    arr = arr * data["c_std"][None, :, None] + data["c_mean"][None, :, None]
    # keep predictions inside the range seen in training (e.g. no negative water cut, BHP within well limits)
    arr = np.clip(arr, data["c_min"][None, :, None], data["c_max"][None, :, None])
    return np.where(data["zero_mask"][None], 0.0, arr)


def ridge_baseline(data):
    """Ridge regression from the flattened (standardized) log-permeability to the standardized curves."""
    n, nz = data["shape"][0], data["shape"][1]
    Xk = data["X"][:, :nz].reshape(n, -1).astype(np.float64)
    mcol = 10.0 * ((data["lm"] - data["m_mean"]) / data["m_std"])[:, None]   # fault multiplier as one extra feature
    Xf = np.concatenate([Xk, mcol], axis=1)
    Yf = data["Cn"].astype(np.float64)
    tr, va, te = data["train"], data["val"], data["test"]
    Xc = Xf - Xf[tr].mean(axis=0)
    ym = Yf[tr].mean(axis=0)
    best, best_pred = 1e30, None
    for alpha in 10.0 ** np.arange(-2, 6):
        A = Xc[tr] @ Xc[tr].T + alpha * np.eye(len(tr))                   # dual form: n x n system
        W = Xc[tr].T @ np.linalg.solve(A, Yf[tr] - ym)
        err = np.mean((Xc[va] @ W + ym - Yf[va]) ** 2)
        if err < best:
            best, best_pred = err, Xc[te] @ W + ym
    return denorm_curves(best_pred, data, len(data["keys"]))


def split_channels(arr, nsnap, nz):
    n, _, ny, nx = arr.shape
    return arr.reshape(n, 2, nsnap, nz, ny, nx)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(model, data, args, device):
    X = torch.tensor(data["X"]); Cn = torch.tensor(data["Cn"])
    Yn = torch.tensor(data["Yn"]) if data["aux"] else None
    tr, va = data["train"], data["val"]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, hist, since_best = 1e30, None, [], 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            opt.zero_grad()
            curves, fields = model(X[b].to(device))
            loss = F.mse_loss(curves, Cn[b].to(device))
            if fields is not None:
                loss = loss + args.aux_weight * F.mse_loss(fields, Yn[b].to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            vc, _ = model(X[va].to(device))
            vloss = F.mse_loss(vc, Cn[va].to(device)).item()           # selection on the curves only
        hist.append((tot / len(tr), vloss))
        if vloss < best:
            best, since_best = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        if ep == 1 or ep % max(1, args.epochs // 20) == 0:
            print(f"epoch {ep:4d}/{args.epochs}  train {hist[-1][0]:.4e}  val(curves) {vloss:.4e}  "
                  f"best val {best:.4e}  ({time.time() - t0:.0f} s)")
        if args.patience and since_best >= args.patience:
            print(f"Early stopping at epoch {ep}: no validation improvement for {args.patience} epochs.")
            break
    model.load_state_dict(best_state)
    return np.array(hist)


def predict(model, data, idx, device):
    model.eval()
    with torch.no_grad():
        curves, fields = model(torch.tensor(data["X"][idx]).to(device))
    c = denorm_curves(curves.cpu().numpy(), data, len(data["keys"]))
    f = None
    if fields is not None:
        f = fields.cpu().numpy() * data["y_std"] + data["y_mean"]
    return c, f


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def caption(fig, text, y=0.0):
    fig.text(0.01, y, textwrap.fill(text, 150), ha="left", va="bottom", fontsize=9, style="italic")


def make_figures(data, hist, pred, metrics_fno, metrics_base):
    keys = data["keys"]
    te = data["test"]
    true = data["C"][te]
    t = data["t_years"]
    nk = len(keys)

    # ---- training figure ----
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    ep = np.arange(1, len(hist) + 1)
    ax[0].semilogy(ep, hist[:, 0], label="Training")
    ax[0].semilogy(ep, hist[:, 1], label="Validation (curves)")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MSE on standardized curves"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Training curves")
    x = np.arange(nk); w = 0.38
    ax[1].bar(x - w / 2, [metrics_fno[k]["rel_L2"] for k in keys], w, label="FNO")
    ax[1].bar(x + w / 2, [metrics_base[k]["rel_L2"] for k in keys], w, label="Ridge baseline")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([k.replace("S_", "").replace("_", "\n") for k in keys], fontsize=7, rotation=90)
    ax[1].set_ylabel("Relative L2 error (test set)"); ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("Test error per production curve")
    fig.suptitle("FNO surrogate for production profiles: training and test error", fontsize=13, y=0.98)
    caption(fig, "Left: a validation curve close to the training curve means the model generalizes; a large gap means "
                 "overfitting (more simulation runs help). Right: relative L2 error = norm(prediction - truth) / norm(truth) "
                 "over all test realizations and times, for the FNO and for a simple linear (ridge) baseline. The FNO should "
                 "beat the baseline, especially on nonlinear curves such as water cut. Curves that are nearly constant "
                 "(e.g. a rate sitting on its target) get a small relative error trivially.", y=0.0)
    fig.subplots_adjust(bottom=0.22, top=0.84)
    fig.savefig("fig_fault_training.png", dpi=120)

    # ---- production profile figure ----
    ncol = 4
    nrow = int(np.ceil(nk / ncol))
    height = 3.6 * nrow + 1.4
    fig, ax = plt.subplots(nrow, ncol, figsize=(5 * ncol, height), squeeze=False)
    m = min(4, len(te))
    colors = plt.cm.tab10(np.arange(m))
    for j, k in enumerate(keys):
        a = ax[j // ncol, j % ncol]
        for r in range(m):
            a.plot(t, true[r, j], color=colors[r], lw=1.8, label=f"OPM, run {te[r]}" if j == 0 else None)
            a.plot(t, pred[r, j], color=colors[r], ls="--", lw=1.6, label="FNO" if (j == 0 and r == 0) else None)
        ttl, ylab = label(k)
        a.set_title(ttl, fontsize=10); a.set_xlabel("Time [years]"); a.set_ylabel(ylab); a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7)
    for j in range(nk, nrow * ncol):
        ax[j // ncol, j % ncol].set_visible(False)
    fig.suptitle("Production profiles for unseen test realizations: simulator (solid) vs FNO (dashed)",
                 fontsize=13, y=0.99)
    caption(fig, "Each color is one realization that the model never saw during training. Solid lines are the OPM simulation, "
                 "dashed lines are the FNO prediction from the permeability field alone. Look for the timing of water "
                 "breakthrough in the water cut: getting the breakthrough time right is the most important accuracy "
                 "requirement for a surrogate used in optimization.", y=0.0)
    fig.subplots_adjust(bottom=1.1 / height, top=0.92, hspace=0.45, wspace=0.3)
    fig.savefig("fig_fault_prediction.png", dpi=120)


def make_field_figure(data, pred_fields):
    n, nz, ny, nx = data["shape"]
    nsnap = len(data["snap_idx"])
    yrs = data["snap_years"]
    te = data["test"]
    true = split_channels(data["Y"][te], nsnap, nz)
    pred = split_channels(pred_fields, nsnap, nz)
    m = min(3, len(te))
    fig, ax = plt.subplots(m, 4, figsize=(15, 3.6 * m + 1), squeeze=False)
    for r in range(m):
        lk = data["logk"][te[r]].mean(axis=0)
        s_true, s_pred = true[r, 0, -1].mean(axis=0), pred[r, 0, -1].mean(axis=0)
        panels = [(lk, "viridis", "log10 K [mD]", f"Input: permeability (run {te[r]})", None),
                  (s_true, "Blues", "Sw [-]", "Simulator (OPM)", (0.2, 0.8)),
                  (s_pred, "Blues", "Sw [-]", "FNO prediction", (0.2, 0.8)),
                  (np.abs(s_pred - s_true), "Reds", "|error| in Sw [-]", "Absolute error", None)]
        for c, (img, cm, lab, ttl, lim) in enumerate(panels):
            kw = dict(vmin=lim[0], vmax=lim[1]) if lim else {}
            im = ax[r, c].imshow(img, origin="lower", cmap=cm, **kw)
            ax[r, c].set_title(ttl, fontsize=10)
            ax[r, c].set_xlabel("Cell index in x"); ax[r, c].set_ylabel("Cell index in y" if c == 0 else "")
            fig.colorbar(im, ax=ax[r, c], fraction=0.046, pad=0.04).set_label(lab, fontsize=8)
    fig.suptitle(f"Auxiliary task: water saturation at t = {yrs[-1]:.1f} years (layer average)", fontsize=13, y=0.99)
    caption(fig, "The same network also predicts saturation maps. This is an auxiliary task meant to help it learn the "
                 "flow physics; the main target is the production profiles.", y=0.0)
    fig.subplots_adjust(bottom=0.12, top=0.9, hspace=0.4, wspace=0.4)
    fig.savefig("fig_fields_prediction.png", dpi=120)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset_fault.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularization")
    ap.add_argument("--patience", type=int, default=40, help="stop if validation does not improve for N epochs (0 = off)")
    ap.add_argument("--width", type=int, default=32, help="channels in the Fourier layers")
    ap.add_argument("--modes", type=int, default=8, help="Fourier modes kept per direction (k_max)")
    ap.add_argument("--layers", type=int, default=4, help="number of Fourier layers")
    ap.add_argument("--pad", type=int, default=4, help="boundary padding in cells (0 = none)")
    ap.add_argument("--aux-fields", action="store_true", help="also predict Sw and P maps (auxiliary task)")
    ap.add_argument("--aux-weight", type=float, default=0.5, help="weight of the field loss")
    ap.add_argument("--snap-step", type=int, default=20, help="field snapshots: every Nth time step")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.aux_fields and "SW" not in np.load(a.data).files:
        raise SystemExit("--aux-fields needs P and SW in the dataset, but it was collected with --no-fields.")
    data = load_and_prepare(a.data, a.aux_fields, a.snap_step, a.seed)
    n, nz, ny, nx = data["shape"]
    keys = data["keys"]
    nk, nt = len(keys), len(data["t_years"])
    print(f"runs: {n}  (train {len(data['train'])}, val {len(data['val'])}, test {len(data['test'])})")
    print(f"curves ({nk}): {keys}   time points: {nt}   device: {device}")
    if len(data["train"]) < 50:
        print("NOTE: fewer than 50 training runs. Expect poor generalization; this is fine for a pipeline test.")

    n_field = data["Yn"].shape[1] if a.aux_fields else 0
    model = FNOWells(data["X"].shape[1], nk * nt, ny, nx, n_field, a.width, a.modes, a.layers, a.pad).to(device)
    print(f"input channels: {data['X'].shape[1]}")
    print(f"forced-zero points (wells not yet open etc.): {int(data['zero_mask'].sum())} of {data['zero_mask'].size}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    base = ridge_baseline(data)
    hist = train(model, data, a, device)
    pred, pred_fields = predict(model, data, data["test"], device)

    true = data["C"][data["test"]]
    m_fno = curve_metrics(pred, true, keys)
    m_base = curve_metrics(base, true, keys)
    print(f"\n{'curve':14s} {'FNO relL2':>10s} {'ridge relL2':>12s} {'FNO RMSE':>10s}")
    for k in keys:
        print(f"{k.replace('S_', ''):14s} {m_fno[k]['rel_L2']:10.4f} {m_base[k]['rel_L2']:12.4f} {m_fno[k]['RMSE']:10.4g}")
    bt = {}
    for w in ("PROD1", "PROD2"):
        kk = f"S_WWCT_{w}"
        if kk not in keys:
            continue
        j = keys.index(kk)
        t = data["t_years"]
        bt_true = breakthrough_times(true[:, j], t)
        bt[w] = {"FNO_MAE_years": float(np.mean(np.abs(breakthrough_times(pred[:, j], t) - bt_true))),
                 "ridge_MAE_years": float(np.mean(np.abs(breakthrough_times(base[:, j], t) - bt_true))),
                 "true_range_years": [float(bt_true.min()), float(bt_true.max())]}
        print(f"\nWater breakthrough time at {w} (water cut > 0.05), mean absolute error on test set:")
        print(f"  FNO   {bt[w]['FNO_MAE_years']:.3f} years     ridge {bt[w]['ridge_MAE_years']:.3f} years     "
              f"(true range {bt[w]['true_range_years'][0]:.1f} to {bt[w]['true_range_years'][1]:.1f} years)")
    json.dump({"n_train": int(len(data["train"])), "n_val": int(len(data["val"])), "n_test": int(len(data["test"])),
               "fno": m_fno, "ridge_baseline": m_base, "breakthrough": bt}, open("fno_fault_metrics.json", "w"), indent=2)
    torch.save({"state_dict": model.state_dict(), "config": vars(a), "keys": keys,
                "x_mean": data["x_mean"], "x_std": data["x_std"],
                "m_mean": data["m_mean"], "m_std": data["m_std"],
                "c_mean": data["c_mean"], "c_std": data["c_std"]}, "fno_fault_model.pt")
    make_figures(data, hist, pred, m_fno, m_base)
    if a.aux_fields:
        make_field_figure(data, pred_fields)
    print("\nSaved fno_fault_model.pt, fno_fault_metrics.json, fig_fault_training.png, fig_fault_prediction.png"
          + (", fig_fields_prediction.png" if a.aux_fields else ""))


if __name__ == "__main__":
    main()
