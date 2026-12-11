import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import train_fno_fault as T
import learning_curve_fno as L


def mean_curve_reference(data, sizes):
    keys, t = data["keys"], data["t_years"]
    true = data["C"][data["test"]]
    full_train = np.array(data["train"])
    out = {}
    for n in sizes:
        mean_curve = data["C"][full_train[:n]].mean(axis=0, keepdims=True)
        pred = np.repeat(mean_curve, len(true), axis=0)
        out[n] = L.summarize(pred, true, keys, t)
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset_fault1000.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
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
    ap.add_argument("--seed0-file", default="learning_curve.json", help="results of seed 0 from learning_curve_fno.py")
    ap.add_argument("--out", default="learning_curve_seeds.json")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = T.load_and_prepare(a.data, False, 20, 0)
    n, nz, ny, nx = data["shape"]
    keys, t = data["keys"], data["t_years"]
    nk, nt = len(keys), len(t)
    full_train = np.array(data["train"])
    true = data["C"][data["test"]]
    print(f"runs: {n}  (train pool {len(full_train)}, val {len(data['val'])}, test {len(data['test'])})  device: {device}")

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for seed in a.seeds:
        res.setdefault(str(seed), {})
        for ntr in a.sizes:
            if str(ntr) in res[str(seed)]:
                print(f"seed {seed}, n_train = {ntr}: already done, skipping")
                continue
            if ntr > len(full_train):
                print(f"seed {seed}, n_train = {ntr}: larger than the training pool, skipping")
                continue
            t0 = time.time()
            print(f"\n===== seed {seed}, n_train = {ntr} =====")
            d = dict(data)
            d["train"] = full_train[:ntr]
            torch.manual_seed(seed); np.random.seed(seed)
            model = T.FNOWells(d["X"].shape[1], nk * nt, ny, nx, 0, a.width, a.modes, a.layers, a.pad).to(device)
            args = SimpleNamespace(epochs=a.epochs, batch=a.batch, lr=a.lr, weight_decay=a.weight_decay,
                                   patience=a.patience, aux_weight=0.5)
            hist = T.train(model, d, args, device)
            pred, _ = T.predict(model, d, d["test"], device)
            res[str(seed)][str(ntr)] = {"fno": L.summarize(pred, true, keys, t),
                                        "epochs_run": int(len(hist)), "minutes": round((time.time() - t0) / 60, 1)}
            json.dump(res, open(a.out, "w"), indent=2)
            r = res[str(seed)][str(ntr)]["fno"]
            print(f"seed {seed}, n_train = {ntr}:  FNO {r['rel_L2_15']:.4f}  "
                  f"bt PROD1 {r['breakthrough_MAE_years']['PROD1']:.3f}  PROD2 {r['breakthrough_MAE_years']['PROD2']:.3f}")


    all_seeds = {s: v for s, v in res.items()}
    if os.path.exists(a.seed0_file):
        s0 = json.load(open(a.seed0_file))
        all_seeds["0"] = {k: {"fno": v["fno"]} for k, v in s0.items()}
    ridge = None
    if os.path.exists(a.seed0_file):
        ridge = {k: v["ridge"] for k, v in json.load(open(a.seed0_file)).items()}
    ref = mean_curve_reference(data, a.sizes)

    lines = []
    lines.append(f"Seeds included: {sorted(all_seeds, key=int)}   (test set: {len(true)} runs, the same for all seeds)")
    lines.append("")
    lines.append("n_train | FNO mean rel. L2 (mean +- std) | FNO bt PROD1 [yr] | FNO bt PROD2 [yr] | "
                 "ridge rel. L2 | ridge bt PROD1/PROD2 | mean-curve ref. rel. L2 | ref. bt PROD1/PROD2")
    for ntr in a.sizes:
        vals = [all_seeds[s][str(ntr)]["fno"] for s in sorted(all_seeds, key=int) if str(ntr) in all_seeds[s]]
        if not vals:
            continue
        rel = np.array([v["rel_L2_15"] for v in vals])
        b1 = np.array([v["breakthrough_MAE_years"]["PROD1"] for v in vals])
        b2 = np.array([v["breakthrough_MAE_years"]["PROD2"] for v in vals])
        sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
        rg = ridge[str(ntr)] if ridge and str(ntr) in ridge else None
        rg_txt = (f"{rg['rel_L2_15']:.3f} | {rg['breakthrough_MAE_years']['PROD1']:.2f}/"
                  f"{rg['breakthrough_MAE_years']['PROD2']:.2f}") if rg else "n/a | n/a"
        rf = ref[ntr]
        lines.append(f"{ntr:7d} | {rel.mean():.3f} +- {sd(rel):.3f} (n={len(rel)}) | {b1.mean():.2f} +- {sd(b1):.2f} | "
                     f"{b2.mean():.2f} +- {sd(b2):.2f} | {rg_txt} | {rf['rel_L2_15']:.3f} | "
                     f"{rf['breakthrough_MAE_years']['PROD1']:.2f}/{rf['breakthrough_MAE_years']['PROD2']:.2f}")
    text = "\n".join(lines)
    print("\n" + text)
    open("learning_curve_seeds.txt", "w").write(text + "\n")
    print("\nSaved learning_curve_seeds.json and learning_curve_seeds.txt")


if __name__ == "__main__":
    main()
