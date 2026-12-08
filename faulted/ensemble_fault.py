#!/usr/bin/env python3
"""
ensemble_fault.py  |  Lager, kjorer og samler et ensemble av OPM-kjoringer for
fault-casen (COMPART_V3.DATA). Det som varierer mellom kjoringene er:

   1) permeabiliteten: tilfeldig, romlig korrelert felt rundt lagverdiene
      (500, 80, 700, 150, 400 mD)
   2) faultens tetthet (MULTFLT): trekkes log-uniformt mellom --mult-min og --mult-max

Bruk (i mappen der COMPART_V3.DATA ligger):

    python ensemble_fault.py generate --n 20     # lager runs_fault/run_0000 ...
    python ensemble_fault.py run --jobs 4        # kjorer flow, skriver tid per kjoring
    python ensemble_fault.py collect             # lager dataset_fault.npz
    python ensemble_fault.py all --n 20 --jobs 4

Nyttige valg:
    --base COMPART_V3.DATA   basefil
    --seed 42                grunn-fro (kjoring i far fro = seed + i)
    --sigma 0.5              standardavvik til ln(k) i hvert felt
    --corr 3 3 1             korrelasjonslengde i celler (x y z)
    --mult-min 0.001 --mult-max 0.1
    --fields                 lagre ogsa trykk og vannmetning (tar mye plass)

Krever: numpy, scipy.  For 'collect' ogsa: pip install resdata
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

CASE = "CASE"
LAYER_K = [500.0, 80.0, 700.0, 150.0, 400.0]   # mD, lag 1..5 (som i basefilen)

# Cellestorrelser i basefilen (m), brukes som inputkanaler til FNO senere
_d = np.array([20, 20, 20, 20, 28, 38, 50, 60, 60, 60, 60, 50, 38, 28, 25], dtype=float)
DX = np.concatenate([_d, _d[::-1]])
DY = DX.copy()
FAULT_I = 15            # faulten ligger mellom I=15 og I=16 (1-indeksert)

WELLS_PROD = ["PROD1", "PROD2", "PROD3"]
WELLS_INJ = ["INJ", "INJ2"]
SUMMARY_KEYS = (
    [f"{v}:{w}" for v in ("WOPR", "WWPR", "WWCT", "WBHP") for w in WELLS_PROD]
    + [f"WBHP:{w}" for w in WELLS_INJ]
    + [f"WWIR:{w}" for w in WELLS_INJ]
    + ["FPR"]
)


# --------------------------------------------------------------------------
# Hjelpefunksjoner
# --------------------------------------------------------------------------
def read_dims(deck_text):
    m = re.search(r"DIMENS\s*\n(?:\s*--[^\n]*\n)*\s*(\d+)\s+(\d+)\s+(\d+)", deck_text)
    if not m:
        raise RuntimeError("Fant ikke DIMENS i basefilen")
    return tuple(int(v) for v in m.groups())  # nx, ny, nz


def calibrate_std(shape, sigma_cells, n_cal=200, seed=12345):
    """Standardavvik til et filtrert hvit-stoy-felt (skalerer til ca. enhetsvarians)."""
    rng = np.random.default_rng(seed)
    vals = [gaussian_filter(rng.standard_normal(shape), sigma=sigma_cells, mode="wrap").std()
            for _ in range(n_cal)]
    return float(np.mean(vals))


def make_perm_field(shape_zyx, sigma_cells_zyx, seed, layer_k, sigma_lnk, norm):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape_zyx)
    g = gaussian_filter(noise, sigma=sigma_cells_zyx, mode="wrap") / norm
    base = np.asarray(layer_k, dtype=float)[:, None, None]       # (nz,1,1)
    return base * np.exp(sigma_lnk * g)                          # mD, (nz, ny, nx)


def write_perm_include(path, kx):
    """PERMX = PERMY = k, PERMZ = 0.1 * k.  Eclipse: x raskest, deretter y, sa z."""
    flat = kx.ravel(order="C")

    def block(name, arr):
        lines = [name]
        for i in range(0, arr.size, 10):
            lines.append("  " + " ".join(f"{v:.5g}" for v in arr[i:i + 10]))
        lines.append("/\n")
        return "\n".join(lines)

    with open(path, "w") as f:
        f.write("-- Automatisk generert permeabilitet [mD]\n")
        f.write(block("PERMX", flat))
        f.write(block("PERMY", flat))
        f.write(block("PERMZ", 0.1 * flat))


def make_case_template(base_text):
    """Bytter PERMX/PERMY/PERMZ (flere linjer hver) med INCLUDE, og lar MULTFLT-verdien
    vaere en plassholder @MULT@."""
    pat = r"^{kw}[ \t]*\n.*?/[ \t]*\n"
    out, n = re.subn(pat.format(kw="PERMX"), "INCLUDE\n  'PERM.INC' /\n\n", base_text,
                     count=1, flags=re.M | re.S)
    if n != 1:
        raise RuntimeError("Fant ikke PERMX-blokk i basefilen")
    for kw in ("PERMY", "PERMZ"):
        out, n = re.subn(pat.format(kw=kw), "", out, count=1, flags=re.M | re.S)
        if n != 1:
            raise RuntimeError(f"Fant ikke {kw}-blokk i basefilen")
    out, n = re.subn(r"('FLT1'\s+)[0-9.eE+-]+(\s*/)", r"\g<1>@MULT@\g<2>", out, count=1)
    if n != 1:
        raise RuntimeError("Fant ikke MULTFLT 'FLT1' i basefilen")
    return out


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------
def cmd_generate(a):
    base = Path(a.base)
    base_text = base.read_text()
    nx, ny, nz = read_dims(base_text)
    assert (nx, ny, nz) == (30, 30, 5), "Skriptet er skrevet for 30x30x5"
    shape = (nz, ny, nx)
    sig = (a.corr[2], a.corr[1], a.corr[0])  # (z, y, x)
    norm = calibrate_std(shape, sig)
    template = make_case_template(base_text)

    root = Path(a.runs)
    root.mkdir(exist_ok=True)
    rows = []
    for i in range(a.n):
        d = root / f"run_{i:04d}"
        d.mkdir(exist_ok=True)
        seed = a.seed + i
        rng = np.random.default_rng(10_000_000 + seed)
        mult = float(10 ** rng.uniform(np.log10(a.mult_min), np.log10(a.mult_max)))
        k = make_perm_field(shape, sig, seed, LAYER_K, a.sigma, norm)
        write_perm_include(d / "PERM.INC", k)
        (d / f"{CASE}.DATA").write_text(template.replace("@MULT@", f"{mult:.6g}"))
        np.save(d / "perm.npy", k.astype(np.float32))
        rows.append(dict(run=i, seed=seed, mult=mult,
                         kgeo_field=float(np.exp(np.log(k).mean())),
                         kmin=float(k.min()), kmax=float(k.max())))
    with open(root / "params.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    manifest = dict(created=datetime.now().isoformat(timespec="seconds"), base=str(base),
                    grid=[nx, ny, nz], n=a.n, seed0=a.seed, layer_k=LAYER_K, sigma_lnk=a.sigma,
                    corr_cells_xyz=a.corr, norm=norm, mult_range=[a.mult_min, a.mult_max],
                    flow_version=flow_version())
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Laget {a.n} kjoringer i {root}/ (grid {nx}x{ny}x{nz}). Se {root}/params.csv")
    print(f"MULTFLT: {min(r['mult'] for r in rows):.4g} .. {max(r['mult'] for r in rows):.4g}")


def flow_version():
    try:
        r = subprocess.run(["flow", "--version"], capture_output=True, text=True, timeout=30)
        return (r.stdout or r.stderr).strip().splitlines()[0]
    except Exception:
        return "ukjent"


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def run_one(args):
    d, threads = args
    d = Path(d)
    if (d / "output" / f"{CASE}.UNSMRY").exists():
        return d.name, "hoppet over (ferdig)", 0.0
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.time()
    with open(d / "flow.log", "w") as log:
        r = subprocess.run(["flow", f"{CASE}.DATA", "--output-dir=output"],
                           cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    ok = r.returncode == 0 and (d / "output" / f"{CASE}.UNSMRY").exists()
    if ok:
        (d / "runtime_s.txt").write_text(f"{dt:.1f}\n")
    return d.name, "ok" if ok else f"FEIL (se {d}/flow.log)", dt


def cmd_run(a):
    if shutil.which("flow") is None:
        sys.exit("Fant ikke 'flow' i PATH. Installer OPM Flow forst.")
    dirs = sorted(Path(a.runs).glob("run_*"))
    if not dirs:
        sys.exit("Ingen kjoringer funnet. Kjor 'generate' forst.")
    threads = 1 if a.jobs > 1 else (os.cpu_count() or 1)
    jobs = [(str(d), threads) for d in dirs]
    times = []
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for name, status, dt in ex.map(run_one, jobs):
            print(f"{name}: {status}" + (f"  ({dt:.0f} s)" if dt else ""), flush=True)
            if dt:
                times.append(dt)
    if times:
        print(f"\nGjennomsnittlig tid per kjoring: {np.mean(times):.1f} s "
              f"(min {min(times):.1f}, maks {max(times):.1f}); totalt {time.time() - t_all:.0f} s "
              f"med {a.jobs} parallelle jobber")


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------
def read_tstep_grid(deck_text):
    """Leser ALLE TSTEP-blokker (dekket har flere) og gir rapporttidene i dager, med t = 0."""
    text = re.sub(r"--[^\n]*", "", deck_text)
    blocks = re.findall(r"^TSTEP[ \t]*\n(.*?)/", text, re.S | re.M)
    if not blocks:
        raise RuntimeError("Fant ikke TSTEP i basefilen")
    steps = []
    for b in blocks:
        for tok in b.split():
            if "*" in tok:
                n, dt = tok.split("*")
                steps += [float(dt)] * int(n)
            else:
                steps.append(float(tok))
    return np.concatenate([[0.0], np.cumsum(steps)])


def read_run(d, shape, tgrid, with_fields=False):
    from resdata.summary import Summary

    out = Path(d) / "output"
    smry = Summary(str(out / f"{CASE}.SMSPEC"))
    time_ = np.asarray(smry.numpy_vector("TIME"), dtype=float)
    s = {}
    for k in SUMMARY_KEYS:
        try:
            v = np.asarray(smry.numpy_vector(k), dtype=float)
        except Exception:
            v = np.zeros_like(time_)          # brønn ikke definert enna -> 0
        s[k] = np.interp(tgrid, time_, v).astype(np.float32)
    fields = {}
    if with_fields:
        from resdata.resfile import ResdataFile
        rst = ResdataFile(str(out / f"{CASE}.UNRST"))
        for kw in ("PRESSURE", "SWAT"):
            count = getattr(rst, "num_named_kw", None) or getattr(rst, "num_named_kws")
            n = count(kw)
            fields[kw] = np.stack([np.asarray(rst.iget_named_kw(kw, i).numpy_view(), dtype=np.float32)
                                   .reshape(shape) for i in range(n)])
    return s, fields


def cmd_collect(a):
    base_text = Path(a.base).read_text()
    nx, ny, nz = read_dims(base_text)
    shape = (nz, ny, nx)
    tgrid = read_tstep_grid(base_text)
    params = {}
    pf = Path(a.runs) / "params.csv"
    if pf.exists():
        with open(pf) as f:
            for r in csv.DictReader(f):
                params[int(r["run"])] = float(r["mult"])
    dirs = [d for d in sorted(Path(a.runs).glob("run_*"))
            if (d / "output" / f"{CASE}.UNSMRY").exists()]
    if not dirs:
        sys.exit("Ingen ferdige kjoringer funnet.")
    K, MULT, P, SW, SM, ids = [], [], [], [], {}, []
    for d in dirs:
        s, f = read_run(d, shape, tgrid, with_fields=a.fields)
        i = int(d.name.split("_")[1])
        K.append(np.load(d / "perm.npy"))
        MULT.append(params[i])
        if a.fields:
            P.append(f["PRESSURE"]); SW.append(f["SWAT"])
        for k, v in s.items():
            SM.setdefault(k, []).append(v)
        ids.append(i)
    for name, lst in SM.items():
        lens = {len(x) for x in lst}
        if len(lens) != 1:
            sys.exit(f"Ulik antall tidssteg i {name}: {sorted(lens)}")
    arrays = dict(run_id=np.array(ids), K=np.stack(K), mult=np.array(MULT, dtype=np.float32),
                  time_days=tgrid.astype(np.float32),
                  dx=DX.astype(np.float32), dy=DY.astype(np.float32), fault_i=np.int32(FAULT_I),
                  **{f"S_{k.replace(':', '_')}": np.stack(v) for k, v in SM.items()})
    if a.fields:
        arrays["P"] = np.stack(P)
        arrays["SW"] = np.stack(SW)
    bad = [k for k, v in arrays.items() if k.startswith("S_") and not np.isfinite(v).all()]
    if bad:
        print("ADVARSEL: NaN/inf i", bad)
    np.savez_compressed(a.out, **arrays)
    print(f"Lagret {a.out}: {len(ids)} kjoringer, K{arrays['K'].shape}, "
          f"{len(SM)} kurver, {len(tgrid)} tidspunkter")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["generate", "run", "collect", "all"])
    p.add_argument("--base", default="COMPART_V3.DATA")
    p.add_argument("--runs", default="runs_fault")
    p.add_argument("--out", default="dataset_fault.npz")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--corr", type=float, nargs=3, default=[3, 3, 1], metavar=("CX", "CY", "CZ"))
    p.add_argument("--mult-min", type=float, default=0.001)
    p.add_argument("--mult-max", type=float, default=0.1)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--fields", action="store_true", help="lagre ogsa trykk og vannmetning (mye plass)")
    a = p.parse_args()
    if a.step in ("generate", "all"):
        cmd_generate(a)
    if a.step in ("run", "all"):
        cmd_run(a)
    if a.step in ("collect", "all"):
        cmd_collect(a)


if __name__ == "__main__":
    main()
