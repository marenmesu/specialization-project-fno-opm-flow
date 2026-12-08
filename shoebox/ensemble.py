#!/usr/bin/env python3
"""
ensemble.py  |  Genererer, kjorer og samler et ensemble av OPM-kjoringer
der KUN permeabiliteten varierer (tilfeldig, romlig korrelert felt).

Bruk (i samme mappe som SHOEBOX.DATA):

    python ensemble.py generate --n 20      # lager runs/run_0000 ... med CASE.DATA og PERM.INC
    python ensemble.py run                  # kjorer flow pa alle kjoringer som ikke er ferdige
    python ensemble.py collect              # leser resultatene og lager dataset.npz
    python ensemble.py all --n 20           # alt over etter hverandre

Nyttige valg:
    --jobs 4         antall flow-kjoringer samtidig
    --seed 42        grunn-frø (kjoring i far frø = seed + i)
    --sigma 0.5      standardavvik til ln(k) i hvert felt
    --corr 3 3 1     korrelasjonslengde i celler (x y z)
    --kgeo 100       geometrisk middel av permeabilitet [mD]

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
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

CASE = "CASE"


# --------------------------------------------------------------------------
# Hjelpefunksjoner
# --------------------------------------------------------------------------
def read_dims(deck_text):
    m = re.search(r"DIMENS\s*\n(?:\s*--[^\n]*\n)*\s*(\d+)\s+(\d+)\s+(\d+)", deck_text)
    if not m:
        raise RuntimeError("Fant ikke DIMENS i basefilen")
    return tuple(int(v) for v in m.groups())  # nx, ny, nz


def calibrate_std(shape, sigma_cells, n_cal=200, seed=12345):
    """Standardavvik til et filtrert hvit-stoy-felt. Brukes til a skalere hvert felt
    til omtrent enhetsvarians UTEN a standardisere hvert enkelt felt
    (da beholder vi variasjonen i gjennomsnitt mellom realiseringer)."""
    rng = np.random.default_rng(seed)
    vals = [gaussian_filter(rng.standard_normal(shape), sigma=sigma_cells, mode="wrap").std()
            for _ in range(n_cal)]
    return float(np.mean(vals))


def make_perm_field(shape_zyx, sigma_cells_zyx, seed, kgeo, sigma_lnk, norm):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape_zyx)
    g = gaussian_filter(noise, sigma=sigma_cells_zyx, mode="wrap") / norm
    return kgeo * np.exp(sigma_lnk * g)  # mD, form (nz, ny, nx)


def write_perm_include(path, kx):
    """PERMX = PERMY = k, PERMZ = 0.1 * k.  Eclipse: x raskest, deretter y, sa z."""
    flat = kx.ravel(order="C")  # (nz, ny, nx) C-orden => x raskest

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


def make_case_deck(base_text):
    """Bytter ut PERMX/PERMY/PERMZ-blokkene i basefilen med en INCLUDE."""
    pat = r"^{kw}[ \t]*\n[^\n]*?/[ \t]*\n"
    out, n = re.subn(pat.format(kw="PERMX"), "INCLUDE\n  'PERM.INC' /\n", base_text, flags=re.M)
    if n != 1:
        raise RuntimeError("Fant ikke noyaktig ett PERMX-blokk i basefilen")
    for kw in ("PERMY", "PERMZ"):
        out, n = re.subn(pat.format(kw=kw), "", out, flags=re.M)
        if n != 1:
            raise RuntimeError(f"Fant ikke noyaktig ett {kw}-blokk i basefilen")
    return out


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------
def cmd_generate(a):
    base = Path(a.base)
    base_text = base.read_text()
    nx, ny, nz = read_dims(base_text)
    shape = (nz, ny, nx)
    sig = (a.corr[2], a.corr[1], a.corr[0])  # (z, y, x)
    norm = calibrate_std(shape, sig)
    case_text = make_case_deck(base_text)

    root = Path(a.runs)
    root.mkdir(exist_ok=True)
    rows = []
    for i in range(a.n):
        d = root / f"run_{i:04d}"
        d.mkdir(exist_ok=True)
        seed = a.seed + i
        k = make_perm_field(shape, sig, seed, a.kgeo, a.sigma, norm)
        write_perm_include(d / "PERM.INC", k)
        (d / f"{CASE}.DATA").write_text(case_text)
        np.save(d / "perm.npy", k.astype(np.float32))
        rows.append(dict(run=i, seed=seed, kgeo_field=float(np.exp(np.log(k).mean())),
                         kmin=float(k.min()), kmax=float(k.max())))
    with open(root / "params.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    manifest = dict(created=datetime.now().isoformat(timespec="seconds"), base=str(base),
                    grid=[nx, ny, nz], n=a.n, seed0=a.seed, kgeo=a.kgeo, sigma_lnk=a.sigma,
                    corr_cells_xyz=a.corr, norm=norm, flow_version=flow_version())
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Laget {a.n} kjoringer i {root}/  (grid {nx}x{ny}x{nz}). Se {root}/params.csv")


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
        return d.name, "hoppet over (ferdig)"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    with open(d / "flow.log", "w") as log:
        r = subprocess.run(["flow", f"{CASE}.DATA", "--output-dir=output"],
                           cwd=d, stdout=log, stderr=subprocess.STDOUT, env=env)
    ok = r.returncode == 0 and (d / "output" / f"{CASE}.UNSMRY").exists()
    return d.name, "ok" if ok else f"FEIL (se {d}/flow.log)"


def cmd_run(a):
    if shutil.which("flow") is None:
        sys.exit("Fant ikke 'flow' i PATH. Installer OPM Flow forst.")
    dirs = sorted(Path(a.runs).glob("run_*"))
    if not dirs:
        sys.exit("Ingen kjoringer funnet. Kjor 'generate' forst.")
    threads = 1 if a.jobs > 1 else 0  # 0 = la OpenMP velge selv
    jobs = [(str(d), threads or os.cpu_count()) for d in dirs]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for name, status in ex.map(run_one, jobs):
            print(f"{name}: {status}")


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------
SUMMARY_KEYS = ["WOPR:PROD", "WWPR:PROD", "WWCT:PROD", "WBHP:PROD", "WBHP:INJ", "WWIR:INJ", "FPR"]


def read_tstep_grid(deck_text):
    """Leser TSTEP fra dekket og gir rapporttidene i dager, inkludert t = 0."""
    m = re.search(r"^TSTEP[ \t]*\n(.*?)/", deck_text, re.S | re.M)
    if not m:
        raise RuntimeError("Fant ikke TSTEP i basefilen")
    steps = []
    for tok in re.sub(r"--[^\n]*", "", m.group(1)).split():
        if "*" in tok:
            n, dt = tok.split("*")
            steps += [float(dt)] * int(n)
        else:
            steps.append(float(tok))
    return np.concatenate([[0.0], np.cumsum(steps)])


def read_run(d, shape, tgrid, with_fields=True):
    from resdata.resfile import ResdataFile
    from resdata.summary import Summary

    out = Path(d) / "output"
    smry = Summary(str(out / f"{CASE}.SMSPEC"))
    # OPM skriver ett summary-punkt per tidssteg (ikke bare per rapportsteg),
    # og antall delsteg varierer mellom kjoringer. Interpoler til felles tidsgrid.
    time = np.asarray(smry.numpy_vector("TIME"), dtype=float)
    s = {k: np.interp(tgrid, time, np.asarray(smry.numpy_vector(k), dtype=float)).astype(np.float32)
         for k in SUMMARY_KEYS}

    fields = {}
    if not with_fields:
        return s, fields
    rst = ResdataFile(str(out / f"{CASE}.UNRST"))
    for kw in ("PRESSURE", "SWAT"):
        count = getattr(rst, "num_named_kw", None) or getattr(rst, "num_named_kws")
        n = count(kw)
        fields[kw] = np.stack([np.asarray(rst.iget_named_kw(kw, i).numpy_view(), dtype=np.float32)
                               .reshape(shape) for i in range(n)])  # (T, nz, ny, nx)
    return s, fields


def cmd_collect(a):
    base_text = Path(a.base).read_text()
    nx, ny, nz = read_dims(base_text)
    shape = (nz, ny, nx)
    tgrid = read_tstep_grid(base_text)
    dirs = [d for d in sorted(Path(a.runs).glob("run_*"))
            if (d / "output" / f"{CASE}.UNSMRY").exists()]
    if not dirs:
        sys.exit("Ingen ferdige kjoringer funnet.")
    K, P, SW, SM, ids = [], [], [], {}, []
    for d in dirs:
        s, f = read_run(d, shape, tgrid, with_fields=not a.no_fields)
        K.append(np.load(d / "perm.npy"))
        if not a.no_fields:
            P.append(f["PRESSURE"]); SW.append(f["SWAT"])
        for k, v in s.items():
            SM.setdefault(k, []).append(v)
        ids.append(int(d.name.split("_")[1]))
    # alle kjoringer ma ha like mange tidssteg
    checks = list(SM.items()) if a.no_fields else [("PRESSURE", P), ("SWAT", SW), *SM.items()]
    for name, lst in checks:
        lens = {len(x) for x in lst}
        if len(lens) != 1:
            sys.exit(f"Ulik antall tidssteg i {name}: {sorted(lens)}")
    if not a.no_fields and len(P[0]) != len(tgrid):
        print(f"ADVARSEL: restart har {len(P[0])} tidssteg, summary-grid har {len(tgrid)}. "
              "Sjekk om P/SW inkluderer starttilstanden.")
    arrays = dict(run_id=np.array(ids), K=np.stack(K), time_days=tgrid.astype(np.float32),
                  **{f"S_{k.replace(':', '_')}": np.stack(v) for k, v in SM.items()})
    if not a.no_fields:
        arrays["P"] = np.stack(P)
        arrays["SW"] = np.stack(SW)
    np.savez_compressed(a.out, **arrays)
    pshape = arrays["P"].shape if "P" in arrays else "ikke lagret (--no-fields)"
    print(f"Lagret {a.out}: {len(ids)} kjoringer, K{arrays['K'].shape}, P{pshape}, "
          f"summary-grid {len(tgrid)} tidspunkter")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["generate", "run", "collect", "all"])
    p.add_argument("--base", default="SHOEBOX.DATA")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="dataset.npz")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kgeo", type=float, default=100.0)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--corr", type=float, nargs=3, default=[3, 3, 1], metavar=("CX", "CY", "CZ"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--no-fields", action="store_true",
                   help="lagre bare K og well-kurver (ikke P og SW). Sparer mye minne ved mange kjoringer")
    a = p.parse_args()
    if a.step in ("generate", "all"):
        cmd_generate(a)
    if a.step in ("run", "all"):
        cmd_run(a)
    if a.step in ("collect", "all"):
        cmd_collect(a)


if __name__ == "__main__":
    main()
