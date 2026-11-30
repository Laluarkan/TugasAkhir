"""
run_benchmarks_repeated.py
--------------------------
Menjalankan benchmark_coldstart.py dan benchmark_analytic.py BERGANTIAN sebanyak N kali
(default 3), lalu mengagregasi hasilnya. Tujuannya: waktu komputasi pada satu run dapat
berubah 1,5-4x akibat beban sistem, sehingga yang dilaporkan adalah rata-rata antar-run
beserta simpangan baku ANTAR-RUN (ukuran keterulangan yang sebenarnya).

Cara pakai (dari root repo, di PowerShell di luar IDE, CoppeliaSim DITUTUP):
    python run_benchmarks_repeated.py            # 3 run
    python run_benchmarks_repeated.py 5          # 5 run

Hasil:
    runs/<n>_result_coldstart.csv, runs/<n>_result_analytic.csv   (mentah tiap run)
    result_coldstart.csv, result_analytic.csv                     (agregat; dibaca make_figures_10_12.py)
Kolom agregat:
    waktu_ms_mean            = rata-rata dari rata-rata tiap run
    waktu_ms_std             = simpangan baku antar-run (ddof=1)
    waktu_ms_std_dalam_run   = rata-rata simpangan baku di dalam run (arti SD pada protokol lama)
Opsi: --only analytic | coldstart   (menjalankan satu skrip saja, untuk uji)
"""
import csv
import os
import shutil
import subprocess
import sys

import numpy as np

SCRIPTS = [("benchmark_coldstart.py", "result_coldstart.csv"),
           ("benchmark_analytic.py", "result_analytic.csv")]
KEY = ("jalur", "bagian", "metode")
FIRST_RUN_COLS = ("galat_akhir_mm", "galat_NN_mm", "failsafe")  # nilai deterministik: ambil run 1


def read(f):
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def aggregate(all_runs):
    """all_runs: list (per run) berisi list baris dict. Mengembalikan baris agregat."""
    cols = list(all_runs[0][0].keys())
    index = [{tuple(r[k] for k in KEY): r for r in run} for run in all_runs]
    out = []
    for key in index[0]:
        rows = [ix[key] for ix in index if key in ix]
        agg = {k: v for k, v in zip(KEY, key)}
        for c in cols:
            if c in KEY:
                continue
            vals = np.array([num(r.get(c)) for r in rows])
            if c in FIRST_RUN_COLS:
                agg[c] = rows[0].get(c, "")
            elif c == "waktu_ms_mean":
                agg[c] = np.nanmean(vals)
                agg["waktu_ms_std"] = np.nanstd(vals, ddof=1) if np.isfinite(vals).sum() > 1 else 0.0
            elif c == "waktu_ms_std":
                agg["waktu_ms_std_dalam_run"] = np.nanmean(vals) if np.isfinite(vals).any() else ""
            else:
                agg[c] = np.nanmean(vals) if np.isfinite(vals).any() else ""
        out.append(agg)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_runs = int(args[0]) if args else 3
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    scripts = [s for s in SCRIPTS if (only is None or only in s[0])]
    os.makedirs("runs", exist_ok=True)
    collected = {csvname: [] for _, csvname in scripts}

    for r in range(1, n_runs + 1):
        for script, csvname in scripts:
            print(f"\n##### RUN {r}/{n_runs}: {script} #####", flush=True)
            subprocess.run([sys.executable, script], check=True)
            shutil.copy(csvname, os.path.join("runs", f"{r}_{csvname}"))
            collected[csvname].append(read(csvname))

    for _, csvname in scripts:
        agg = aggregate(collected[csvname])
        fields = list(agg[0].keys())
        with open(csvname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(agg)
        print(f"\nAgregat ({n_runs} run) tersimpan: {csvname}")

    print("\nRingkasan waktu (ms): rata-rata ± SD antar-run")
    for _, csvname in scripts:
        for row in read(csvname):
            if row.get("waktu_ms_mean", "") != "":
                print(f"  {row['jalur']:<9}{row['bagian']:<17}{row['metode']:<13}"
                      f"{float(row['waktu_ms_mean']):.4f} ± {float(row['waktu_ms_std']):.4f}")


if __name__ == "__main__":
    main()