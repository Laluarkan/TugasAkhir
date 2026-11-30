"""
make_figures_10_12.py
---------------------
Membuat Gambar 10 (galat per langkah), Gambar 11 (MAE & RMSE), Gambar 12 (iterasi & waktu)
dan MENCETAK nilai untuk mengisi Tabel 5 ([isi] MAE/RMSE/galat maks) serta Tabel 6 (waktu analitik).

Letakkan di root repo (tempat file error_*.npy berada), lalu:
    python make_figures_10_12.py

Berkas yang dibaca (jika ada):
  error_dh_targets_lurus.npy, error_jac_targets_lurus.npy, error_hybrid_targets_lurus.npy
  error_dh_targets_lengkung.npy, error_jac_targets_lengkung.npy, error_hybrid_targets_lengkung.npy
  result_coldstart.csv      (keluaran benchmark_coldstart.py)
  result_analytic.csv       (keluaran benchmark_analytic.py)
Satuan galat pada file .npy adalah meter; skrip mengonversi ke mm.
Ganti LANG = "id" menjadi "en" untuk versi bahasa Inggris.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG = "id"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

L = {
    "id": {"dh": "Analitik DH", "jac": "Jacobian DLS", "hyb": "Hybrid IK",
           "lurus": "Jalur lurus", "lengkung": "Jalur lengkung",
           "step": "Langkah (waypoint ke-)", "err": "Galat posisi (mm)",
           "mae": "MAE (mm)", "rmse": "RMSE (mm)",
           "it": "Rata-rata jumlah iterasi", "tm": "Waktu komputasi (ms, skala log)",
           "A": "A. Waypoint\npertama", "B": "B. Seluruh\njalur (per target)", "C": "C. Semua titik\ncold-start",
           "last": "waypoint terakhir\n(singular)"},
    "en": {"dh": "Analytic DH", "jac": "Jacobian DLS", "hyb": "Hybrid IK",
           "lurus": "Straight path", "lengkung": "Curved path",
           "step": "Step (waypoint no.)", "err": "Position error (mm)",
           "mae": "MAE (mm)", "rmse": "RMSE (mm)",
           "it": "Mean number of iterations", "tm": "Computation time (ms, log scale)",
           "A": "A. First\nwaypoint", "B": "B. Whole path\n(per target)", "C": "C. All points\ncold-start",
           "last": "last waypoint\n(singular)"},
}[LANG]
COL = {"dh": "#1f4e9c", "jac": "#2e8b57", "hyb": "#f28e2b"}
PATHS = {"lurus": "targets_lurus", "lengkung": "targets_lengkung"}


def dec(x, nd=1):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if LANG == "id" else s


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("OK:", name)


# ---------------------------------------------------------------- data galat
def load_errors():
    E = {}
    for p, base in PATHS.items():
        for m in ("dh", "jac", "hybrid"):
            f = f"error_{m}_{base}.npy"
            if os.path.exists(f):
                E[(p, "hyb" if m == "hybrid" else m)] = np.load(f).ravel() * 1000.0
            else:
                print("! tidak ada:", f)
    return E


def stats_and_print(E):
    print("\n=== NILAI UNTUK TABEL 5 (mm) ===")
    print(f"{'Jalur':<10}{'Metode':<14}{'N':>4}{'MAE':>8}{'RMSE':>8}{'Maks':>8}{'langkah maks':>14}")
    S = {}
    for p in PATHS:
        for m in ("dh", "jac", "hyb"):
            if (p, m) not in E:
                continue
            e = E[(p, m)]
            S[(p, m)] = (e.mean(), np.sqrt((e ** 2).mean()), e.max(), int(e.argmax()) + 1)
            print(f"{p:<10}{L[m]:<14}{len(e):>4}{S[(p,m)][0]:>8.2f}{S[(p,m)][1]:>8.2f}{S[(p,m)][2]:>8.2f}{S[(p,m)][3]:>14}")
    print("(langkah maks = nomor langkah tempat galat terbesar; 100 berarti waypoint terakhir)\n")
    return S


# ---------------------------------------------------------------- Gambar 10
def fig10(E):
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.2))
    for ax, p, tag in zip(axes, ("lurus", "lengkung"), ("(a)", "(b)")):
        for m in ("dh", "jac", "hyb"):
            if (p, m) in E:
                e = E[(p, m)]
                ax.plot(np.arange(1, len(e) + 1), e, color=COL[m], lw=1.3,
                        label=f"{L[m]} (MAE {dec(e.mean(), 2)} mm)")
        ax.set_title(f"{tag} {L[p]}", fontsize=10, loc="left", pad=26)
        ax.set_ylabel(L["err"]); ax.grid(ls=":", alpha=0.5)
        ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel(L["step"])
    fig.tight_layout()
    save(fig, "Gambar10_galat_per_langkah")


# ---------------------------------------------------------------- Gambar 11
def fig11(S):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for ax, k, title in ((axes[0], 0, "(a) " + L["mae"]), (axes[1], 1, "(b) " + L["rmse"])):
        w = 0.25
        for j, m in enumerate(("dh", "jac", "hyb")):
            vals = [S.get((p, m), (np.nan, np.nan))[k] for p in ("lurus", "lengkung")]
            xs = np.arange(2) + (j - 1) * w
            bars = ax.bar(xs, vals, w, color=COL[m], edgecolor="#333", lw=0.5, label=L[m])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, dec(v, 2), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(np.arange(2)); ax.set_xticklabels([L["lurus"], L["lengkung"]])
        ax.set_title(title, fontsize=10, loc="left"); ax.grid(axis="y", ls=":", alpha=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(L["err"]); axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "Gambar11_MAE_RMSE")


# ---------------------------------------------------------------- Gambar 12
def read_csv(f):
    if not os.path.exists(f):
        print("! tidak ada:", f); return []
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def fig12():
    cs, an = read_csv("result_coldstart.csv"), read_csv("result_analytic.csv")
    if not cs or not an:
        print("Gambar 12 dilewati (CSV belum lengkap)."); return
    key = {"A": "A_titik_pertama", "B": "B_seluruh_jalur", "C": "C_semua_cold"}

    def get(rows, jalur, bagian, metode, col):
        for r in rows:
            if r["jalur"] == jalur and r["bagian"] == bagian and r["metode"] == metode:
                return float(r[col]) if r[col] != "" else np.nan
        return np.nan

    groups = [(s, p) for p in ("Lurus", "Lengkung") for s in ("A", "B", "C")]
    lab = [f"{L[s]}\n[{L['lurus'] if p == 'Lurus' else L['lengkung']}]" for s, p in groups]
    methods = [("dh", "Analitik"), ("jac", "Jacobian DLS" if False else "Jacobian"), ("hyb", "Hybrid")]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.4))
    w = 0.26
    # --- iterasi
    ax = axes[0]
    for j, (m, _) in enumerate(methods):
        vals = []
        for s, p in groups:
            if m == "dh":
                vals.append(1.0)
            else:
                vals.append(get(cs, p, key[s], "Jacobian" if m == "jac" else "Hybrid", "iterasi"))
        xs = np.arange(len(groups)) + (j - 1) * w
        bars = ax.bar(xs, vals, w, color=COL[m], edgecolor="#333", lw=0.5, label=L[m])
        for b, v in zip(bars, vals):
            txt = dec(v, 2)
            if abs(v - round(v)) < 1e-9:
                txt = str(int(round(v)))
            elif v >= 10:
                txt = dec(v, 1)
            ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center", va="bottom", fontsize=7)
    ax.set_ylabel(L["it"]); ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_title("(a)", loc="left", fontsize=10, pad=22); ax.grid(axis="y", ls=":", alpha=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # --- waktu (log)
    ax = axes[1]
    for j, (m, _) in enumerate(methods):
        vals, sds = [], []
        for s, p in groups:
            if m == "dh":
                vals.append(get(an, p, key[s], "Analitik", "waktu_ms_mean")); sds.append(get(an, p, key[s], "Analitik", "waktu_ms_std"))
            else:
                nm = "Jacobian" if m == "jac" else "Hybrid"
                vals.append(get(cs, p, key[s], nm, "waktu_ms_mean")); sds.append(get(cs, p, key[s], nm, "waktu_ms_std"))
        xs = np.arange(len(groups)) + (j - 1) * w
        vals, sds = np.array(vals), np.array(sds)
        lower = np.minimum(sds, vals * 0.9)  # agar batang galat tidak menembus nol pada skala log
        ax.bar(xs, vals, w, color=COL[m], edgecolor="#333", lw=0.5, label=L[m], yerr=[lower, sds],
               error_kw=dict(lw=0.8, capsize=2))
        for x, v, sd in zip(xs, vals, sds):
            ax.text(x, (v + sd) * 1.25, dec(v, 3 if v < 0.1 else 2), ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_yscale("log"); ax.set_ylabel(L["tm"])
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_title("(b)", loc="left", fontsize=10); ax.grid(axis="y", ls=":", alpha=0.5, which="major"); ax.set_axisbelow(True)
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "Gambar12_iterasi_dan_waktu")

    print("\n=== WAKTU ANALITIK UNTUK TABEL 6 (ms, mean ± SD) ===")
    for s, p in groups:
        print(f"{key[s]:<17}{p:<9}: {get(an, p, key[s], 'Analitik', 'waktu_ms_mean'):.4f} ± {get(an, p, key[s], 'Analitik', 'waktu_ms_std'):.4f}")


if __name__ == "__main__":
    E = load_errors()
    S = stats_and_print(E)
    if E:
        fig10(E)
        fig11(S)
    fig12()