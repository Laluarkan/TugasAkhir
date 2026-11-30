"""
dls_sensitivity.py  --  Analisis sensitivitas faktor redaman (lambda) pada Jacobian DLS.
Tanpa CoppeliaSim. Hanya butuh numpy + matplotlib. Jalankan dari root repo (folder target/ ada):
    python dls_sensitivity.py
Keluaran:
    - tabel di konsol dan result_dls_sensitivity.csv
    - figures/Gambar_profil_iterasi.png        (iterasi DLS per waypoint, lambda = 0,1)
    - figures/Gambar_sensitivitas_lambda.png   (pengaruh lambda: iterasi, langkah sendi, galat waypoint ke-100)
Ganti LANG = "id" menjadi "en" untuk label bahasa Inggris.
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG = "id"
# Parameter setara dengan kode simulasi (total offset lateral d2 + d3 = 0,15 m)
D1, A2, D2, A3, D3 = 0.35, 0.28, 0.12, 0.28, 0.03
MAX_ITER, TOL, ALPHA = 50, 1e-4, 1.0
LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]          # 0 = pseudoinvers tanpa redaman
PATHS = {"lurus": "target/targets_lurus.npy", "lengkung": "target/targets_lengkung.npy"}

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
TXT = {
    "id": {"lurus": "Jalur lurus", "lengkung": "Jalur lengkung", "wp": "Waypoint ke-", "it": "Jumlah iterasi DLS",
           "lim": "batas iterasi (50)", "a": "Iterasi rata-rata per waypoint",
           "b": "Langkah sendi terbesar\nper iterasi (°, skala log)", "c": "Galat waypoint ke-100\n(mm, skala log)",
           "lam": "Faktor redaman λ"},
    "en": {"lurus": "Straight path", "lengkung": "Curved path", "wp": "Waypoint no.", "it": "DLS iterations",
           "lim": "iteration limit (50)", "a": "Mean iterations per waypoint",
           "b": "Largest joint step\nper iteration (°, log scale)", "c": "Error at waypoint 100\n(mm, log scale)",
           "lam": "Damping factor λ"},
}[LANG]


def dh(a, al, d, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d], [0, 0, 0, 1.]])


def chain(t):
    T1 = dh(0, -np.pi / 2, D1, t[0])
    T2 = T1 @ dh(A2, 0, D2, t[1] - np.pi / 4)
    T3 = T2 @ dh(A3, 0, D3, t[2] + np.pi / 4)
    return [np.eye(4), T1, T2, T3]


def jac(T):
    P = T[3][:3, 3]
    return np.column_stack([np.cross(T[i][:3, 2], P - T[i][:3, 3]) for i in range(3)])


def solve(target, th0, lam):
    """Return theta, iterasi, konvergen, residu (m), langkah sendi terbesar per iterasi (deg)."""
    th = np.array(th0, float)
    maxstep = 0.0
    for i in range(MAX_ITER):
        T = chain(th)
        e = target - T[3][:3, 3]
        n = np.linalg.norm(e)
        if n < TOL:
            return th, i + 1, True, n, maxstep
        J = jac(T)
        try:
            d = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(3)) @ e
        except np.linalg.LinAlgError:
            return th, MAX_ITER, False, n, np.inf
        if not np.all(np.isfinite(d)):
            return th, MAX_ITER, False, n, np.inf
        maxstep = max(maxstep, np.degrees(np.linalg.norm(ALPHA * d)))
        th = th + ALPHA * d
        th = (th + np.pi) % (2 * np.pi) - np.pi
    T = chain(th)
    return th, MAX_ITER, False, np.linalg.norm(target - T[3][:3, 3]), maxstep


def run_path(P, lam):
    th = np.zeros(3)
    its, conv, res, steps, thetas = [], [], [], [], []
    for p in P:
        th, it, ok, r, ms = solve(p, th, lam)
        its.append(it); conv.append(ok); res.append(r); steps.append(ms); thetas.append(np.degrees(th))
    return dict(it=np.array(its), conv=np.array(conv), res=np.array(res), step=np.array(steps),
                jump=np.abs(np.diff(np.array(thetas), axis=0)).max())


def main():
    R, rows = {}, []
    print(f"{'jalur':<9}{'lambda':>7}{'iter rata2':>11}{'iter wp100':>11}{'tak konv.':>10}"
          f"{'galat wp100 (mm)':>18}{'langkah maks/iter (deg)':>25}{'lonjakan antar-wp (deg)':>25}")
    for k, f in PATHS.items():
        P = np.load(f)
        for lam in LAMBDAS:
            r = run_path(P, lam)
            R[(k, lam)] = r
            stp = r["step"].max()
            print(f"{k:<9}{lam:>7}{r['it'].mean():>11.2f}{int(r['it'][-1]):>11d}{int((~r['conv']).sum()):>10d}"
                  f"{r['res'][-1] * 1000:>18.3f}{stp:>25.1f}{r['jump']:>25.1f}")
            rows.append([k, lam, r["it"].mean(), int(r["it"][-1]), int((~r["conv"]).sum()),
                         r["res"][-1] * 1000, stp, r["jump"]])
    with open("result_dls_sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["jalur", "lambda", "iter_rata2", "iter_wp100", "tak_konvergen", "galat_wp100_mm",
                    "langkah_maks_per_iterasi_deg", "lonjakan_antarwaypoint_deg"])
        w.writerows(rows)

    # ---- Gambar: profil iterasi per waypoint (lambda = 0,1)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, k, tag in zip(axes, PATHS, ("(a)", "(b)")):
        it = R[(k, 0.1)]["it"]
        ax.bar(np.arange(1, len(it) + 1), it, color="#2e8b57", width=0.85)
        ax.axhline(MAX_ITER, color="#b23b3b", ls="--", lw=0.8)
        ax.text(2, MAX_ITER + 1.2, TXT["lim"], fontsize=7, color="#b23b3b")
        ax.set_title(f"{tag} {TXT[k]}", fontsize=9.5, loc="left")
        ax.set_xlabel(TXT["wp"], fontsize=9)
        ax.grid(axis="y", ls=":", alpha=0.5)
        ax.set_ylim(0, 58)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(TXT["it"], fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/Gambar_profil_iterasi.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- Gambar: sensitivitas lambda
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))
    xs = np.arange(len(LAMBDAS))
    lab = ["0" if l == 0 else (str(l).replace(".", ",") if LANG == "id" else str(l)) for l in LAMBDAS]
    for k, c in (("lurus", "#1f4e9c"), ("lengkung", "#f28e2b")):
        axes[0].plot(xs, [R[(k, l)]["it"].mean() for l in LAMBDAS], "o-", color=c, label=TXT[k])
        axes[1].plot(xs, [min(R[(k, l)]["step"].max(), 1e6) for l in LAMBDAS], "o-", color=c)
        axes[2].plot(xs, [max(R[(k, l)]["res"][-1] * 1000, 1e-3) for l in LAMBDAS], "o-", color=c)
    axes[0].set_ylabel(TXT["a"], fontsize=8.5)
    axes[1].set_ylabel(TXT["b"], fontsize=8.5); axes[1].set_yscale("log")
    axes[2].set_ylabel(TXT["c"], fontsize=8.5); axes[2].set_yscale("log")
    for ax, t in zip(axes, ("(a)", "(b)", "(c)")):
        ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8)
        ax.set_xlabel(TXT["lam"], fontsize=9)
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.grid(ls=":", alpha=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/Gambar_sensitivitas_lambda.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nGambar tersimpan di figures/")


if __name__ == "__main__":
    main()