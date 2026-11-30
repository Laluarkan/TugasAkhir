"""
benchmark_coldstart.py
----------------------
Mengukur manfaat tebakan awal NN pada fase COLD-START (titik pertama jalur),
tanpa CoppeliaSim. Hanya butuh: numpy, torch, joblib, scikit-learn.

Letakkan di folder root repo (sejajar dengan folder model/ dan target/), lalu:
    python benchmark_coldstart.py

Yang diukur untuk setiap jalur (lurus & lengkung):
  [A] Titik pertama saja  : Jacobian murni (mulai [0,0,0]) vs Hybrid (mulai tebakan NN)
      -> iterasi, waktu (ms, mean/std/median dari N_REPEAT pengulangan), galat akhir
      -> galat tebakan NN (m) dan status failsafe
  [B] Seluruh 100 titik   : 3 pengulangan penuh tiap metode (warm-start antar titik),
      untuk menunjukkan bahwa setelah titik awal, kedua metode setara.
  [C] (opsional) Semua titik diperlakukan cold-start independen (ALL_POINTS_COLD=True)
      -> distribusi iterasi/waktu pada 100 titik, memberi n lebih besar daripada [A].

Hasil juga disimpan ke result_coldstart.csv.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import joblib
import csv

# =========================================
# KONFIGURASI
# =========================================
MODEL_PATH = "model/ik_model_2L_Ref_Baseline.pth"
SCALER_PATH = "model/scaler_MLP_Global.pkl"
TARGET_FILES = {
    "Lurus": "target/targets_lurus.npy",
    "Lengkung": "target/targets_lengkung.npy",
}

N_REPEAT = 200           # pengulangan pengukuran waktu titik pertama
N_WARMUP = 20            # pemanasan (tidak dihitung)
N_PATH_REPEAT = 10       # pengulangan satu jalur penuh (bagian B)
ALL_POINTS_COLD = True   # aktifkan bagian C

# Parameter DH (sama dengan cobaJacoNN2.py)
D1, A2, D2, A3, D3, D_TIP = 0.35, 0.28, 0.08, 0.28, 0.04, 0.03

# Parameter solver (sama dengan eksperimen utama)
MAX_ITER = 50
TOLERANCE = 1e-4
DAMPING = 0.1
LEARNING_RATE = 1.0
FAILSAFE_THRESHOLD = 0.3

torch.set_num_threads(1)  # hindari variasi akibat multithreading pada MLP kecil


# =========================================
# MODEL NN (struktur harus sama dengan saat training)
# =========================================
class IKModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 6),
        )

    def forward(self, x):
        return self.net(x)


# =========================================
# KINEMATIKA & JACOBIAN
# =========================================
def dh_matrix(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.,       sa,       ca,      d],
        [0.,       0.,       0.,     1.],
    ])


def forward_kinematics(th):
    T01 = dh_matrix(0, -np.pi / 2, D1, th[0])
    T12 = dh_matrix(A2, 0, D2, th[1] - np.pi / 4)
    T23 = dh_matrix(A3, 0, D3, th[2] + np.pi / 4)
    T3t = dh_matrix(0, 0, D_TIP, 0)
    T02 = T01 @ T12
    T03 = T02 @ T23
    Tf = T03 @ T3t
    return Tf[0:3, 3], [np.eye(4), T01, T02, T03, Tf]


def jacobian(tf):
    o_tip = tf[-1][0:3, 3]
    cols = []
    for i in range(3):
        z, o = tf[i][0:3, 2], tf[i][0:3, 3]
        cols.append(np.cross(z, o_tip - o))
    return np.column_stack(cols)


def dls_refine(target, theta0):
    """Jacobian DLS. Return (theta, converged, iterasi, galat_akhir)."""
    theta = np.array(theta0, dtype=float)
    lam2 = DAMPING ** 2
    for i in range(MAX_ITER):
        pos, tf = forward_kinematics(theta)
        err = target - pos
        n = np.linalg.norm(err)
        if n < TOLERANCE:
            return theta, True, i + 1, n
        J = jacobian(tf)
        d = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(3)) @ err
        theta = theta + LEARNING_RATE * d
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
    pos, _ = forward_kinematics(theta)
    return theta, False, MAX_ITER, np.linalg.norm(target - pos)


# =========================================
# NN GUESS + FAILSAFE
# =========================================
def nn_guess(target, model, scaler):
    x = torch.tensor(scaler.transform(np.array([target])), dtype=torch.float32)
    with torch.no_grad():
        o = model(x).numpy()[0]
    return np.array([np.arctan2(o[0], o[1]),
                     np.arctan2(o[2], o[3]),
                     np.arctan2(o[4], o[5])])


def hybrid_first(target, model, scaler, fallback=(0.0, 0.0, 0.0)):
    """Satu panggilan Hybrid lengkap: NN -> failsafe -> DLS. Return (theta, iter, err_nn, failsafe_aktif)."""
    th_nn = nn_guess(target, model, scaler)
    pos_nn, _ = forward_kinematics(th_nn)
    err_nn = np.linalg.norm(target - pos_nn)
    if err_nn > FAILSAFE_THRESHOLD:
        theta0, fs = np.array(fallback, dtype=float), True
    else:
        theta0, fs = th_nn, False
    th, ok, it, e = dls_refine(target, theta0)
    return th, it, err_nn, fs, e


def stats(arr):
    a = np.asarray(arr)
    return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0, np.median(a)


# =========================================
# MAIN
# =========================================
def main():
    model = IKModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    scaler = joblib.load(SCALER_PATH)

    rows = []
    print("=" * 78)
    print("[A] COLD-START: TITIK PERTAMA JALUR  (N_REPEAT = %d)" % N_REPEAT)
    print("=" * 78)

    for name, f in TARGET_FILES.items():
        if not os.path.exists(f):
            print(f"! {f} tidak ditemukan, dilewati")
            continue
        targets = np.load(f)
        t0 = targets[0]
        print(f"\nJalur {name} | titik pertama = {np.round(t0, 4)} m")

        # pemanasan
        for _ in range(N_WARMUP):
            dls_refine(t0, [0, 0, 0])
            hybrid_first(t0, model, scaler)

        # --- Jacobian murni (mulai [0,0,0]) ---
        t_jac = []
        for _ in range(N_REPEAT):
            s = time.perf_counter()
            _, _, it_j, e_j = dls_refine(t0, [0, 0, 0])
            t_jac.append((time.perf_counter() - s) * 1000)

        # --- Hybrid (NN + failsafe + DLS), waktu total ---
        t_hyb = []
        for _ in range(N_REPEAT):
            s = time.perf_counter()
            _, it_h, err_nn, fs, e_h = hybrid_first(t0, model, scaler)
            t_hyb.append((time.perf_counter() - s) * 1000)

        # --- Waktu inferensi NN saja (scaler + forward + FK failsafe) ---
        t_nn = []
        for _ in range(N_REPEAT):
            s = time.perf_counter()
            th = nn_guess(t0, model, scaler)
            forward_kinematics(th)
            t_nn.append((time.perf_counter() - s) * 1000)

        mj, sj, medj = stats(t_jac)
        mh, sh, medh = stats(t_hyb)
        mn, sn, medn = stats(t_nn)

        print(f"  Galat tebakan NN (FK)      : {err_nn*1000:.2f} mm | failsafe aktif: {fs}")
        print(f"  Jacobian murni  : {it_j:>2} iter | {mj:.4f} ± {sj:.4f} ms (median {medj:.4f}) | galat akhir {e_j*1000:.4f} mm")
        print(f"  Hybrid          : {it_h:>2} iter | {mh:.4f} ± {sh:.4f} ms (median {medh:.4f}) | galat akhir {e_h*1000:.4f} mm")
        print(f"    - inferensi NN + failsafe saja: {mn:.4f} ± {sn:.4f} ms")
        print(f"  Reduksi iterasi : {100*(it_j-it_h)/it_j:.1f} %")
        print(f"  Reduksi waktu   : {100*(mj-mh)/mj:.1f} %  (negatif = Hybrid lebih lambat)")

        rows.append([name, "A_titik_pertama", "Jacobian", it_j, mj, sj, medj, e_j * 1000, "", ""])
        rows.append([name, "A_titik_pertama", "Hybrid", it_h, mh, sh, medh, e_h * 1000, err_nn * 1000, fs])
        rows.append([name, "A_inferensi_NN", "NN+failsafe", "", mn, sn, medn, "", "", ""])

    # ---------------- B: seluruh jalur ----------------
    print("\n" + "=" * 78)
    print("[B] SELURUH JALUR (warm-start antar titik), %d pengulangan" % N_PATH_REPEAT)
    print("=" * 78)
    for name, f in TARGET_FILES.items():
        if not os.path.exists(f):
            continue
        targets = np.load(f)
        res = {"Jacobian": ([], []), "Hybrid": ([], [])}
        for rep in range(N_PATH_REPEAT + 2):  # 2 putaran pertama = pemanasan
            for method in ("Jacobian", "Hybrid"):
                last = np.zeros(3)
                total_it = 0
                s = time.perf_counter()
                for k, t in enumerate(targets):
                    if method == "Hybrid" and k == 0:
                        last, it, _, _, _ = hybrid_first(t, model, scaler)
                    else:
                        last, _, it, _ = dls_refine(t, last)
                    total_it += it
                dt = (time.perf_counter() - s) * 1000 / len(targets)
                if rep >= 2:
                    res[method][0].append(dt)
                    res[method][1].append(total_it / len(targets))
        print(f"\nJalur {name}")
        for m in ("Jacobian", "Hybrid"):
            mt, st, _ = stats(res[m][0])
            print(f"  {m:<9}: {mt:.4f} ± {st:.4f} ms/target | {np.mean(res[m][1]):.2f} iter/target")
            rows.append([name, "B_seluruh_jalur", m, np.mean(res[m][1]), mt, st, "", "", "", ""])

    # ---------------- C: semua titik cold-start ----------------
    if ALL_POINTS_COLD:
        print("\n" + "=" * 78)
        print("[C] SEMUA TITIK DIPERLAKUKAN COLD-START INDEPENDEN")
        print("=" * 78)
        for name, f in TARGET_FILES.items():
            if not os.path.exists(f):
                continue
            targets = np.load(f)
            it_j_all, it_h_all, fs_cnt = [], [], 0
            tj_all, th_all = [], []
            for t in targets:
                s = time.perf_counter()
                _, _, ij, _ = dls_refine(t, [0, 0, 0])
                tj_all.append((time.perf_counter() - s) * 1000)
                s = time.perf_counter()
                _, ih, _, fs, _ = hybrid_first(t, model, scaler)
                th_all.append((time.perf_counter() - s) * 1000)
                it_j_all.append(ij)
                it_h_all.append(ih)
                fs_cnt += int(fs)
            mj, sj, _ = stats(tj_all)
            mh, sh, _ = stats(th_all)
            print(f"\nJalur {name} (n={len(targets)} titik)")
            print(f"  Jacobian : {np.mean(it_j_all):.2f} iter | {mj:.4f} ± {sj:.4f} ms")
            print(f"  Hybrid   : {np.mean(it_h_all):.2f} iter | {mh:.4f} ± {sh:.4f} ms | failsafe aktif {fs_cnt}/{len(targets)}")
            rows.append([name, "C_semua_cold", "Jacobian", np.mean(it_j_all), mj, sj, "", "", "", ""])
            rows.append([name, "C_semua_cold", "Hybrid", np.mean(it_h_all), mh, sh, "", "", "", fs_cnt])

    with open("result_coldstart.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["jalur", "bagian", "metode", "iterasi", "waktu_ms_mean", "waktu_ms_std",
                    "waktu_ms_median", "galat_akhir_mm", "galat_NN_mm", "failsafe"])
        w.writerows(rows)
    print("\nTersimpan: result_coldstart.csv")


if __name__ == "__main__":
    main()