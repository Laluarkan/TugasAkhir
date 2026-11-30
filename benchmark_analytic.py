"""
benchmark_analytic.py
---------------------
Melengkapi benchmark_coldstart.py: mengukur waktu komputasi solusi ANALITIK DH
dengan protokol yang sama, dan mengukur ulang Jacobian DLS di PROSES YANG SAMA
agar keduanya dapat dibandingkan secara adil pada kondisi mesin yang sama.
Hanya butuh numpy (tanpa torch dan tanpa CoppeliaSim).

Letakkan di root repo (sejajar folder target/), lalu:
    python benchmark_analytic.py

Keluaran: tampilan konsol + result_analytic.csv
"""
import csv
import math
import time
import numpy as np

TARGET_FILES = {"Lurus": "target/targets_lurus.npy",
                "Lengkung": "target/targets_lengkung.npy"}
N_REPEAT, N_WARMUP, N_PATH_REPEAT = 200, 20, 10

# Parameter sama dengan cobaDH.py / benchmark_coldstart.py
D1, L2, L3, O = 0.35, 0.28, 0.28, 0.15
A2, A3, D2, D3, D_TIP = 0.28, 0.28, 0.08, 0.04, 0.03
MAX_ITER, TOL, LAM, ALPHA = 50, 1e-4, 0.1, 1.0


# ---------- Solusi analitik (identik dengan solve_ik_corrected di cobaDH.py) ----------
def analytic_ik(x, y, z):
    try:
        r = math.sqrt(x ** 2 + y ** 2)
        if r < O:
            return None
        t1 = math.atan2(y, x) - math.asin(O / r)
        rr = math.sqrt(r ** 2 - O ** 2)
        yp = D1 - z
        d2 = rr ** 2 + yp ** 2
        if math.sqrt(d2) > (L2 + L3):
            return None
        c = np.clip((d2 - L2 ** 2 - L3 ** 2) / (2 * L2 * L3), -1.0, 1.0)
        q2 = math.acos(c)
        q1 = math.atan2(yp, rr) - math.atan2(L3 * math.sin(q2), L2 + L3 * math.cos(q2))
        return np.array([t1, q1 + math.pi / 4.0, q2 - math.pi / 4.0])
    except Exception:
        return None


# ---------- FK + Jacobian DLS (identik dengan benchmark_coldstart.py) ----------
def dh_matrix(a, alpha, d, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0., sa, ca, d],
                     [0., 0., 0., 1.]])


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
    tip = tf[-1][0:3, 3]
    return np.column_stack([np.cross(tf[i][0:3, 2], tip - tf[i][0:3, 3]) for i in range(3)])


def dls(target, theta0):
    theta = np.array(theta0, dtype=float)
    for i in range(MAX_ITER):
        pos, tf = forward_kinematics(theta)
        err = target - pos
        if np.linalg.norm(err) < TOL:
            return theta, i + 1
        J = jacobian(tf)
        d = J.T @ np.linalg.inv(J @ J.T + LAM ** 2 * np.eye(3)) @ err
        theta = theta + ALPHA * d
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
    return theta, MAX_ITER


def stats(a):
    a = np.asarray(a)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0), np.median(a)


def main():
    rows = []
    for name, f in TARGET_FILES.items():
        T = np.load(f)
        print("=" * 72)
        print(f"Jalur {name}  ({len(T)} titik)")
        print("=" * 72)

        # ketepatan solusi analitik (pemeriksaan)
        res = []
        fails = 0
        for t in T:
            s = analytic_ik(*t)
            if s is None:
                fails += 1
                continue
            res.append(np.linalg.norm(t - forward_kinematics(s)[0]))
        print(f"Analitik: gagal {fails}/{len(T)} titik | galat FK maks {max(res)*1000:.2e} mm")

        # [A] titik pertama
        t0 = T[0]
        for _ in range(N_WARMUP):
            analytic_ik(*t0); dls(t0, [0, 0, 0])
        ta, td = [], []
        for _ in range(N_REPEAT):
            s = time.perf_counter(); analytic_ik(*t0); ta.append((time.perf_counter() - s) * 1000)
        for _ in range(N_REPEAT):
            s = time.perf_counter(); dls(t0, [0, 0, 0]); td.append((time.perf_counter() - s) * 1000)
        for m, v in (("Analitik", ta), ("Jacobian DLS", td)):
            mu, sd, med = stats(v)
            print(f"[A] titik pertama   {m:<13}: {mu:.4f} ± {sd:.4f} ms (median {med:.4f})")
            rows.append([name, "A_titik_pertama", m, mu, sd, med])

        # [B] seluruh jalur, warm-start untuk DLS
        pa, pd_ = [], []
        for rep in range(N_PATH_REPEAT + 2):
            s = time.perf_counter()
            for t in T:
                analytic_ik(*t)
            ea = (time.perf_counter() - s) * 1000 / len(T)
            last = np.zeros(3)
            s = time.perf_counter()
            for t in T:
                last, _ = dls(t, last)
            ed = (time.perf_counter() - s) * 1000 / len(T)
            if rep >= 2:
                pa.append(ea); pd_.append(ed)
        for m, v in (("Analitik", pa), ("Jacobian DLS", pd_)):
            mu, sd, med = stats(v)
            print(f"[B] seluruh jalur   {m:<13}: {mu:.4f} ± {sd:.4f} ms/target")
            rows.append([name, "B_seluruh_jalur", m, mu, sd, med])

        # [C] semua titik cold-start independen
        ca_, cd_ = [], []
        for t in T:
            s = time.perf_counter(); analytic_ik(*t); ca_.append((time.perf_counter() - s) * 1000)
            s = time.perf_counter(); dls(t, [0, 0, 0]); cd_.append((time.perf_counter() - s) * 1000)
        for m, v in (("Analitik", ca_), ("Jacobian DLS", cd_)):
            mu, sd, med = stats(v)
            print(f"[C] cold-start tiap titik {m:<13}: {mu:.4f} ± {sd:.4f} ms")
            rows.append([name, "C_semua_cold", m, mu, sd, med])
        print()

    with open("result_analytic.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["jalur", "bagian", "metode", "waktu_ms_mean", "waktu_ms_std", "waktu_ms_median"])
        w.writerows(rows)
    print("Tersimpan: result_analytic.csv")


if __name__ == "__main__":
    main()