import time
import math
import numpy as np
import sys
import os

# Tambahkan path ke folder API sim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program Single Target Started')

# ==========================================
# KONFIGURASI
# ==========================================
# --- INPUT SUDUT TARGET (Derajat) DI SINI ---
TARGET_T1_DEG = 0   # Sudut Joint 1
TARGET_T2_DEG = 0  # Sudut Joint 2
TARGET_T3_DEG = 0    # Sudut Joint 3

# Toleransi pergerakan
TOL_MOVE = math.radians(0.5)

# ==========================================
# FUNGSI KINEMATIKA (FK) - Sesuai Gambar/Kode
# ==========================================
def dh_matrix(a, alpha, d, theta):
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [ 0,     sa,     ca,    d],
        [ 0,      0,      0,    1]
    ])

def calculate_fk(t1, t2, t3):
    # Parameter DH sesuai gambar/kode Anda:
    # T01: rotasi t1, d=0.35
    T01 = dh_matrix(0, -np.pi/2, 0.1589, t1)
    
    # T12: rotasi t2 (offset -45 deg), a=0.28, d=0.08
    T12 = dh_matrix(0.24365, 0, 0.11167, t2 + np.pi/2)
    
    # T23: rotasi t3 (offset +45 deg), a=0.28, d=0.04
    T23 = dh_matrix(0.21325, 0, 0, t3 + np.pi/2)

    T34 = dh_matrix(0.08422, np.pi/2, 0, t3 + np.pi/2)


    T45 = dh_matrix(-0.00068, -np.pi/2, 0.00113, t3)

    T56 = dh_matrix(0, 0, 0.08246, t3)
    
    # Tip: d=0.03
    # T_tip = dh_matrix(0, 0, 0.03, 0)
    
    # Total Transformasi
    T_total = T01 @ T12 @ T23 @ T34 @ T45 @ T56 #@ T_tip
    
    x = T_total[0, 3]
    y = T_total[1, 3]
    z = T_total[2, 3]
    
    return x, y, z

# ==========================================
# FUNGSI UTILITAS
# ==========================================
def wait_until_reached(clientID, joint_handles, target_angles):
    print("Sedang bergerak...")
    start = time.time()
    while True:
        current_angles = []
        for i in range(3):
            _, pos = sim.simxGetJointPosition(clientID, joint_handles[i], sim.simx_opmode_blocking)
            current_angles.append(pos)
        
        # Hitung selisih error per joint
        err = [abs(current_angles[i] - target_angles[i]) for i in range(3)]
        
        # Jika semua joint sudah dalam toleransi
        if all(e < TOL_MOVE for e in err):
            print("Target tercapai!")
            break
            
        # Timeout safety (5 detik)
        if time.time() - start > 5.0:
            print("⚠️ Warning: Waktu habis (Timeout), gerakan mungkin belum selesai sempurna.")
            break
        
        time.sleep(0.05)

def main():
    # 1. Koneksi
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    if clientID == -1:
        print("⚠️ Gagal connect ke CoppeliaSim.")
        return

    print("✅ Connected to CoppeliaSim")

    # 2. Ambil Handle Object
    _, j1 = sim.simxGetObjectHandle(clientID, 'joint1', sim.simx_opmode_blocking)
    _, j2 = sim.simxGetObjectHandle(clientID, 'joint2', sim.simx_opmode_blocking)
    _, j3 = sim.simxGetObjectHandle(clientID, 'joint3', sim.simx_opmode_blocking)
    _, j4 = sim.simxGetObjectHandle(clientID, 'joint4', sim.simx_opmode_blocking)
    _, j5 = sim.simxGetObjectHandle(clientID, 'joint5', sim.simx_opmode_blocking)
    _, j6 = sim.simxGetObjectHandle(clientID, 'joint6', sim.simx_opmode_blocking)
    _, tip = sim.simxGetObjectHandle(clientID, 'tip', sim.simx_opmode_blocking)
    
    joint_handles = [j1, j2, j3, j4, j5, j6]

    # 3. Konversi Input Derajat ke Radian
    t1_rad = math.radians(TARGET_T1_DEG)
    t2_rad = math.radians(TARGET_T2_DEG)
    t3_rad = math.radians(TARGET_T3_DEG)
    targets = [t1_rad, t2_rad, t3_rad, t1_rad, t2_rad, t3_rad]

    print(f"\nTarget Sudut: [{TARGET_T1_DEG}, {TARGET_T2_DEG}, {TARGET_T3_DEG}] derajat")

    # 4. Kirim Perintah Gerak ke CoppeliaSim
    sim.simxSetJointTargetPosition(clientID, j1, t1_rad, sim.simx_opmode_oneshot)
    sim.simxSetJointTargetPosition(clientID, j2, t2_rad, sim.simx_opmode_oneshot)
    sim.simxSetJointTargetPosition(clientID, j3, t3_rad, sim.simx_opmode_oneshot)
    sim.simxSetJointTargetPosition(clientID, j4, t1_rad, sim.simx_opmode_oneshot)
    sim.simxSetJointTargetPosition(clientID, j5, t2_rad, sim.simx_opmode_oneshot)
    sim.simxSetJointTargetPosition(clientID, j6, t3_rad, sim.simx_opmode_oneshot)

    # 5. Tunggu Robot Bergerak
    wait_until_reached(clientID, joint_handles, targets)

    # 6. Hitung FK Manual (Python)
    calc_x, calc_y, calc_z = calculate_fk(t1_rad, t2_rad, t3_rad)

    # 7. Ambil Posisi Aktual dari Simulasi (Ground Truth)
    _, pos_sim = sim.simxGetObjectPosition(clientID, tip, -1, sim.simx_opmode_blocking)
    sim_x, sim_y, sim_z = pos_sim

    # 8. Tampilkan Perbandingan
    print("\n" + "="*40)
    print("HASIL PERBANDINGAN POSISI (X, Y, Z)")
    print("="*40)
    print(f"{'Metode':<15} | {'X':<10} | {'Y':<10} | {'Z':<10}")
    print("-" * 55)
    print(f"{'Hitungan FK':<15} | {calc_x:.5f}    | {calc_y:.5f}    | {calc_z:.5f}")
    print(f"{'Aktual Sim':<15} | {sim_x:.5f}    | {sim_y:.5f}    | {sim_z:.5f}")
    print("-" * 55)
    
    # Hitung Error Euclidean
    error = math.sqrt((calc_x - sim_x)**2 + (calc_y - sim_y)**2 + (calc_z - sim_z)**2)
    print(f"Selisih Error   : {error:.6f} meter")
    
    if error < 0.001:
        print("✅ Status: AKURAT (Sinkron)")
    else:
        print("❌ Status: MENYIMPANG (Cek parameter DH)")

    # Tutup koneksi
    sim.simxFinish(clientID)

if __name__ == "__main__":
    main()