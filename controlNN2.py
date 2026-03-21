import time
import math
import csv
import numpy as np
import sys
import os

# Tambahkan path ke folder API sim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program started')

# ==========================================
# KONFIGURASI
# ==========================================
# Step grid
joint1_range = np.arange(0, 181, 10.5)    
joint2_range = np.arange(45, -136, -10.5)   
joint3_range = np.arange(-45, 316, 21.1)    

# Toleransi pergerakan robot (agar dianggap "sampai" di posisi target)
TOL_MOVE = math.radians(0.5)

# Toleransi VALIDASI DATASET (Hanya simpan jika error FK < ini)
VALIDATION_THRESHOLD = 0.0005  # 0.5 mm

# Nama file output CSV
CSV_FILE = "dataset/dataset_f5000.csv"

# ==========================================
# FUNGSI KINEMATIKA (FK)
# ==========================================
def dh_matrix(a, alpha, d, theta):
    """
    Menghitung matriks transformasi DH (4x4)
    """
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
    """
    Menghitung posisi x, y, z berdasarkan parameter DH.
    """
    # Parameter DH:
    # A1: alpha=-pi/2, a=0,    d=0.35, theta=t1
    # A2: alpha=0,     a=0.28, d=0.08, theta=t2 - pi/4
    # A3: alpha=0,     a=0.28, d=0.04, theta=t3 + pi/4
    # Tip: alpha=0,    a=0,    d=0.03, theta=0
    
    T01 = dh_matrix(0,      -np.pi/2, 0.35, t1)
    T12 = dh_matrix(0.28,   0,        0.08, t2 - np.pi/4)
    T23 = dh_matrix(0.28,   0,        0.04, t3 + np.pi/4)
    T_tip = dh_matrix(0,    0,        0.03, 0)
    
    # T_total = T01 * T12 * T23 * T_tip
    T_total = T01 @ T12 @ T23 @ T_tip
    
    x_calc = T_total[0, 3]
    y_calc = T_total[1, 3]
    z_calc = T_total[2, 3]
    
    return x_calc, y_calc, z_calc

# ==========================================
# FUNGSI UTILITAS SIMULASI
# ==========================================
def wait_until_reached(clientID, joint_handles, target_angles, timeout=2.0):
    """
    Tunggu sampai semua joint berada dekat dengan target_angles.
    """
    start = time.time()
    while True:
        _, pos1 = sim.simxGetJointPosition(clientID, joint_handles[0], sim.simx_opmode_blocking)
        _, pos2 = sim.simxGetJointPosition(clientID, joint_handles[1], sim.simx_opmode_blocking)
        _, pos3 = sim.simxGetJointPosition(clientID, joint_handles[2], sim.simx_opmode_blocking)
        
        current = [pos1, pos2, pos3]
        err = [abs(current[i] - target_angles[i]) for i in range(3)]
        
        if all(e < TOL_MOVE for e in err):
            break
            
        if time.time() - start > timeout:
            break
        
        time.sleep(0.01)

def main():
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    if clientID == -1:
        print("⚠️ Gagal connect ke CoppeliaSim.")
        return

    print("✅ Connected to CoppeliaSim")

    # Ambil handle joint dan tip
    _, j1 = sim.simxGetObjectHandle(clientID, 'joint1', sim.simx_opmode_blocking)
    _, j2 = sim.simxGetObjectHandle(clientID, 'joint2', sim.simx_opmode_blocking)
    _, j3 = sim.simxGetObjectHandle(clientID, 'joint3', sim.simx_opmode_blocking)
    _, tip = sim.simxGetObjectHandle(clientID, 'tip', sim.simx_opmode_blocking)

    joint_handles = [j1, j2, j3]

    # Buka file CSV
    with open(CSV_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        # Header (Ditambah kolom error_m)
        writer.writerow([
            "theta1_deg","theta2_deg","theta3_deg",
            "theta1_rad","theta2_rad","theta3_rad",
            "sin_t1","cos_t1","sin_t2","cos_t2","sin_t3","cos_t3",
            "x","y","z",
            "error_m" 
        ])

        # Iterasi grid
        total_iterations = len(joint1_range)*len(joint2_range)*len(joint3_range)
        processed_count = 0
        saved_count = 0
        skipped_count = 0
        
        print(f"{'Progress':<10} | {'Error (m)':<12} | {'Status'}")
        print("-" * 40)

        for t1_deg in joint1_range:
            for t2_deg in joint2_range:
                for t3_deg in joint3_range:
                    t1_rad = math.radians(t1_deg)
                    t2_rad = math.radians(t2_deg)
                    t3_rad = math.radians(t3_deg)

                    # 1. Set posisi joint
                    sim.simxSetJointTargetPosition(clientID, j1, t1_rad, sim.simx_opmode_oneshot)
                    sim.simxSetJointTargetPosition(clientID, j2, t2_rad, sim.simx_opmode_oneshot)
                    sim.simxSetJointTargetPosition(clientID, j3, t3_rad, sim.simx_opmode_oneshot)

                    # 2. Tunggu robot sampai
                    wait_until_reached(clientID, joint_handles, [t1_rad, t2_rad, t3_rad])

                    sim.simxSetIntegerSignal(clientID, "PlotSignal", 1, sim.simx_opmode_oneshot)

                    # 3. Ambil posisi tip Aktual (Simulasi)
                    _, pos_sim = sim.simxGetObjectPosition(clientID, tip, -1, sim.simx_opmode_blocking)
                    x_sim, y_sim, z_sim = pos_sim

                    # 4. Hitung posisi tip Manual (Rumus FK DH)
                    x_calc, y_calc, z_calc = calculate_fk(t1_rad, t2_rad, t3_rad)

                    # 5. Hitung Error
                    error_distance = math.sqrt((x_sim - x_calc)**2 + (y_sim - y_calc)**2 + (z_sim - z_calc)**2)

                    # 6. Hitung sin cos
                    sin_t1, cos_t1 = math.sin(t1_rad), math.cos(t1_rad)
                    sin_t2, cos_t2 = math.sin(t2_rad), math.cos(t2_rad)
                    sin_t3, cos_t3 = math.sin(t3_rad), math.cos(t3_rad)

                    processed_count += 1

                    # 7. VALIDASI DAN SIMPAN
                    # Hanya simpan jika error di bawah threshold (0.0005 m)
                    if error_distance < VALIDATION_THRESHOLD:
                        writer.writerow([
                            t1_deg, t2_deg, t3_deg,
                            t1_rad, t2_rad, t3_rad,
                            sin_t1, cos_t1, sin_t2, cos_t2, sin_t3, cos_t3,
                            x_sim, y_sim, z_sim,
                            error_distance  # Masukkan error ke kolom terakhir
                        ])
                        saved_count += 1
                        status_msg = "✅ SAVED"
                    else:
                        skipped_count += 1
                        status_msg = "❌ SKIPPED (High Error)"

                    # Print status ke terminal
                    print(f"[{processed_count}/{total_iterations}] \t| {error_distance:.6f} \t| {status_msg}")

    # ===== BAGIAN OUTPUT YANG DIUBAH SESUAI PERMINTAAN =====
    print("-" * 40)
    print(f"Selesai.")
    print(f"Total Iterasi Kombinasi : {total_iterations}")
    print(f"Total Data Disimpan     : {saved_count}")
    print(f"Total Data Dibuang      : {skipped_count}")
    print(f"File tersimpan di       : {CSV_FILE}")
    
    sim.simxFinish(clientID)

if __name__ == "__main__":
    main()