import time
import math
import numpy as np
import sys
import os

# Tambahkan path ke folder API sim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program IK FIXED Started')

# ==========================================
# 1. TARGET (Gunakan Koordinat Anda yang Valid)
# ==========================================
# Target: [0.04417, 0.2563, 0.37797] -> Harusnya menghasilkan [45, -30, 90]
TARGET_X = 0.350
TARGET_Y = 0.2
TARGET_Z = 0.050

# Parameter Fisik
D1 = 0.35
L2 = 0.28
L3 = 0.28
LATERAL_OFFSET = 0.15 # 0.08 + 0.04 + 0.03

TOL_MOVE = math.radians(0.5)

# ==========================================
# 2. RUMUS IK (FIXED COORDINATE SYSTEM)
# ==========================================
def solve_ik_corrected(x, y, z):
    try:
        # --- A. Theta 1 (Base) ---
        # Sama seperti sebelumnya (Tangent correction)
        r_ground = math.sqrt(x**2 + y**2)
        if r_ground < LATERAL_OFFSET: return None
        
        angle_to_target = math.atan2(y, x)
        angle_correction = math.asin(LATERAL_OFFSET / r_ground)
        theta1 = angle_to_target - angle_correction

        # --- B. Mapping ke Planar 2-Link (CRITICAL FIX) ---
        # Hitung jangkauan horizontal (Radial distance)
        r_reach = math.sqrt(r_ground**2 - LATERAL_OFFSET**2)
        
        # PERBAIKAN SUMBU VERTIKAL:
        # Berdasarkan matriks T01 (alpha=-90), sumbu Y lokal terbalik terhadap Z global.
        # Z_global = -Y_lokal + 0.35  ==>  Y_lokal = 0.35 - Z_global
        
        X_planar = r_reach
        Y_planar = D1 - z   # <--- Perhatikan ini! (Bukan z - D1)
        
        # --- C. Geometri 2-Link Standard ---
        # Sisi miring (jarak pangkal bahu ke ujung tip)
        D_sq = X_planar**2 + Y_planar**2
        D = math.sqrt(D_sq)
        
        if D > (L2 + L3): return None

        # Hitung Sudut Siku (Elbow / q2) dalam frame Planar
        # Law of Cosines: c^2 = a^2 + b^2 - 2ab cos(C)
        cos_q2 = (D_sq - L2**2 - L3**2) / (2 * L2 * L3)
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        
        # Solusi Elbow Up vs Down. 
        # Untuk target T3=90, q2 harus positif besar (~135 deg).
        q2 = math.acos(cos_q2)  # Ambil solusi positif
        
        # Hitung Sudut Bahu (Shoulder / q1) dalam frame Planar
        k1 = L2 + L3 * math.cos(q2)
        k2 = L3 * math.sin(q2)
        q1 = math.atan2(Y_planar, X_planar) - math.atan2(k2, k1)

        # --- D. Kembalikan ke Definisi DH User ---
        # Mapping dari Planar Standard ke DH User dengan Offset
        # T2 (User) = q1 + 45 deg
        # T3 (User) = q2 - 45 deg
        
        theta2_final = q1 + (math.pi / 4.0)
        theta3_final = q2 - (math.pi / 4.0)
        
        return [theta1, theta2_final, theta3_final]

    except Exception as e:
        print(f"Math Error: {e}")
        return None

# ==========================================
# 3. UTILITAS
# ==========================================
def wait_until_reached(clientID, joint_handles, target_angles):
    print("Bergerak...", end="")
    start = time.time()
    while True:
        errs = []
        for i in range(3):
            _, pos = sim.simxGetJointPosition(clientID, joint_handles[i], sim.simx_opmode_blocking)
            errs.append(abs(pos - target_angles[i]))
        if all(e < TOL_MOVE for e in errs):
            print(" OK!")
            break
        if time.time() - start > 3.0:
            print(" Timeout!")
            break

def main():
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    if clientID == -1: print("Gagal Connect"); return
    print("✅ Connected")

    # Handles
    joints = [sim.simxGetObjectHandle(clientID, f'joint{i+1}', sim.simx_opmode_blocking)[1] for i in range(3)]
    _, tip = sim.simxGetObjectHandle(clientID, 'tip', sim.simx_opmode_blocking)
    _, target_obj = sim.simxGetObjectHandle(clientID, 'target', sim.simx_opmode_blocking)

    # Set Target Marker
    sim.simxSetObjectPosition(clientID, target_obj, -1, [TARGET_X, TARGET_Y, TARGET_Z], sim.simx_opmode_oneshot)

    # --- HITUNG IK ---
    sol = solve_ik_corrected(TARGET_X, TARGET_Y, TARGET_Z)

    if sol:
        t1, t2, t3 = sol
        print("\n" + "="*40)
        print("HASIL PERHITUNGAN IK (FIXED)")
        print("="*40)
        print(f"Target Koordinat   : [{TARGET_X}, {TARGET_Y}, {TARGET_Z}]")
        print(f"Ekspektasi Sudut   : [45.0, -30.0, 90.0]")
        print(f"Hasil Sudut (Deg)  : [{math.degrees(t1):.2f}, {math.degrees(t2):.2f}, {math.degrees(t3):.2f}]")
        print("-" * 40)

        # Eksekusi
        for i in range(3):
            sim.simxSetJointTargetPosition(clientID, joints[i], sol[i], sim.simx_opmode_oneshot)
        
        wait_until_reached(clientID, joints, sol)

        # Cek Error
        _, pos = sim.simxGetObjectPosition(clientID, tip, -1, sim.simx_opmode_blocking)
        err = math.sqrt(sum((TARGET_X-pos[0])**2 + (TARGET_Y-pos[1])**2 + (TARGET_Z-pos[2])**2 for i in range(3))) # Simple dist
        err = np.linalg.norm(np.array([TARGET_X, TARGET_Y, TARGET_Z]) - np.array(pos))

        print(f"\nPosisi Aktual      : [{pos[0]:.5f}, {pos[1]:.5f}, {pos[2]:.5f}]")
        print(f"Error Jarak        : {err:.6f} m")
        
        if err < 0.005: print("✅ STATUS: SUKSES!")
        else: print("❌ STATUS: MASIH MELENCENG")
        
    sim.simxFinish(clientID)

if __name__ == "__main__":
    main()