import numpy as np
import sys, os, time
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Tambahkan path ke API CoppeliaSim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program IK Continuous/PTP Path (Auto-Detect) Started')

# =========================================
# KONFIGURASI
# ==========================================
# Ganti dengan list target yang ingin dieksekusi berurutan
TARGET_FILES = [
    "target/targets_lengkung.npy",
    "target/targets_lurus.npy"
] 
USE_QUINTIC_GENERATOR = False  
NUM_POINTS = 100              

# =========================================
# PARAMETER FISIK
# ==========================================
D1 = 0.35
L2 = 0.28   
L3 = 0.28   
LATERAL_OFFSET = 0.15  

# =========================================
# FUNGSI TRAJECTORY POLYNOMIAL (QUINTIC)
# ==========================================
def quintic_scaling(t, t_total):
    tau = t / t_total
    return 10 * (tau**3) - 15 * (tau**4) + 6 * (tau**5)

def generate_quintic_path(start_pos, end_pos, num_points):
    path = []
    start_pos = np.array(start_pos)
    end_pos = np.array(end_pos)
    for i in range(num_points):
        s = quintic_scaling(i, num_points - 1)
        current_pos = start_pos + (end_pos - start_pos) * s
        path.append(current_pos.tolist())
    return path

# =========================================
# SOLVER IK
# ==========================================
def solve_ik_corrected(x, y, z):
    try:
        r_ground = math.sqrt(x**2 + y**2)
        if r_ground < LATERAL_OFFSET: return None
        
        angle_to_target = math.atan2(y, x)
        angle_correction = math.asin(LATERAL_OFFSET / r_ground)
        theta1 = angle_to_target - angle_correction

        r_reach = math.sqrt(r_ground**2 - LATERAL_OFFSET**2)
        X_planar = r_reach
        Y_planar = D1 - z   
        
        D_sq = X_planar**2 + Y_planar**2
        D = math.sqrt(D_sq)
        
        if D > (L2 + L3): return None

        cos_q2 = (D_sq - L2**2 - L3**2) / (2 * L2 * L3)
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        q2 = math.acos(cos_q2)  
        
        k1 = L2 + L3 * math.cos(q2)
        k2 = L3 * math.sin(q2)
        q1 = math.atan2(Y_planar, X_planar) - math.atan2(k2, k1)

        theta2_final = q1 + (math.pi / 4.0)
        theta3_final = q2 - (math.pi / 4.0)
        
        return [theta1, theta2_final, theta3_final]

    except Exception:
        return None

# =========================================
# MAIN PROGRAM
# =========================================
def main():
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    if clientID == -1:
        print("❌ Gagal connect ke CoppeliaSim"); sys.exit()
    print("✅ Terhubung ke CoppeliaSim")
    
    sim.simxSynchronous(clientID, True)

    _, tip_h = sim.simxGetObjectHandle(clientID, 'tip', sim.simx_opmode_blocking)
    joint_names = ['joint1', 'joint2', 'joint3']
    joint_h = [sim.simxGetObjectHandle(clientID, n, sim.simx_opmode_blocking)[1] for n in joint_names]

    sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)

    # LOOPING UNTUK SETIAP JALUR (Lurus -> Lengkung)
    for target_idx, TARGET_FILENAME in enumerate(TARGET_FILES):
        print(f"\n{'='*60}")
        print(f"🌟 MEMULAI EKSEKUSI JALUR [{target_idx+1}/{len(TARGET_FILES)}]: {TARGET_FILENAME}")
        print(f"{'='*60}")

        targets = []
        if USE_QUINTIC_GENERATOR:
            p_start = [0.3, -0.2, 0.2]
            p_end   = [0.3,  0.2, 0.4] 
            targets = generate_quintic_path(p_start, p_end, NUM_POINTS)
        else:
            print(f"📂 Memuat file: {TARGET_FILENAME}")
            if os.path.exists(TARGET_FILENAME):
                loaded_data = np.load(TARGET_FILENAME)
                targets = loaded_data.tolist()
                print(f"✅ Berhasil memuat {len(targets)} titik target.")
            else:
                print(f"❌ File {TARGET_FILENAME} tidak ditemukan! Lewati jalur ini."); continue

        if not targets: print("❌ Error: List target kosong! Lewati."); continue

        # --- AUTO DETECT MODE ---
        is_continuous = False
        if len(targets) > 1:
            dist_step = np.linalg.norm(np.array(targets[0]) - np.array(targets[1]))
            if dist_step < 0.05: # Jika jarak antar titik < 5 cm
                is_continuous = True
                
        if is_continuous:
            print("🛣️ Terdeteksi Mode: CONTINUOUS PATH (Jalur Mulus, titik rapat)")
        else:
            print("🎯 Terdeteksi Mode: POINT-TO-POINT (Target Acak, menunggu di tiap titik)")

        print("\n⚙️ Menghitung IK...")
        trajectory_joints = []  
        valid_targets = []      
        
        t_calc_start = time.perf_counter() 
        
        for target in targets:
            sol = solve_ik_corrected(target[0], target[1], target[2])
            if sol is not None:
                trajectory_joints.append(sol)
                valid_targets.append(target)
                
        t_calc_end = time.perf_counter()
        
        total_calc_time = (t_calc_end - t_calc_start) * 1000 
        num_valid = len(trajectory_joints)
        
        if num_valid == 0:
            print("❌ Tidak ada target valid! Lewati."); continue

        avg_time_per_target = total_calc_time / num_valid
        print(f"✅ {num_valid} titik valid.")
        print(f"⏱️  Total Waktu Komputasi IK : {total_calc_time:.4f} ms")
        print(f"⚡ Rata-rata per Target     : {avg_time_per_target:.4f} ms")
        
        print("\n🚀 Setup posisi awal (Bergerak menuju titik Start jalur ini)...")
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
        start_joint = trajectory_joints[0]
        
        sim.simxPauseCommunication(clientID, True)
        for i in range(3):
            sim.simxSetJointTargetPosition(clientID, joint_h[i], start_joint[i], sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        
        for _ in range(100): sim.simxSynchronousTrigger(clientID) 
            
        print("✅ Robot siap dan stabil. Memulai eksekusi jalur...")
        print("-" * 60)

        path_actual_x, path_actual_y, path_actual_z = [], [], []
        stat_errors = []
        
        t_exec_start = time.time()

        for i, joint_cfg in enumerate(trajectory_joints):
            sim.simxPauseCommunication(clientID, True)
            sim.simxSetJointTargetPosition(clientID, joint_h[0], joint_cfg[0], sim.simx_opmode_oneshot)
            sim.simxSetJointTargetPosition(clientID, joint_h[1], joint_cfg[1], sim.simx_opmode_oneshot)
            sim.simxSetJointTargetPosition(clientID, joint_h[2], joint_cfg[2], sim.simx_opmode_oneshot)
            sim.simxSetIntegerSignal(clientID, "PlotSignal", 1, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            
            target_now = valid_targets[i]
            
            # LOGIKA TUNGGU SESUAI MODE
            if is_continuous:
                sim.simxSynchronousTrigger(clientID)
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
            else:
                # Mode Target Acak: Tunggu robot bergerak dan stabil (~2.5 detik)
                for _ in range(50):
                    sim.simxSynchronousTrigger(clientID)
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)

            err = np.linalg.norm(np.array(pos) - np.array(target_now))
            
            path_actual_x.append(pos[0])
            path_actual_y.append(pos[1])
            path_actual_z.append(pos[2])
            stat_errors.append(err)
            
            if i % (20 if is_continuous else 2) == 0 or i == num_valid-1:
                print(f"Step {i:<3} | Err: {err:.6f} m")

        total_exec_time = time.time() - t_exec_start
        print("-" * 60)
        
        mae = np.mean(stat_errors)
        max_err = np.max(stat_errors)
        std_dev = np.std(stat_errors)
        rmse = np.sqrt(np.mean(np.square(stat_errors))) 

        print(f"🏁 RINGKASAN PERFORMA JALUR INI:")
        print(f"   ► Durasi Eksekusi      : {total_exec_time:.2f} detik")
        print(f"   ► Rata-rata Error (MAE): {mae:.6f} m")
        print(f"   ► RMSE (Tracking Error): {rmse:.6f} m")
        print(f"   ► Error Maksimum       : {max_err:.6f} m")
        print(f"   ► Standar Deviasi      : {std_dev:.6f} m")
        
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)

        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
        np.save(f"pos_dh_{base_name}.npy", np.column_stack([path_actual_x, path_actual_y, path_actual_z]))
        np.save(f"error_dh_{base_name}.npy", stat_errors)
        np.save(f"time_dh_{base_name}.npy", np.array([avg_time_per_target]))

        # Siapkan plot untuk jalur ini
        target_points = np.array(valid_targets)
        fig = plt.figure(figsize=(14, 7))
        fig.canvas.manager.set_window_title(f'Result: {base_name}') # Set nama window
        
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        # Jika mode acak, plot titik-titik saja (scatter), bukan garis putus-putus
        if is_continuous:
            ax1.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', label='Target Path')
        else:
            ax1.scatter(target_points[:,0], target_points[:,1], target_points[:,2], c='red', s=50, label='Random Targets')
            
        ax1.plot(path_actual_x, path_actual_y, path_actual_z, c='blue', linewidth=2, marker='o' if not is_continuous else None, label='Actual Robot Pos')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        ax1.set_title(f'3D Path Tracking (DH) - {base_name}\nMAE: {mae:.5f} m | RMSE: {rmse:.5f} m')
        ax1.set_xlim([0.0, 0.6]); ax1.set_ylim([-0.3, 0.3]); ax1.set_zlim([0, 0.6])
        ax1.legend()
        
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(stat_errors, color='purple', alpha=0.7, marker='o' if not is_continuous else None)
        ax2.axhline(mae, c='r', linestyle='--', label=f'MAE: {mae:.4f}')
        ax2.set_title('Settled Error per Target' if not is_continuous else 'Tracking Error per Step')
        ax2.set_ylabel('Error (m)')
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend()

        ax3 = fig.add_subplot(2, 2, 4)
        labels = ['Avg IK Calc (ms)', 'Sim Step (est. ms)']
        sim_step_est = 50.0 
        values = [avg_time_per_target, sim_step_est]
        bars = ax3.bar(labels, values, color=['green', 'orange'])
        ax3.set_title('Computational Cost')
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        # plt.show() ditunda hingga akhir program

    # --- SELESAI SEMUA JALUR ---
    print(f"\n{'='*60}")
    print("✅ SELURUH EKSEKUSI JALUR SELESAI")
    print("Membuka grafik hasil percobaan... (Tutup jendela grafik untuk mengakhiri program)")
    print(f"{'='*60}")
    
    sim.simxFinish(clientID)
    
    # Menampilkan kedua grafik (lurus dan lengkung) sekaligus di akhir program
    plt.show()

if __name__ == "__main__":
    main()