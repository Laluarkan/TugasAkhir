import numpy as np
import sys, os, time
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Tambahkan path ke API CoppeliaSim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program Jacobian IK Continuous/PTP Path (Auto-Detect) Started')

# =========================================
# KONFIGURASI UMUM
# ==========================================
TARGET_FILENAME = "target/targets_lengkung.npy" # Sesuaikan dengan target
USE_QUINTIC_GENERATOR = False  
NUM_POINTS = 100              

# =========================================
# PARAMETER ROBOT (DH)
# ==========================================
D1 = 0.35
A2 = 0.28
D2 = 0.08 
A3 = 0.28
D3 = 0.04 
D_TIP = 0.03

# =========================================
# PARAMETER JACOBIAN SOLVER
# ==========================================
MAX_ITER = 50        
TOLERANCE = 1e-4      
DAMPING = 0.1         
LEARNING_RATE = 1.0   

# =========================================
# FUNGSI MATEMATIKA (DH & JACOBIAN)
# ==========================================
def dh_matrix(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0.,     sa,     ca,    d],
        [0.,     0.,     0.,   1.]
    ])

def forward_kinematics(thetas):
    th1, th2, th3 = thetas
    T01 = dh_matrix(0, -np.pi/2, D1, th1)
    T12 = dh_matrix(A2, 0, D2, th2 - np.pi/4) 
    T23 = dh_matrix(A3, 0, D3, th3 + np.pi/4) 
    T3_tip = dh_matrix(0, 0, D_TIP, 0)

    T02 = T01 @ T12
    T03 = T02 @ T23
    T_final = T03 @ T3_tip
    
    pos = T_final[0:3, 3]
    transforms = [np.eye(4), T01, T02, T03, T_final]
    return pos, transforms

def calculate_jacobian(transforms):
    o_tip = transforms[-1][0:3, 3]
    z0, o0 = transforms[0][0:3, 2], transforms[0][0:3, 3] 
    z1, o1 = transforms[1][0:3, 2], transforms[1][0:3, 3] 
    z2, o2 = transforms[2][0:3, 2], transforms[2][0:3, 3] 
    
    J1 = np.cross(z0, o_tip - o0)
    J2 = np.cross(z1, o_tip - o1)
    J3 = np.cross(z2, o_tip - o2)
    return np.column_stack((J1, J2, J3))

def solve_ik_jacobian(target_pos, initial_theta):
    theta = np.array(initial_theta, dtype=float)
    for i in range(MAX_ITER):
        current_pos, transforms = forward_kinematics(theta)
        error = target_pos - current_pos
        
        err_norm = np.linalg.norm(error)
        if err_norm < TOLERANCE:
            return theta, True, i+1
            
        J = calculate_jacobian(transforms)
        lambda_sq = DAMPING**2
        JJT = J @ J.T
        inv_term = np.linalg.inv(JJT + lambda_sq * np.eye(3))
        d_theta = J.T @ inv_term @ error
        
        theta += LEARNING_RATE * d_theta
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        
    return theta, False, MAX_ITER

# =========================================
# FUNGSI QUINTIC GENERATOR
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

    targets = []
    if USE_QUINTIC_GENERATOR:
        print("⚠️ Mode: Generate Quintic Path")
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
            print(f"❌ File {TARGET_FILENAME} tidak ditemukan!"); sys.exit()

    if not targets:
        print("❌ Error: List target kosong!"); sys.exit()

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

    print("\n⚙️ Menghitung IK (Jacobian Iterative)...")
    trajectory_joints = []  
    valid_targets = []      
    
    last_theta = [0.0, 0.0, 0.0] 
    t_calc_start = time.perf_counter()
    total_iterations = 0
    
    for idx, target in enumerate(targets):
        sol, converged, iters = solve_ik_jacobian(target, last_theta)
        trajectory_joints.append(sol)
        valid_targets.append(target)
        last_theta = sol 
        total_iterations += iters

    t_calc_end = time.perf_counter()
    
    total_calc_time = (t_calc_end - t_calc_start) * 1000 
    num_valid = len(trajectory_joints)
    avg_time_per_target = total_calc_time / num_valid
    avg_iter = total_iterations / num_valid

    print(f"✅ {num_valid} titik diproses.")
    print(f"⏱️  Total Waktu Komputasi : {total_calc_time:.4f} ms")
    print(f"⚡ Rata-rata per Target    : {avg_time_per_target:.4f} ms")
    print(f"🔄 Rata-rata Iterasi       : {avg_iter:.1f} iterasi/target")

    # --- 3. INITIALIZATION ---
    print("\n🚀 Setup posisi awal (Bergerak menuju titik Start)...")
    sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
    start_joint = trajectory_joints[0]
    
    sim.simxPauseCommunication(clientID, True)
    for i in range(3):
        sim.simxSetJointTargetPosition(clientID, joint_h[i], start_joint[i], sim.simx_opmode_oneshot)
    sim.simxPauseCommunication(clientID, False)
    
    # Tunggu lebih lama agar robot stabil di titik awal
    for _ in range(100): 
        sim.simxSynchronousTrigger(clientID) 
        
    print("✅ Robot siap dan stabil di titik awal. Memulai perekaman data...")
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

    print(f"🏁 RINGKASAN PERFORMA (JACOBIAN):")
    print(f"   ► Durasi Gerakan    : {total_exec_time:.2f} detik")
    print(f"   ► Rata-rata Error   : {mae:.6f} m")
    print(f"   ► RMSE (Tracking)   : {rmse:.6f} m")
    print(f"   ► Error Maksimum    : {max_err:.6f} m")
    print(f"   ► Standar Deviasi   : {std_dev:.6f} m")
    
    sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
    sim.simxFinish(clientID)

    # =========================================
    # EKSPOR DATA UNTUK GRAFIK GABUNGAN BAB 4.3
    # =========================================
    base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
    np.save(f"error_jac_{base_name}.npy", stat_errors)
    np.save(f"time_jac_{base_name}.npy", np.array([avg_time_per_target]))
    np.save(f"iter_jac_{base_name}.npy", np.array([avg_iter]))
    print(f"💾 Data diekspor: error_jac_{base_name}.npy")

    # =========================================
    # VISUALISASI
    # =========================================
    target_points = np.array(valid_targets)
    fig = plt.figure(figsize=(14, 7))
    
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    # Plot Scatter untuk Target Acak, Plot Garis untuk Continuous
    if is_continuous:
        ax1.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1, label='Target Path')
    else:
        ax1.scatter(target_points[:,0], target_points[:,1], target_points[:,2], c='red', s=50, label='Random Targets')
        
    ax1.plot(path_actual_x, path_actual_y, path_actual_z, c='green', linewidth=2, marker='o' if not is_continuous else None, label='Jacobian Path')
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    ax1.set_title(f'Jacobian Tracking\nMAE: {mae:.5f} m | RMSE: {rmse:.5f} m')
    
    # Penguncian Skala Matplotlib
    ax1.set_xlim([0.0, 0.6])
    ax1.set_ylim([-0.3, 0.3])
    ax1.set_zlim([0, 0.6])
    ax1.legend()
    
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(stat_errors, color='green', alpha=0.7, marker='o' if not is_continuous else None)
    ax2.axhline(mae, c='r', linestyle='--', label=f'MAE: {mae:.4f}')
    ax2.set_title('Settled Error per Target' if not is_continuous else 'Tracking Error per Step')
    ax2.set_ylabel('Error (m)')
    ax2.grid(True)
    ax2.legend()

    ax3 = fig.add_subplot(2, 2, 4)
    labels = ['Avg Jacobian (ms)', 'Sim Step (est. ms)']
    sim_step_est = 50.0 
    values = [avg_time_per_target, sim_step_est]
    
    bars = ax3.bar(labels, values, color=['darkgreen', 'orange'])
    ax3.set_title('Computational Cost')
    ax3.set_ylabel('Time (ms)')
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()