import numpy as np
import sys, os, time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program Jacobian IK DLS (3-Row DH) Started')

# =========================================
# KONFIGURASI UMUM
# ==========================================
TARGET_FILES = [
    "target/targets_lurus.npy",
    "target/targets_lengkung.npy"
] 

# =========================================
# PARAMETER ROBOT (DH - STRICT 3 ROWS)
# ==========================================
D1 = 0.35
A2 = 0.28
D2 = 0.07 
A3 = 0.28
D3 = 0.08 

# =========================================
# PARAMETER JACOBIAN SOLVER (DLS)
# ==========================================
MAX_ITER = 50        
TOLERANCE = 1e-4      
DAMPING = 0.1         
LEARNING_RATE = 1.0   

# =========================================
# FUNGSI MATEMATIKA (DH 3 Baris & JACOBIAN)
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
    
    T02 = T01 @ T12
    T_final = T02 @ T23
    
    pos = T_final[0:3, 3]
    transforms = [np.eye(4), T01, T02, T_final]
    return pos, transforms

def calculate_jacobian(transforms):
    o3 = transforms[-1][0:3, 3] 
    
    z0, o0 = transforms[0][0:3, 2], transforms[0][0:3, 3] 
    z1, o1 = transforms[1][0:3, 2], transforms[1][0:3, 3] 
    z2, o2 = transforms[2][0:3, 2], transforms[2][0:3, 3] 
    
    J1 = np.cross(z0, o3 - o0)
    J2 = np.cross(z1, o3 - o1)
    J3 = np.cross(z2, o3 - o2)
    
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
# MAIN PROGRAM
# =========================================
def main():
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    if clientID == -1:
        print("Gagal connect ke CoppeliaSim")
        sys.exit()
    print("Terhubung ke CoppeliaSim")
    
    sim.simxSynchronous(clientID, True)
    
    _, tip_h = sim.simxGetObjectHandle(clientID, 'tip', sim.simx_opmode_blocking)
    joint_names = ['joint1', 'joint2', 'joint3']
    joint_h = [sim.simxGetObjectHandle(clientID, n, sim.simx_opmode_blocking)[1] for n in joint_names]
    
    sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
    
    summary_results = {}

    for target_idx, TARGET_FILENAME in enumerate(TARGET_FILES):
        print(f"\n{'='*60}")
        print(f"MEMULAI EKSEKUSI JALUR [{target_idx+1}/{len(TARGET_FILES)}]: {TARGET_FILENAME}")
        print(f"{'='*60}")
        
        targets = []
        if os.path.exists(TARGET_FILENAME):
            loaded_data = np.load(TARGET_FILENAME)
            targets = loaded_data.tolist()
            print(f"Berhasil memuat {len(targets)} titik target.")
        else:
            print(f"File {TARGET_FILENAME} tidak ditemukan! Lewati jalur ini.")
            continue
            
        if not targets:
            continue

        print("\nMenghitung IK (Jacobian DLS Iterative)...")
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
        
        if num_valid == 0:
            continue
            
        avg_time_per_target = total_calc_time / num_valid
        avg_iter = total_iterations / num_valid
        
        print(f"{num_valid} titik diproses.")
        print(f"Total Waktu Komputasi : {total_calc_time:.4f} ms")
        print(f"Rata-rata per Target  : {avg_time_per_target:.4f} ms")
        print(f"Rata-rata Iterasi     : {avg_iter:.1f} iterasi/target")

        print("\nMengangkat lengan ke posisi aman (Safe Position)...")
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
        
        sim.simxPauseCommunication(clientID, True)
        sim.simxSetJointTargetPosition(clientID, joint_h[0], 0.0, sim.simx_opmode_oneshot)
        sim.simxSetJointTargetPosition(clientID, joint_h[1], 0.0, sim.simx_opmode_oneshot)
        sim.simxSetJointTargetPosition(clientID, joint_h[2], 0.0, sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        
        for _ in range(80): 
            sim.simxSynchronousTrigger(clientID)

        print("Turun menuju titik Start jalur ini...")
        start_joint = trajectory_joints[0]
        
        sim.simxPauseCommunication(clientID, True)
        for i in range(3):
            sim.simxSetJointTargetPosition(clientID, joint_h[i], start_joint[i], sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        
        for _ in range(100): 
            sim.simxSynchronousTrigger(clientID) 
            
        print("Robot siap di titik awal. Memulai perekaman data jalur...")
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
            
            sim.simxSynchronousTrigger(clientID)
            _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
            
            err = np.linalg.norm(np.array(pos) - np.array(target_now))
            
            path_actual_x.append(pos[0])
            path_actual_y.append(pos[1])
            path_actual_z.append(pos[2])
            stat_errors.append(err)
            
            if i % 20 == 0 or i == num_valid-1:
                print(f"Step {i:<3} | Err: {err:.6f} m")
                
        total_exec_time = time.time() - t_exec_start
        print("-" * 60)
        
        mae = np.mean(stat_errors)
        rmse = np.sqrt(np.mean(np.square(stat_errors)))
        
        print(f"RINGKASAN PERFORMA JALUR INI:")
        print(f"   Rata-rata Error (MAE) : {mae:.6f} m")
        print(f"   RMSE (Tracking)       : {rmse:.6f} m")
        
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)

        sim.simxPauseCommunication(clientID, True)
        sim.simxSetJointTargetPosition(clientID, joint_h[0], 0.0, sim.simx_opmode_oneshot)
        sim.simxSetJointTargetPosition(clientID, joint_h[1], 0.0, sim.simx_opmode_oneshot)
        sim.simxSetJointTargetPosition(clientID, joint_h[2], 0.0, sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        for _ in range(50):
            sim.simxSynchronousTrigger(clientID)

        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')

        np.save(f"error_jac_{base_name}.npy", np.array(stat_errors))
        np.save(f"time_jac_{base_name}.npy", np.array([avg_time_per_target]))
        np.save(f"iter_jac_{base_name}.npy", np.array([avg_iter]))
        np.save(f"pos_jac_{base_name}.npy",
        np.column_stack([path_actual_x, path_actual_y, path_actual_z]))

        target_points = np.array(valid_targets)
        
        # Simpan data untuk grafik komparasi nanti
        summary_results[base_name] = {'mae': mae, 'time': avg_time_per_target}

        # --- GRAFIK 1: 3D PATH SPASIAL ---
        fig_3d = plt.figure(figsize=(7, 6))
        fig_3d.canvas.manager.set_window_title(f'3D Path: {base_name}')
        ax1 = fig_3d.add_subplot(111, projection='3d')
        ax1.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1.5, label='Target Path')
        ax1.plot(path_actual_x, path_actual_y, path_actual_z, c='green', linewidth=2.5, label='Jacobian DLS Path')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        ax1.set_title(f'3D Path Tracking - {base_name}')
        ax1.set_xlim([0.0, 0.6]); ax1.set_ylim([-0.3, 0.3]); ax1.set_zlim([0, 0.6])
        ax1.legend()

        # --- GRAFIK 2: TRACKING ERROR ---
        fig_err = plt.figure(figsize=(7, 5))
        fig_err.canvas.manager.set_window_title(f'Error Plot: {base_name}')
        ax2 = fig_err.add_subplot(111)
        ax2.plot(stat_errors, color='green', alpha=0.8, linewidth=1.5)
        ax2.axhline(mae, c='r', linestyle='--', label=f'MAE: {mae:.4f} m')
        ax2.set_title(f'Tracking Error per Step - {base_name}')
        ax2.set_xlabel('Step Komputasi')
        ax2.set_ylabel('Error (m)')
        ax2.grid(True, linestyle=':', alpha=0.7)
        ax2.legend()

    # =========================================
    # GRAFIK 3 & 4: KOMPARASI ANALITIK VS JACOBIAN
    # =========================================
    print(f"\n{'='*60}")
    print("MEMBUAT GRAFIK KOMPARASI METODE")
    print(f"{'='*60}")
    
    # Data Historis dari Jurnal 1 (Metode Analitik)
    data_analitik = {
        'targets_lurus': {'mae': 0.0014, 'time': 0.0081},
        'targets_lengkung': {'mae': 0.0022, 'time': 0.0112}
    }
    
    labels = ['Jalur Lurus', 'Jalur Lengkung']
    x = np.arange(len(labels))
    width = 0.35
    
    mae_analitik = [data_analitik['targets_lurus']['mae'], data_analitik['targets_lengkung']['mae']]
    mae_jacobian = [summary_results.get('targets_lurus', {}).get('mae', 0), summary_results.get('targets_lengkung', {}).get('mae', 0)]
    
    time_analitik = [data_analitik['targets_lurus']['time'], data_analitik['targets_lengkung']['time']]
    time_jacobian = [summary_results.get('targets_lurus', {}).get('time', 0), summary_results.get('targets_lengkung', {}).get('time', 0)]

    # --- GRAFIK 3: KOMPARASI MAE ---
    fig_comp_err, ax_comp_err = plt.subplots(figsize=(8, 5))
    fig_comp_err.canvas.manager.set_window_title('Komparasi MAE')
    rects1 = ax_comp_err.bar(x - width/2, mae_analitik, width, label='Analitik DH (Jurnal 1)', color='blue')
    rects2 = ax_comp_err.bar(x + width/2, mae_jacobian, width, label='Jacobian DLS (Jurnal 2)', color='green')
    ax_comp_err.set_ylabel('Mean Absolute Error (m)')
    ax_comp_err.set_title('Komparasi Akurasi Pelacakan (MAE)')
    ax_comp_err.set_xticks(x)
    ax_comp_err.set_xticklabels(labels)
    ax_comp_err.legend()
    ax_comp_err.grid(axis='y', linestyle='--', alpha=0.7)
    
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax_comp_err.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    # --- GRAFIK 4: KOMPARASI WAKTU KOMPUTASI ---
    fig_comp_time, ax_comp_time = plt.subplots(figsize=(8, 5))
    fig_comp_time.canvas.manager.set_window_title('Komparasi Waktu Komputasi')
    rects3 = ax_comp_time.bar(x - width/2, time_analitik, width, label='Analitik DH (Jurnal 1)', color='blue')
    rects4 = ax_comp_time.bar(x + width/2, time_jacobian, width, label='Jacobian DLS (Jurnal 2)', color='green')
    ax_comp_time.set_ylabel('Waktu Komputasi (ms)')
    ax_comp_time.set_title('Komparasi Kecepatan Perhitungan per Target')
    ax_comp_time.set_xticks(x)
    ax_comp_time.set_xticklabels(labels)
    ax_comp_time.legend()
    ax_comp_time.grid(axis='y', linestyle='--', alpha=0.7)
    
    for rect in rects3 + rects4:
        height = rect.get_height()
        ax_comp_time.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    sim.simxFinish(clientID)
    print("Semua proses selesai. Menampilkan grafik terpisah...")
    plt.show()

if __name__ == "__main__":
    main()