import numpy as np
import sys, os, time, math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn as nn
import joblib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

TARGET_FILES = [
    "target/targets_lengkung.npy",
    "target/targets_lurus.npy"
]
MODEL_PATH = "model/ik_model_2L_Ref_Baseline.pth" 
SCALER_PATH = "model/scaler_MLP_Global.pkl"

# Ganti dengan list target yang ingin dieksekusi berurutan
TARGET_FILES = [
    "target/targets_lengkung.npy"
    # "target/targets_lurus.npy"
] 
USE_QUINTIC_GENERATOR = False 
NUM_POINTS = 100

# =========================================
# 2. PARAMETER ROBOT (DH)
# ==========================================
D1 = 0.35
A2 = 0.28
D2 = 0.08
A3 = 0.28
D3 = 0.04
D_TIP = 0.03
LATERAL_OFFSET = 0.15  
HOME_POS = [0.4779, 0.150, 0.5479]

MAX_ITER = 50        
TOLERANCE = 1e-4      
DAMPING = 0.1         
LEARNING_RATE = 1.0   

class IK_Model_Class(nn.Module):
    def __init__(self):
        super(IK_Model_Class, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 6) 
        )
    def forward(self, x): 
        return self.net(x)

def solve_ik_analytic(x, y, z):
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
        
        if D > (A2 + A3): return None
        
        cos_q2 = (D_sq - A2**2 - A3**2) / (2 * A2 * A3)
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        q2 = math.acos(cos_q2)  
        
        k1 = A2 + A3 * math.cos(q2)
        k2 = A3 * math.sin(q2)
        q1 = math.atan2(Y_planar, X_planar) - math.atan2(k2, k1)
        
        theta2_final = q1 + (math.pi / 4.0)
        theta3_final = q2 - (math.pi / 4.0)
        
        return [theta1, theta2_final, theta3_final]
    except Exception:
        return None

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

def solve_hybrid_ik(target_pos, model, scaler, use_nn, initial_guess):
    if use_nn:
        target_in = np.array([target_pos])
        input_scaled = scaler.transform(target_in)
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
        
        with torch.no_grad():
            nn_output = model(input_tensor).numpy()[0] 
        
        th1 = np.arctan2(nn_output[0], nn_output[1]) 
        th2 = np.arctan2(nn_output[2], nn_output[3]) 
        th3 = np.arctan2(nn_output[4], nn_output[5]) 
        theta_nn = np.array([th1, th2, th3], dtype=float)
        
        pos_nn, _ = forward_kinematics(theta_nn)
        err_nn = np.linalg.norm(target_pos - pos_nn)
        
        if err_nn > 0.3: 
            theta = np.array(initial_guess, dtype=float)
        else:
            theta = theta_nn
    else:
        theta = np.array(initial_guess, dtype=float)
        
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

def return_to_home(clientID, joint_h):
    print("Returning to Home Position...")
    home_joints = solve_ik_analytic(HOME_POS[0], HOME_POS[1], HOME_POS[2])
    if home_joints is None: 
        home_joints = [0.0, 0.0, 0.0]
    sim.simxPauseCommunication(clientID, True)
    for i in range(3): 
        sim.simxSetJointTargetPosition(clientID, joint_h[i], home_joints[i], sim.simx_opmode_oneshot)
    sim.simxPauseCommunication(clientID, False)
    for _ in range(50): 
        sim.simxSynchronousTrigger(clientID)

def execute_trajectory(trajectory, valid_targets, method_name, clientID, joint_h, tip_h):
    print(f"Moving robot using {method_name}...")
    sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
    
    sim.simxPauseCommunication(clientID, True)
    for i in range(3): 
        sim.simxSetJointTargetPosition(clientID, joint_h[i], trajectory[0][i], sim.simx_opmode_oneshot)
    sim.simxPauseCommunication(clientID, False)
    for _ in range(50): 
        sim.simxSynchronousTrigger(clientID)
    
    x_act, y_act, z_act, errors = [], [], [], []
    for i, joint_cfg in enumerate(trajectory):
        sim.simxPauseCommunication(clientID, True)
        for j in range(3): 
            sim.simxSetJointTargetPosition(clientID, joint_h[j], joint_cfg[j], sim.simx_opmode_oneshot)
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 1, sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        
        sim.simxSynchronousTrigger(clientID)
        _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
        err = np.linalg.norm(np.array(pos) - np.array(valid_targets[i]))
        x_act.append(pos[0])
        y_act.append(pos[1])
        z_act.append(pos[2])
        errors.append(err)
        
    sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
    return x_act, y_act, z_act, errors

def main():
    print("Loading Neural Network Model & Scaler...")
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("Model or Scaler file not found. Ensure paths are correct.")
        sys.exit()
        
    model = IK_Model_Class()
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
    except RuntimeError:
        print("Model structure mismatch.")
        sys.exit()
    model.eval()
    scaler = joblib.load(SCALER_PATH)
    
    sim.simxFinish(-1)
    clientID = sim.simxStart('127.0.0.1', 19999, True, True, 5000, 5)
    
    if clientID == -1:
        print("Failed to connect to CoppeliaSim")
        sys.exit()
    print("Connected to CoppeliaSim")
    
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
                print(f"❌ File {TARGET_FILENAME} tidak ditemukan! Lewati jalur ini."); continue

        if not targets: print("❌ Error: List target kosong! Lewati."); continue

        # --- AUTO DETECT MODE ---
        is_continuous = False
        if len(targets) > 1:
            dist_step = np.linalg.norm(np.array(targets[0]) - np.array(targets[1]))
            if dist_step < 0.05: 
                is_continuous = True
                
        if is_continuous:
            print("🛣️ Terdeteksi Mode: CONTINUOUS PATH (Jalur Mulus, titik rapat)")
        else:
            print("🎯 Terdeteksi Mode: POINT-TO-POINT (Target Acak, menunggu di tiap titik)")

        print("\n⚙️ Menghitung IK (Hybrid Cerdas)...")
        trajectory_joints = []  
        valid_targets = []      
        
        t_calc_start = time.perf_counter()
        total_iterations = 0
        last_solution = [0.0, 0.0, 0.0]
        
        for idx, target in enumerate(targets):
            if idx == 0 or not is_continuous:
                sol, converged, iters = solve_hybrid_ik(target, model, scaler, use_nn=True, initial_guess=last_solution)
            else:
                sol, converged, iters = solve_hybrid_ik(target, model, scaler, use_nn=False, initial_guess=last_solution)
                
            trajectory_joints.append(sol)
            valid_targets.append(target)
            total_iterations += iters
            last_solution = sol

        t_calc_end = time.perf_counter()
        
        num_valid = len(trajectory_joints)
        if num_valid == 0: print("❌ Gagal Total, lewati."); continue

        total_calc_time = (t_calc_end - t_calc_start) * 1000 
        avg_time_per_target = total_calc_time / num_valid
        avg_iter = total_iterations / num_valid

        print(f"\n✅ {num_valid} titik diproses.")
        print(f"⏱️  Total Waktu Komputasi : {total_calc_time:.4f} ms")
        print(f"⚡ Rata-rata per Target    : {avg_time_per_target:.4f} ms")
        print(f"🔄 Rata-rata Iterasi Jac   : {avg_iter:.1f} iterasi/target")

        # --- 3. INITIALIZATION ---
        print("\n🚀 Setup posisi awal (Bergerak menuju titik Start jalur ini)...")
        start_joint = trajectory_joints[0]
        
        sim.simxPauseCommunication(clientID, True)
        for i in range(3):
            sim.simxSetJointTargetPosition(clientID, joint_h[i], start_joint[i], sim.simx_opmode_oneshot)
        sim.simxPauseCommunication(clientID, False)
        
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

            if is_continuous:
                sim.simxSynchronousTrigger(clientID)
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
            else:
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
        
        print(f"🏁 HASIL AKHIR JALUR INI (HYBRID):")
        print(f"   ► Durasi Gerakan    : {total_exec_time:.2f} detik")
        print(f"   ► Rata-rata Error   : {mae:.6f} m")
        print(f"   ► RMSE (Tracking)   : {rmse:.6f} m")
        print(f"   ► Max Error         : {max_err:.6f} m")
        print(f"   ► Standar Deviasi   : {std_dev:.6f} m")
        
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)

        # =========================================
        # EKSPOR DATA UNTUK GRAFIK GABUNGAN BAB 4.3
        # =========================================
        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
        np.save(f"error_hybrid_{base_name}.npy", stat_errors)
        np.save(f"time_hybrid_{base_name}.npy", np.array([avg_time_per_target]))
        np.save(f"iter_hybrid_{base_name}.npy", np.array([avg_iter]))
        print(f"💾 Data diekspor: error_hybrid_{base_name}.npy")

        # =========================================
        # VISUALISASI JALUR INI
        # =========================================
        target_points = np.array(valid_targets)
        fig = plt.figure(figsize=(14, 7))
        fig.canvas.manager.set_window_title(f'Result: {base_name}') # Set nama window
        
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        if is_continuous:
            ax1.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1, label='Target')
        else:
            ax1.scatter(target_points[:,0], target_points[:,1], target_points[:,2], c='red', s=50, label='Random Targets')
            
        ax1.plot(path_actual_x, path_actual_y, path_actual_z, c='orange', linewidth=2, marker='o' if not is_continuous else None, label='Actual Hybrid Path')
        ax1.set_title(f'Tracking Path (Hybrid) - {base_name}\nMAE: {mae:.4f} m | RMSE: {rmse:.4f} m')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        
        ax1.set_xlim([0.0, 0.6])
        ax1.set_ylim([-0.3, 0.3])
        ax1.set_zlim([0, 0.6])
        ax1.legend()
        
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(stat_errors, color='orange', alpha=0.7, marker='o' if not is_continuous else None)
        ax2.axhline(mae, c='r', linestyle='--', label=f'MAE: {mae:.4f}')
        ax2.set_title('Settled Error per Target' if not is_continuous else 'Tracking Error per Step')
        ax2.set_ylabel('Error (m)')
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend()

        ax3 = fig.add_subplot(2, 2, 4)
        labels = ['Avg Hybrid (ms)', 'Sim Step (est. ms)']
        sim_step_est = 50.0 
        values = [avg_time_per_target, sim_step_est]
        
        bars = ax3.bar(labels, values, color=['darkorange', 'brown'])
        ax3.set_title('Computational Cost')
        ax3.set_ylabel('Time (ms)')
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        # plt.show() ditunda

    # --- SELESAI SEMUA JALUR ---
    print(f"\n{'='*60}")
    print("✅ SELURUH EKSEKUSI JALUR SELESAI")
    print("Membuka grafik hasil percobaan... (Tutup jendela grafik untuk mengakhiri program)")
    print(f"{'='*60}")
    
    # Putuskan koneksi dari CoppeliaSim
    sim.simxFinish(clientID)
    
    # Tampilkan semua grafik sekaligus di akhir
    plt.show()

if __name__ == "__main__":
    main()