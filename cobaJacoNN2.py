import numpy as np
import sys, os, time
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn as nn
import joblib

# Tambahkan path ke API CoppeliaSim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program HYBRID IK (Ref Model Style) Started')

# =========================================
# 1. KONFIGURASI FILE & MODEL
# =========================================
# Sesuai nama output dari script training yang baru
MODEL_PATH = "ik_model_REF_TF_Style.pth" 
SCALER_PATH = "scaler_MLP_Global.pkl"

TARGET_FILENAME = "targets_lengkung.npy"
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

# Parameter Jacobian Refinement
MAX_ITER_JACOBIAN = 20  
TOLERANCE = 1e-4        # 0.1 mm
DAMPING = 0.05          # DLS Damping

# =========================================
# 3. DEFINISI MODEL (SESUAI Model_Ref_TFStyle)
# =========================================
class IK_Model_Class(nn.Module):
    def __init__(self):
        super(IK_Model_Class, self).__init__()
        # Struktur persis seperti Model_Ref_TFStyle di training
        # 3 Input -> 256 -> 256 -> 256 -> 6 Output
        # TANPA DROPOUT
        self.net = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 6) # Output: sin_t1, cos_t1, ..., cos_t3
        )
    def forward(self, x): return self.net(x)

# =========================================
# 4. FUNGSI MATEMATIKA (FK & JACOBIAN)
# =========================================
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

# =========================================
# 5. SOLVER HYBRID (SMOOTH VERSION)
# =========================================
def solve_hybrid_ik(target_pos, model, scaler, prev_theta=None):
    # --- STEP 1: NN PREDICTION ---
    target_in = np.array([target_pos])
    input_scaled = scaler.transform(target_in)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        nn_output = model(input_tensor).numpy()[0] 
    
    # Konversi ke Radian
    th1 = np.arctan2(nn_output[0], nn_output[1])
    th2 = np.arctan2(nn_output[2], nn_output[3])
    th3 = np.arctan2(nn_output[4], nn_output[5])
    
    nn_guess = np.array([th1, th2, th3])

    # --- STEP 2: LOGIKA KONTINUITAS (SMOOTHING) ---
    if prev_theta is not None:
        # Jika NN menebak posisi yang jauh dari posisi robot sekarang (lompatan > 0.5 rad)
        # Kita abaikan tebakan NN, dan pakai posisi terakhir robot sebagai start point
        # Ini mencegah robot "kejang" atau zig-zag
        dist = np.linalg.norm(nn_guess - prev_theta)
        
        if dist > 0.5: 
            theta = prev_theta.copy() # Abaikan NN, pakai posisi terakhir
        else:
            # Campur (Blend) tebakan NN dengan posisi terakhir agar mulus
            # 30% NN, 70% Posisi Terakhir
            theta = (0.3 * nn_guess) + (0.7 * prev_theta)
    else:
        theta = nn_guess

    # --- STEP 3: JACOBIAN REFINEMENT ---
    # Damping dinamis untuk stabilitas
    CURRENT_DAMPING = 0.15 
    
    curr_pos, _ = forward_kinematics(theta)
    if np.linalg.norm(target_pos - curr_pos) < TOLERANCE:
        return theta, True, 0

    for i in range(MAX_ITER_JACOBIAN):
        current_pos, transforms = forward_kinematics(theta)
        error = target_pos - current_pos
        
        err_norm = np.linalg.norm(error)
        if err_norm < TOLERANCE:
            return theta, True, i+1
            
        J = calculate_jacobian(transforms)
        
        lambda_val = CURRENT_DAMPING + (0.5 * err_norm)
        lambda_sq = lambda_val**2
        
        JJT = J @ J.T
        inv_term = np.linalg.inv(JJT + lambda_sq * np.eye(3))
        d_theta = J.T @ inv_term @ error
        
        # CLAMPING: Batasi kecepatan perubahan sudut (Max 0.05 rad per iterasi)
        d_theta = np.clip(d_theta, -0.05, 0.05) 
        
        theta += d_theta 
        theta = (theta + np.pi) % (2 * np.pi) - np.pi 
        
    return theta, False, MAX_ITER_JACOBIAN

# =========================================
# 6. QUINTIC GENERATOR (HELPER)
# =========================================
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
# 7. MAIN PROGRAM
# =========================================
def main():
    # --- A. LOAD MODEL & SCALER ---
    print("🧠 Memuat Model AI & Scaler...")
    
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print(f"❌ Error: File tidak ditemukan! Cek {MODEL_PATH} dan {SCALER_PATH}")
        sys.exit()
        
    model = IK_Model_Class()
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
    except RuntimeError as e:
        print("\n❌ Error Struktur Model!")
        print("Pastikan class IK_Model_Class cocok dengan Model_Ref_TFStyle.")
        print(f"Detail: {e}")
        sys.exit()

    model.eval()
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model AI & Scaler Siap.")

    # --- B. CONNECT SIM ---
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

    # --- 1. LOAD TARGETS ---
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

    if not targets: print("❌ Error: List target kosong!"); sys.exit()

    # --- 2. PRE-CALCULATION ---
    print("\n⚙️ Menghitung IK (Hybrid: Ref Model -> Jacobian)...")
    trajectory_joints = []  
    valid_targets = []      
    
    t_calc_start = time.perf_counter()
    total_iterations = 0
    
    last_solution = None # Variabel untuk menyimpan solusi sebelumnya
    
    for idx, target in enumerate(targets):
        # Kirim last_solution ke solver
        sol, converged, iters = solve_hybrid_ik(target, model, scaler, prev_theta=last_solution)
        
        trajectory_joints.append(sol)
        valid_targets.append(target)
        total_iterations += iters
        
        # Simpan solusi ini untuk iterasi berikutnya
        last_solution = sol

    t_calc_end = time.perf_counter()
    
    num_valid = len(trajectory_joints)
    if num_valid == 0: print("❌ Gagal Total"); return

    total_calc_time = (t_calc_end - t_calc_start) * 1000 
    avg_time_per_target = total_calc_time / num_valid
    avg_iter = total_iterations / num_valid

    print(f"✅ {num_valid} titik diproses.")
    print(f"⏱️  Total Waktu Komputasi : {total_calc_time:.4f} ms")
    print(f"⚡ Rata-rata per Target    : {avg_time_per_target:.4f} ms")
    print(f"🔄 Rata-rata Iterasi Jac   : {avg_iter:.1f} iterasi/target")

    # --- 3. EXECUTION ---
    print("\n🚀 Memulai gerakan robot...")
    start_joint = trajectory_joints[0]
    
    sim.simxPauseCommunication(clientID, True)
    for i in range(3):
        sim.simxSetJointTargetPosition(clientID, joint_h[i], start_joint[i], sim.simx_opmode_oneshot)
    sim.simxPauseCommunication(clientID, False)
    
    for _ in range(20): sim.simxSynchronousTrigger(clientID)
        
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
        
        sim.simxSynchronousTrigger(clientID)
        
        _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
        path_actual_x.append(pos[0])
        path_actual_y.append(pos[1])
        path_actual_z.append(pos[2])

        target_now = valid_targets[i]
        err = np.linalg.norm(np.array(pos) - np.array(target_now))
        stat_errors.append(err)
        
        if i % 20 == 0 or i == num_valid-1:
            print(f"Step {i:<3} | Err: {err:.6f} m")

    total_exec_time = time.time() - t_exec_start
    print("-" * 60)
    
    mae = np.mean(stat_errors)
    max_err = np.max(stat_errors)
    
    print(f"🏁 HASIL AKHIR:")
    print(f"   MAE Error: {mae:.6f} m")
    print(f"   Max Error: {max_err:.6f} m")
    
    sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
    sim.simxFinish(clientID)

    # VISUALISASI
    target_points = np.array(valid_targets)
    fig = plt.figure(figsize=(10, 5))
    
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='r', linestyle='--', label='Target')
    ax1.plot(path_actual_x, path_actual_y, path_actual_z, c='b', linewidth=2, label='Actual')
    ax1.set_title(f'Tracking Path (MAE: {mae:.4f} m)')
    ax1.legend()
    
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(stat_errors, color='purple')
    ax2.set_title('Error per Step')
    ax2.set_ylabel('Error (m)')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()