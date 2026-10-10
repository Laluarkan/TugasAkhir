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
    return_to_home(clientID, joint_h)
    
    summary_results = []
    
    for target_idx, TARGET_FILENAME in enumerate(TARGET_FILES):
        print(f"\n{'='*60}")
        print(f"STARTING PATH EXECUTION [{target_idx+1}/{len(TARGET_FILES)}]: {TARGET_FILENAME}")
        print(f"{'='*60}")
        
        if not os.path.exists(TARGET_FILENAME):
            print(f"File {TARGET_FILENAME} not found. Skipping.")
            continue
            
        targets = np.load(TARGET_FILENAME).tolist()
        if not targets: continue
            
        is_continuous = False
        if len(targets) > 1:
            dist_step = np.linalg.norm(np.array(targets[0]) - np.array(targets[1]))
            if dist_step < 0.05:
                is_continuous = True
                
        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
        path_label = "Curved Path" if "lengkung" in base_name.lower() else "Straight Path"
        
        traj_ana, traj_jac, traj_hyb = [], [], []
        valid_targets_ana, valid_targets_jac, valid_targets_hyb = [], [], []
        
        t_start = time.perf_counter() 
        for target in targets:
            sol = solve_ik_analytic(target[0], target[1], target[2])
            if sol is not None:
                traj_ana.append(sol)
                valid_targets_ana.append(target)
        time_ana = ((time.perf_counter() - t_start) * 1000) / len(traj_ana) if traj_ana else 0
        iter_ana = 1.0 
        
        last_theta = [0.0, 0.0, 0.0] 
        total_iter_jac = 0
        t_start = time.perf_counter()
        for target in targets:
            sol, _, iters = solve_ik_jacobian(target, last_theta)
            traj_jac.append(sol)
            valid_targets_jac.append(target)
            total_iter_jac += iters
            last_theta = sol
        time_jac = ((time.perf_counter() - t_start) * 1000) / len(traj_jac) if traj_jac else 0
        iter_jac = total_iter_jac / len(traj_jac) if traj_jac else 0
        
        last_theta = [0.0, 0.0, 0.0] 
        total_iter_hyb = 0
        t_start = time.perf_counter()
        for idx, target in enumerate(targets):
            use_nn = (idx == 0 or not is_continuous)
            sol, _, iters = solve_hybrid_ik(target, model, scaler, use_nn, last_theta)
            traj_hyb.append(sol)
            valid_targets_hyb.append(target)
            total_iter_hyb += iters
            last_theta = sol
        time_hyb = ((time.perf_counter() - t_start) * 1000) / len(traj_hyb) if traj_hyb else 0
        iter_hyb = total_iter_hyb / len(traj_hyb) if traj_hyb else 0
        
        path_x_ana, path_y_ana, path_z_ana, err_ana = [], [], [], []
        path_x_jac, path_y_jac, path_z_jac, err_jac = [], [], [], []
        path_x_hyb, path_y_hyb, path_z_hyb, err_hyb = [], [], [], []
        
        if traj_ana:
            path_x_ana, path_y_ana, path_z_ana, err_ana = execute_trajectory(traj_ana, valid_targets_ana, "Analytic DH", clientID, joint_h, tip_h)
            return_to_home(clientID, joint_h)
            
        if traj_jac:
            path_x_jac, path_y_jac, path_z_jac, err_jac = execute_trajectory(traj_jac, valid_targets_jac, "Jacobian DLS", clientID, joint_h, tip_h)
            return_to_home(clientID, joint_h)
            
        if traj_hyb:
            path_x_hyb, path_y_hyb, path_z_hyb, err_hyb = execute_trajectory(traj_hyb, valid_targets_hyb, "Hybrid (Jacobian + NN)", clientID, joint_h, tip_h)
            return_to_home(clientID, joint_h)
            
        mae_ana = np.mean(err_ana) if err_ana else 0
        mae_jac = np.mean(err_jac) if err_jac else 0
        mae_hyb = np.mean(err_hyb) if err_hyb else 0
        
        rmse_ana = np.sqrt(np.mean(np.square(err_ana))) if err_ana else 0
        rmse_jac = np.sqrt(np.mean(np.square(err_jac))) if err_jac else 0
        rmse_hyb = np.sqrt(np.mean(np.square(err_hyb))) if err_hyb else 0
        
        summary_results.append({
            "path": path_label,
            "mae_ana": mae_ana, "rmse_ana": rmse_ana, "time_ana": time_ana, "iter_ana": iter_ana,
            "mae_jac": mae_jac, "rmse_jac": rmse_jac, "time_jac": time_jac, "iter_jac": iter_jac,
            "mae_hyb": mae_hyb, "rmse_hyb": rmse_hyb, "time_hyb": time_hyb, "iter_hyb": iter_hyb
        })
        
        target_points = np.array(valid_targets_ana)
        
        fig_3d = plt.figure(figsize=(10, 8))
        fig_3d.canvas.manager.set_window_title(f'3D Path: {path_label}')
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        ax_3d.scatter(0, 0, 0, c='black', marker='^', s=150, label='Base Robot')
        
        ax_3d.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1.5, label='Target Path (Full)')
        
        sampled_idx = np.linspace(0, len(target_points) - 1, min(30, len(target_points)), dtype=int)
        ax_3d.scatter(target_points[sampled_idx, 0], target_points[sampled_idx, 1], target_points[sampled_idx, 2], c='yellow', edgecolors='orange', s=100, marker='o', label='Sampled 30 Targets', zorder=5)
        
        ax_3d.plot(path_x_ana, path_y_ana, path_z_ana, c='blue', linewidth=1.5, alpha=0.7, label='Analytic DH')
        ax_3d.plot(path_x_jac, path_y_jac, path_z_jac, c='green', linewidth=1.5, alpha=0.7, label='Jacobian DLS')
        ax_3d.plot(path_x_hyb, path_y_hyb, path_z_hyb, c='orange', linewidth=2.0, alpha=0.9, label='Hybrid (Jac+NN)')
        
        if len(target_points) > 0:
            ax_3d.text(target_points[0, 0], target_points[0, 1], target_points[0, 2] + 0.02, "Start", color='black', fontweight='bold', ha='center')
            ax_3d.text(target_points[-1, 0], target_points[-1, 1], target_points[-1, 2] + 0.02, "End", color='black', fontweight='bold', ha='center')
            
        ax_3d.set_xlabel('X (m)'); ax_3d.set_ylabel('Y (m)'); ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title(f'3D Path Tracking Comparison - {path_label}')
        ax_3d.set_xlim([-0.1, 0.6]); ax_3d.set_ylim([-0.3, 0.3]); ax_3d.set_zlim([0, 0.6])
        ax_3d.legend()
        fig_3d.tight_layout()
        
        fig_err = plt.figure(figsize=(10, 5))
        fig_err.canvas.manager.set_window_title(f'Error: {path_label}')
        ax_err = fig_err.add_subplot(111)
        ax_err.plot(err_ana, color='blue', alpha=0.7, label=f'Analytic DH (MAE: {mae_ana:.4f} m)')
        ax_err.plot(err_jac, color='green', alpha=0.7, label=f'Jacobian DLS (MAE: {mae_jac:.4f} m)')
        ax_err.plot(err_hyb, color='orange', alpha=0.9, label=f'Hybrid Jac+NN (MAE: {mae_hyb:.4f} m)')
        ax_err.set_title(f'Tracking Error per Step - {path_label}')
        ax_err.set_ylabel('Error (m)')
        ax_err.set_xlabel('Computation Step')
        ax_err.grid(True, linestyle=':', alpha=0.7)
        ax_err.legend()
        fig_err.tight_layout()
        
    sim.simxFinish(clientID)
    
    paths = [r['path'] for r in summary_results]
    x = np.arange(len(paths))
    width = 0.25
    
    fig_mae, ax_mae = plt.subplots(figsize=(10, 6))
    fig_mae.canvas.manager.set_window_title('Overall MAE Comparison')
    ax_mae.bar(x - width, [r['mae_ana'] for r in summary_results], width, label='Analytic DH', color='blue')
    ax_mae.bar(x,         [r['mae_jac'] for r in summary_results], width, label='Jacobian DLS', color='green')
    ax_mae.bar(x + width, [r['mae_hyb'] for r in summary_results], width, label='Hybrid Jac+NN', color='orange')
    ax_mae.set_ylabel('Mean Absolute Error (m)')
    ax_mae.set_title('Tracking Accuracy Comparison (MAE)')
    ax_mae.set_xticks(x); ax_mae.set_xticklabels(paths)
    ax_mae.legend(); ax_mae.grid(axis='y', linestyle='--', alpha=0.7)
    for container in ax_mae.containers: ax_mae.bar_label(container, fmt='%.4f', padding=3)

    fig_rmse, ax_rmse = plt.subplots(figsize=(10, 6))
    fig_rmse.canvas.manager.set_window_title('Overall RMSE Comparison')
    ax_rmse.bar(x - width, [r['rmse_ana'] for r in summary_results], width, label='Analytic DH', color='blue')
    ax_rmse.bar(x,         [r['rmse_jac'] for r in summary_results], width, label='Jacobian DLS', color='green')
    ax_rmse.bar(x + width, [r['rmse_hyb'] for r in summary_results], width, label='Hybrid Jac+NN', color='orange')
    ax_rmse.set_ylabel('Root Mean Square Error (m)')
    ax_rmse.set_title('Tracking Accuracy Comparison (RMSE)')
    ax_rmse.set_xticks(x); ax_rmse.set_xticklabels(paths)
    ax_rmse.legend(); ax_rmse.grid(axis='y', linestyle='--', alpha=0.7)
    for container in ax_rmse.containers: ax_rmse.bar_label(container, fmt='%.4f', padding=3)

    fig_time, ax_time = plt.subplots(figsize=(10, 6))
    fig_time.canvas.manager.set_window_title('Overall Time Comparison')
    ax_time.bar(x - width, [r['time_ana'] for r in summary_results], width, label='Analytic DH', color='blue')
    ax_time.bar(x,         [r['time_jac'] for r in summary_results], width, label='Jacobian DLS', color='green')
    ax_time.bar(x + width, [r['time_hyb'] for r in summary_results], width, label='Hybrid Jac+NN', color='orange')
    ax_time.set_ylabel('Computation Time (ms)')
    ax_time.set_title('Computation Time Comparison per Target')
    ax_time.set_xticks(x); ax_time.set_xticklabels(paths)
    ax_time.legend(); ax_time.grid(axis='y', linestyle='--', alpha=0.7)
    for container in ax_time.containers: ax_time.bar_label(container, fmt='%.4f', padding=3)

    fig_iter, ax_iter = plt.subplots(figsize=(10, 6))
    fig_iter.canvas.manager.set_window_title('Overall Iterations Comparison')
    ax_iter.bar(x - width, [r['iter_ana'] for r in summary_results], width, label='Analytic DH', color='blue')
    ax_iter.bar(x,         [r['iter_jac'] for r in summary_results], width, label='Jacobian DLS', color='green')
    ax_iter.bar(x + width, [r['iter_hyb'] for r in summary_results], width, label='Hybrid Jac+NN', color='orange')
    ax_iter.set_ylabel('Average Iterations')
    ax_iter.set_title('Average Iterations per Target')
    ax_iter.set_xticks(x); ax_iter.set_xticklabels(paths)
    ax_iter.legend(); ax_iter.grid(axis='y', linestyle='--', alpha=0.7)
    for container in ax_iter.containers: ax_iter.bar_label(container, fmt='%.1f', padding=3)

    print("\n" + "="*95)
    print("COMPARISON TABLE: ANALYTIC DH vs JACOBIAN DLS vs HYBRID")
    print("-" * 95)
    print(f"| {'Path Scenario':<15} | {'Method':<16} | {'MAE (m)':<10} | {'RMSE (m)':<10} | {'Time (ms)':<10} | {'Iter':<8} |")
    print("-" * 95)
    for r in summary_results:
        print(f"| {r['path']:<15} | {'Analytic DH':<16} | {r['mae_ana']:<10.6f} | {r['rmse_ana']:<10.6f} | {r['time_ana']:<10.4f} | {r['iter_ana']:<8.1f} |")
        print(f"| {'':<15} | {'Jacobian DLS':<16} | {r['mae_jac']:<10.6f} | {r['rmse_jac']:<10.6f} | {r['time_jac']:<10.4f} | {r['iter_jac']:<8.1f} |")
        print(f"| {'':<15} | {'Hybrid (Jac+NN)':<16} | {r['mae_hyb']:<10.6f} | {r['rmse_hyb']:<10.6f} | {r['time_hyb']:<10.4f} | {r['iter_hyb']:<8.1f} |")
        print("-" * 95)
    print("Displaying all comparison graphs... (Close the graph windows to end the program)")
    plt.show()

if __name__ == "__main__":
    main()