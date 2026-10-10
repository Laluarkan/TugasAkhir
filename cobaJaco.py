import numpy as np
import sys, os, time, math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program IK Comparison (Analytic DH vs Jacobian DLS) Started')
TARGET_FILES = [
    "target/targets_lengkung.npy",
    "target/targets_lurus.npy"
]

D1_ANA = 0.35
L2_ANA = 0.28   
L3_ANA = 0.28   
LATERAL_OFFSET = 0.15  
HOME_POS = [0.4779, 0.150, 0.5479]

D1_JAC = 0.35
A2_JAC = 0.28
D2_JAC = 0.07 
A3_JAC = 0.28
D3_JAC = 0.08 
MAX_ITER = 50        
TOLERANCE = 1e-4      
DAMPING = 0.1         
LEARNING_RATE = 1.0   

ENABLE_LAG_COMPENSATION = True
COMP_FACTOR = 0.45      
VEL_FACTOR = 0.15 

def solve_ik_analytic(x, y, z):
    try:
        r_ground = math.sqrt(x**2 + y**2)
        if r_ground < LATERAL_OFFSET: return None
        
        angle_to_target = math.atan2(y, x)
        angle_correction = math.asin(LATERAL_OFFSET / r_ground)
        theta1 = angle_to_target - angle_correction
        
        r_reach = math.sqrt(r_ground**2 - LATERAL_OFFSET**2)
        X_planar = r_reach
        Y_planar = D1_ANA - z   
        
        D_sq = X_planar**2 + Y_planar**2
        D = math.sqrt(D_sq)
        
        if D > (L2_ANA + L3_ANA): return None
        
        cos_q2 = (D_sq - L2_ANA**2 - L3_ANA**2) / (2 * L2_ANA * L3_ANA)
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        q2 = math.acos(cos_q2)  
        
        k1 = L2_ANA + L3_ANA * math.cos(q2)
        k2 = L3_ANA * math.sin(q2)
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
    T01 = dh_matrix(0, -np.pi/2, D1_JAC, th1)
    T12 = dh_matrix(A2_JAC, 0, D2_JAC, th2 - np.pi/4) 
    T23 = dh_matrix(A3_JAC, 0, D3_JAC, th3 + np.pi/4) 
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

def main():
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
    
    summary_results = []
    
    for target_idx, TARGET_FILENAME in enumerate(TARGET_FILES):
        print(f"\n{'='*60}")
        print(f"STARTING PATH EXECUTION [{target_idx+1}/{len(TARGET_FILES)}]: {TARGET_FILENAME}")
        print(f"{'='*60}")
        
        targets = []
        if os.path.exists(TARGET_FILENAME):
            loaded_data = np.load(TARGET_FILENAME)
            targets = loaded_data.tolist()
        else:
            print(f"File {TARGET_FILENAME} not found! Skipping this path.")
            continue
            
        if not targets: 
            continue
            
        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
        path_label = "Curved Path" if "lengkung" in base_name.lower() else "Straight Path"
        
        traj_ana, traj_jac = [], []
        valid_targets_ana, valid_targets_jac = [], []
        
        t_start_ana = time.perf_counter() 
        for target in targets:
            sol = solve_ik_analytic(target[0], target[1], target[2])
            if sol is not None:
                traj_ana.append(sol)
                valid_targets_ana.append(target)
        time_ana = ((time.perf_counter() - t_start_ana) * 1000) / len(traj_ana) if traj_ana else 0
        
        last_theta = [0.0, 0.0, 0.0] 
        t_start_jac = time.perf_counter()
        for target in targets:
            sol, _, _ = solve_ik_jacobian(target, last_theta)
            traj_jac.append(sol)
            valid_targets_jac.append(target)
            last_theta = sol
        time_jac = ((time.perf_counter() - t_start_jac) * 1000) / len(traj_jac) if traj_jac else 0
        
        path_x_ana, path_y_ana, path_z_ana, err_ana = [], [], [], []
        path_x_jac, path_y_jac, path_z_jac, err_jac = [], [], [], []
        
        def execute_trajectory(trajectory, valid_targets, method_name):
            print(f"Moving robot using {method_name}...")
            
            for i in range(3):
                sim.simxGetJointPosition(clientID, joint_h[i], sim.simx_opmode_streaming)
                
            sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, True)
            for i in range(3): sim.simxSetJointTargetPosition(clientID, joint_h[i], 0.0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            for _ in range(50): sim.simxSynchronousTrigger(clientID)
            
            sim.simxPauseCommunication(clientID, True)
            for i in range(3): sim.simxSetJointTargetPosition(clientID, joint_h[i], trajectory[0][i], sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            for _ in range(50): sim.simxSynchronousTrigger(clientID)
            
            x_act, y_act, z_act, errors = [], [], [], []
            for i, joint_cfg in enumerate(trajectory):
                if ENABLE_LAG_COMPENSATION:
                    res1, j1_curr = sim.simxGetJointPosition(clientID, joint_h[0], sim.simx_opmode_buffer)
                    res2, j2_curr = sim.simxGetJointPosition(clientID, joint_h[1], sim.simx_opmode_buffer)
                    res3, j3_curr = sim.simxGetJointPosition(clientID, joint_h[2], sim.simx_opmode_buffer)
                    
                    prev_cfg = trajectory[i-1] if i > 0 else joint_cfg
                    v1_ff = (joint_cfg[0] - prev_cfg[0]) * VEL_FACTOR
                    v2_ff = (joint_cfg[1] - prev_cfg[1]) * VEL_FACTOR
                    v3_ff = (joint_cfg[2] - prev_cfg[2]) * VEL_FACTOR
                    
                    if res1 == sim.simx_return_ok:
                        j1_send = joint_cfg[0] + (joint_cfg[0] - j1_curr) * COMP_FACTOR + v1_ff
                        j2_send = joint_cfg[1] + (joint_cfg[1] - j2_curr) * COMP_FACTOR + v2_ff
                        j3_send = joint_cfg[2] + (joint_cfg[2] - j3_curr) * COMP_FACTOR + v3_ff
                    else:
                        j1_send, j2_send, j3_send = joint_cfg[0], joint_cfg[1], joint_cfg[2]
                else:
                    j1_send, j2_send, j3_send = joint_cfg[0], joint_cfg[1], joint_cfg[2]

                sim.simxPauseCommunication(clientID, True)
                sim.simxSetJointTargetPosition(clientID, joint_h[0], j1_send, sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[1], j2_send, sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[2], j3_send, sim.simx_opmode_oneshot)
                sim.simxSetIntegerSignal(clientID, "PlotSignal", 1, sim.simx_opmode_oneshot)
                sim.simxPauseCommunication(clientID, False)
                
                sim.simxSynchronousTrigger(clientID)
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
                
                err = np.linalg.norm(np.array(pos) - np.array(valid_targets[i])) * 1000 
                x_act.append(pos[0] * 1000)
                y_act.append(pos[1] * 1000)
                z_act.append(pos[2] * 1000)
                errors.append(err)
                
            return x_act, y_act, z_act, errors
            
        if traj_ana:
            path_x_ana, path_y_ana, path_z_ana, err_ana = execute_trajectory(traj_ana, valid_targets_ana, "Analytic DH")
        if traj_jac:
            path_x_jac, path_y_jac, path_z_jac, err_jac = execute_trajectory(traj_jac, valid_targets_jac, "Jacobian DLS")
            
        mae_ana = np.mean(err_ana) if err_ana else 0
        mae_jac = np.mean(err_jac) if err_jac else 0
        rmse_ana = np.sqrt(np.mean(np.square(err_ana))) if err_ana else 0
        rmse_jac = np.sqrt(np.mean(np.square(err_jac))) if err_jac else 0
        
        summary_results.append({
            "path": path_label,
            "mae_ana": mae_ana, "rmse_ana": rmse_ana, "time_ana": time_ana,
            "mae_jac": mae_jac, "rmse_jac": rmse_jac, "time_jac": time_jac
        })
        
        target_points = np.array(valid_targets_ana) * 1000
        fig_3d = plt.figure(figsize=(8, 6))
        fig_3d.canvas.manager.set_window_title(f'3D Path: {path_label}')
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        ax_3d.scatter(0, 0, 0, c='black', marker='^', s=150, label='Base Robot')
        
        ax_3d.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1.5, label='Target Path (Full)')
        
        sampled_idx = np.linspace(0, len(target_points) - 1, min(30, len(target_points)), dtype=int)
        ax_3d.scatter(target_points[sampled_idx, 0], target_points[sampled_idx, 1], target_points[sampled_idx, 2], c='yellow', edgecolors='orange', s=100, marker='o', label='Sampled 30 Targets')
        
        ax_3d.plot(path_x_ana, path_y_ana, path_z_ana, c='blue', linewidth=1.5, alpha=0.8, label='Analytic DH Path')
        ax_3d.plot(path_x_jac, path_y_jac, path_z_jac, c='green', linewidth=1.5, alpha=0.8, label='Jacobian DLS Path')
        
        if len(target_points) > 0:
            ax_3d.text(target_points[0, 0], target_points[0, 1], target_points[0, 2] + 20.0, "Start", color='black', fontweight='bold', ha='center')
            ax_3d.text(target_points[-1, 0], target_points[-1, 1], target_points[-1, 2] + 20.0, "End", color='black', fontweight='bold', ha='center')
            
        ax_3d.set_xlabel('X (mm)'); ax_3d.set_ylabel('Y (mm)'); ax_3d.set_zlabel('Z (mm)')
        ax_3d.set_title(f'3D Path Tracking - {path_label}')
        ax_3d.set_xlim([-100, 600]); ax_3d.set_ylim([-300, 300]); ax_3d.set_zlim([0, 600])
        ax_3d.legend()
        fig_3d.tight_layout()
        
        fig_err = plt.figure(figsize=(8, 5))
        fig_err.canvas.manager.set_window_title(f'Error: {path_label}')
        ax_err = fig_err.add_subplot(111)
        ax_err.plot(err_ana, color='blue', alpha=0.8, label=f'Analytic DH (MAE: {mae_ana:.4f} mm)')
        ax_err.plot(err_jac, color='green', alpha=0.8, label=f'Jacobian DLS (MAE: {mae_jac:.4f} mm)')
        ax_err.set_title(f'Tracking Error per Step - {path_label}')
        ax_err.set_ylabel('Error (mm)')
        ax_err.set_xlabel('Computation Step')
        ax_err.grid(True, linestyle=':', alpha=0.7)
        ax_err.legend()
        fig_err.tight_layout()
        
    sim.simxFinish(clientID)
    
    print("\n" + "="*95)
    print("COMPARISON TABLE OF ACCURACY AND COMPUTATION TIME (ANALYTIC DH vs JACOBIAN DLS)")
    print("-" * 95)
    print(f"| {'Path Scenario':<15} | {'Method':<15} | {'MAE (mm)':<15} | {'RMSE (mm)':<15} | {'Time (ms)':<15} |")
    print("-" * 95)
    for res in summary_results:
        print(f"| {res['path']:<15} | {'Analytic DH':<15} | {res['mae_ana']:<15.6f} | {res['rmse_ana']:<15.6f} | {res['time_ana']:<15.6f} |")
        print(f"| {'':<15} | {'Jacobian DLS':<15} | {res['mae_jac']:<15.6f} | {res['rmse_jac']:<15.6f} | {res['time_jac']:<15.6f} |")
        print("-" * 95)
    print("=" * 95 + "\n")
    
    paths = [r['path'] for r in summary_results]
    mae_ana = [r['mae_ana'] for r in summary_results]
    mae_jac = [r['mae_jac'] for r in summary_results]
    time_ana = [r['time_ana'] for r in summary_results]
    time_jac = [r['time_jac'] for r in summary_results]
    x = np.arange(len(paths))
    width = 0.35
    
    fig_bar_mae, ax_bar_mae = plt.subplots(figsize=(8, 6))
    fig_bar_mae.canvas.manager.set_window_title('MAE Comparison')
    rects1 = ax_bar_mae.bar(x - width/2, mae_ana, width, label='Analytic DH', color='blue')
    rects2 = ax_bar_mae.bar(x + width/2, mae_jac, width, label='Jacobian DLS', color='green')
    ax_bar_mae.set_ylabel('Mean Absolute Error (mm)')
    ax_bar_mae.set_title('Tracking Accuracy Comparison (MAE)')
    ax_bar_mae.set_xticks(x)
    ax_bar_mae.set_xticklabels(paths)
    ax_bar_mae.legend()
    ax_bar_mae.grid(axis='y', linestyle='--', alpha=0.7)
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax_bar_mae.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
                    
    fig_bar_time, ax_bar_time = plt.subplots(figsize=(8, 6))
    fig_bar_time.canvas.manager.set_window_title('Time Comparison')
    rects3 = ax_bar_time.bar(x - width/2, time_ana, width, label='Analytic DH', color='blue')
    rects4 = ax_bar_time.bar(x + width/2, time_jac, width, label='Jacobian DLS', color='green')
    ax_bar_time.set_ylabel('Computation Time (ms)')
    ax_bar_time.set_title('Computation Time Comparison per Target')
    ax_bar_time.set_xticks(x)
    ax_bar_time.set_xticklabels(paths)
    ax_bar_time.legend()
    ax_bar_time.grid(axis='y', linestyle='--', alpha=0.7)
    for rect in rects3 + rects4:
        height = rect.get_height()
        ax_bar_time.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
                    
    print("Displaying all comparison graphs... (Close the graph windows to end the program)")
    plt.show()

if __name__ == "__main__":
    main()