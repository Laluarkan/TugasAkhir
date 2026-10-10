import numpy as np
import sys, os, time
import math
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'api')))
import sim

print('Program IK Continuous/PTP Path Started (Excel Export Enabled)')

TARGET_FILES = [
    "target/targets_lengkung.npy",
    "target/targets_lurus.npy"
] 

D1 = 0.35
L2 = 0.28   
L3 = 0.28   
LATERAL_OFFSET = 0.15  
HOME_POS = [0.4779, 0.150, 0.5479]

ENABLE_LAG_COMPENSATION = True
COMP_FACTOR = 0.45      
VEL_FACTOR = 0.15       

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
    
    summary_data = []
    excel_writer = pd.ExcelWriter("Hasil_Pengujian_Robot.xlsx", engine="openpyxl")
    
    for target_idx, TARGET_FILENAME in enumerate(TARGET_FILES):
        print(f"\n{'='*60}")
        print(f"STARTING PATH EXECUTION [{target_idx+1}/{len(TARGET_FILES)}]: {TARGET_FILENAME}")
        print(f"{'='*60}")
        
        targets = []
        if os.path.exists(TARGET_FILENAME):
            loaded_data = np.load(TARGET_FILENAME)
            targets = loaded_data.tolist()
        else:
            continue
            
        if not targets: 
            continue
            
        is_continuous = False
        if len(targets) > 1:
            dist_step = np.linalg.norm(np.array(targets[0]) - np.array(targets[1]))
            if dist_step < 0.05:
                is_continuous = True
                
        scene_name = "Spatial Random Target"
        move_mode = "Point-to-Point (PTP)"
        
        if "lurus" in TARGET_FILENAME.lower():
            scene_name = "Linear Straight Path"
            move_mode = "Continuous Path"
            sheet_name = "Jalur_Lurus"
        elif "lengkung" in TARGET_FILENAME.lower():
            scene_name = "Curved Path (S-Curve)"
            move_mode = "Continuous Path"
            sheet_name = "Jalur_Lengkung"
            
        print(f"Detected Mode: {move_mode}")
        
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
            continue
            
        avg_time_per_target = total_calc_time / num_valid
        
        path_actual_x, path_actual_y, path_actual_z = [], [], []
        stat_errors = []
        joint_history_1, joint_history_2, joint_history_3 = [], [], []
        
        for i in range(3):
            sim.simxGetJointPosition(clientID, joint_h[i], sim.simx_opmode_streaming)

        if is_continuous:
            sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, True)
            for i in range(3):
                sim.simxSetJointTargetPosition(clientID, joint_h[i], 0.0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            for _ in range(50): 
                sim.simxSynchronousTrigger(clientID)
            
            first_joint = trajectory_joints[0]
            
            sim.simxPauseCommunication(clientID, True)
            sim.simxSetJointTargetPosition(clientID, joint_h[0], first_joint[0], sim.simx_opmode_oneshot)
            sim.simxSetJointTargetPosition(clientID, joint_h[1], first_joint[1], sim.simx_opmode_oneshot)
            sim.simxSetJointTargetPosition(clientID, joint_h[2], first_joint[2], sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            
            for _ in range(50):
                sim.simxSynchronousTrigger(clientID)
                joint_history_1.append(first_joint[0])
                joint_history_2.append(first_joint[1])
                joint_history_3.append(first_joint[2])
                
            for _ in range(20): 
                sim.simxSynchronousTrigger(clientID)
                
            for i, joint_cfg in enumerate(trajectory_joints):
                if ENABLE_LAG_COMPENSATION:
                    res1, j1_curr = sim.simxGetJointPosition(clientID, joint_h[0], sim.simx_opmode_buffer)
                    res2, j2_curr = sim.simxGetJointPosition(clientID, joint_h[1], sim.simx_opmode_buffer)
                    res3, j3_curr = sim.simxGetJointPosition(clientID, joint_h[2], sim.simx_opmode_buffer)
                    
                    prev_cfg = trajectory_joints[i-1] if i > 0 else joint_cfg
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
                
                target_now = valid_targets[i]
                sim.simxSynchronousTrigger(clientID)
                
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
                err = np.linalg.norm(np.array(pos) - np.array(target_now))
                
                path_actual_x.append(pos[0])
                path_actual_y.append(pos[1])
                path_actual_z.append(pos[2])
                stat_errors.append(err)
                
                joint_history_1.append(joint_cfg[0])
                joint_history_2.append(joint_cfg[1])
                joint_history_3.append(joint_cfg[2])
        else:
            sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, True)
            for i in range(3):
                sim.simxSetJointTargetPosition(clientID, joint_h[i], 0.0, sim.simx_opmode_oneshot)
            sim.simxPauseCommunication(clientID, False)
            for _ in range(50): 
                sim.simxSynchronousTrigger(clientID)
            
            home_joints = solve_ik_corrected(HOME_POS[0], HOME_POS[1], HOME_POS[2])
            if home_joints is None:
                home_joints = [0.0, 0.0, 0.0]
                
            for i, target_now in enumerate(valid_targets):
                target_joints = trajectory_joints[i]
                
                sim.simxPauseCommunication(clientID, True)
                sim.simxSetJointTargetPosition(clientID, joint_h[0], target_joints[0], sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[1], target_joints[1], sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[2], target_joints[2], sim.simx_opmode_oneshot)
                sim.simxSetIntegerSignal(clientID, "PlotSignal", 1, sim.simx_opmode_oneshot)
                sim.simxPauseCommunication(clientID, False)
                
                for _ in range(50):
                    sim.simxSynchronousTrigger(clientID)
                    joint_history_1.append(target_joints[0])
                    joint_history_2.append(target_joints[1])
                    joint_history_3.append(target_joints[2])
                    
                _, pos = sim.simxGetObjectPosition(clientID, tip_h, -1, sim.simx_opmode_blocking)
                err = np.linalg.norm(np.array(pos) - np.array(target_now))
                
                path_actual_x.append(pos[0])
                path_actual_y.append(pos[1])
                path_actual_z.append(pos[2])
                stat_errors.append(err)
                
                sim.simxPauseCommunication(clientID, True)
                sim.simxSetJointTargetPosition(clientID, joint_h[0], home_joints[0], sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[1], home_joints[1], sim.simx_opmode_oneshot)
                sim.simxSetJointTargetPosition(clientID, joint_h[2], home_joints[2], sim.simx_opmode_oneshot)
                sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot) 
                sim.simxPauseCommunication(clientID, False)
                
                for _ in range(50):
                    sim.simxSynchronousTrigger(clientID)
                    joint_history_1.append(home_joints[0])
                    joint_history_2.append(home_joints[1])
                    joint_history_3.append(home_joints[2])
                    
        mae = np.mean(stat_errors)
        rmse = np.sqrt(np.mean(np.square(stat_errors))) 
        
        summary_data.append({
            "scene": scene_name,
            "mode": move_mode,
            "mae": mae,
            "rmse": rmse,
            "calc_time": avg_time_per_target
        })
        
        # Simpan ke DataFrame untuk diekspor ke Excel
        df_export = pd.DataFrame({
            "Step": range(1, len(valid_targets) + 1),
            "Ref_X (m)": [t[0] for t in valid_targets],
            "Ref_Y (m)": [t[1] for t in valid_targets],
            "Ref_Z (m)": [t[2] for t in valid_targets],
            "Actual_X (m)": path_actual_x,
            "Actual_Y (m)": path_actual_y,
            "Actual_Z (m)": path_actual_z,
            "Joint_1 (rad)": trajectory_joints[:len(valid_targets)], # akan disesuaikan listnya
        })
        # Perbaikan kolom sudut sendi agar rapi di Excel
        df_export["Joint_1 (rad)"] = [j[0] for j in trajectory_joints[:len(valid_targets)]]
        df_export["Joint_2 (rad)"] = [j[1] for j in trajectory_joints[:len(valid_targets)]]
        df_export["Joint_3 (rad)"] = [j[2] for j in trajectory_joints[:len(valid_targets)]]
        df_export["Tracking Error (m)"] = stat_errors
        
        df_export.to_excel(excel_writer, sheet_name=sheet_name, index=False)
        
        sim.simxSetIntegerSignal(clientID, "PlotSignal", 0, sim.simx_opmode_oneshot)
        
        base_name = os.path.basename(TARGET_FILENAME).replace('.npy', '')
        if "lurus" in base_name.lower():
            path_label = "Straight Path"
        elif "lengkung" in base_name.lower():
            path_label = "Curved Path"
        else:
            path_label = base_name
            
        target_points = np.array(valid_targets)
        
        fig_3d = plt.figure(figsize=(8, 6))
        fig_3d.canvas.manager.set_window_title(f'3D Path: {path_label}')
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        ax_3d.scatter(0, 0, 0, c='black', marker='^', s=150, label='Base Robot')
        
        if is_continuous:
            ax_3d.plot(target_points[:,0], target_points[:,1], target_points[:,2], c='red', linestyle='--', linewidth=1.5, label='Target Path (Full)')
            sampled_idx = np.linspace(0, len(target_points) - 1, min(30, len(target_points)), dtype=int)
            ax_3d.scatter(target_points[sampled_idx, 0], target_points[sampled_idx, 1], target_points[sampled_idx, 2], c='yellow', edgecolors='orange', s=100, marker='o', label='Sampled 30 Targets')
            ax_3d.plot(path_actual_x, path_actual_y, path_actual_z, c='blue', linewidth=2, label='Actual Robot Pos')
        else:
            ax_3d.scatter(target_points[:,0], target_points[:,1], target_points[:,2], c='yellow', edgecolors='orange', s=100, label='Random Targets')
            ax_3d.scatter(path_actual_x, path_actual_y, path_actual_z, c='blue', s=20, marker='x', label='Actual Robot Pos')
            
        if len(target_points) > 0:
            ax_3d.text(target_points[0, 0], target_points[0, 1], target_points[0, 2] + 0.02, "Start", color='black', fontweight='bold', ha='center')
            ax_3d.text(target_points[-1, 0], target_points[-1, 1], target_points[-1, 2] + 0.02, "End", color='black', fontweight='bold', ha='center')
            
        ax_3d.set_xlabel('X')
        ax_3d.set_ylabel('Y')
        ax_3d.set_zlabel('Z')
        ax_3d.set_title(f'3D Path Tracking (DH) - {path_label}')
        ax_3d.set_xlim([-0.1, 0.6])
        ax_3d.set_ylim([-0.3, 0.3])
        ax_3d.set_zlim([0, 0.6])
        ax_3d.legend()
        fig_3d.tight_layout()
        
        fig_err = plt.figure(figsize=(8, 5))
        fig_err.canvas.manager.set_window_title(f'Error: {path_label}')
        ax_err = fig_err.add_subplot(111)
        ax_err.plot(stat_errors, color='purple', alpha=0.7, marker='o' if not is_continuous else None)
        ax_err.axhline(mae, c='r', linestyle='--', label=f'MAE: {mae:.4f} m')
        ax_err.set_title('Settled Error per Target' if not is_continuous else 'Tracking Error per Step')
        ax_err.set_ylabel('Error (m)')
        ax_err.set_xlabel('Target Step')
        ax_err.grid(True, linestyle=':', alpha=0.6)
        ax_err.legend()
        fig_err.tight_layout()
        
        fig_joint = plt.figure(figsize=(10, 5))
        fig_joint.canvas.manager.set_window_title(f'Joint Profile: {path_label}')
        ax_joint = fig_joint.add_subplot(111)
        ax_joint.plot(joint_history_1, label='Joint 1 (Base/Yaw)', color='r', linewidth=2)
        ax_joint.plot(joint_history_2, label='Joint 2 (Shoulder/Pitch)', color='g', linewidth=2)
        ax_joint.plot(joint_history_3, label='Joint 3 (Elbow/Pitch)', color='b', linewidth=2)
        ax_joint.set_title(f'Characteristics of Joint Angle Changes ({path_label})')
        ax_joint.set_xlabel('Computation Step')
        ax_joint.set_ylabel('Joint Angle (Radian)')
        ax_joint.grid(True, linestyle=':', alpha=0.7)
        ax_joint.legend()
        fig_joint.tight_layout()
        
    excel_writer.close()
    print("\n[INFO] Data berhasil diekspor ke file Excel: Hasil_Pengujian_Robot.xlsx")
    
    sim.simxFinish(clientID)
    
    print("\n" + "="*85)
    print("Table 4.4 Recapitulation of MAE and RMSE Values for All Testing Scenarios")
    print("-" * 85)
    print(f"| {'Testing Scenario':<26} | {'Movement Mode':<22} | {'MAE (m)':<10} | {'RMSE (m)':<10} |")
    print("-" * 85)
    for row in summary_data:
        print(f"| {row['scene']:<26} | {row['mode']:<22} | {row['mae']:<10.4f} | {row['rmse']:<10.4f} |")
    print("=" * 85)
    
    scenes = [row['scene'] for row in summary_data]
    maes = [row['mae'] for row in summary_data]
    rmses = [row['rmse'] for row in summary_data]
    
    x = np.arange(len(scenes))
    width = 0.35
    
    fig_412, ax_bar_err = plt.subplots(figsize=(10, 6))
    fig_412.canvas.manager.set_window_title('Error Comparison')
    rects1 = ax_bar_err.bar(x - width/2, maes, width, label='MAE (m)', color='blue')
    rects2 = ax_bar_err.bar(x + width/2, rmses, width, label='RMSE (m)', color='red')
    
    ax_bar_err.set_ylabel('Error (meter)')
    ax_bar_err.set_title('Tracking Error Comparison Based on Testing Scenarios')
    ax_bar_err.set_xticks(x)
    ax_bar_err.set_xticklabels(scenes)
    ax_bar_err.legend()
    ax_bar_err.grid(axis='y', linestyle='--', alpha=0.7)
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax_bar_err.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom')
                    
    print("Displaying all test graphs... (Close the graph windows to end the program)")
    plt.show()

if __name__ == "__main__":
    main()