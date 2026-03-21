import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# KONFIGURASI NAMA FILE
# ==========================================
scenarios = {
    'Target Acak': 'targets',
    'Jalur Lurus': 'targets_lurus',
    'Jalur Lengkung': 'targets_lengkung'
}

methods = {
    'dh': 'DH Analitik',
    'jac': 'Jacobian',
    'hybrid': 'Hybrid MLP'
}

# ==========================================
# 1. CETAK TABEL RINGKASAN STATISTIK
# ==========================================
print("="*85)
print(f"{'SKENARIO':<16} | {'METODE':<13} | {'MAE (m)':<10} | {'RMSE (m)':<10} | {'WAKTU (ms)':<10} | {'ITERASI'}")
print("="*85)

for scenario_name, suffix in scenarios.items():
    for method_key, method_name in methods.items():
        f_err = f"error_{method_key}_{suffix}.npy"
        f_time = f"time_{method_key}_{suffix}.npy"
        f_iter = f"iter_{method_key}_{suffix}.npy"
        
        # Load Error
        if os.path.exists(f_err):
            err_data = np.load(f_err)
            mae = np.mean(err_data)
            rmse = np.sqrt(np.mean(np.square(err_data)))
        else:
            mae, rmse = 0.0, 0.0
            
        # Load Time
        if os.path.exists(f_time):
            calc_time = np.load(f_time)[0]
        else:
            calc_time = 0.0
            
        # Load Iterations (DH tidak punya iterasi)
        if method_key == 'dh':
            iters = 0.0
        else:
            if os.path.exists(f_iter):
                iters = np.load(f_iter)[0]
            else:
                iters = 0.0
                
        print(f"{scenario_name:<16} | {method_name:<13} | {mae:.6f} | {rmse:.6f} | {calc_time:<10.4f} | {iters:.1f}")
    print("-" * 85)

# ==========================================
# 2. VISUALISASI GRAFIK GABUNGAN (Contoh: Jalur Lengkung)
# ==========================================
# Anda bisa mengganti 'targets_lengkung' dengan 'targets_lurus' jika ingin plot yang lain
target_to_plot = 'targets' 

err_dh_file = f"error_dh_{target_to_plot}.npy"
err_jac_file = f"error_jac_{target_to_plot}.npy"
err_hybrid_file = f"error_hybrid_{target_to_plot}.npy"

if os.path.exists(err_dh_file) and os.path.exists(err_jac_file) and os.path.exists(err_hybrid_file):
    err_dh = np.load(err_dh_file)
    err_jac = np.load(err_jac_file)
    err_hybrid = np.load(err_hybrid_file)
    
    fig = plt.figure(figsize=(15, 5))
    
    # Plot 1: Perbandingan Tracking Error (RMSE)
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(err_dh, label='DH Analitik', color='red', alpha=0.8)
    ax1.plot(err_jac, label='Jacobian Murni', color='blue', alpha=0.8)
    ax1.plot(err_hybrid, label='Hybrid MLP', color='green', linewidth=2)
    ax1.set_title('Perbandingan Tracking Error\n(Jalur Lengkung)')
    ax1.set_xlabel('Langkah Simulasi')
    ax1.set_ylabel('Error Posisi (m)')
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Plot 2: Perbandingan Rata-rata Iterasi
    ax2 = fig.add_subplot(1, 3, 2)
    metode_iter = ['Jacobian', 'Hybrid MLP']
    # Load data iterasi
    iter_jac = np.load(f"iter_jac_{target_to_plot}.npy")[0]
    iter_hybrid = np.load(f"iter_hybrid_{target_to_plot}.npy")[0]
    bars_iter = ax2.bar(metode_iter, [iter_jac, iter_hybrid], color=['blue', 'green'])
    ax2.set_title('Rata-rata Iterasi per Target')
    ax2.set_ylabel('Jumlah Iterasi')
    for bar in bars_iter:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f'{yval:.1f}', ha='center', va='bottom')
        
    # Plot 3: Perbandingan Waktu Komputasi
    ax3 = fig.add_subplot(1, 3, 3)
    metode_time = ['DH', 'Jacobian', 'Hybrid']
    time_dh = np.load(f"time_dh_{target_to_plot}.npy")[0]
    time_jac = np.load(f"time_jac_{target_to_plot}.npy")[0]
    time_hybrid = np.load(f"time_hybrid_{target_to_plot}.npy")[0]
    bars_time = ax3.bar(metode_time, [time_dh, time_jac, time_hybrid], color=['red', 'blue', 'green'])
    ax3.set_title('Rata-rata Waktu Komputasi per Target')
    ax3.set_ylabel('Waktu (ms)')
    for bar in bars_time:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f'{yval:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()
else:
    print("\n[!] Grafik tidak bisa ditampilkan karena ada file .npy yang belum lengkap untuk Jalur Lengkung.")