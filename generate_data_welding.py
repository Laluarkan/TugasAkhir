import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# KONFIGURASI
# ==========================================
FILE_LURUS = "targets_lurus.npy"
FILE_LENGKUNG = "targets_lengkung.npy"

POINTS_PER_PATH = 100  # Lebih banyak titik agar S-curve mulus

# Ketinggian Target (Z)
# 0.1 m = 10 cm di atas dasar robot (base)
Z_HEIGHT = 0.065

# ==========================================
# FUNGSI GENERATOR
# ==========================================

def generate_line(start_pos, end_pos, num_points):
    """
    Membuat jalur garis lurus.
    """
    x = np.linspace(start_pos[0], end_pos[0], num_points)
    y = np.linspace(start_pos[1], end_pos[1], num_points)
    z = np.linspace(start_pos[2], end_pos[2], num_points)
    
    return np.vstack((x, y, z)).T

def generate_s_curve(start_x, end_x, avg_y, amplitude, cycles, height, num_points):
    """
    Membuat jalur berbentuk S (Gelombang Sinus) pada bidang XY.
    """
    # X bergerak lurus dari start ke end
    x = np.linspace(end_x, start_x,  num_points)
    
    # Y bergelombang (Sinus)
    # Kita buat parameter 't' dari 0 sampai 2*pi*cycles
    t = np.linspace(0, 2 * np.pi * cycles, num_points)
    y = avg_y + amplitude * np.sin(t)
    
    # Z tetap (datar)
    z = np.full_like(x, height)
    
    return np.vstack((x, y, z)).T

def main():
    print("🛠️ Generating Split Welding Paths...")

    # ==========================================
    # 1. GENERATE DATASET GARIS LURUS
    # ==========================================
    # Garis lurus panjang di depan robot (dari kiri ke kanan)
    path_straight = generate_line(
        start_pos=[0.35, -0.2, Z_HEIGHT], 
        end_pos=[0.35, 0.2, Z_HEIGHT], 
        num_points=POINTS_PER_PATH
    )
    
    np.save(FILE_LURUS, path_straight)
    print(f"✅ Dataset Lurus: {len(path_straight)} titik -> Disimpan di '{FILE_LURUS}'")

    # ==========================================
    # 2. GENERATE DATASET LENGKUNG (BENTUK S)
    # ==========================================
    # Bentuk S di area yang sedikit lebih jauh
    path_curve = generate_s_curve(
        start_x=0.15,          # Mulai X
        end_x=0.45,            # Akhir X (Maju ke depan)
        avg_y=0.0,             # Tengah-tengah Y (di center)
        amplitude=0.1,         # Lebar gelombang S (10 cm kiri-kanan)
        cycles=1,              # 1 Gelombang penuh (Bentuk S)
        height=Z_HEIGHT,       # Ketinggian sama
        num_points=POINTS_PER_PATH
    )

    np.save(FILE_LENGKUNG, path_curve)
    print(f"✅ Dataset Lengkung (S): {len(path_curve)} titik -> Disimpan di '{FILE_LENGKUNG}'")

    # ==========================================
    # 3. VISUALISASI (Cek Jalur)
    # ==========================================
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot Base Robot
    ax.scatter(0, 0, 0, c='black', marker='^', s=150, label='Base Robot')
    
    # Plot Lurus
    ax.plot(path_straight[:,0], path_straight[:,1], path_straight[:,2], 
            c='blue', linewidth=2, marker='.', label='Jalur Lurus')

    # Plot Lengkung S
    ax.plot(path_curve[:,0], path_curve[:,1], path_curve[:,2], 
            c='red', linewidth=2, marker='.', label='Jalur Lengkung (S)')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Visualisasi Jalur Las (Tinggi Z={Z_HEIGHT}m)')
    ax.legend()
    
    # Set view limits
    ax.set_xlim([-0.1, 0.6])
    ax.set_ylim([-0.3, 0.3])
    ax.set_zlim([0, 0.5])
    
    plt.show()

if __name__ == "__main__":
    main()