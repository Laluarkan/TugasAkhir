import numpy as np

# Konfigurasi
N_SAMPLES = 20
FILENAME = "targets.npy"

# Batas ruang kerja (Workspace) kasar berdasarkan panjang lengan
# D1=0.35, A2=0.28, A3=0.28 -> Max reach sekitar 0.5 - 0.6m
R_MAX = 0.5 
Z_MIN = 0.1
Z_MAX = 0.6

def generate_fixed_targets():
    targets = []
    print(f"Generating {N_SAMPLES} random targets...")
    
    for _ in range(N_SAMPLES):
        # Generate random spherical coords converted to cartesian
        # Agar target tersebar di ruang yang masuk akal
        theta = np.random.uniform(-np.pi, np.pi)
        r = np.random.uniform(0.2, R_MAX)
        
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = np.random.uniform(Z_MIN, Z_MAX)
        
        targets.append([x, y, z])
        
    targets = np.array(targets)
    np.save(FILENAME, targets)
    print(f"✅ {N_SAMPLES} targets saved to '{FILENAME}'")
    print("Coordinates sample:\n", targets[:3])

if __name__ == "__main__":
    generate_fixed_targets()