import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import joblib
import sys
import copy
import time
import os 
from datetime import datetime 

# ======================================================================
# 0. KONFIGURASI UMUM
# ======================================================================
# Ganti nama file ini setiap kali Anda ingin mengganti data
DATASET_NAME = "dataset/dataset_S10000.csv" 
DATASET_PATH = f"./{DATASET_NAME}"

# Nama file Log Penyimpanan (File ini akan terus bertambah panjang)
LOG_FILENAME = "history_training_log.csv"

# Hyperparameter Global
EPOCHS = 150
PATIENCE = 20
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 64

# ======================================================================
# 1. PERSIAPAN DATA
# ======================================================================
print(f"📂 Memuat dataset: {DATASET_PATH}...")
try:
    df = pd.read_csv(DATASET_PATH)
except FileNotFoundError:
    print(f"❌ File {DATASET_PATH} tidak ditemukan! Pastikan path benar.")
    sys.exit()

X = df[["x", "y", "z"]].values
Y = df[["theta1_rad","theta2_rad","theta3_rad"]].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"✅ Data Split: Train={len(X_train)}, Test={len(X_test)} (80:20)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Simpan scaler dengan nama unik (opsional, agar tidak tertimpa)
scaler_filename = f"scaler_{os.path.basename(DATASET_NAME).replace('.csv','')}.pkl"
joblib.dump(scaler, scaler_filename)
print(f"✅ Scaler disimpan sebagai: {scaler_filename}")

train_data = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
test_data = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32), torch.tensor(Y_test, dtype=torch.float32))

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print("✅ Data siap. Memulai Eksperimen Multi-Arsitektur (2 Hidden Layers)...\n")

# ======================================================================
# 2. DEFINISI 4 ARSITEKTUR MODEL (VERSI 2 HIDDEN LAYER)
# ======================================================================

class Model_1_Small(nn.Module):
    def __init__(self):
        super(Model_1_Small, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, 3)
        )
    def forward(self, x): return self.net(x)

class Model_2_Medium(nn.Module):
    def __init__(self):
        super(Model_2_Medium, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 3)
        )
    def forward(self, x): return self.net(x)

class Model_3_Large(nn.Module):
    def __init__(self):
        super(Model_3_Large, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 3)
        )
    def forward(self, x): return self.net(x)

class Model_4_Mixed(nn.Module):
    def __init__(self):
        super(Model_4_Mixed, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 3)
        )
    def forward(self, x): return self.net(x)

# ======================================================================
# 3. FUNGSI TRAINING & EVALUASI
# ======================================================================

def count_parameters(model):
    """Menghitung total parameter (bobot)"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_accuracy_degrees(model, loader):
    model.eval()
    errors = []
    with torch.no_grad():
        for X_batch, Y_batch in loader:
            outputs = model(X_batch)
            abs_diff = torch.abs(outputs - Y_batch)
            abs_diff_deg = abs_diff * (180.0 / np.pi)
            errors.extend(abs_diff_deg.numpy().flatten())
    return np.mean(errors), np.max(errors)

def train_experiment(model, model_name, structure_desc):
    """
    Melatih model dan MENGEMBALIKAN dictionary dengan statistik lengkap.
    """
    print(f"🚀 MEMULAI EXPERIMENT: {model_name} ({structure_desc})")
    start_time = time.time()
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_loss = float('inf')
    counter = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    final_epoch = 0
    
    for epoch in range(EPOCHS):
        final_epoch = epoch + 1
        model.train()
        train_loss = 0
        for X_batch, Y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, Y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, Y_batch in test_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, Y_batch)
                val_loss += loss.item()
        avg_val = val_loss / len(test_loader)
        
        # Early Stopping
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_model_wts = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            
        if counter >= PATIENCE:
            print(f"   ⏹️ Early Stopping di Epoch {epoch+1}")
            break

    # Simpan Model .pth (Optional: bisa dikomentari jika harddisk penuh)
    duration = time.time() - start_time
    save_path = f"ik_model_{model_name}.pth"
    torch.save(best_model_wts, save_path)
    
    # Evaluasi
    model.load_state_dict(best_model_wts)
    mae_deg, max_deg = evaluate_accuracy_degrees(model, test_loader)
    total_params = count_parameters(model)
    
    print(f"   ✅ Selesai. MAE: {mae_deg:.4f}° | Time: {duration:.2f}s")
    print("-" * 60)
    
    # Return Dictionary
    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset Used": DATASET_NAME, # Menambahkan info dataset
        "Model Name": model_name,
        "Architecture": structure_desc,
        "Epochs": final_epoch,
        "Avg Error (deg)": round(mae_deg, 4),
        "Max Error (deg)": round(max_deg, 4),
        "Params": total_params,
        "Time (s)": round(duration, 2)
    }

# ======================================================================
# 4. EKSEKUSI & GENERATE TABEL (LOGGING APPEND)
# ======================================================================

experiments = [
    (Model_1_Small(),  "1_Small_2Layers",  "2 Layers [64-64]"),
    (Model_2_Medium(), "2_Medium_2Layers", "2 Layers [128-128]"),
    (Model_3_Large(),  "3_Large_2Layers",  "2 Layers [256-256]"),
    (Model_4_Mixed(),  "4_Mixed_Progressive", "3 Layers [64-128-256]")
]

all_results = []

for model_instance, name, struct_desc in experiments:
    result_data = train_experiment(model_instance, name, struct_desc)
    all_results.append(result_data)

# --- MENYIMPAN HASIL (APPEND MODE) ---
print("\n📊 --- MENYIMPAN HASIL KE LOG ---")

df_results = pd.DataFrame(all_results)

# Mengatur Urutan Kolom (Dataset & Timestamp ditaruh paling depan agar jelas)
column_order = ["Timestamp", "Dataset Used", "Model Name", "Architecture", 
                "Epochs", "Avg Error (deg)", "Max Error (deg)", "Params", "Time (s)"]
df_results = df_results[column_order]

# Tampilkan Hasil Run Kali Ini di Console
print("Hasil Eksekusi Saat Ini:")
print(df_results.to_string(index=False))

# Logika Penyimpanan: Append vs Write New
if not os.path.isfile(LOG_FILENAME):
    # Jika file belum ada, buat baru dengan Header
    df_results.to_csv(LOG_FILENAME, index=False)
    print(f"\n📝 File baru dibuat: {LOG_FILENAME}")
else:
    # Jika file sudah ada, tambahkan data tanpa Header (mode='a')
    df_results.to_csv(LOG_FILENAME, mode='a', header=False, index=False)
    print(f"\n➕ Hasil ditambahkan ke file yang ada: {LOG_FILENAME}")

print("\n🎉 SELESAI!")