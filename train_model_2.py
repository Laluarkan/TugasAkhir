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
DATASET_NAME = "dataset/dataset_s10000.csv"  # Gunakan dataset terbaik
DATASET_PATH = f"./{DATASET_NAME}"
LOG_FILENAME = "result/history_training_log_6.csv"

# Hyperparameter Global
EPOCHS = 200
PATIENCE = 100
DROPOUT_RATE = 0.2  # Set 0.0 jika ingin murni tanpa dropout
LEARNING_RATE = 0.01
BATCH_SIZE = 64

# ======================================================================
# 1. PERSIAPAN DATA
# ======================================================================
print(f"📂 Memuat dataset: {DATASET_PATH}...")
try:
    df = pd.read_csv(DATASET_PATH)
except FileNotFoundError:
    print("❌ File tidak ditemukan! Jalankan generate_dataset.py dulu.")
    sys.exit()

X = df[["x", "y", "z"]].values
# Menggunakan 6 Output (sin dan cos untuk 3 sendi)
Y = df[["sin_t1","cos_t1","sin_t2", "cos_t2", "sin_t3", "cos_t3"]].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"✅ Data Split: Train={len(X_train)}, Test={len(X_test)} (80:20)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "model/scaler_MLP_Global.pkl")

# Menggunakan data X mentah (X_train_scaled) dan Y mentah (sin cos)
train_data = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
test_data = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32), torch.tensor(Y_test, dtype=torch.float32))

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Data siap. LR={LEARNING_RATE}, Patience={PATIENCE}...\n")

# ======================================================================
# 2. DEFINISI ARSITEKTUR MODEL (10 VARIASI)
# ======================================================================
# Output layer disesuaikan menjadi 6 (memprediksi sin & cos untuk 3 sendi)

# --- KELOMPOK 2 HIDDEN LAYERS (5 Model) ---
# class Model_2L_Small(nn.Module):
#     def __init__(self):
#         super(Model_2L_Small, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_2L_Medium(nn.Module):
#     def __init__(self):
#         super(Model_2L_Medium, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_2L_Large(nn.Module):
#     def __init__(self):
#         super(Model_2L_Large, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_2L_Mixed(nn.Module):
#     def __init__(self):
#         super(Model_2L_Mixed, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 6) 
#         )
#     def forward(self, x): return self.net(x)

class Model_2L_Ref(nn.Module):
    def __init__(self):
        super(Model_2L_Ref, self).__init__()
        # Tanpa Dropout sama sekali (Sebagai baseline pembanding 2 layer)
        self.net = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 6) 
        )
    def forward(self, x): return self.net(x)


# --- KELOMPOK 3 HIDDEN LAYERS (5 Model) ---
# class Model_3L_Small(nn.Module):
#     def __init__(self):
#         super(Model_3L_Small, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_3L_Medium(nn.Module):
#     def __init__(self):
#         super(Model_3L_Medium, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_3L_Large(nn.Module):
#     def __init__(self):
#         super(Model_3L_Large, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_3L_Mixed(nn.Module):
#     def __init__(self):
#         super(Model_3L_Mixed, self).__init__()
#         self.net = nn.Sequential(
#             nn.Linear(3, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(64, 128), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(128, 256), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
#             nn.Linear(256, 6) 
#         )
#     def forward(self, x): return self.net(x)

# class Model_3L_Ref(nn.Module):
#     def __init__(self):
#         super(Model_3L_Ref, self).__init__()
#         # Tanpa Dropout sama sekali (Sebagai baseline pembanding 3 layer)
#         self.net = nn.Sequential(
#             nn.Linear(3, 256), nn.ReLU(),
#             nn.Linear(256, 256), nn.ReLU(),
#             nn.Linear(256, 256), nn.ReLU(),
#             nn.Linear(256, 6) 
#         )
#     def forward(self, x): return self.net(x)


# ======================================================================
# 3. FUNGSI TRAINING & EVALUASI
# ======================================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_accuracy_degrees(model, loader):
    model.eval()
    errors = []
    with torch.no_grad():
        for X_batch, Y_batch in loader:
            outputs = model(X_batch)
            
            # 1. Ekstrak prediksi sin & cos
            pred_sin_t1, pred_cos_t1 = outputs[:, 0], outputs[:, 1]
            pred_sin_t2, pred_cos_t2 = outputs[:, 2], outputs[:, 3]
            pred_sin_t3, pred_cos_t3 = outputs[:, 4], outputs[:, 5]
            
            # 2. Ekstrak target asli sin & cos
            true_sin_t1, true_cos_t1 = Y_batch[:, 0], Y_batch[:, 1]
            true_sin_t2, true_cos_t2 = Y_batch[:, 2], Y_batch[:, 3]
            true_sin_t3, true_cos_t3 = Y_batch[:, 4], Y_batch[:, 5]
            
            # 3. Konversi kembali ke radian pakai atan2
            pred_th1 = torch.atan2(pred_sin_t1, pred_cos_t1)
            pred_th2 = torch.atan2(pred_sin_t2, pred_cos_t2)
            pred_th3 = torch.atan2(pred_sin_t3, pred_cos_t3)
            
            true_th1 = torch.atan2(true_sin_t1, true_cos_t1)
            true_th2 = torch.atan2(true_sin_t2, true_cos_t2)
            true_th3 = torch.atan2(true_sin_t3, true_cos_t3)
            
            # Susun dalam satu tensor
            pred_th = torch.stack([pred_th1, pred_th2, pred_th3], dim=1)
            true_th = torch.stack([true_th1, true_th2, true_th3], dim=1)
            
            # 4. Hitung selisih mutlak
            abs_diff = torch.abs(pred_th - true_th)
            
            # Koreksi masalah Wrap-Around (contoh: selisih antara 359 derajat dan 1 derajat adalah 2, bukan 358)
            abs_diff = torch.where(abs_diff > np.pi, 2 * np.pi - abs_diff, abs_diff)
            
            # Konversi radian ke derajat untuk output agar mudah dibaca
            abs_diff_deg = abs_diff * (180.0 / np.pi)
            errors.extend(abs_diff_deg.numpy().flatten())
            
    return np.mean(errors), np.max(errors)

def train_experiment(model, model_name, structure_desc):
    print(f"\n🚀 MEMULAI EXPERIMENT: {model_name} ({structure_desc})")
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
        
        # Early Stopping Logic
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_model_wts = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            
        if counter >= PATIENCE:
            print(f"   ⏹️ Early Stopping di Epoch {epoch+1}")
            break

    duration = time.time() - start_time
    save_path = f"model/ik_model_{model_name}.pth"
    torch.save(best_model_wts, save_path)
    
    model.load_state_dict(best_model_wts)
    mae_deg, max_deg = evaluate_accuracy_degrees(model, test_loader)
    total_params = count_parameters(model)
    
    print(f"   ✅ Selesai. MAE: {mae_deg:.4f}° | Time: {duration:.2f}s")
    print("-" * 60)
    
    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset Used": DATASET_NAME,
        "Model Name": model_name,
        "Architecture": structure_desc,
        "Epochs": final_epoch,
        "Avg Error (deg)": round(mae_deg, 4),
        "Max Error (deg)": round(max_deg, 4),
        "Params": total_params,
        "Time (s)": round(duration, 2)
    }

# ======================================================================
# 4. EKSEKUSI
# ======================================================================

experiments = [
    # KELOMPOK 2 HIDDEN LAYERS (5 Model)
    # (Model_2L_Small(),      "2L_Small",      "2 Layers [64-64]"),
    # (Model_2L_Medium(),     "2L_Medium",     "2 Layers [128-128]"),
    # (Model_2L_Large(),      "2L_Large",      "2 Layers [256-256]"),
    # (Model_2L_Mixed(),      "2L_Mixed",      "2 Layers [64-128]"),
    (Model_2L_Ref(),        "2L_Ref_Baseline","2 Layers [256-256] (NoDrop)"),
    
    # KELOMPOK 3 HIDDEN LAYERS (5 Model)
    # (Model_3L_Small(),      "3L_Small",      "3 Layers [64-64-64]"),
    # (Model_3L_Medium(),     "3L_Medium",     "3 Layers [128-128-128]"),
    # (Model_3L_Large(),      "3L_Large",      "3 Layers [256-256-256]"),
    # (Model_3L_Mixed(),      "3L_Mixed",      "3 Layers [64-128-256]"),
    # (Model_3L_Ref(),        "3L_Ref_Baseline","3 Layers [256-256-256] (NoDrop)")
]

all_results = []

for model_instance, name, struct_desc in experiments:
    result_data = train_experiment(model_instance, name, struct_desc)
    all_results.append(result_data)

# --- MENYIMPAN HASIL ---
print("\n📊 --- MENYIMPAN HASIL KE LOG ---")
df_results = pd.DataFrame(all_results)
column_order = ["Timestamp", "Dataset Used", "Model Name", "Architecture", 
                "Epochs", "Avg Error (deg)", "Max Error (deg)", "Params", "Time (s)"]
df_results = df_results[column_order]

print("Hasil Eksekusi Keseluruhan:")
print(df_results.to_string(index=False))

# Pastikan folder 'result' ada sebelum menyimpan file
os.makedirs(os.path.dirname(LOG_FILENAME), exist_ok=True)

if not os.path.isfile(LOG_FILENAME):
    df_results.to_csv(LOG_FILENAME, index=False)
else:
    df_results.to_csv(LOG_FILENAME, mode='a', header=False, index=False)

print("\n🎉 SELESAI!")