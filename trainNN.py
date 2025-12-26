import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import joblib

# ======================================================================
# 0. KONFIGURASI
# ======================================================================
DATASET_NAME = "dataset_K.csv"
DATASET_PATH = f"./{DATASET_NAME}"
base_filename = DATASET_NAME.split('.')[0]

# ======================================================================
# 1. Load dataset
# ======================================================================
try:
    df = pd.read_csv(DATASET_PATH)
    print(f"Berhasil memuat dataset: {DATASET_PATH} ({len(df)} data)")
except FileNotFoundError:
    print(f"Error: File dataset '{DATASET_PATH}' tidak ditemukan.")
    exit()

# Input = posisi end effector
X = df[["x", "y", "z"]].values
# Output = sin & cos semua joint
Y = df[["sin_t1","cos_t1","sin_t2","cos_t2","sin_t3","cos_t3"]].values

# ======================================================================
# 2. Split data (Rasio 80-20, random_state=42)
# ======================================================================
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# ======================================================================
# 3. Normalisasi Input
# ======================================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data berhasil di-split dan di-normalisasi.")

# ======================================================================
# 4. Persiapan Data PyTorch
# ======================================================================
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)

train_data = TensorDataset(X_train_tensor, Y_train_tensor)
test_data = TensorDataset(X_test_tensor, Y_test_tensor)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# ======================================================================
# 5. Define Neural Network (MLP) [cite: 1090-1091, 2959-2960]
# ======================================================================
class IK_MLP(nn.Module):
    def __init__(self):
        super(IK_MLP, self).__init__()
        # Ini adalah arsitektur Multilayer Perceptron
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6)  # 6 output (sin/cos 3 joint)
        )
    def forward(self, x):
        return self.net(x)

model_mlp = IK_MLP()

# ======================================================================
# 6. Training MLP
# ======================================================================
print("\n--- Memulai Pelatihan Model MLP ---")
criterion = nn.MSELoss()
optimizer = optim.Adam(model_mlp.parameters(), lr=0.001)

EPOCHS = 50
for epoch in range(EPOCHS):
    model_mlp.train()
    total_loss = 0
    for batch_X, batch_Y in train_loader:
        optimizer.zero_grad()
        outputs = model_mlp(batch_X)
        loss = criterion(outputs, batch_Y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)

    # Validation loss
    model_mlp.eval()
    with torch.no_grad():
        val_loss = 0
        for batch_X, batch_Y in test_loader:
            outputs = model_mlp(batch_X)
            loss = criterion(outputs, batch_Y)
            val_loss += loss.item()
        val_loss /= len(test_loader)

    if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {avg_loss:.6f} | Val Loss: {val_loss:.6f}")

print("✅ Pelatihan MLP selesai.")

# ======================================================================
# 7. Simpan model MLP & Scaler
# ======================================================================
model_filename = f"ik_model_MLP_{base_filename}.pth"
scaler_filename = f"scaler_MLP_{base_filename}.pkl"

torch.save(model_mlp.state_dict(), model_filename)
joblib.dump(scaler, scaler_filename)

print(f"Model MLP disimpan ke: {model_filename}")
print(f"Scaler MLP disimpan ke: {scaler_filename}")