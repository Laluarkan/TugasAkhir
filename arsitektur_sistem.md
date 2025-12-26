``` mermaid
flowchart TD
  subgraph INPUT["INPUT"]
    Model("Model MLP Terlatih<br>(.pth)")
    Scaler("Model Scaler<br>(.pkl)")
  end

  subgraph PROSES["PROSES"]
    P_target("Generate Target Posisi<br>P_target (x, y, z)")
    subgraph subGraph2["Metode 1: DH (Analitik)"]
      DH["DH Analitik<br>Perhitungan Kinetimatis"]
    end
    subgraph subGraph3["Metode 2: Jacobian Murni"]
      J_Murni["Iterasi Jacobian (N kali)<br>Mulai dari q_guess = 0"]
    end
    subgraph subGraph4["Metode 3: Hybrid MLP-Jacobian"]
      MLP["MLP Predictor<br>(Memuat Model & Scaler)"]
      J_Hybrid["Iterasi Jacobian (M kali)<br>Mulai dari q_guess = MLP"]
    end
    SIM["Simulasi Robot Dinamis<br>(CoppeliaSim: Massa, Torsi, PID)"]
    Analysis["Blok Analisis Kinerja<br>(Perhitungan Error)"]
  end

  subgraph OUTPUT["OUTPUT"]
    Metrics["Metrik Kinerja<br>- Akurasi (Error Posisi)<br>- Jml. Iterasi (Konvergensi)<br>- Waktu Stabil (Settling Time)<br>- Error Pelacakan (RMSE)"]
    Grafik["Grafik Perbandingan"]
  end

  Model --> MLP
  Scaler --> MLP
  P_target --> DH
  P_target --> J_Murni
  P_target --> MLP
  MLP -- Tebakan Awal Cerdas (q_guess) --> J_Hybrid
  DH -- q_target --> SIM
  J_Murni -- q_target --> SIM
  J_Hybrid -- q_target --> SIM
  SIM -- Posisi Aktual (P_actual) --> Analysis
  SIM -- Posisi/Sudut Aktual (Feedback) --> J_Murni
  SIM -- Posisi/Sudut Aktual (Feedback) --> J_Hybrid
  Analysis --> Metrics
  P_target -- Data Referensi --> Analysis
  Metrics --> Grafik

  INPUT --> P_target
  INPUT -.-> PROSES
  PROSES --> OUTPUT
