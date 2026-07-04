# Submission SMSML — Muhammad Halim Amrin

Repository ini berisi submission lengkap untuk kelas **Membangun Sistem Machine Learning (MSML)** oleh **Muhammad Halim Amrin**.
Proyek ini menerapkan siklus Machine Learning Operations (MLOps) secara komprehensif menggunakan dataset **Cardiovascular Disease**.

---

## 🔗 Repository Terkait

| Kriteria | Repository | Deskripsi |
|---|---|---|
| **Kriteria 1** | [Eksperimen_SML_Muhammad-Halim-Amrin](https://github.com/halimamrin312/Eksperimen_SML_Muhammad-Halim-Amrin) | Eksperimen & Preprocessing Otomatis |
| **Kriteria 3** | [Workflow-CI](https://github.com/halimamrin312/Workflow-CI) | Workflow CI Retraining Model |
| **Kriteria 2 (DagsHub)** | [mlops-cardio-disease](https://dagshub.com/halimamrin312/mlops-cardio-disease) | MLflow Tracking Online |

---

## 📂 Struktur Folder

```
SMSML_Muhammad-Halim-Amrin/
├── Eksperimen_SML_Muhammad-Halim-Amrin.txt   # Link repo Kriteria 1
├── Workflow-CI.txt                            # Link repo Kriteria 3
│
├── Membangun_model/                           # Kriteria 2
│   ├── modelling.py                           # Baseline training (autolog)
│   ├── modelling_tuning.py                    # Hyperparameter tuning (manual logging ke DagsHub)
│   ├── cardio_preprocessing/                  # Dataset preprocessed
│   ├── DagsHub.txt                            # Link DagsHub MLflow tracking
│   ├── requirements.txt                       # Dependencies
│   ├── screenshoot_dashboard.png              # Bukti MLflow dashboard
│   └── screenshoot_artifak.png                # Bukti MLflow artifacts
│
└── Monitoring dan Logging/                    # Kriteria 4
    ├── 1.bukti_serving                        # Bukti model serving
    ├── 2.prometheus.yml                       # Konfigurasi Prometheus
    ├── 3.prometheus_exporter.py               # FastAPI + Prometheus exporter (10 metrik)
    ├── 4.bukti monitoring Prometheus/         # Screenshot metrik Prometheus
    ├── 5.bukti monitoring Grafana/            # Screenshot dashboard Grafana (11 panel)
    ├── 6.bukti alerting Grafana/              # Screenshot alert rules & notifikasi (3 alert)
    ├── 7.Inference.py                         # Simulator traffic & data drift
    ├── model.pkl                              # Model RandomForest terlatih
    └── scaler.joblib                          # StandardScaler
```

---

## 🗂️ Dataset

**Cardiovascular Disease Dataset**
- Sumber: [Kaggle — sulianova](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- 70.000 baris, 12 fitur
- Task: Klasifikasi biner — prediksi ada/tidaknya penyakit kardiovaskular (`cardio`: 0/1)
- Fitur: age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active

---

## 🚀 Cara Menjalankan

### Kriteria 1 — Preprocessing
```bash
cd Eksperimen_SML_Muhammad-Halim-Amrin
python automate_Muhammad-Halim-Amrin.py
```

### Kriteria 2 — Training Baseline (lokal)
```bash
cd SMSML_Muhammad-Halim-Amrin/Membangun_model
python modelling.py
mlflow ui --port 5000
```

### Kriteria 2 — Training Tuning (DagsHub)
```bash
cd SMSML_Muhammad-Halim-Amrin/Membangun_model
export DAGSHUB_TOKEN=<your_token>
python modelling_tuning.py
```

### Kriteria 3 — Retraining via MLflow Project
```bash
cd Workflow-CI
mlflow run . --env-manager=local -P n_estimators=100 -P max_depth=10 -P min_samples_split=5
```

### Kriteria 4 — Monitoring & Logging
```bash
# Terminal 1 — Jalankan API
cd "SMSML_Muhammad-Halim-Amrin/Monitoring dan Logging"
uvicorn prometheus_exporter:app --port 8000

# Terminal 2 — Jalankan Prometheus
prometheus --config.file=2.prometheus.yml --storage.tsdb.path=./data

# Terminal 3 — Jalankan Grafana
docker run -d --name=grafana --network=host grafana/grafana

# Terminal 4 — Jalankan simulator traffic
python 7.Inference.py
```

---

## 📊 Metrik Monitoring (10 Metrik — Advanced)

| # | Metrik | Tipe | Deskripsi |
|---|---|---|---|
| 1 | `api_requests_total` | Counter | Total request API |
| 2 | `api_request_latency_seconds` | Histogram | Latency request |
| 3 | `model_predictions_total` | Counter | Total prediksi per kelas |
| 4 | `feature_age_value` | Gauge | Nilai age input (drift monitor) |
| 5 | `feature_ap_hi_value` | Gauge | Tekanan darah sistolik (drift monitor) |
| 6 | `feature_weight_value` | Gauge | Berat badan input (drift monitor) |
| 7 | `model_prediction_probability` | Gauge | Confidence prediksi |
| 8 | `model_loaded_status` | Gauge | Status model (1=loaded) |
| 9 | `system_memory_usage_bytes` | Gauge | Memory usage service |
| 10 | `system_cpu_usage_percent` | Gauge | CPU usage service |

---

## 🔔 Alert Rules Grafana (3 Alert — Advanced)

| Alert | Kondisi | Severity |
|---|---|---|
| Blood Pressure Data Drift Detected | `feature_ap_hi_value > 200` | Warning |
| API High Latency Alert | Latency > 500ms | Critical |
| Model Server Offline | `model_loaded_status < 1` | Critical |

---

## 🛠️ Tech Stack

- **Python** 3.12
- **MLflow** 2.19.0
- **Scikit-Learn** — RandomForestClassifier
- **FastAPI** + **Uvicorn** — Model serving
- **Prometheus** — Metrics scraping
- **Grafana** — Visualization & alerting
- **Docker** — Container deployment
- **DagsHub** — Online MLflow tracking
- **GitHub Actions** — CI/CD pipeline
