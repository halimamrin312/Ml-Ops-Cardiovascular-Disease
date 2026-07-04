import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import mlflow
import mlflow.sklearn

def train_baseline():
    print("Memulai pelatihan model baseline (Kriteria 2 - Basic)...")

    # 1. Tentukan MLflow Local Tracking
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Cardio-Disease-Baseline")

    # 2. Memuat dataset preprocessing
    train_path = 'cardio_preprocessing/train_processed.csv'
    test_path = 'cardio_preprocessing/test_processed.csv'

    if not os.path.exists(train_path):
        train_path = '../Eksperimen_SML_Muhammad-Halim-Amrin/cardio_preprocessing/train_processed.csv'
        test_path = '../Eksperimen_SML_Muhammad-Halim-Amrin/cardio_preprocessing/test_processed.csv'

    if not os.path.exists(train_path):
        raise FileNotFoundError("Data preprocessing tidak ditemukan. Jalankan Kriteria 1 terlebih dahulu.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop('cardio', axis=1)
    y_train = train_df['cardio']
    X_test = test_df.drop('cardio', axis=1)
    y_test = test_df['cardio']

    # 3. Aktifkan MLflow Autolog
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RandomForest-Baseline") as run:
        print(f"Run ID: {run.info.run_id}")

        # 4. Inisialisasi dan latih model (Tanpa Tuning)
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        # 5. Evaluasi sederhana
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Akurasi model baseline: {acc:.4f}")
        print("\nClassification Report:\n", classification_report(y_test, y_pred))

    print("Pelatihan baseline selesai. Log disimpan di folder mlruns/ lokal.")

if __name__ == "__main__":
    train_baseline()
