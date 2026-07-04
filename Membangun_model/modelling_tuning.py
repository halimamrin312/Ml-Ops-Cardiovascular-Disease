import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

load_dotenv()

def train_tuning():
    print("Memulai pelatihan model dengan Hyperparameter Tuning & Online Tracking (Advanced)...")

    # 1. Konfigurasi DagsHub MLflow Tracking
    username = os.environ.get("DAGSHUB_USERNAME", "halimamrin312")
    token = os.environ.get("DAGSHUB_TOKEN")

    if not token:
        raise ValueError("DAGSHUB_TOKEN environment variable tidak ditemukan. Set via .env atau export.")

    tracking_uri = f"https://dagshub.com/{username}/mlops-cardio-disease.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    os.environ["MLFLOW_TRACKING_USERNAME"] = username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token

    mlflow.set_experiment("Cardio-Disease-Tuning")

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

    # 3. Hyperparameter Tuning menggunakan GridSearchCV
    print("Menjalankan GridSearchCV untuk tuning...")
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    }

    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_model = grid_search.best_estimator_
    print(f"Hyperparameter Terbaik: {best_params}")

    # 4. Evaluasi Model
    y_pred = best_model.predict(X_test)
    y_probs = best_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Metriks Evaluasi - Akurasi: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

    # Buat direktori temporary untuk artefak
    temp_dir = 'temp_artifacts'
    os.makedirs(temp_dir, exist_ok=True)

    # 5. MLflow Manual Logging
    with mlflow.start_run(run_name="RandomForest-Tuned") as run:
        print(f"Logging ke DagsHub dengan Run ID: {run.info.run_id}")

        # Log Hyperparameters
        for param_name, param_val in best_params.items():
            mlflow.log_param(param_name, param_val)
        mlflow.log_param("model_type", "RandomForestClassifier")

        # Log Metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        # Artefak 1: Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Disease', 'Disease'],
                    yticklabels=['No Disease', 'Disease'])
        plt.title('Confusion Matrix - Cardiovascular Disease')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_path = os.path.join(temp_dir, 'confusion_matrix.png')
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path)

        # Artefak 2: Feature Importance Plot
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=X_train.columns[indices], palette="viridis")
        plt.title('Feature Importances - Cardiovascular Disease')
        plt.xlabel('Relative Importance')
        fi_path = os.path.join(temp_dir, 'feature_importance.png')
        plt.savefig(fi_path)
        plt.close()
        mlflow.log_artifact(fi_path)

        # Artefak 3: ROC Curve Plot
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Cardiovascular Disease')
        plt.legend(loc="lower right")
        roc_path = os.path.join(temp_dir, 'roc_curve.png')
        plt.savefig(roc_path)
        plt.close()
        mlflow.log_artifact(roc_path)

        # Artefak 4: Model Configuration JSON
        config_data = {
            "model_name": "RandomForestClassifier",
            "dataset": "Cardiovascular Disease",
            "best_params": {k: (v if v is not None else "None") for k, v in best_params.items()},
            "metrics": {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "roc_auc": roc_auc
            }
        }
        config_path = os.path.join(temp_dir, 'model_config.json')
        with open(config_path, 'w') as jf:
            json.dump(config_data, jf, indent=4)
        mlflow.log_artifact(config_path)

        # Log model scikit-learn
        mlflow.sklearn.log_model(best_model, "model")
        print("Model, metrik, dan 4 file artefak berhasil di-log ke DagsHub.")

    # Bersihkan file temp
    for file in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, file))
    os.rmdir(temp_dir)

    print("Pelatihan model tuning selesai.")

if __name__ == "__main__":
    train_tuning()
