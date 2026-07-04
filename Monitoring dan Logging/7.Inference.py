import time
import random
import requests

URL = "http://localhost:8000/predict"

def simulate_inference():
    print("Memulai simulasi inference untuk menguji model server (Cardiovascular Disease)...")

    count = 0
    while count < 150:
        # Generate data realistis sesuai distribusi dataset cardio
        payload = {
            "age": round(random.uniform(30.0, 70.0), 1),
            "gender": random.choice([1, 2]),
            "height": random.randint(150, 185),
            "weight": round(random.uniform(50.0, 100.0), 1),
            "ap_hi": random.randint(100, 160),
            "ap_lo": random.randint(60, 100),
            "cholesterol": random.choice([1, 2, 3]),
            "gluc": random.choice([1, 2, 3]),
            "smoke": random.choice([0, 1]),
            "alco": random.choice([0, 1]),
            "active": random.choice([0, 1])
        }

        # --- SIMULASI DATA DRIFT / OUTLIER ---
        # Setiap 15 request sekali, kirim outlier ekstrem untuk memicu alert Grafana
        if count % 15 == 0:
            print(">>> Mengirimkan data outlier (Simulasi Drift) untuk menguji Alerting...")
            payload["ap_hi"] = 250      # Tekanan darah sangat tinggi (outlier)
            payload["age"] = 85.0       # Usia ekstrem
            payload["weight"] = 150.0   # Berat badan ekstrem

        try:
            response = requests.post(URL, json=payload, timeout=2)
            if response.status_code == 200:
                result = response.json()
                print(f"[{count+1}] Prediksi: {result['class']} | Probabilitas: {result['probability']:.4f} | Latency: {result['latency_ms']:.2f}ms")
            else:
                print(f"[{count+1}] Gagal memanggil API: HTTP {response.status_code}")
        except Exception as e:
            print(f"[{count+1}] Error koneksi: {e}")

        if count % 15 == 0:
            time.sleep(7.0)
        else:
            time.sleep(0.5)
        count += 1

if __name__ == "__main__":
    simulate_inference()
