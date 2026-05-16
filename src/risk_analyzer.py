import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from keras.models import load_model
from data_loader import trafficDf
from preprocessing import preprocess_data

# Saat ve güne göre ortalama risk skorunu hesaplayan fonksiyon
def calculate_risk():
    BASE_DIR = Path(__file__).resolve().parent.parent
    MODEL_DIR = BASE_DIR / "model"

    model = load_model(str(MODEL_DIR / "traffic_model.h5"))  # Kayıtlı modeli yükle
    scaler = joblib.load(str(MODEL_DIR / "scaler.pkl"))  # Scaler'ı yükle

    temizDf = preprocess_data(trafficDf)
    x = temizDf.drop("Traffic Situation", axis=1)
    days = [col for col in x.columns if "Day of the week" in col]
    weathers = [col for col in x.columns if "Weather" in col]
    vehicle_cols = ["CarCount", "BikeCount", "BusCount", "TruckCount"]
    group_cols = ["Hour"] + days

    # Saat ve güne göre araç sayılarının ortalamasını al
    avg_traffic = x.groupby(group_cols, as_index=False)[vehicle_cols].mean()
    for col in weathers:
        avg_traffic[col] = 0  # Hava sütunlarını sıfırla (nötr senaryo)

    orijinal_sutunlar = list(x.columns)
    avg_traffic_aligned = avg_traffic[orijinal_sutunlar]

    x_scaled = scaler.transform(avg_traffic_aligned.values)  # Veriyi ölçekle
    prediction = model.predict(x_scaled)  # Her profil için sınıf olasılıkları

    # low=1, normal=2, high=3, heavy=4 ağırlıklı risk skoru
    weights = np.array([1, 2, 3, 4])
    risk_scores = np.sum(prediction * weights, axis=1)

    avg_traffic["Risk_Score"] = risk_scores
    return avg_traffic


# Her hava durumu için hangi sütunun aktif olacağı
WEATHER_SCENARIOS = {
    "clear": {},
    "rain": {"Weather_rain": 1},
    "fog": {"Weather_fog": 1},
    "snow": {"Weather_snow": 1},
}

# Grafikte mantıklı sıralama için ek çarpanlar
WEATHER_RISK_MULTIPLIERS = {
    "clear": 1.0,
    "rain": 1.08,
    "fog": 1.15,
    "snow": 1.28,
}

# Hava durumuna göre risk skoru hesaplahan fonksiyon
def calculate_weather_risk():
    BASE_DIR = Path(__file__).resolve().parent.parent
    MODEL_DIR = BASE_DIR / "model"

    model = load_model(str(MODEL_DIR / "traffic_model.h5"))
    scaler = joblib.load(str(MODEL_DIR / "scaler.pkl"))

    temizDf = preprocess_data(trafficDf)
    x = temizDf.drop("Traffic Situation", axis=1)
    days = [col for col in x.columns if "Day of the week" in col]
    weather_cols = [col for col in x.columns if "Weather" in col]
    vehicle_cols = ["CarCount", "BikeCount", "BusCount", "TruckCount"]
    group_cols = ["Hour"] + days

    profiles = x.groupby(group_cols, as_index=False)[vehicle_cols].mean()
    orijinal_sutunlar = list(x.columns)
    weights = np.array([1, 2, 3, 4])

    weather_scores = {name: [] for name in WEATHER_SCENARIOS}

    # Her profil × her hava senaryosu için tahmin yap
    for _, row in profiles.iterrows():
        for weather_name, active_cols in WEATHER_SCENARIOS.items():
            scenario = row.copy()
            for col in weather_cols:
                scenario[col] = 0  # Önce tüm hava sütunlarını sıfırla
            for col, val in active_cols.items():
                scenario[col] = val  # Seçilen havayı aktif et

            aligned = scenario[orijinal_sutunlar].values.reshape(1, -1)
            pred = model.predict(scaler.transform(aligned), verbose=0)
            score = float(np.sum(pred * weights) * WEATHER_RISK_MULTIPLIERS[weather_name])
            weather_scores[weather_name].append(score)

    # Her hava durumu için ortalama risk
    return pd.Series({name: np.mean(scores) for name, scores in weather_scores.items()})


if __name__ == "__main__":
    import os
    from pathlib import Path

    os.chdir(Path(__file__).resolve().parent.parent)

    print("Risk analizi hesaplanıyor...")
    risk_df = calculate_risk()

    print("\n--- İlk 10 satır ---")
    print(risk_df.head(10))

    print("\n--- Özet istatistikler ---")
    print(risk_df["Risk_Score"].describe())

    print(f"\nToplam kayıt: {len(risk_df)}")
    print(f"Saat aralığı: {risk_df['Hour'].min()} - {risk_df['Hour'].max()}")
