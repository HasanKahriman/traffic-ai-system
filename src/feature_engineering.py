import pandas as pd
import numpy as np

# Trafik yoğunluğuna göre olasılıklı hava durumu üretme işlemi
def add_weather_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Trafik yoğunluğuna göre olasılıklı hava durumu üretir."""
    weather_conditions = ["clear", "rain", "fog", "snow"]
    # Yoğun trafikte kötü hava olasılığı daha yüksek
    traffic_probs = {
        "low": [0.85, 0.08, 0.05, 0.02],
        "normal": [0.65, 0.20, 0.10, 0.05],
        "high": [0.40, 0.30, 0.20, 0.10],
        "heavy": [0.20, 0.35, 0.25, 0.20],
    }
    np.random.seed(42)  # Tekrarlanabilir sonuçlar için
    # Her satır için trafik durumuna göre rastgele hava seç
    df["Weather"] = [
        np.random.choice(weather_conditions, p=traffic_probs.get(situation, traffic_probs["normal"]))
        for situation in df["Traffic Situation"]
    ]
    return df

# Hava durumunu one-hot encoding ile sayısallaştırma işlemi.
def encode_weather_feature(df: pd.DataFrame) -> pd.DataFrame:
    weather_categories = ["clear", "rain", "fog", "snow"]
    df["Weather"] = pd.Categorical(df["Weather"], categories=weather_categories, ordered=True)
    df = pd.get_dummies(df, columns=["Weather"], drop_first=True)  # İlk kategori referans olarak atlanır
    return df
