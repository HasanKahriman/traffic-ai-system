import tensorflow as tf
import joblib
from keras.models import Sequential
from keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import pandas as pd
from data_loader import trafficDf
from preprocessing import preprocess_data

# Modeli eğitip diske kaydetme işlemi
def train_and_save_model(df: pd.DataFrame):
    # X ve y ayrımı
    x = df.drop("Traffic Situation", axis=1).values
    y = df["Traffic Situation"].values

    # Veriyi %80 eğitim, %20 test olarak bölme
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Özellikleri ölçeklendirme
    scaler = RobustScaler()
    x_train = scaler.fit_transform(x_train)  # Eğitim verisinden öğren ve dönüştür
    x_test = scaler.transform(x_test)  # Aynı ölçeği test verisine uygula

    # Model: 64 → 32 → 4 sınıf
    model = Sequential([
        Dense(64, activation='relu'),  # ReLU aktivasyonu
        Dropout(0.2),  # Overfitting'i azaltır
        Dense(32, activation='relu'),
        Dense(4, activation='softmax')  # 4 trafik sınıfı için olasılık dağılımı
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # 50 epoch boyunca eğit, %20'sini doğrulama için ayırır (Overfitting'i önlemek için)
    history = model.fit(x_train, y_train, epochs=50, batch_size=32, validation_split=0.2)
    print("Eğitim tamamlandı.")

    model.save('model/traffic_model.h5')  # Eğitilmiş modeli kaydet
    joblib.dump(scaler, 'model/scaler.pkl')  # Scaler'ı kaydet
    print("Model ve Scaler kaydedildi.")
    return model, scaler


if __name__ == "__main__":
    import os
    from pathlib import Path

    # Çalışma dizinini proje köküne al (model/ klasörü için)
    os.chdir(Path(__file__).resolve().parent.parent)

    preprocessed_data = preprocess_data(trafficDf)
    model, scaler = train_and_save_model(preprocessed_data)
