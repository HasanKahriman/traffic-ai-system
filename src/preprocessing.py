import pandas as pd
import datetime as datetime
from sklearn.preprocessing import LabelEncoder
from data_loader import trafficDf
from feature_engineering import add_weather_feature, encode_weather_feature

# Ham veriyi model için hazırlama işlemi
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()  # NaN satırları sil
    df = df.drop(columns=["Date", "Total"])  # Gereksiz sütunları kaldır
    df = df.drop_duplicates()  # Tekrarlayan satırları temizle

    # Saat bilgisini sayısal değere çevirme işlemi (0-23)
    df['Hour'] = pd.to_datetime(df['Time'], format='%I:%M:%S %p').dt.hour
    df = df.drop(columns=["Time"])

    # Haftanın günlerini one-hot encoding ile sayısallaştırma işlemi
    df = pd.get_dummies(df, columns=["Day of the week"], drop_first=True)

    df = add_weather_feature(df)  # Sentetik hava durumu ekle
    df = encode_weather_feature(df)  # Hava durumunu model formatına çevir

    # Trafik durumunu sayısal etiketlere dönüştürme işlemi
    traffic_mapping = {'low': 0, 'normal': 1, 'high': 2, 'heavy': 3}
    df['Traffic Situation'] = df['Traffic Situation'].map(traffic_mapping)
    return df


if __name__ == "__main__":
    print("Original data:")
    print(trafficDf.describe())
    print(trafficDf.head())
    print("Preprocessed data:")
    preprocessed_data = preprocess_data(trafficDf)
    print(preprocessed_data.describe())
    print(preprocessed_data.head())
