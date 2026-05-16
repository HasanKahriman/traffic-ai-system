import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from src.data_loader import trafficDf
from src.preprocessing import preprocess_data
from src.traffic_model import train_and_save_model
from src.risk_analyzer import calculate_risk
from src.visualization import plot_risk_charts

def main():
    print("#"*50)
    print(" TRAFİK RİSK ANALİZİ VE YAPAY ZEKA SİSTEMİ ")
    print("#"*50, "\n")

    try:
        # ADIM 1: Veri Ön İşleme
        print(" Ham veri yükleniyor ve ön işleme yapılıyor...")
        preprocessed_df = preprocess_data(trafficDf)
        print(f" Veri başarıyla işlendi. (Satır, Sütun): {preprocessed_df.shape}\n")

        # ADIM 2:Modelin Eğitilmesi
        # Eğer her seferinde eğitimi yapmak istemiyorsanız yorum satırına alın.
        print("Derin öğrenme modeli eğitiliyor...")
        print("  (Bu işlem bilgisayarınızın hızına göre birkaç saniye sürebilir)\n")
        model, scaler = train_and_save_model(preprocessed_df)
        print(" Model başarıyla eğitildi ve /model klasörüne kaydedildi.\n")

        # ADIM 3: Risk Skorlarının Hesaplanması
        print(" Saatlere ve hava durumuna göre risk skorları hesaplanıyor...")
        risk_df = calculate_risk()
        print("  Risk hesaplaması tamamlandı. İşte verinin ilk 5 satırı:")
        print("-" * 50)
        print(risk_df.head(5).to_string(index=False))
        print("-" * 50, "\n")

        # ADIM 4: Görselleştirme
        print("[ADIM 4] Analiz sonuçları grafiğe dökülüyor...")
        print("  (Grafik penceresi açılacak. Programı sonlandırmak için açılan grafiği kapatın.)")
        plot_risk_charts(risk_df)
        
        print(" Tüm işlemler başarıyla tamamlandı!")

    except Exception as e:
        print(f" Bir hata oluştu: {str(e)}")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
    
    main()