# 🚦 Trafik Risk Analizi ve Yapay Zeka Sistemi (Traffic AI System)

Bu proje, geçmiş trafik verilerini analiz ederek günün saatlerine, haftanın günlerine ve farklı hava durumu senaryolarına göre **Trafik Sıkışıklığı Risk Skorlarını** tahmin eden uçtan uca bir Yapay Zeka ve Veri Bilimi sistemidir.

Proje; ham verilerin yüklenmesi, veri temizleme, olasılıksal sentetik özellik üretimi (Feature Engineering), Derin Öğrenme (Keras/TensorFlow) modeli eğitimi, risk analizi algoritması ve zengin veri görselleştirme adımlarından oluşan modüler bir mimariye sahiptir.

---

## 📁 Proje Dizin Yapısı

Proje, kodun okunabilirliğini ve bakımını kolaylaştırmak amacıyla modüler bir yapıda tasarlanmıştır:

```text
traffic-ai-system/
│
├── assets/
│   └── output.png               # Model çıktı grafikleri (Risk analizi görseli)
│
├── data/
│   └── Traffic.csv              # Projenin temel trafik veritabanı (Ham Veri)
│
├── model/
│   ├── scaler.pkl               # Eğitimde kullanılan RobustScaler ölçekleyici nesnesi
│   └── traffic_model.h5         # Eğitilmiş ve kaydedilmiş Keras Derin Öğrenme modeli
│
├── src/                         # Kaynak kodların yer aldığı modül klasörü
│   ├── __pycache__/
│   ├── data_loader.py           # Veri yükleme ve dinamik kök dizin yönetimi
│   ├── feature_engineering.py   # Sentetik hava durumu üretimi ve One-Hot kodlama
│   ├── preprocessing.py         # Temizleme, saat dönüşümü ve veri ön işleme pipeline'ı
│   ├── risk_analyzer.py         # Yapay zeka tahminleri ile ağırlıklı risk skoru hesabı
│   ├── traffic_model.py         # Derin öğrenme model mimarisi, eğitim ve kayıt süreci
│   └── visualization.py         # Matplotlib tabanlı çoklu analiz grafiklerinin çizimi
│
└── main.py                      # Projeyi baştan sona yöneten ve çalıştıran ana orkestra şefi
```

---

## 🛠️ Kurulum ve Gereksinimler

Projenin çalışabilmesi için bilgisayarınızda **Python 3.8+** sürümünün ve aşağıdaki kütüphanelerin kurulu olması gerekmektedir.

### Gerekli Kütüphanelerin Kurulumu

Terminal veya komut satırını açarak aşağıdaki komutu çalıştırabilirsiniz:

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib joblib
```

---

## 🚀 Projeyi Çalıştırma

Tüm sistemi tek bir komutla başlatabilirsiniz. Proje kök dizinindeyken (`traffic-ai-system` klasörünün içinde) terminale şu komutu yazın:

```bash
python main.py
```

### `main.py` Çalıştığında Hangi Adımlar Gerçekleşir?

1. **Veri Ön İşleme:** `Traffic.csv` dosyası otomatik olarak bulunur, eksik ve mükerrer veriler temizlenir, zaman formatları sayısal değerlere dönüştürülür.
2. **Özellik Mühendisliği:** Trafik yoğunluğuyla korelasyonlu olacak şekilde olasılıksal sentetik hava durumu (`Weather`) sütunu eklenir ve sayısallaştırılır.
3. **Model Eğitimi:** Veriler `%80 Eğitim` ve `%20 Test` olarak bölünür. Yapay sinir ağı modeli 50 epoch boyunca eğitilir, `model/` klasörüne kaydedilir.
4. **Risk Analizi:** Eğitilen model kullanılarak her saat ve gün kombinasyonu için olasılık tabanlı ağırlıklı risk skorları hesaplanır.
5. **Görselleştirme:** Elde edilen tüm sonuçlar Matplotlib penceresinde 3 farklı grafik halinde ekrana yansıtılır.

---

## 🧩 Modüllerin Detaylı İncelemesi

### 1. `main.py` — Ana Yönetici

Projenin giriş noktasıdır. `src/` klasöründeki bağımsız modülleri sırasıyla çağırarak veri akışını (pipeline) yönetir. `sys.path.append` kullanımı sayesinde çalışma dizini hatalarını engeller.

### 2. `src/data_loader.py` — Veri Yükleyici

`pathlib` kütüphanesini kullanarak projenin çalıştığı işletim sisteminden bağımsız olarak dinamik kök dizin tespiti yapar. `data/Traffic.csv` dosyasını okuyarak bir Pandas DataFrame nesnesi (`trafficDf`) oluşturur.

### 3. `src/feature_engineering.py` — Özellik Mühendisliği

Sistemde yapısal olarak bulunmayan hava durumu etkisini simüle eder:

- **`add_weather_feature`:** Trafik durumuna göre (`low`, `normal`, `high`, `heavy`) mantıklı olasılık dağılımları (`traffic_probs`) kullanarak rastgele hava durumu atar. Örneğin, çok yoğun trafikte havanın yağmurlu veya karlı olma olasılığı yüksek ayarlanmıştır.
- **`encode_weather_feature`:** Kategorik hava durumu verilerini yapay zeka modelinin anlayacağı biçime getirmek için One-Hot Encoding (`pd.get_dummies`) uygular.

### 4. `src/preprocessing.py` — Veri Ön İşleme

Ham veriyi yapay zekaya beslemeden önce temizleyen ana filtredir:

- `dropna()` ve `drop_duplicates()` ile kirli verileri eler.
- AM/PM formatındaki zaman bilgisini `0–23` arası saat değerine çevirir.
- Haftanın günlerini One-Hot kodlamaya tabi tutar.
- Trafik durumlarını (`Traffic Situation`) hedef etiket olarak sayısallaştırır: `low: 0`, `normal: 1`, `high: 2`, `heavy: 3`.

### 5. `src/traffic_model.py` — Model Mimarisi ve Eğitim

Keras ardışık (`Sequential`) model mimarisini barındırır:

- **Ölçeklendirme:** Aykırı değerlere karşı dayanıklı olan `RobustScaler` kullanılır.
- **Katmanlar:** 64 nöronlu giriş katmanı (ReLU) → %20 Dropout (ezberlemeyi önlemek için) → 32 nöronlu gizli katman (ReLU) → 4 nöronlu çıkış katmanı (Softmax).
- **Derleme:** Sınıflandırma için `sparse_categorical_crossentropy` ve `adam` optimizasyonu kullanılır.

### 6. `src/risk_analyzer.py` — Risk Hesaplama Motoru

Modelin ürettiği sınıf olasılıklarını matematiksel bir risk skoruna dönüştürür:

$$\text{Risk Skoru} = (P_{\text{low}} \times 1) + (P_{\text{normal}} \times 2) + (P_{\text{high}} \times 3) + (P_{\text{heavy}} \times 4)$$

Böylece risk `1.0` ile `4.0` arasında sürekli bir değere dönüşür. Ayrıca farklı hava koşulları için (`clear`, `rain`, `fog`, `snow`) özel çarpanlar uygulayarak risk simülasyonları yapar.

### 7. `src/visualization.py` — Grafiksel Raporlama

Hesaplanan risk skorlarını 3 farklı alt grafikte (`subplot`) görselleştirir:

1. **Çizgi Grafik (Line Plot):** Günün 24 saati boyunca ortalama risk değişim trendi.
2. **Sütun Grafik (Bar Plot):** Haftanın günlerine göre karşılaştırmalı ortalama risk seviyeleri.
3. **Renklendirilmiş Sütun Grafik:** Hava durumunun (Açık, Yağmurlu, Sisli, Karlı) trafik riskine doğrudan etkisi.

---

## 📈 Model Çıktıları ve Risk Değerlendirmesi

![Trafik Risk Analizi Grafikleri](assets/output.png)


- Gece ve sabaha karşı saatlerde (örn. `Hour 0`), araç yoğunluğu az olduğundan model %100 olasılıkla `low` veya `normal` tahmini yapar; bu da risk skorunun tam olarak **~2.0** civarında çıkmasını sağlar.
- İş çıkışı, sabah saatleri veya kötü hava şartları simüle edildiğinde çıkış olasılıkları `heavy` (4) yönüne kayacağından risk skoru **3.5+** seviyelerine tırmanmaktadır.