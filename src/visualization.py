from matplotlib.lines import lineStyles
import pandas as pd
import matplotlib.pyplot as plt
from pandas.core.generic import DataFrameFormatter
from risk_analyzer import calculate_risk, calculate_weather_risk

# Saat ,gün ve hava durumuna göre risk skoru için grafik çizme işlemi
def plot_risk_charts(df: pd.DataFrame):
    # One-hot sütunlarından gün ve hava isimlerini çıkar
    days = [col for col in df.columns if "Day of the week" in col]
    weathers = [col for col in df.columns if "Weather" in col]

    def get_day_name(row):
        """Aktif gün sütunundan gün adını bulur."""
        for col in days:
            if row[col] == 1:
                return col.replace("Day of the week_", "")
        return "Friday"  # Varsayılan (drop_first nedeniyle)

    def get_weather_name(row):
        """Aktif hava sütunundan hava durumunu bulur."""
        for col in weathers:
            if row[col] == 1:
                return col.replace("Weather_", "")
        return "clear"

    df["Day_Name"] = df.apply(get_day_name, axis=1)  # Satır bazında gün adı
    df["Weather_Name"] = df.apply(get_weather_name, axis=1)

    plt.figure(figsize=(15, 10))
    plt.suptitle("Trafik Risk Analizi", fontsize=15, fontweight="bold", y=0.98)

    # Grafik 1: Saatlere göre risk çizgisi
    plt.subplot(2, 2, (1, 2))
    hourlyRisk = df.groupby("Hour")["Risk_Score"].mean()  # Saat başına ortalama risk
    plt.plot(hourlyRisk.index, hourlyRisk.values, color="red", marker="o", linestyle="-", linewidth=2)
    plt.fill_between(hourlyRisk.index, hourlyRisk.values, color="red", alpha=0.1)  # Alanı doldur
    plt.title("Günün Saatlerine Göre Ortalama Trafik Riski", fontsize=12)
    plt.xlabel("Saat (0-23)", fontsize=10)
    plt.ylabel("Ortalama Risk Skoru (1-4)", fontsize=10)
    plt.xticks(range(24))
    plt.grid(True, linestyle="--", alpha=0.7)

    # Grafik 2: Haftanın günlerine göre risk
    plt.subplot(2, 2, 3)
    daily_risk = df.groupby("Day_Name")["Risk_Score"].mean()
    days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    days_ordered = [day for day in days_order if day in daily_risk.index]
    daily_risk = daily_risk.reindex(days_ordered)  # Günleri doğru sıraya koyma
    bars = plt.bar(daily_risk.index, daily_risk.values, color="blue", edgecolor="black")
    plt.bar_label(bars, fmt='%.2f', padding=3, fontsize=10)  # Çubuk üstüne değer yazma
    plt.title("Haftanın Günlerine Göre Trafik Riski", fontsize=12)
    plt.xlabel("Gün", fontsize=10)
    plt.ylabel("Ortalama Risk Skoru (1-4)", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.ylim(0, max(daily_risk.values) * 1.20)

    # Grafik 3: Hava durumuna göre risk
    plt.subplot(2, 2, 4)
    weather_order = ["clear", "rain", "fog", "snow"]
    weather_risk = calculate_weather_risk().reindex(weather_order)
    color_map = {"clear": "yellow", "rain": "blue", "fog": "gray", "snow": "cyan"}
    colors = [color_map.get(w, "blue") for w in weather_risk.index]
    bars = plt.bar(weather_risk.index, weather_risk.values, color=colors, edgecolor="black")
    plt.bar_label(bars, fmt='%.2f', padding=3, fontsize=10)
    plt.title("Hava Durumuna Göre Trafik Riski", fontsize=12)
    plt.xlabel("Hava Durumu", fontsize=10)
    plt.ylabel("Ortalama Risk Skoru (1-4)", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.ylim(0, max(weather_risk.values) * 1.20)

    plt.tight_layout()  # Grafiklerin üst üste binmesini önler
    plt.show()


if __name__ == "__main__":
    import os
    from pathlib import Path

    os.chdir(Path(__file__).resolve().parent.parent)

    print("Risk verisi hesaplanıyor...")
    risk_df = calculate_risk()

    print("Grafikler çiziliyor...")
    plot_risk_charts(risk_df)
