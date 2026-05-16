from pathlib import Path
import pandas as pd

# Proje kök dizinini bul (traffic-ai-system klasörü)
base_dir = Path(__file__).resolve().parent.parent
csv_path = base_dir / "data" / "Traffic.csv"

# CSV dosyasını oku ve DataFrame olarak yükle
trafficDf = pd.read_csv(csv_path)
