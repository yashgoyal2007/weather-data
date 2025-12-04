import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 

# Robust CSV path (tries common names in script folder)
base_dir = Path(__file__).parent
candidates = [base_dir / "Weather Data.csv", base_dir / "weather data.csv", base_dir / "weather_data.csv", base_dir / "WeatherData.csv"]
csv_path = next((p for p in candidates if p.exists()), None)
if csv_path is None:
    raise FileNotFoundError(f"No CSV found in {base_dir}. Checked: {[p.name for p in candidates]}")
df = pd.read_csv(csv_path)

print("\n--- HEAD ---")
print(df.head())
print("\n--- INFO ---")
print(df.info())
print("\n--- DESCRIBE ---")
print(df.describe())

# ---------------------------
# TASK 2: CLEANING (robust to different column names)
# ---------------------------

# Normalize column names to find common fields
def _norm(col):
    return str(col).lower().replace(" ", "").replace("/", "").replace("-", "").replace("_", "")

cols = { _norm(c): c for c in df.columns }

# detect date column
date_keys = ["datetime", "date", "datetimecolumn", "time"]
date_col = next((cols[k] for k in date_keys if k in cols), None)
if date_col is None:
    raise KeyError("No date/datetime column found in CSV. Columns: {}".format(list(df.columns)))

# detect temperature column
temp_keys = ["tempc", "temp", "temperature"]
temp_col = next((cols[k] for k in temp_keys if k in cols), None)
if temp_col is None:
    raise KeyError("No temperature column found in CSV. Columns: {}".format(list(df.columns)))

# detect humidity column
hum_keys = ["relhum%", "relhum", "humidity", "hum"]
hum_col = next((cols[k] for k in hum_keys if k in cols), None)
if hum_col is None:
    raise KeyError("No humidity column found in CSV. Columns: {}".format(list(df.columns)))

# detect rainfall column (optional)
rain_keys = ["rainfallmm", "rainfall", "precipitation", "precipmm"]
rain_col = next((cols[k] for k in rain_keys if k in cols), None)

# Convert date -> canonical 'date'
df["date"] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=["date"]).copy()

# rename temperature/humidity to canonical names
df = df.rename(columns={temp_col: "temperature", hum_col: "humidity"})

synthetic_rain = False
# If rainfall present, keep it; otherwise create synthetic rainfall
if rain_col is not None:
    df = df.rename(columns={rain_col: "rainfall_mm"})
else:
    synthetic_rain = True
    np.random.seed(42)
    # vectorized synthetic rainfall
    r = np.random.rand(len(df))
    rainfall = np.zeros(len(df))
    light_mask = (r >= 0.70) & (r < 0.90)
    heavy_mask = r >= 0.90
    rainfall[light_mask] = np.round(np.random.uniform(0, 5, light_mask.sum()), 2)
    rainfall[heavy_mask] = np.round(np.random.uniform(5, 20, heavy_mask.sum()), 2)
    df["rainfall_mm"] = rainfall

# Ensure numeric columns and drop bad numeric rows
for c in ["temperature", "humidity", "rainfall_mm"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["temperature", "humidity"]).reset_index(drop=True)

# Keep clean subset (ensure expected columns exist)
df = df[["date", "temperature", "humidity", "rainfall_mm"]]

# sort by date
df = df.sort_values("date").reset_index(drop=True)

print("\n--- CLEANED DATA ---")
print(df.head())

# ---------------------------
# TASK 3: NUMPY STATISTICS
# ---------------------------

daily_mean = np.mean(df["temperature"])
daily_min = np.min(df["temperature"])
daily_max = np.max(df["temperature"])
daily_std = np.std(df["temperature"], ddof=0)

print("\n--- DAILY TEMPERATURE STATS ---")
print(f"Mean: {daily_mean:.2f}°C")
print(f"Min: {daily_min:.2f}°C")
print(f"Max: {daily_max:.2f}°C")
print(f"Std Dev: {daily_std:.2f}°C")

# Add month & year
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year

monthly_stats = df.groupby("month").agg({
    "temperature": ["mean", "min", "max", "std"],
    "rainfall_mm": "sum"
}).sort_index()

print("\n--- MONTHLY STATS ---")
print(monthly_stats)

# ---------------------------
# TASK 4: VISUALIZATIONS
# ---------------------------

plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["temperature"], linewidth=1)
plt.title("Daily Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig("daily_temperature.png")
plt.close()

monthly_rain = df.groupby("month")["rainfall_mm"].sum().reindex(range(1,13), fill_value=0)
plt.figure(figsize=(10, 5))
plt.bar(monthly_rain.index, monthly_rain.values)
plt.title("Monthly Rainfall Totals")
plt.xlabel("Month")
plt.ylabel("Rainfall (mm)")
plt.tight_layout()
plt.savefig("monthly_rainfall.png")
plt.close()

plt.figure(figsize=(10, 5))
plt.scatter(df["temperature"], df["humidity"], s=10, alpha=0.7)
plt.title("Humidity vs Temperature")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.tight_layout()
plt.savefig("humidity_vs_temperature.png")
plt.close()

plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["temperature"], label="Temperature", linewidth=1)
plt.bar(df["date"], df["rainfall_mm"], alpha=0.3, label="Rainfall")
plt.legend()
plt.title("Temperature & Rainfall Over Time")
plt.tight_layout()
plt.savefig("combined_plot.png")
plt.close()

print("\n--- PLOTS SAVED ---")
print("✔ daily_temperature.png")
print("✔ monthly_rainfall.png")
print("✔ humidity_vs_temperature.png")
print("✔ combined_plot.png")

# ---------------------------
# TASK 5: GROUPING & AGGREGATION
# ---------------------------

monthly_avg = df.groupby("month")[["temperature", "humidity"]].mean().sort_index()

print("\n--- MONTHLY AVERAGES ---")
print(monthly_avg)

def season_of_month(m):
    if m in [12, 1, 2]: return "Winter"
    if m in [3, 4, 5]: return "Spring"
    if m in [6, 7, 8]: return "Summer"
    return "Autumn"

df["season"] = df["month"].apply(season_of_month)

seasonal_stats = df.groupby("season")[["temperature", "rainfall_mm"]].mean()

print("\n--- SEASONAL STATS ---")
print(seasonal_stats)

# ---------------------------
# TASK 6: EXPORT + REPORT
# ---------------------------

df.to_csv("cleaned_weather_data.csv", index=False)

rain_note = "Generated synthetic rainfall data used for rainfall analysis." if synthetic_rain else "Rainfall column from input CSV used for rainfall analysis."

report = f"""
# Weather Analysis Report

## Key Temperature Statistics
- Mean Temperature: {daily_mean:.2f}°C
- Minimum Temperature: {daily_min:.2f}°C
- Maximum Temperature: {daily_max:.2f}°C
- Standard Deviation: {daily_std:.2f}°C

## Monthly Rainfall
{rain_note}

## Files Generated
- cleaned_weather_data.csv
- daily_temperature.png
- monthly_rainfall.png
- humidity_vs_temperature.png
- combined_plot.png
"""

with open("weather_report.md", "w", encoding="utf-8") as f:
    f.write(report)

print("\n--- FILES EXPORTED ---")
print("✔ cleaned_weather_data.csv")
print("✔ weather_report.md")

print("\n✓ All tasks complete!")