from pathlib import Path
import numpy as np
import pandas as pd

def generate_retail_data(path="data/retail_sales.csv", days=1095, seed=42):
    """Create a reproducible demonstration dataset; it is synthetic, not market data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    promotion = rng.binomial(1, 0.16, days)
    holiday = ((dates.month == 12) & (dates.day >= 20)).astype(int)
    weather_temp = 12 + 11 * np.sin(2 * np.pi * (doy - 80) / 365.25) + rng.normal(0, 2, days)
    trend = np.linspace(0, 18, days)
    yearly = 24 * np.sin(2 * np.pi * doy / 365.25)
    weekly = np.where(dow >= 5, 16, -3)
    noise = rng.normal(0, 9, days)
    sales = 105 + trend + yearly + weekly + promotion * 28 + holiday * 45 + 0.7 * weather_temp + noise
    sales = np.maximum(0, np.round(sales)).astype(int)
    df = pd.DataFrame({
        "date": dates, "sales": sales, "promotion": promotion,
        "holiday": holiday, "weather_temp": np.round(weather_temp, 1)
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df

if __name__ == "__main__":
    df = generate_retail_data()
    print(f"Created data/retail_sales.csv: {len(df)} rows")
    print(df.head())
