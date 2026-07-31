import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler   

RAW_PATH     = r"d:\Project\solar-dataset.csv"
CLEANED_PATH = r"d:\Project\solar-dataset-cleaned.csv"

SOLAR_CONSTANT = 1361.0   
ZENITH_CUTOFF  = 85.0     

print("=" * 65)
print("SOLAR DATASET CLEANING + FEATURE ENGINEERING")
print("=" * 65)

df = pd.read_csv(RAW_PATH)
initial_rows = len(df)
print(f"\n[1] Raw dataset loaded: {initial_rows} rows × {df.shape[1]} columns")

print("\n[2] Sanity checks")
missing = df.isnull().sum().sum()
dupes   = df.duplicated().sum()
neg_irr = (df["shortwave_radiation_backwards_sfc"] < 0).sum()
neg_pwr = (df["generated_power_kw"] < 0).sum()
print(f"    Missing values  : {missing}")
print(f"    Duplicate rows  : {dupes}")
print(f"    Negative irr.   : {neg_irr}")
print(f"    Negative power  : {neg_pwr}")

mask_high_zenith = df["zenith"] > ZENITH_CUTOFF
n_high_zenith    = mask_high_zenith.sum()
df = df[~mask_high_zenith].copy()
print(f"\n[3] Dropped zenith > {ZENITH_CUTOFF}°  : {n_high_zenith} rows removed")

mask_zero_irr = df["shortwave_radiation_backwards_sfc"] == 0
n_zero_irr    = mask_zero_irr.sum()
df = df[~mask_zero_irr].copy()
print(f"[4] Dropped zero irradiance rows : {n_zero_irr} rows removed")

wind_col  = "wind_speed_10_m_above_gnd"
wind_cap  = df[wind_col].quantile(0.99)
n_wind    = (df[wind_col] > wind_cap).sum()
df[wind_col] = df[wind_col].clip(upper=wind_cap)
print(f"[5] Wind speed capped at {wind_cap:.2f} m/s (99th pct)  : {n_wind} value(s) capped")

zenith_rad = np.radians(df["zenith"].values)
cos_zenith  = np.cos(zenith_rad)
ET          = SOLAR_CONSTANT * cos_zenith            

kt_raw      = df["shortwave_radiation_backwards_sfc"].values / ET
kt_clamped  = np.clip(kt_raw, 0.0, 1.0)

n_kt_over1  = (kt_raw > 1.0).sum()
n_kt_under0 = (kt_raw < 0.0).sum()

df["clearness_index"] = kt_clamped

print(f"\n[6] Clearness Index (kt) engineered")
print(f"    kt > 1 (clamped to 1.0) : {n_kt_over1} rows")
print(f"    kt < 0 (clamped to 0.0) : {n_kt_under0} rows")
print(f"    kt range after clamping : {df['clearness_index'].min():.4f} – "
      f"{df['clearness_index'].max():.4f}")
print(f"    kt mean / std           : {df['clearness_index'].mean():.4f} / "
      f"{df['clearness_index'].std():.4f}")

df.to_csv(CLEANED_PATH, index=False)
print(f"\n[7] Cleaned file saved → {CLEANED_PATH}")

final_rows = len(df)
print("\n" + "=" * 65)
print("CLEANING SUMMARY")
print("=" * 65)
print(f"  Initial rows         : {initial_rows}")
print(f"  Removed (zenith>85°) : {n_high_zenith}")
print(f"  Removed (zero irr.)  : {n_zero_irr}")
print(f"  Wind values capped   : {n_wind}")
print(f"  kt values clamped    : {n_kt_over1 + n_kt_under0}")
print(f"  Final rows           : {final_rows}  "
      f"({100 * final_rows / initial_rows:.1f}% retained)")
print(f"  Final columns        : {df.shape[1]}  (added: clearness_index)")
print("=" * 65)

print("\nFinal dataset — descriptive statistics (key columns):")
key_cols = [
    "shortwave_radiation_backwards_sfc",
    "clearness_index",
    "temperature_2_m_above_gnd",
    "relative_humidity_2_m_above_gnd",
    "total_cloud_cover_sfc",
    "wind_speed_10_m_above_gnd",
    "zenith",
    "angle_of_incidence",
    "generated_power_kw",
]
print(df[key_cols].describe().round(3).to_string())

print("\nFirst 5 rows (irradiance, clearness_index, zenith, power):")
print(df[["shortwave_radiation_backwards_sfc",
          "clearness_index",
          "zenith",
          "generated_power_kw"]].head().to_string())
