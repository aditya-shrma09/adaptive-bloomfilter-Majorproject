
import pandas as pd
from pathlib import Path

# Load raw dataset
file_path = Path("data/raw/events.csv")
df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Columns:", list(df.columns))

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== UNIQUE VALUES ==========")
print("Unique visitors:", df["visitorid"].nunique())
print("Unique items:", df["itemid"].nunique())

print("\n========== EVENT DISTRIBUTION ==========")
print(df["event"].value_counts())

print("\n========== TIMESTAMP ANALYSIS ==========")

timestamps = pd.to_numeric(df["timestamp"], errors="coerce")

print("Invalid timestamps:", timestamps.isna().sum())

valid_timestamps = pd.to_datetime(
    timestamps.dropna(),
    unit="ms",
    errors="coerce"
)

print("First event:", valid_timestamps.min())
print("Last event:", valid_timestamps.max())

print("\n========== DUPLICATE ANALYSIS ==========")
print("Exact duplicate rows:", df.duplicated().sum())

print("\n========== CHRONOLOGICAL ORDER ==========")
print(
    "Already sorted:",
    timestamps.is_monotonic_increasing
)

print("\n========== VALIDATION COMPLETE ==========")
