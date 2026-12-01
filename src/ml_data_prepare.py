
import pandas as pd

# Load original Retailrocket data
df = pd.read_csv("data/raw/events.csv")

# Convert Unix milliseconds to datetime
df["datetime"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True
)

# Sort chronologically
df = df.sort_values("datetime")

# Keep only the FIRST occurrence of each visitor
unique_df = df.drop_duplicates(
    subset=["visitorid"],
    keep="first"
)

# Count newly encountered unique visitors per hour
hourly = (
    unique_df.set_index("datetime")
    .resample("h")
    .size()
    .asfreq("h", fill_value=0)
)

# Prepare ML dataset
ml_df = pd.DataFrame(index=hourly.index)

# Time features for the hour being predicted
next_time = ml_df.index + pd.Timedelta(hours=1)

ml_df["hour"] = next_time.hour
ml_df["day_of_week"] = next_time.dayofweek
ml_df["is_weekend"] = (
    next_time.dayofweek >= 5
).astype(int)

# Historical unique visitor counts
ml_df["current_count"] = hourly
ml_df["previous_hour_count"] = hourly.shift(1)
ml_df["previous_2_hour_count"] = hourly.shift(2)
ml_df["previous_24_hour_count"] = hourly.shift(24)
#ml_df["previous_168_hour_count"] = hourly.shift(168)

ml_df["avg_last_6_hours"] = (
    hourly.rolling(6).mean()
)

ml_df["avg_last_24_hours"] = (
    hourly.rolling(24).mean()
)

# Target: new unique visitors next hour
ml_df["target_next_hour"] = hourly.shift(-1)

# Remove incomplete rows
ml_df = ml_df.dropna()

ml_df.to_csv("unique_hourly_training_dataset.csv")

print(ml_df.head())
print("Training rows:", len(ml_df))
print("Total unique visitors:", unique_df["visitorid"].nunique())