
import pandas as pd
from pathlib import Path

# ------------------------------------------
# 1. LOAD RAW RETAILROCKET DATA
# ------------------------------------------

df = pd.read_csv("data/raw/events.csv")

# Remove records without essential information
df = df.dropna(subset=["timestamp", "visitorid"])

# Convert Unix milliseconds to UTC datetime
df["datetime"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True
)

# Sort chronologically; preserve order for equal timestamps
df = df.sort_values("timestamp", kind="mergesort")


# ------------------------------------------
# 2. GLOBAL VISITOR DEDUPLICATION
# ------------------------------------------

# Keep only the first occurrence of each visitor
unique_df = df.drop_duplicates(
    subset=["visitorid"],
    keep="first"
)


# ------------------------------------------
# 3. HOURLY AGGREGATION
# ------------------------------------------

# Count newly encountered unique visitors per hour
hourly = (
    unique_df
    .set_index("datetime")
    .resample("h")
    .size()
    .asfreq("h", fill_value=0)
)


# ------------------------------------------
# 4. PREPARE ML DATASET
# ------------------------------------------

ml_df = pd.DataFrame(index=hourly.index)

# Time features for the hour being predicted
next_time = ml_df.index + pd.Timedelta(hours=1)

ml_df["hour"] = next_time.hour
ml_df["day_of_week"] = next_time.dayofweek
ml_df["is_weekend"] = (
    next_time.dayofweek >= 5
).astype(int)


# ------------------------------------------
# 5. HISTORICAL INPUT FEATURES
# ------------------------------------------

ml_df["current_count"] = hourly

ml_df["previous_hour_count"] = hourly.shift(1)

ml_df["previous_2_hour_count"] = hourly.shift(2)

ml_df["previous_24_hour_count"] = hourly.shift(24)

# Rolling averages include current and previous hours
ml_df["avg_last_6_hours"] = (
    hourly.rolling(window=6).mean()
)

ml_df["avg_last_24_hours"] = (
    hourly.rolling(window=24).mean()
)


# ------------------------------------------
# 6. NEXT-HOUR TARGET
# ------------------------------------------

ml_df["target_next_hour"] = hourly.shift(-1)


# ------------------------------------------
# 7. THREE-CLASS TARGET GENERATION
# ------------------------------------------

# Initial threshold: 10%
threshold = 0.10

current = ml_df["current_count"]
next_hour = ml_df["target_next_hour"]

# Class 0: Decreasing
# Class 1: Stable
# Class 2: Increasing

ml_df["traffic_class"] = 1  # Default: Stable

ml_df.loc[
    next_hour < current * (1 - threshold),
    "traffic_class"
] = 0

ml_df.loc[
    next_hour > current * (1 + threshold),
    "traffic_class"
] = 2


# ------------------------------------------
# 8. REMOVE INCOMPLETE RECORDS
# ------------------------------------------

ml_df = ml_df.dropna()

ml_df["traffic_class"] = (
    ml_df["traffic_class"].astype(int)
)


# ------------------------------------------
# 9. VALIDATION
# ------------------------------------------

feature_columns = [
    "hour",
    "day_of_week",
    "is_weekend",
    "current_count",
    "previous_hour_count",
    "previous_2_hour_count",
    "previous_24_hour_count",
    "avg_last_6_hours",
    "avg_last_24_hours"
]

assert ml_df[feature_columns].notna().all().all()
assert ml_df["target_next_hour"].notna().all()

# Verify that each target matches the next hour's count
assert (
    ml_df["target_next_hour"].iloc[:-1].reset_index(drop=True)
    == ml_df["current_count"].iloc[1:].reset_index(drop=True)
).all()

assert ml_df["traffic_class"].isin([0, 1, 2]).all()


# ------------------------------------------
# 10. CLASS DISTRIBUTION
# ------------------------------------------

class_names = {
    0: "Decreasing",
    1: "Stable",
    2: "Increasing"
}

distribution = (
    ml_df["traffic_class"]
    .value_counts()
    .reindex([0, 1, 2], fill_value=0)
)

print("\nTHREE-CLASS DISTRIBUTION")
print("-" * 45)

for class_id, count in distribution.items():
    percentage = count / len(ml_df) * 100

    print(
        f"{class_names[class_id]:15} "
        f"{count:5} records ({percentage:.2f}%)"
    )

print("-" * 45)


# ------------------------------------------
# 11. SAVE FINAL DATASET
# ------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "traffic_classification_dataset.csv"

ml_df.to_csv(output_path, index_label="datetime")


# ------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------

print("\nDATASET PREPARATION COMPLETE")

print("Total records:", len(ml_df))
print("Input features:", len(feature_columns))
print("Target column: traffic_class")
print("Original count target: target_next_hour")
print("Unique visitors:", unique_df["visitorid"].nunique())

print("\nSaved to:", output_path)

print("\nDataset preview:")
print(ml_df.head())
