
import pandas as pd
import numpy as np

# Load the prepared ML training dataset
df = pd.read_csv(r"data\processed\unique_hourly_training_dataset.csv")

# Calculate percentage change safely
df["percentage_change"] = np.where(
    df["current_count"] > 0,
    (
        (df["target_next_hour"] - df["current_count"])
        / df["current_count"]
    ) * 100,
    np.nan
)

# Assign traffic classes using a 10% threshold
df["traffic_class"] = np.select(
    [
        df["percentage_change"] < -10,
        df["percentage_change"].between(-10, 10),
        df["percentage_change"] > 10
    ],
    [
        0,  # Decreasing
        1,  # Stable
        2   # Increasing
    ],
    default=-1
)

# Class names
class_names = {
    0: "Decreasing",
    1: "Stable",
    2: "Increasing",
    -1: "Undefined (zero current count)"
}

# Count records in each class
distribution = df["traffic_class"].value_counts().reindex(
    [0, 1, 2, -1], fill_value=0
)

# Display results
print("\nTRAFFIC CLASS DISTRIBUTION")
print("-" * 45)

for class_id, count in distribution.items():
    percentage = (count / len(df)) * 100

    print(
        f"{class_names[class_id]:30} "
        f"{count:5} records ({percentage:.2f}%)"
    )

print("-" * 45)
print(f"Total records: {len(df)}")

# Save the dataset with its new classification column
df.to_csv("data/ml_training_classified.csv", index=False)

print("\nClassified dataset saved to data/ml_training_classified.csv")
