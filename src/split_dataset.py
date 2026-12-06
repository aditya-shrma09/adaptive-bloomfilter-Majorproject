
import pandas as pd
from pathlib import Path

# ------------------------------------------
# 1. LOAD CLASSIFICATION DATASET
# ------------------------------------------

df = pd.read_csv(
    "data/processed/traffic_classification_dataset.csv",
    parse_dates=["datetime"]
)

# Sort chronologically
df = df.sort_values("datetime").reset_index(drop=True)


# ------------------------------------------
# 2. CHRONOLOGICAL SPLIT
# ------------------------------------------

total_rows = len(df)

train_end = int(total_rows * 0.70)
val_end = int(total_rows * 0.85)

train_df = df.iloc[:train_end].copy()

val_df = df.iloc[train_end:val_end].copy()

test_df = df.iloc[val_end:].copy()


# ------------------------------------------
# 3. DISPLAY SPLIT INFORMATION
# ------------------------------------------

datasets = {
    "TRAINING": train_df,
    "VALIDATION": val_df,
    "TESTING": test_df
}

class_names = {
    0: "Decreasing",
    1: "Stable",
    2: "Increasing"
}

print("\nCHRONOLOGICAL DATASET SPLIT")
print("=" * 55)

for name, data in datasets.items():

    print(f"\n{name} DATA")
    print("-" * 45)

    print("Records:", len(data))
    print("Start:", data["datetime"].min())
    print("End:", data["datetime"].max())

    print("\nClass distribution:")

    distribution = (
        data["traffic_class"]
        .value_counts()
        .reindex([0, 1, 2], fill_value=0)
    )

    for class_id, count in distribution.items():

        percentage = count / len(data) * 100

        print(
            f"{class_names[class_id]:15} "
            f"{count:5} ({percentage:.2f}%)"
        )


# ------------------------------------------
# 4. SAVE SPLIT DATASETS
# ------------------------------------------

output_dir = Path("data/splits")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)


# ------------------------------------------
# 5. FINAL SUMMARY
# ------------------------------------------

print("\n" + "=" * 55)
print("DATASET SPLITTING COMPLETE")

print("Total records:", total_rows)
print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))

print("\nFiles saved in:", output_dir)
