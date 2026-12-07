
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ------------------------------------------
# 1. DEFINE PATHS
# ------------------------------------------

DATA_DIR = Path("data/splits")
OUTPUT_DIR = Path("data/scaled")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------
# 2. SELECT SIX FEATURES
# ------------------------------------------

FEATURES = [
    "hour",
    "day_of_week",
    "current_count",
    "previous_hour_count",
    "avg_last_6_hours",
    "avg_last_24_hours"
]

TARGET = "traffic_class"


# ------------------------------------------
# 3. LOAD DATASETS
# ------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")


# ------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# ------------------------------------------

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]


# ------------------------------------------
# 5. FIT SCALER ON TRAINING DATA ONLY
# ------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Use the same fitted scaler for validation and testing
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# ------------------------------------------
# 6. SAVE SCALED DATASETS
# ------------------------------------------

train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=FEATURES
)

val_scaled = pd.DataFrame(
    X_val_scaled,
    columns=FEATURES
)

test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=FEATURES
)

# Keep target labels unchanged
train_scaled[TARGET] = y_train.reset_index(drop=True)
val_scaled[TARGET] = y_val.reset_index(drop=True)
test_scaled[TARGET] = y_test.reset_index(drop=True)

train_scaled.to_csv(OUTPUT_DIR / "train_scaled.csv", index=False)
val_scaled.to_csv(OUTPUT_DIR / "validation_scaled.csv", index=False)
test_scaled.to_csv(OUTPUT_DIR / "test_scaled.csv", index=False)


# ------------------------------------------
# 7. SAVE FITTED SCALER
# ------------------------------------------

joblib.dump(scaler, MODEL_DIR / "scaler.pkl")


# ------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------

print("\nFEATURE SCALING COMPLETE")
print("=" * 45)

print("Features used:", len(FEATURES))
print("Training records:", len(X_train_scaled))
print("Validation records:", len(X_val_scaled))
print("Testing records:", len(X_test_scaled))

print("\nScaled training data preview:")
print(train_scaled.head())

print("\nSaved scaler to:", MODEL_DIR / "scaler.pkl")
print("Saved scaled datasets to:", OUTPUT_DIR)
