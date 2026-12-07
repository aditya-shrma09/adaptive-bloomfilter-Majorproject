
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# ------------------------------------------
# 1. DEFINE PROJECT PATHS
# ------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "scaled" / "test_scaled.csv"

MODEL_PATH = BASE_DIR / "models" / "traffic_classifier_79.pkl"

SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------
# 2. DEFINE FEATURES AND CLASSES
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

CLASS_NAMES = [
    "Decreasing",
    "Stable",
    "Increasing"
]

CLASS_IDS = [0, 1, 2]


# ------------------------------------------
# 3. LOAD MODEL, SCALER AND TEST DATA
# ------------------------------------------

print("\nLOADING MODEL AND TEST DATA")
print("-" * 45)

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

test_df = pd.read_csv(DATA_PATH)

print("Model loaded successfully")
print("Scaler loaded successfully")
print("Test records:", len(test_df))


# ------------------------------------------
# 4. PREPARE TEST DATA
# ------------------------------------------

X_test = test_df[FEATURES]
y_test = test_df[TARGET].astype(int)

# Test data is already scaled by the training pipeline.
# Do NOT fit or transform it again.

X_test = X_test.to_numpy()


# ------------------------------------------
# 5. GENERATE PREDICTIONS
# ------------------------------------------

print("\nRUNNING PREDICTIONS")
print("-" * 45)

probabilities = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(probabilities, axis=1)

print("Predictions completed")


# ------------------------------------------
# 6. ACCURACY
# ------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print("-" * 45)

print(f"Accuracy: {accuracy * 100:.2f}%")


# ------------------------------------------
# 7. CLASSIFICATION REPORT
# ------------------------------------------

print("\nCLASSIFICATION REPORT")
print("-" * 65)

report = classification_report(
    y_test,
    y_pred,
    labels=CLASS_IDS,
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)


# ------------------------------------------
# 8. CONFUSION MATRIX
# ------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_IDS
)

print("\nCONFUSION MATRIX")
print("-" * 45)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print(cm_df)


# Save confusion matrix as image
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Traffic Classification - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ------------------------------------------
# 9. SAVE ACTUAL VS PREDICTED RESULTS
# ------------------------------------------

results_df = pd.DataFrame({
    "actual_class": y_test.map(
        dict(enumerate(CLASS_NAMES))
    ).reset_index(drop=True),

    "predicted_class": pd.Series(y_pred).map(
        dict(enumerate(CLASS_NAMES))
    ),

    "decreasing_probability": probabilities[:, 0],
    "stable_probability": probabilities[:, 1],
    "increasing_probability": probabilities[:, 2]
})

results_df.to_csv(
    OUTPUT_DIR / "prediction_results.csv",
    index=False
)


# ------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------

print("\nEVALUATION COMPLETE")
print("=" * 45)

print(f"Test records: {len(y_test)}")
print(f"Correct predictions: {(y_test.to_numpy() == y_pred).sum()}")
print(f"Incorrect predictions: {(y_test.to_numpy() != y_pred).sum()}")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nSaved files:")
print("- results/confusion_matrix.png")
print("- results/prediction_results.csv")
