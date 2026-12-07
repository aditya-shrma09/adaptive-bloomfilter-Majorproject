
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import joblib
import pandas as pd
from pathlib import Path
import numpy as np

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model and scaler
model = joblib.load(BASE_DIR / "models" / "traffic_classifier_79.pkl")
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")

# Exact features used during training
FEATURES = [
    "hour",
    "day_of_week",
    "current_count",
    "previous_hour_count",
    "avg_last_6_hours",
    "avg_last_24_hours"
]

# IMPORTANT:
# Update this order if your training script used a different encoding.
CLASS_NAMES = ["Decreasing", "Stable", "Increasing"]


def predict_traffic(input_features):

    # Validate input
    missing_features = [
        feature for feature in FEATURES
        if feature not in input_features
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    # Convert input into DataFrame
    data = pd.DataFrame(
        [[input_features[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    # Scale features using the saved scaler
    scaled_data = scaler.transform(data)

    # Get neural network predictions
    probabilities = model.predict(
        scaled_data,
        verbose=0
    )[0]

    # Find class with highest probability
    predicted_index = int(np.argmax(probabilities))

    predicted_class = CLASS_NAMES[predicted_index]

    # Organize probabilities
    probability_results = {
        class_name: round(float(probability), 4)
        for class_name, probability in zip(
            CLASS_NAMES, probabilities
        )
    }

    return {
        "predicted_class": predicted_class,
        "probabilities": probability_results
    }


# Test prediction
# if __name__ == "__main__":

#     sample_input = {
#         "hour": 14,
#         "day_of_week": 2,
#         "current_count": 650,
#         "previous_hour_count": 620,
#         "avg_last_6_hours": 615.5,
#         "avg_last_24_hours": 600.2
#     }

#     result = predict_traffic(sample_input)

#     print("\nTraffic Prediction")
#     print("------------------")

#     print("Predicted Class:", result["predicted_class"])

#     print("\nPrediction Probabilities:")

#     for class_name, probability in result["probabilities"].items():
#         print(f"{class_name}: {probability * 100:.2f}%")
