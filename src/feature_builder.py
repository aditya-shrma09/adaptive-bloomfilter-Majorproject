
import pandas as pd


def build_features(completed_hour, hourly_history):
    """
    Build the six ML features using completed hourly counts.

    completed_hour:
        Timestamp of the latest completed hour.

    hourly_history:
        List of consecutive hourly unique visitor counts,
        including the latest completed hour.
    """

    # We need 24 hours of history
    if len(hourly_history) < 24:
        return None

    # The model predicts the NEXT hour
    next_hour = completed_hour + pd.Timedelta(hours=1)

    # Calculate features
    features = {
        "hour": next_hour.hour,

        "day_of_week": next_hour.dayofweek,

        "current_count": hourly_history[-1],

        "previous_hour_count": hourly_history[-2],

        "avg_last_6_hours": sum(
            hourly_history[-6:]
        ) / 6,

        "avg_last_24_hours": sum(
            hourly_history[-24:]
        ) / 24
    }

    return features
# if __name__ == "__main__":

#     history = [
#         100, 120, 150, 130, 140, 160,
#         170, 180, 190, 200, 210, 220,
#         230, 240, 250, 260, 270, 280,
#         290, 300, 310, 320, 330, 340
#     ]

#     completed_hour = pd.Timestamp(
#         "2015-05-03 10:00:00",
#         tz="UTC"
#     )

#     result = build_features(
#         completed_hour,
#         history
#     )

#     print("\nGENERATED FEATURES")
#     print("-" * 40)

#     for feature, value in result.items():
#         print(f"{feature}: {value}")