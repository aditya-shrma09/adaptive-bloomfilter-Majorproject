
# from stream_generator import generate_stream
# from feature_builder import build_features
# from predict import predict_traffic
# from database_manager import initialize_database, save_hour_record

# import pandas as pd


# def process_stream(delay=0, limit=20000,start=0):

#     # Initialize SQLite database and table
#     initialize_database()

#     # Remember visitors across the entire dataset
#     seen_visitors = set()

#     # Store consecutive hourly unique visitor counts
#     hourly_history = []

#     # Overall statistics
#     total_events = 0
#     total_unique_visitors = 0

#     # Current hour
#     current_hour = None
#     current_hour_count = 0

#     print("\nSTREAM PROCESSOR STARTED")
#     print("-" * 50)

#     # Called whenever an hour is completed
#     def complete_hour(hour, count):

#         # Add completed hourly count to history
#         hourly_history.append(count)

#         print(
#             f"\nHour: {hour} | "
#             f"Unique visitors: {count}"
#         )

#         # Generate ML features
#         features = build_features(hour, hourly_history)

#         # Default: no prediction until enough history is available
#         result = None

#         if features is not None:

#             print("\nGENERATED FEATURES")
#             print("-" * 40)

#             for name, value in features.items():
#                 print(f"{name}: {value}")

#             print("-" * 40)

#             # Predict traffic for the next hour
#             result = predict_traffic(features)

#             next_hour = hour + pd.Timedelta(hours=1)

#             print("\nTRAFFIC PREDICTION")
#             print("-" * 40)

#             print("Prediction for:", next_hour)
#             print("Predicted traffic:", result["predicted_class"])

#             print("\nPrediction probabilities:")

#             for class_name, probability in result["probabilities"].items():

#                 print(
#                     f"{class_name}: "
#                     f"{probability * 100:.2f}%"
#                 )

#             print("-" * 40)

#         # Save completed hour, features and prediction
#         save_hour_record(
#             hour,
#             count,
#             features,
#             result
#         )

#         print("Database: Hourly record saved.")

#     try:

#         # Consume events from stream generator
#         for event in generate_stream(delay=delay, limit=limit):

#             total_events += 1

#             visitor_id = event["visitorid"]
#             timestamp = event["timestamp"]

#             # Convert Unix timestamp into UTC datetime
#             event_time = pd.to_datetime(
#                 timestamp,
#                 unit="ms",
#                 utc=True
#             )

#             event_hour = event_time.floor("h")

#             # Initialize the first hour
#             if current_hour is None:

#                 current_hour = event_hour

#             # Detect transition to a new hour
#             elif event_hour > current_hour:

#                 # Complete the previous hour
#                 complete_hour(
#                     current_hour,
#                     current_hour_count
#                 )

#                 # Fill missing hours with zero
#                 next_hour = current_hour + pd.Timedelta(hours=1)

#                 while next_hour < event_hour:

#                     complete_hour(next_hour, 0)

#                     next_hour += pd.Timedelta(hours=1)

#                 # Start counting the new hour
#                 current_hour = event_hour
#                 current_hour_count = 0

#             # Count only globally new visitors
#             if visitor_id not in seen_visitors:

#                 seen_visitors.add(visitor_id)

#                 total_unique_visitors += 1
#                 current_hour_count += 1

#     except KeyboardInterrupt:

#         print("\nStream manually stopped.")

#     # Do not save or predict the final hour:
#     # it may be incomplete because the stream has ended.

#     print("\nPROCESSING SUMMARY")
#     print("-" * 50)

#     print("Total events received:", total_events)
#     print("Total unique visitors:", total_unique_visitors)
#     print("Duplicate events:", total_events - total_unique_visitors)
#     print("Completed hours stored:", len(hourly_history))

#     print("-" * 50)


# if __name__ == "__main__":

#     process_stream(
#         delay=0.001,
#         limit=20000,
#         start=0
#     )
import argparse
import pandas as pd

from stream_generator import generate_stream
from feature_builder import build_features
from predict import predict_traffic
from database_manager import initialize_database, save_hour_record


def process_stream(delay=0, limit=20000, start=0):

    initialize_database()

    seen_visitors = set()
    hourly_history = []

    total_events = 0
    total_unique_visitors = 0

    current_hour = None
    current_hour_count = 0

    print("\nSTREAM PROCESSOR STARTED", flush=True)
    print("-" * 50, flush=True)

    def complete_hour(hour, count):

        hourly_history.append(count)

        print(
            f"\nHour: {hour} | Unique visitors: {count}",
            flush=True
        )

        features = build_features(hour, hourly_history)

        result = None

        if features is not None:

            print("\nGENERATED FEATURES", flush=True)

            for name, value in features.items():
                print(f"{name}: {value}", flush=True)

            result = predict_traffic(features)

            next_hour = hour + pd.Timedelta(hours=1)

            print("\nTRAFFIC PREDICTION", flush=True)
            print("Prediction for:", next_hour, flush=True)
            print(
                "Predicted traffic:",
                result["predicted_class"],
                flush=True
            )

            print("\nPrediction probabilities:", flush=True)

            for name, probability in result["probabilities"].items():
                print(
                    f"{name}: {probability * 100:.2f}%",
                    flush=True
                )

        save_hour_record(
            hour,
            count,
            features,
            result
        )

        print("Database: Hourly record saved.", flush=True)

    try:

        for event in generate_stream(
            delay=delay,
            limit=limit,
            start=start
        ):

            total_events += 1

            visitor_id = event["visitorid"]
            timestamp = event["timestamp"]

            event_time = pd.to_datetime(
                timestamp,
                unit="ms",
                utc=True
            )

            event_hour = event_time.floor("h")

            if current_hour is None:
                current_hour = event_hour

            elif event_hour > current_hour:

                complete_hour(
                    current_hour,
                    current_hour_count
                )

                next_hour = current_hour + pd.Timedelta(hours=1)

                while next_hour < event_hour:

                    complete_hour(next_hour, 0)

                    next_hour += pd.Timedelta(hours=1)

                current_hour = event_hour
                current_hour_count = 0

            if visitor_id not in seen_visitors:

                seen_visitors.add(visitor_id)

                total_unique_visitors += 1
                current_hour_count += 1

            # Report progress every 100 events
            if total_events % 100 == 0:

                print(
                    f"EVENT|{event_time.isoformat()}|{visitor_id}",
                    flush=True
                )

                print(
                    f"PROGRESS|{total_events}|"
                    f"{total_unique_visitors}|"
                    f"{total_events - total_unique_visitors}",
                    flush=True
                )

    except KeyboardInterrupt:

        print("\nStream manually stopped.", flush=True)

    print("\nSTREAM GENERATION FINISHED", flush=True)

    print("\nPROCESSING SUMMARY", flush=True)
    print("-" * 50, flush=True)

    print("Total events received:", total_events, flush=True)
    print("Total unique visitors:", total_unique_visitors, flush=True)

    print(
        "Duplicate events:",
        total_events - total_unique_visitors,
        flush=True
    )

    print("Completed hours stored:", len(hourly_history), flush=True)

    print("-" * 50, flush=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--delay", type=float, default=0.001)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--start", type=int, default=0)

    args = parser.parse_args()

    limit = args.limit if args.limit > 0 else None

    process_stream(
        delay=args.delay,
        limit=limit,
        start=args.start
    )
