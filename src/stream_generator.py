
import pandas as pd
import json
import time
import argparse

from pathlib import Path


# ------------------------------------------
# 1. DEFINE PROJECT PATHS
# ------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "events.csv"


# ------------------------------------------
# 2. STREAM GENERATOR
# ------------------------------------------

def generate_stream(delay=0, limit=None):

    print("\nLOADING RETAILROCKET DATA")
    print("-" * 45)

    # Load only the columns needed for visitor processing
    df = pd.read_csv(
        DATA_PATH,
        usecols=["timestamp", "visitorid"]
    )

    # Remove incomplete records
    df = df.dropna(
        subset=["timestamp", "visitorid"]
    )

    # Ensure timestamp is numeric
    df["timestamp"] = pd.to_numeric(
        df["timestamp"],
        errors="coerce"
    )

    df = df.dropna(subset=["timestamp"])

    # Sort events chronologically
    df = df.sort_values(
        "timestamp",
        kind="mergesort"
    )

    print("Total events loaded:", len(df))
    print("Starting stream...\n")

    emitted = 0

    # Emit events one by one
    for row in df.itertuples(index=False):

        timestamp = int(row.timestamp)
        visitorid = int(row.visitorid)

        event = {
            "timestamp": timestamp,
            "datetime": pd.to_datetime(
                timestamp,
                unit="ms",
                utc=True
            ).isoformat(),
            "visitorid": visitorid
        }

        # Yield one event to the consumer
        yield event

        emitted += 1

        # Optional playback delay
        if delay > 0:
            time.sleep(delay)

        # Stop after requested number of events
        if limit is not None and emitted >= limit:
            break

    print("\nSTREAM GENERATION FINISHED")
    print("Total events emitted:", emitted)



# ------------------------------------------
# 3. RUN GENERATOR
# ------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Retailrocket historical stream generator"
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0,
        help="Delay between events in seconds"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum events to emit. Use 0 for all events."
    )

    args = parser.parse_args()

    limit = args.limit if args.limit > 0 else None

    try:
        for event in generate_stream(
            delay=args.delay,
            limit=limit
        ):
            print(json.dumps(event))

    except KeyboardInterrupt:
        print("\nStream manually stopped by user.")
