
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


def generate_stream(delay=0, limit=None, start=0):

    print("\nLOADING RETAILROCKET DATA")
    print("-" * 45)

    df = pd.read_csv(
        DATA_PATH,
        usecols=["timestamp", "visitorid"]
    )

    df = df.dropna(subset=["timestamp", "visitorid"])
    df["timestamp"] = pd.to_numeric(
        df["timestamp"],
        errors="coerce"
    )
    df = df.dropna(subset=["timestamp"])

    # Preserve chronological ordering
    df = df.sort_values("timestamp", kind="mergesort")

    total_events = len(df)

    print("Total events loaded:", total_events)

    # Validate starting position
    if start < 0 or start >= total_events:
        raise ValueError(
            f"Start must be between 0 and {total_events - 1}"
        )

    # Select events from requested starting position
    df = df.iloc[start:]

    if limit is not None:
        df = df.iloc[:limit]

    print("Starting from event:", start)
    print("Events selected:", len(df))
    print("Starting stream...\n")

    emitted = 0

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

        yield event

        emitted += 1

        if delay > 0:
            time.sleep(delay)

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
        default=20000,
        help="Maximum events to emit. Use 0 for all events."
    )
    parser.add_argument(
    "--start",
    type=int,
    default=0,
    help="Starting event position"
)

    args = parser.parse_args()

    limit = args.limit if args.limit > 0 else None

    try:
        for event in generate_stream(
            delay=args.delay,
            limit=limit,
            start=args.start
        ):
            print(json.dumps(event),flush=True)

    except KeyboardInterrupt:
        print("\nStream manually stopped by user.",flush=True)
