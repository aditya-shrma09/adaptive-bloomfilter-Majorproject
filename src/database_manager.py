
import sqlite3
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "traffic.db"


def get_connection():

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    return sqlite3.connect(DATABASE_PATH)


def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS hourly_records (

            completed_hour TEXT PRIMARY KEY,

            unique_visitors INTEGER NOT NULL,

            hour INTEGER,
            day_of_week INTEGER,

            current_count INTEGER,
            previous_hour_count INTEGER,

            avg_last_6_hours REAL,
            avg_last_24_hours REAL,

            predicted_class TEXT,

            probability_decreasing REAL,
            probability_stable REAL,
            probability_increasing REAL
        )
    """)

    connection.commit()
    connection.close()

    print("Database initialized successfully.")


def save_hour_record(hour, count, features=None, prediction=None):

    connection = get_connection()

    cursor = connection.cursor()

    # Default values when the model is not ready to predict
    feature_values = features or {}
    prediction_values = (
        prediction["probabilities"] if prediction else {}
    )

    cursor.execute("""
        INSERT OR REPLACE INTO hourly_records (

            completed_hour,
            unique_visitors,

            hour,
            day_of_week,

            current_count,
            previous_hour_count,

            avg_last_6_hours,
            avg_last_24_hours,

            predicted_class,

            probability_decreasing,
            probability_stable,
            probability_increasing

        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        hour.isoformat(),
        count,

        feature_values.get("hour"),
        feature_values.get("day_of_week"),

        feature_values.get("current_count"),
        feature_values.get("previous_hour_count"),

        feature_values.get("avg_last_6_hours"),
        feature_values.get("avg_last_24_hours"),

        prediction["predicted_class"] if prediction else None,

        prediction_values.get("Decreasing"),
        prediction_values.get("Stable"),
        prediction_values.get("Increasing")

    ))

    connection.commit()
    connection.close()


if __name__ == "__main__":

    initialize_database()
