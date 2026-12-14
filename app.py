
import streamlit as st
import pandas as pd
import sqlite3
import subprocess
import sys
import time

from pathlib import Path
from streamlit_autorefresh import st_autorefresh


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSOR_PATH = BASE_DIR / "src" / "stream_processor.py"

DATABASE_PATH = BASE_DIR / "database" / "traffic.db"

LOG_PATH = BASE_DIR / "database" / "stream_processor.log"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Retailrocket Stream Dashboard",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 16px;
    border-radius: 10px;
    border: 1px solid rgba(128,128,128,0.15);
}

.status-box {
    padding: 12px;
    border-radius: 8px;
    background-color: rgba(128,128,128,0.08);
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "process" not in st.session_state:
    st.session_state.process = None

if "log_handle" not in st.session_state:
    st.session_state.log_handle = None


# ==========================================
# 5. DATABASE FUNCTIONS
# ==========================================



def get_database_data():

    if not DATABASE_PATH.exists():
        st.error(f"Database does not exist: {DATABASE_PATH}")
        return pd.DataFrame()

    try:

        connection = sqlite3.connect(
            str(DATABASE_PATH),
            timeout=10
        )

        df = pd.read_sql_query(
            """
            SELECT *
            FROM hourly_records
            ORDER BY completed_hour ASC
            """,
            connection
        )

        connection.close()

        return df

    except Exception as error:

        st.error(f"SQLite Error: {error}")
        return pd.DataFrame()



def get_recent_logs():

    if not LOG_PATH.exists():
        return []

    try:

        with open(
            LOG_PATH,
            "r",
            encoding="utf-8",
            errors="replace"
        ) as file:

            lines = file.readlines()

        return lines[-100:]

    except OSError:
        return []



def get_progress(logs):

    progress = {
        "events": 0,
        "unique": 0,
        "duplicates": 0
    }

    for line in logs:

        line = line.strip()

        # Support PROGRESS format
        if line.startswith("PROGRESS|"):

            try:
                parts = line.split("|")

                progress = {
                    "events": int(parts[1]),
                    "unique": int(parts[2]),
                    "duplicates": int(parts[3])
                }

            except (ValueError, IndexError):
                continue

        # Support the actual processor summary format
        elif line.startswith("Total events received:"):

            try:
                progress["events"] = int(
                    line.split(":", 1)[1].strip()
                )
            except ValueError:
                pass

        elif line.startswith("Total unique visitors:"):

            try:
                progress["unique"] = int(
                    line.split(":", 1)[1].strip()
                )
            except ValueError:
                pass

        elif line.startswith("Duplicate events:"):

            try:
                progress["duplicates"] = int(
                    line.split(":", 1)[1].strip()
                )
            except ValueError:
                pass

    return progress



def get_recent_events(logs):

    events = []

    for line in logs:

        if line.startswith("EVENT|"):

            try:

                parts = line.strip().split("|", 2)

                events.append({
                    "Timestamp": parts[1],
                    "Visitor ID": parts[2]
                })

            except IndexError:
                continue

    return pd.DataFrame(events[-15:])


# ==========================================
# 6. PROCESS MANAGEMENT
# ==========================================

def is_running():

    process = st.session_state.process

    return (
        process is not None
        and process.poll() is None
    )



def start_stream(delay, limit, start):

    if is_running():
        return

    # Check whether the processor exists
    if not PROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Stream processor not found: {PROCESSOR_PATH}"
        )

    # Check whether the dataset exists
    data_path = BASE_DIR / "data" / "raw" / "events.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Retailrocket dataset not found: {data_path}"
        )

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Clear previous log
    log_handle = open(
        LOG_PATH,
        "w",
        encoding="utf-8",
        buffering=1
    )

    command = [
        sys.executable,
        "-u",
        str(PROCESSOR_PATH),
        "--delay", str(delay),
        "--limit", str(limit),
        "--start", str(start)
    ]

    try:

        process = subprocess.Popen(
            command,
            cwd=str(BASE_DIR),
            stdout=log_handle,
            stderr=subprocess.STDOUT
        )

        st.session_state.process = process
        st.session_state.log_handle = log_handle

    except Exception:
        log_handle.close()
        raise

def stop_stream():

    process = st.session_state.process

    if process is not None and process.poll() is None:

        process.terminate()

        try:
            process.wait(timeout=5)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    if st.session_state.log_handle is not None:

        st.session_state.log_handle.close()
        st.session_state.log_handle = None


# ==========================================
# 7. HEADER
# ==========================================

st.title("📊 Retailrocket Stream Processing Dashboard")

st.caption(
    "Real-time stream monitoring, hourly analytics "
    "and machine learning traffic prediction"
)

st.divider()


# ==========================================
# 8. SIDEBAR CONTROLS
# ==========================================

st.sidebar.title("Stream Controls")

st.sidebar.subheader("Configuration")

event_limit = st.sidebar.number_input(
    "Number of events",
    min_value=0,
    max_value=2756101,
    value=20000,
    step=1000,
    help="Enter 0 to process all available events."
)

delay = st.sidebar.number_input(
    "Delay between events (seconds)",
    min_value=0.0,
    max_value=1.0,
    value=0.001,
    step=0.001,
    format="%.3f"
)

start_position = st.sidebar.number_input(
    "Starting event position",
    min_value=0,
    max_value=2756100,
    value=0,
    step=1000
)

st.sidebar.divider()

running = is_running()

if not running:

    if st.sidebar.button(
        "▶ Start Stream",
        use_container_width=True,
        type="primary"
    ):

        try:

            start_stream(
                delay,
                int(event_limit),
                int(start_position)
            )

            st.rerun()

        except Exception as error:

            st.sidebar.error(
                f"Could not start stream: {error}"
            )

else:

    st.sidebar.success("Stream is running")

    if st.sidebar.button(
        "⏹ Stop Stream",
        use_container_width=True
    ):

        stop_stream()
        st.rerun()


if st.sidebar.button(
    "🔄 Refresh Dashboard",
    use_container_width=True
):
    st.rerun()


st.sidebar.divider()

st.sidebar.caption(
    "Dataset: Retailrocket Events"
)

st.sidebar.caption(
    "Storage: SQLite"
)


# ==========================================
# 9. AUTOMATIC REFRESH
# ==========================================

if is_running():

    st_autorefresh(
        interval=1000,
        key="dashboard_refresh"
    )


# ==========================================
# 10. LOAD DATA
# ==========================================

df = get_database_data()
st.write("Dashboard location:", BASE_DIR)
st.write("Database location:", DATABASE_PATH)
st.write("Database exists:", DATABASE_PATH.exists())
st.write("Records loaded:", len(df))
if not df.empty:
    st.sidebar.write("Columns:", list(df.columns))
    st.sidebar.write("Latest prediction:", df["predicted_class"].iloc[-1])

logs = get_recent_logs()

progress = get_progress(logs)

running = is_running()


if not running and st.session_state.process is not None:

    exit_code = st.session_state.process.poll()

    if exit_code is not None:

        if st.session_state.log_handle is not None:
            st.session_state.log_handle.close()
            st.session_state.log_handle = None

        if exit_code != 0:
            st.error(
                f"Stream processor exited with error code: {exit_code}"
            )

            st.subheader("Processor Error Logs")

            st.code(
                "".join(get_recent_logs()),
                language="text"
            )



# ==========================================
# 11. PROCESSING STATUS
# ==========================================

st.subheader("Stream Status")

col_status, col_events = st.columns(2)

with col_status:

    if running:

        st.success("🟢 Stream Processing Running")

    elif st.session_state.process is not None:

        st.info("Stream Processing Finished or Stopped")

    else:

        st.warning("Stream Not Started")


with col_events:

    st.metric(
        "Events Processed",
        f"{progress['events']:,}"
    )


# ==========================================
# 12. MAIN STATISTICS
# ==========================================

st.subheader("Processing Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Events",
        f"{progress['events']:,}"
    )

with col2:

    st.metric(
        "Unique Visitors",
        f"{progress['unique']:,}"
    )

with col3:

    st.metric(
        "Duplicate Events",
        f"{progress['duplicates']:,}"
    )

with col4:

    st.metric(
        "Completed Hours",
        f"{len(df):,}"
    )


st.divider()


# ==========================================
# 13. TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Overview",
    "🤖 ML Predictions",
    "📡 Incoming Stream",
    "🗄️ Database Records"
])


# ==========================================
# TAB 1: OVERVIEW
# ==========================================

with tab1:

    st.subheader("Hourly Unique Visitor Activity")

    if not df.empty:

        chart_df = df.copy()

        chart_df["completed_hour"] = pd.to_datetime(
            chart_df["completed_hour"],
            utc=True
        )

        chart_df = chart_df.set_index("completed_hour")

        st.line_chart(
            chart_df["unique_visitors"],
            x_label="Completed Hour (UTC)",
            y_label="Unique Visitors",
            height=350
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Average Hourly Count",
                f"{df['unique_visitors'].mean():,.2f}"
            )

        with col2:

            st.metric(
                "Maximum Hourly Count",
                f"{df['unique_visitors'].max():,}"
            )

    else:

        st.info(
            "Hourly analytics will appear after the first hour is completed."
        )


    st.divider()

    st.subheader("Recent Processing Logs")

    if logs:

        st.code(
            "".join(logs[-25:]),
            language="text"
        )

    else:

        st.info("No processing logs available yet.")


# ==========================================
# TAB 2: ML PREDICTIONS
# ==========================================

with tab2:

    st.subheader("Traffic Classification Results")

    if not df.empty:

        predictions = df.dropna(
            subset=["predicted_class"]
        ).copy()

        if not predictions.empty:

            latest = predictions.iloc[-1]

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Latest Prediction")

                st.subheader(
                    str(latest["predicted_class"])
                )

                st.caption(
                    "Prediction for the hour following "
                    + str(latest["completed_hour"])
                )

            with col2:

                st.markdown("### Prediction Probabilities")

                probability_data = pd.DataFrame({
                    "Class": [
                        "Decreasing",
                        "Stable",
                        "Increasing"
                    ],
                    "Probability": [
                        latest["probability_decreasing"],
                        latest["probability_stable"],
                        latest["probability_increasing"]
                    ]
                })

                probability_data["Probability"] = (
                    probability_data["Probability"] * 100
                )

                st.bar_chart(
                    probability_data.set_index("Class"),
                    y="Probability"
                )

            st.divider()

            st.subheader("Prediction History")

            prediction_history = predictions[[
                "completed_hour",
                "predicted_class",
                "probability_decreasing",
                "probability_stable",
                "probability_increasing"
            ]].copy()

            prediction_history["Prediction For"] = (
                pd.to_datetime(
                    prediction_history["completed_hour"],
                    utc=True
                ) + pd.Timedelta(hours=1)
            )

            st.dataframe(
                prediction_history.drop(
                    columns=["completed_hour"]
                ),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "The model needs sufficient hourly history "
                "before generating predictions."
            )

    else:

        st.info("No prediction records available yet.")


# ==========================================
# TAB 3: INCOMING STREAM
# ==========================================

with tab3:

    st.subheader("Incoming Visitor Events")

    st.caption(
        "Showing every 100th event as a monitoring sample. "
        "All events are processed by the stream processor."
    )

    recent_events = get_recent_events(logs)

    if not recent_events.empty:

        st.dataframe(
            recent_events,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Incoming event samples will appear when processing starts."
        )

    st.divider()

    st.subheader("Stream Configuration")

    config1, config2, config3 = st.columns(3)

    config1.metric(
        "Starting Position",
        f"{int(start_position):,}"
    )

    config2.metric(
        "Event Limit",
        "All" if event_limit == 0 else f"{int(event_limit):,}"
    )

    config3.metric(
        "Delay",
        f"{delay:.3f} sec"
    )


# ==========================================
# TAB 4: DATABASE RECORDS
# ==========================================

with tab4:

    st.subheader("Hourly Database Records")

    if not df.empty:

        st.caption(
            f"Total records stored: {len(df):,}"
        )

        st.dataframe(
            df.sort_values(
                "completed_hour",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Database Records as CSV",
            data=csv,
            file_name="hourly_traffic_records.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No hourly records found in the database yet."
        )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Retailrocket Stream Processing and Traffic Prediction | "
    "B.Tech Major Project"
)
