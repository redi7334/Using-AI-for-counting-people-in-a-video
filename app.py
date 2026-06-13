"""
app.py
======
The Streamlit web interface for the People-Counting App.

Run it from a terminal, inside the project folder, with:

    streamlit run app.py

Streamlit then opens a page in your browser where you can:
  1. upload a video,
  2. click a button to process it,
  3. see the total number of UNIQUE people, the annotated video, and a set
     of measurements that can be quoted directly in the thesis case study.

This file is ONLY the user interface. All the heavy AI work happens in
video_processor.py, which we simply call from here.
"""

import csv
import io

import streamlit as st

import config                                # our settings + folder-creation logic
from video_processor import process_video    # the processing engine (same folder)


# ---------------------------------------------------------------------------
# 1. ONE-TIME SETUP
# ---------------------------------------------------------------------------
config.create_directories()

st.set_page_config(page_title="People Counter", layout="centered")


# ---------------------------------------------------------------------------
# 2. PAGE HEADER
# ---------------------------------------------------------------------------
st.title("People Counter")
st.write(
    "Upload a video and the app will detect people with **YOLOv8**, follow each "
    "person with **ByteTrack**, and count how many **different** people appear."
)

# A small read-only sidebar so the current settings are visible at a glance.
with st.sidebar:
    st.header("Settings")
    st.write(f"**Model:** {config.MODEL_NAME}")
    st.write(f"**Device:** {config.DEVICE}")
    st.write(f"**Tracker:** {config.TRACKER_CONFIG}")
    st.write(f"**Confidence:** {config.CONFIDENCE_THRESHOLD}")


# ---------------------------------------------------------------------------
# 3. FILE UPLOAD
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    input_path = config.INPUT_DIR / uploaded_file.name
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.subheader("Original video")
    st.video(str(input_path))

    if st.button("Count people", type="primary"):

        progress_bar = st.progress(0.0, text="Starting...")

        def update_progress(fraction: float) -> None:
            percent = int(fraction * 100)
            progress_bar.progress(fraction, text=f"Processing... {percent}%")

        with st.spinner("Analysing the video, please wait..."):
            result = process_video(
                input_path=str(input_path),
                progress_callback=update_progress,
            )

        progress_bar.progress(1.0, text="Done!")

        # ---------------------------------------------------------------
        # 4. RESULTS
        # ---------------------------------------------------------------
        st.success("Processing complete!")

        # The headline number stays prominent: unique people across the clip.
        st.metric(label="Total unique people", value=result["unique_people"])

        # Secondary metrics, laid out exactly like the HOG + SVM app so the
        # two apps can be compared on the same clip directly.
        col1, col2, col3 = st.columns(3)
        col1.metric(
            label="Max per-frame count",
            value=result["max_per_frame"],
        )
        col2.metric(
            label="Average per-frame count",
            value=f"{result['avg_per_frame']:.2f}",
        )
        col3.metric(
            label="Processing speed (fps)",
            value=f"{result['processing_fps']:.2f}",
        )

        col4, col5, col6 = st.columns(3)
        col4.metric(
            label="Frames processed",
            value=result["frames_processed"],
        )
        col5.metric(
            label="Wall-clock time",
            value=f"{result['elapsed_seconds']:.2f} s",
        )
        col6.metric(
            label="Resolution",
            value=f"{result['width']}x{result['height']}",
        )

        st.subheader("Processed video")
        st.caption(
            "Green boxes are the people YOLOv8 detected; the number on each "
            "box is the ByteTrack identifier. Top-left banner shows the "
            "running unique-people count."
        )
        st.video(result["output_path"])

        # Download the processed video.
        with open(result["output_path"], "rb") as f:
            st.download_button(
                label="Download processed video",
                data=f,
                file_name="processed_" + uploaded_file.name,
                mime="video/mp4",
            )

        # Download per-frame counts as CSV (for the thesis evidence).
        csv_buffer = io.StringIO()
        w = csv.writer(csv_buffer)
        w.writerow(["frame_index", "active_tracks"])
        for i, c in enumerate(result["per_frame_counts"]):
            w.writerow([i, c])
        st.download_button(
            label="Download per-frame counts (CSV)",
            data=csv_buffer.getvalue(),
            file_name="processed_" + uploaded_file.name.rsplit(".", 1)[0] + "_counts.csv",
            mime="text/csv",
        )
else:
    st.info("Upload a video file above to get started.")
