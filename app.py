"""
app.py
======
The Streamlit web interface for the People-Counting App.

Run it from a terminal, inside the project folder, with:

    streamlit run app.py

Streamlit then opens a page in your browser where you can:
  1. upload a video,
  2. click a button to process it,
  3. see the total number of UNIQUE people, plus the annotated video.

This file is ONLY the user interface. All the heavy AI work happens in
video_processor.py, which we simply call from here. Keeping the interface
and the processing logic in separate files keeps the project clean and easy
to explain in your thesis.
"""

import streamlit as st

import config                                # our settings + folder-creation logic
from video_processor import process_video    # the processing engine (same folder)


# ---------------------------------------------------------------------------
# 1. ONE-TIME SETUP
# ---------------------------------------------------------------------------
# Make sure the data/ and models/ folders exist before we try to use them.
config.create_directories()

# Basic page configuration (title shown on the browser tab + page layout).
st.set_page_config(page_title="People Counter", layout="centered")


# ---------------------------------------------------------------------------
# 2. PAGE HEADER
# ---------------------------------------------------------------------------
st.title("People Counter")
st.write(
    "Upload a video and the app will detect people with **YOLOv8**, follow each "
    "person with **ByteTrack**, and count how many **different** people appear."
)

# A small read-only sidebar so you (and your thesis examiner) can see the
# current settings at a glance. The values come straight from config.py.
with st.sidebar:
    st.header("Settings")
    st.write(f"**Model:** {config.MODEL_NAME}")
    st.write(f"**Device:** {config.DEVICE}")
    st.write(f"**Tracker:** {config.TRACKER_CONFIG}")
    st.write(f"**Confidence:** {config.CONFIDENCE_THRESHOLD}")


# ---------------------------------------------------------------------------
# 3. FILE UPLOAD
# ---------------------------------------------------------------------------
# st.file_uploader returns None until the user actually picks a file.
uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    # Save the uploaded video into data/input/ so OpenCV can read it from disk.
    input_path = config.INPUT_DIR / uploaded_file.name
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Show the original video so the user can confirm the correct file was chosen.
    st.subheader("Original video")
    st.video(str(input_path))

    # 4. PROCESS BUTTON ------------------------------------------------------
    if st.button("Count people", type="primary"):

        # A progress bar that the engine will update as it works through frames.
        progress_bar = st.progress(0.0, text="Starting...")

        def update_progress(fraction: float) -> None:
            """Called by the engine after each frame. 'fraction' goes 0.0 -> 1.0."""
            percent = int(fraction * 100)
            progress_bar.progress(fraction, text=f"Processing... {percent}%")

        # Run the actual detection + tracking + counting. On CPU this can take a
        # while, so we also show a spinner for friendly feedback.
        with st.spinner("Analysing the video, please wait..."):
            output_path, unique_people = process_video(
                input_path=str(input_path),
                progress_callback=update_progress,
            )

        progress_bar.progress(1.0, text="Done!")

        # 5. SHOW RESULTS ----------------------------------------------------
        st.success("Processing complete!")
        st.metric(label="Total unique people", value=unique_people)

        st.subheader("Processed video")
        # Show the annotated video (boxes + IDs drawn on it). Note: depending on
        # the codec, in-browser playback may not work for every file - the
        # download button below always works.
        st.video(output_path)

        # A download button so the user can always save the processed file.
        with open(output_path, "rb") as f:
            st.download_button(
                label="Download processed video",
                data=f,
                file_name="processed_" + uploaded_file.name,
                mime="video/mp4",
            )
else:
    st.info("Upload a video file above to get started.")
