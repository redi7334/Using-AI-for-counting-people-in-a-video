"""
video_processor.py
==================
The orchestrator. This is the function the Streamlit app calls. It opens the
uploaded video, then for EVERY frame it:

    1. detects + tracks people          (detector.py)
    2. updates the unique-people count  (tracker.py)
    3. draws boxes, IDs and the count   (drawing.py)
    4. writes the frame to a new video

When the video ends, it returns the path to the new (annotated) video and the
final number of unique people.
"""

from pathlib import Path

import cv2

import config
from detector import PersonDetector
from tracker import UniquePeopleCounter
from drawing import draw_detections, draw_count


def process_video(input_path, progress_callback=None):
    """
    Process one video and return (output_video_path, unique_people_count).

    'progress_callback' is optional. If given, we call it after each frame with
    a number from 0.0 to 1.0 so the user interface can show a progress bar.
    """
    # Create a fresh detector and counter for each video, so tracking IDs and
    # the unique count always start clean (they don't leak between videos).
    detector = PersonDetector()
    counter = UniquePeopleCounter()

    # Open the input video for reading.
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open the video file: {input_path}")

    # Read the video's properties so the output matches the input.
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0  # a safe default if the file doesn't report its frame rate
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Build the output path inside data/output/, always as an .mp4 file.
    output_path = (config.OUTPUT_DIR / ("processed_" + Path(input_path).name)).with_suffix(".mp4")

    # VideoWriter needs a "fourcc" code that says which codec to use.
    # "mp4v" is widely available and works for saving .mp4 files.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break  # no more frames -> we've reached the end of the video

        # 1. detect + track people in this frame
        detections = detector.track(frame)

        # 2. add their IDs to the unique-people set
        counter.update(detections)

        # 3. draw boxes + IDs, then the running count, on top of the frame
        frame = draw_detections(frame, detections)
        frame = draw_count(frame, counter.count)

        # 4. save the annotated frame into the output video
        writer.write(frame)

        # tell the UI how far along we are (e.g. 0.42 == 42% done)
        frame_index += 1
        if progress_callback and total_frames > 0:
            progress_callback(min(frame_index / total_frames, 1.0))

    # Always release resources when finished.
    capture.release()
    writer.release()

    return str(output_path), counter.count
