"""
video_processor.py
==================
The orchestrator. This is the function the Streamlit app calls. It opens the
uploaded video, then for EVERY frame it:

    1. detects + tracks people          (detector.py)
    2. updates the unique-people count  (tracker.py)
    3. draws boxes, IDs and the count   (drawing.py)
    4. writes the frame to a new video

When the video ends, it returns a result dictionary with the output video
path, the final unique-people count and a set of measurements that the
case-study chapter of the thesis can use directly:

    - frames_processed    total number of frames the loop ran on
    - max_per_frame       largest number of active tracks in any single frame
    - avg_per_frame       average number of active tracks per frame
    - elapsed_seconds     wall-clock processing time
    - processing_fps      frames_processed / elapsed_seconds
    - per_frame_counts    list of active-track counts, one per frame
    - source_fps          frame rate reported by the input video
    - width, height       resolution of the input video
"""

from pathlib import Path
import time

import cv2

import config
from detector import PersonDetector
from tracker import UniquePeopleCounter
from drawing import draw_detections, draw_count


def process_video(input_path, progress_callback=None):
    """Process one video and return a result dictionary (see module docstring)."""
    # Create a fresh detector and counter for each video so tracking IDs and
    # the unique count always start clean.
    detector = PersonDetector()
    counter = UniquePeopleCounter()

    # Open the input video for reading.
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open the video file: {input_path}")

    # Read the video's properties so the output matches the input.
    src_fps = capture.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 25.0  # safe default if the file does not report its frame rate
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Build the output path inside data/output/, always as an .mp4 file.
    output_path = (config.OUTPUT_DIR / ("processed_" + Path(input_path).name)).with_suffix(".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (width, height))

    per_frame_counts: list[int] = []
    running_max = 0
    frame_index = 0

    # Wall-clock timer: starts just before the processing loop, ends just after.
    t_start = time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break  # end of video

        # 1. detect + track people in this frame
        detections = detector.track(frame)

        # number of people the tracker sees right now
        n = len(detections)
        per_frame_counts.append(n)
        if n > running_max:
            running_max = n

        # 2. add their IDs to the unique-people set
        counter.update(detections)

        # 3. draw boxes + IDs, then the running count
        frame = draw_detections(frame, detections)
        frame = draw_count(frame, counter.count)

        # 4. save the annotated frame
        writer.write(frame)

        # update the UI progress bar
        frame_index += 1
        if progress_callback and total_frames > 0:
            progress_callback(min(frame_index / total_frames, 1.0))

    # Stop the timer once the loop is done.
    t_elapsed = time.perf_counter() - t_start

    capture.release()
    writer.release()

    n_processed = len(per_frame_counts)
    avg_count = sum(per_frame_counts) / n_processed if n_processed else 0.0
    proc_fps = n_processed / t_elapsed if t_elapsed > 0 else 0.0

    return {
        "output_path": str(output_path),
        "unique_people": counter.count,
        "frames_processed": n_processed,
        "max_per_frame": running_max,
        "avg_per_frame": avg_count,
        "elapsed_seconds": t_elapsed,
        "processing_fps": proc_fps,
        "per_frame_counts": per_frame_counts,
        "source_fps": src_fps,
        "width": width,
        "height": height,
    }
