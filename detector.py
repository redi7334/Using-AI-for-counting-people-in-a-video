"""
detector.py
===========
Perception step: find the people in a single video frame AND give each one a
stable tracking ID.

Why both jobs in one file?  In Ultralytics YOLOv8, detection and tracking are
done together in one call: `model.track(...)`. Under the hood it (1) detects
objects with YOLOv8 and (2) hands those detections to the ByteTrack tracker,
which decides "is this the same person I saw in the previous frame?" and gives
each person an ID that stays the same while they remain visible.

So this class is the "eyes" of the app: give it a frame, get back a tidy list
of the people it found, each with an ID and a box.
"""

from ultralytics import YOLO

import config


class PersonDetector:
    """Loads YOLOv8 once, then detects + tracks people frame by frame."""

    def __init__(self) -> None:
        # If we already downloaded the model into models/, use that file.
        # Otherwise pass just the name ("yolov8n.pt") and Ultralytics will
        # download it automatically the first time it runs.
        weights = str(config.MODEL_PATH) if config.MODEL_PATH.exists() else config.MODEL_NAME
        self.model = YOLO(weights)

    def track(self, frame):
        """
        Run detection + tracking on ONE frame.

        'frame' is a normal OpenCV image (a NumPy array in BGR colour order).
        Returns a list of dictionaries, one per detected person, e.g.:
            {"id": 3, "box": (x1, y1, x2, y2), "conf": 0.91}
        If no people are found, it returns an empty list.
        """
        # persist=True tells the tracker to REMEMBER tracks between frames -
        # this is what keeps a person's ID stable from one frame to the next.
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=config.TRACKER_CONFIG,      # "bytetrack.yaml"
            classes=[config.PERSON_CLASS_ID],   # only keep people (class 0)
            conf=config.CONFIDENCE_THRESHOLD,   # ignore low-confidence guesses
            device=config.DEVICE,               # "cpu"
            verbose=False,                       # keep the console quiet
        )

        detections = []

        # results is a list with one entry per image; we sent one frame.
        boxes = results[0].boxes

        # boxes.id is None when the tracker has not assigned any IDs yet
        # (for example, on a frame where no person is detected).
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()     # tracking IDs  -> list of ints
            xyxy = boxes.xyxy.cpu().numpy()          # box corners   -> array of [x1,y1,x2,y2]
            confs = boxes.conf.cpu().numpy()         # confidences   -> array of floats

            for track_id, box, conf in zip(ids, xyxy, confs):
                x1, y1, x2, y2 = box
                detections.append(
                    {
                        "id": int(track_id),
                        "box": (int(x1), int(y1), int(x2), int(y2)),
                        "conf": float(conf),
                    }
                )

        return detections
