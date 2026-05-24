"""
drawing.py
==========
Everything visual. These helpers take a frame and draw on top of it:
  - a green box around each detected person,
  - that person's tracking ID,
  - a banner in the corner with the running unique-people count.

Keeping all drawing here means the counting logic stays clean and readable.

Note on colours: OpenCV uses BGR order (Blue, Green, Red), NOT the usual RGB.
So (0, 255, 0) is pure green and (255, 255, 255) is white.
"""

import cv2

GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame, detections):
    """Draw a box and an ID label for every detected person."""
    for person in detections:
        x1, y1, x2, y2 = person["box"]
        track_id = person["id"]

        # The bounding box around the person.
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

        # A small filled label above the box so the ID is easy to read.
        label = f"ID {track_id}"
        (text_w, text_h), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 8), (x1 + text_w + 6, y1), GREEN, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), FONT, 0.6, BLACK, 2)

    return frame


def draw_count(frame, count):
    """Draw the running 'Unique people: N' banner in the top-left corner."""
    text = f"Unique people: {count}"
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, 0.9, 2)

    # A solid black rectangle behind the text keeps it readable on any video.
    cv2.rectangle(frame, (10, 10), (20 + text_w, 30 + text_h), BLACK, -1)
    cv2.putText(frame, text, (15, 22 + text_h), FONT, 0.9, WHITE, 2)

    return frame
