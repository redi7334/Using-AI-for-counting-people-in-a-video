"""
tracker.py
==========
The heart of the project: counting UNIQUE people.

The detector already gives every person a tracking ID that stays the same while
they are on screen. So counting distinct people becomes very simple:

    keep a SET of every ID we have ever seen.

A set automatically ignores duplicates, so adding the same ID a thousand times
(once per frame the person is visible) still only stores it once. The number of
unique people is therefore just the size of that set.

This is exactly why detection alone is not enough: detection could tell us
"3 people are visible right now", but only the stable IDs + this set let us say
"23 different people appeared in the whole video", without double-counting.
"""


class UniquePeopleCounter:
    """Remembers every tracking ID it has seen and reports how many are unique."""

    def __init__(self) -> None:
        # A set holds each ID only once, no matter how many times we add it.
        self._seen_ids = set()

    def update(self, detections) -> None:
        """
        Record the people seen in the current frame.

        'detections' is the list of dictionaries produced by PersonDetector.track().
        We simply add each person's ID to our set of seen IDs.
        """
        for person in detections:
            self._seen_ids.add(person["id"])

    @property
    def count(self) -> int:
        """The total number of DIFFERENT people seen so far."""
        return len(self._seen_ids)
