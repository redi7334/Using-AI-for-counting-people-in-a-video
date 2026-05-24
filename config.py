"""
config.py
=========
Central settings file for the People-Counting App.

Everything you might want to tweak lives here in ONE place:
- where files are stored (input videos, output videos, the model file),
- which AI model and tracker to use,
- whether to run on CPU or GPU,
- how confident the detector must be before it reports a "person".

Keeping all settings in a single file is a clean, common pattern: you never
have to dig through the rest of the code to change a value.
"""

from pathlib import Path  # pathlib is the modern, cross-platform way to handle paths


# ---------------------------------------------------------------------------
# 1. PROJECT FOLDERS (paths)
# ---------------------------------------------------------------------------
# BASE_DIR is the folder this config.py file lives in (the project root).
# Using __file__ makes the paths work no matter where the project is copied to.
BASE_DIR = Path(__file__).resolve().parent

# Sub-folders used by the app:
DATA_DIR   = BASE_DIR / "data"      # all video data lives under here
INPUT_DIR  = DATA_DIR / "input"     # uploaded videos are saved here
OUTPUT_DIR = DATA_DIR / "output"    # processed videos are written here
MODELS_DIR = BASE_DIR / "models"    # the AI model file is stored here


# ---------------------------------------------------------------------------
# 2. AI MODEL SETTINGS
# ---------------------------------------------------------------------------
# "yolov8n" = the NANO model: the smallest and fastest YOLOv8 model.
# It runs comfortably on a normal laptop CPU, which is perfect for this project.
MODEL_NAME = "yolov8n.pt"

# Full path where the model file is kept. If it is not there on the first run,
# Ultralytics downloads it automatically to this location.
MODEL_PATH = MODELS_DIR / MODEL_NAME

# Run on the processor (CPU). Change to "0" (a GPU id) or "cuda" if you have an
# NVIDIA GPU and want it faster. "cpu" is the safe, universal default.
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# 3. DETECTION + TRACKING SETTINGS
# ---------------------------------------------------------------------------
# YOLOv8 was trained on the COCO dataset, where the "person" class has id 0.
# We only care about people, so we will tell the model to ignore everything else.
PERSON_CLASS_ID = 0

# Minimum confidence (0.0 - 1.0) for a detection to count as a real person.
# Higher = fewer false alarms but may miss people; 0.5 is a balanced starting point.
CONFIDENCE_THRESHOLD = 0.5

# Which tracking algorithm to use. "bytetrack.yaml" ships with Ultralytics.
# Swap to "botsort.yaml" later if you want to compare trackers in your thesis.
TRACKER_CONFIG = "bytetrack.yaml"


# ---------------------------------------------------------------------------
# 4. FOLDER CREATION LOGIC
# ---------------------------------------------------------------------------
def create_directories() -> None:
    """
    Make sure every folder the app needs actually exists.

    We call this once when the app starts. 'parents=True' creates any missing
    parent folders too, and 'exist_ok=True' makes it safe to call repeatedly
    (it will NOT raise an error if the folder is already there).
    """
    for folder in (INPUT_DIR, OUTPUT_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
