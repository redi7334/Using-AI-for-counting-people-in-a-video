# People Counter

Count the number of **unique** people in a video using AI.

The app detects people with **YOLOv8**, follows each person across frames with the
**ByteTrack** tracker so everyone gets a stable ID, and counts how many *different*
people appear in total (the same person is never counted twice). It draws bounding
boxes, IDs and a live count onto the video and saves the annotated result. The
interface is a small **Streamlit** web page.

This project was built as a Business Informatics bachelor thesis.

## How it works

For every frame of the uploaded video the app does four things: it reads the frame
with OpenCV, detects people and assigns tracking IDs with YOLOv8 + ByteTrack, adds
each ID to a set of "seen" IDs (the size of that set is the unique count), and draws
the boxes, IDs and count before writing the frame to a new video. Detection answers
*"where are the people in this frame?"*, tracking answers *"is this the same person
as before?"*, and the set of IDs answers *"how many different people in total?"*.

## Project structure

This is a flat layout: every file lives in one folder.

```
people-counter/
├── app.py               # Streamlit interface (run this)
├── config.py            # all settings + folder-creation logic
├── detector.py          # YOLOv8 detection + ByteTrack ID assignment
├── tracker.py           # unique-people counting (a set of seen IDs)
├── drawing.py           # draws boxes, IDs and the count with OpenCV
├── video_processor.py   # orchestrates the frame-by-frame loop
├── requirements.txt     # Python libraries
├── packages.txt         # system libraries needed when deploying to the cloud
└── .gitignore           # files Git should ignore
```

The `data/` (input/output videos) and `models/` (downloaded weights) folders are
created automatically the first time you run the app.

> Prefer a `src/` sub-package? Create a `src/` folder, add an empty `__init__.py`,
> move `detector.py`, `tracker.py`, `drawing.py` and `video_processor.py` into it,
> and change the imports to `from src.video_processor import process_video`, etc.

## Run it locally

You need Python 3.9 or newer installed.

```bash
# 1. (recommended) create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. install the libraries
pip install -r requirements.txt

# 3. start the app
streamlit run app.py
```

Streamlit opens a page in your browser (usually http://localhost:8501). Upload a
video, click **Count people**, and wait for it to process. The first run downloads
the YOLOv8 model (~6 MB), so it may take a little longer.

## Deploy online (Streamlit Community Cloud)

1. Push this project to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository, set the branch to `main` and the
   main file to `app.py`, then click **Deploy**.

The `packages.txt` file is important for the cloud: it installs the Linux system
libraries that OpenCV needs (`libgl1`, `libglib2.0-0`) and `ffmpeg` for video
codecs. Without it, the deployed app fails with a `libGL.so.1` error.

**Free-tier limits:** hosting is CPU-only with limited memory (around 1 GB). YOLOv8
on CPU is not fast, so test with **short, small videos** (a few seconds, low
resolution). Large videos may run out of memory or time out.

## Technologies

Python, [Streamlit](https://streamlit.io) (web interface),
[Ultralytics YOLOv8](https://docs.ultralytics.com) (detection + built-in ByteTrack
tracking), [OpenCV](https://opencv.org) (reading/writing video), and NumPy.
