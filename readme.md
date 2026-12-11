# Video Anomaly Detection with YOLO and Rule-Based Event Analytics

This Flask application analyzes uploaded video files and accepts webcam frames for lightweight object detection. For uploaded videos, it combines YOLO object detection, centroid-based tracking, and rule-based heuristics to identify events that may deserve review. It can save event clips, a heatmap image, and a PDF summary.

The repository's current implementation is a prototype. It does not currently implement the DeepSORT, LSTM, or Tkinter components mentioned in an earlier project description.

## What it does

### Recorded-video analysis

- Accepts video uploads in MP4, MOV, AVI, MKV, WEBM, or MPEG format.
- Processes the video frame by frame with Ultralytics YOLO using the `yolov8n.pt` model.
- Detects COCO objects and uses person detections for centroid tracking.
- Applies rule-based heuristics for:
  - Crowd formation
  - Loitering
  - Possible fighting
  - Possible collapse
  - Possible accident-like motion
- Generates event clips with a short lead-in and tail, a heatmap image, and a PDF report.
- Returns download URLs and event descriptions to the browser.

### Webcam frame analysis

The browser can capture webcam frames and send them to the Flask server. `/live_detect` returns a short detected-class summary, while `/frame_detect` returns the detected classes and confidence values for a single frame. This is frame-by-frame feedback, not a persistent live-video event-analysis pipeline.

## Technology

- Python and Flask
- Ultralytics YOLO (`yolov8n.pt`)
- OpenCV and NumPy
- A custom `CentroidTracker` in `utils/tracker.py`
- A custom `SuspicionEngine` in `utils/detectors.py`
- MoviePy for event clips
- ReportLab for PDF reports
- NLTK for sentence tokenization
- HTML, CSS, and browser JavaScript

## Project structure

```text
.
├── app.py
├── requirements.txt
├── utils/
│   ├── tracker.py
│   └── detectors.py
├── templates/
│   └── index.html
├── static/
│   ├── main.js
│   └── styles.css
├── uploads/       # uploaded source videos
└── results/       # generated clips, heatmaps, and reports
```

## Requirements

- Python compatible with the installed versions of the packages in `requirements.txt`
- pip
- A webcam and browser permission for webcam-frame features
- Sufficient CPU/GPU resources for YOLO inference
- FFmpeg may be required by MoviePy for video encoding

## Run locally

```bash
git clone https://github.com/KARTHIKEYAN-GHOST/Anomaly_Detection_in_real_time_and_recorded_videos.git
cd Anomaly_Detection_in_real_time_and_recorded_videos

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in a browser. On first run, Ultralytics may download `yolov8n.pt`; the application also requests the NLTK `punkt` tokenizer resource during startup.

The development server is started with debug mode enabled in the current source. Do not expose it directly to the public internet or use Flask's development server for production deployment.

## HTTP endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Render the upload and webcam interface |
| POST | `/analyze_upload` | Analyze an uploaded video and return clip, report, heatmap, and description URLs |
| POST | `/live_detect` | Detect objects in one submitted webcam frame and return a short summary |
| POST | `/frame_detect` | Detect objects in one submitted frame and return class/confidence data |
| GET | `/download/<filename>` | Download a generated result file |

For `/analyze_upload`, send a multipart form field named `video`. The frame endpoints expect a multipart field named `frame`.

## Event logic

`utils/detectors.py` uses configurable thresholds such as a 12-second loitering window, a six-person crowd threshold, proximity and path-variance checks for fighting, a bounding-box aspect-ratio heuristic for collapse, and a sudden speed-drop heuristic for accident-like events. These are heuristics, not validated clinical, security, or forensic determinations.

## Important limitations and safety

- An event label is a candidate signal for human review, not proof that an incident occurred. False positives and missed events are possible.
- The current tracker is a lightweight centroid tracker, not DeepSORT.
- Event thresholds are hard-coded and depend on camera angle, frame rate, resolution, and scene conditions.
- Webcam processing sends individual frames to the server; it does not save a continuous webcam recording.
- Uploaded videos and generated artifacts remain in `uploads/` and `results/`; add retention and access controls before deployment.
- Add upload-size limits, authentication, authorization, safe file-serving rules, and production configuration before handling untrusted users or sensitive footage.
