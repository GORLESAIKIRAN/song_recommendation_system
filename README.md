# GSK RAGA SYSTEM

AI song discovery with **celebrity face recognition (27 Telugu stars)**, **facial emotion detection (7 emotions via webcam or photo upload)**, **voice search**, **text search**, and **Telugu / Hindi / English** language filtering with Spotify links and 30-second audio previews.

## Architecture & Models

- **Celebrity Recognition (`POST /predict`)**: OpenCV **YuNet** face detector (`models/face_detection_yunet_2023mar.onnx`) + **SFace** 128-D face embedder (`models/face_recognition_sface_2021dec.onnx`, horizontal-flip TTA) + balanced Softmax/Centroid classifier (`models/celebrity_classifier.npz`, `26.5 KB`).
  - Handles multi-face/collage photos by checking up to 6 detected faces and picking the highest-confidence celebrity match.
  - **5-Fold Stratified Out-of-Sample CV**: **92.49% Top-1 / 97.39% Top-3** on 1,305 clean deduplicated images (vs. 80.99% training-set accuracy for the legacy MobileNetV2 `.h5` model).
  - Exact metrics and per-class scores are stored in `models/celebrity_training_report.json`.
- **Emotion Detection (`POST /detect_emotion`)**: OpenCV **YuNet** face crop + Microsoft **FER+ ONNX** (`emotion-ferplus-8.onnx`, 64×64 grayscale with horizontal-flip TTA and softmax merging `Contempt` into `Neutral`).
  - Supports both live webcam frames and uploaded face photos (`image` or `file` form field).
  - Returns `emotion`, `confidence`, `scores` (all 7 probabilities), and `face_detected`.
- **Song Recommendations (`POST /recommend_songs`, `POST /recommend_song`)**:
  - Uses Spotify Web API when `SPOTIPY_CLIENT_ID` and `SPOTIPY_CLIENT_SECRET` are set.
  - Automatically falls back to **iTunes Search API** (`country=IN` for Telugu/Hindi, `US` for English) + **Deezer API** + curated top-hit fallbacks, with deduplication and in-memory TTL caching.
- **No TensorFlow required at runtime**: Total production footprint fits comfortably inside Render's 512 MB Free Tier RAM with sub-second cold start.

## Run Locally

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional: set Spotify credentials (otherwise iTunes/Deezer fallback works automatically)
$env:SPOTIPY_CLIENT_ID = "your-client-id"
$env:SPOTIPY_CLIENT_SECRET = "your-client-secret"
python app.py
```

Open `http://127.0.0.1:5000`.

## Retrain Celebrity Recognition

Add or update images inside `dataset/<Celebrity_Name>/*.jpg`, then run:

```powershell
python train_celebrity.py
```

This automatically deduplicates exact copies, filters blurry/outlier samples, runs 5-fold stratified CV, updates `models/celebrity_classifier.npz`, `models/celebrity_training_report.json`, and `class_indices.npy`.

## Run Tests

```powershell
python -m unittest discover -p "test_*.py" -v
```

## Deploy on Render

This repository includes `render.yaml` and `.python-version` (`3.12.11`). Render automatically builds with `pip install -r requirements.txt` and starts:

```bash
gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 app:app
```

Health check endpoint: `/health`. Optionally add `SPOTIPY_CLIENT_ID` and `SPOTIPY_CLIENT_SECRET` in Render's Environment Variables dashboard.
