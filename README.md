# 🚗 Driver Vigilance Detection System

Real-time video analysis using **EAR**, **MAR** and **head-pose estimation** to detect drowsiness and attention drops.

---

## 📌 Overview

Driver fatigue and distraction are among the leading causes of road accidents. This system uses a standard webcam and computer-vision algorithms—without any specialised hardware—to continuously monitor a driver's face and issue alerts the moment vigilance drops below a safe threshold.

The pipeline fuses three independent biometric signals into a single **Composite Vigilance Score (CVS)**:

| Signal | Method | Danger indicator |
|--------|--------|-----------------|
| Eye closure | Eye Aspect Ratio (EAR) | EAR < 0.19 for ≥ 1 frame |
| Mouth opening | Mouth Aspect Ratio (MAR) | MAR > 0.05 (yawn) |
| Head orientation | Pitch / Yaw via solvePnP | \|pitch\| > 15° or \|yaw\| > 20° |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| Video capture & rendering | OpenCV |
| Face-landmark inference | MediaPipe Face Mesh |
| Linear algebra / geometry | NumPy |

---

## ✨ Key Features

- **Face landmark detection** — 468-point MediaPipe mesh with iris refinement; continuous per-frame tracking even under partial occlusion
- **Real-time EAR computation** — Eye Aspect Ratio calculated for each eye independently; blink-rate (blinks/min) used as a fatigue proxy
- **Real-time MAR computation** — Mouth Aspect Ratio detects yawns, providing an additional drowsiness signal
- **Head-pose estimation** — 3-D-to-2-D correspondence (solvePnP) yields Euler angles (pitch / yaw / roll); sustained off-axis gaze triggers a distraction alert
- **Composite Vigilance Score** — EAR, MAR and head-pose signals are merged into a unified score with configurable thresholds
- **Visual & audio alerts** — On-screen `WARNING!` overlay (and optional OS audio beep) when the CVS falls below the safe zone

---

## 📂 Project Structure

```
ComputerVision/
├── main.py                            # Entry-point: EAR, gaze, blink-rate, CVS overlay
├── src/
│   ├── detectors/
│   │   ├── head_pose_detector.py      # Head-pose estimation (pitch / yaw / roll) + alert
│   │   └── yawn_detector.py           # MAR-based yawn & eye-closure detector
│   ├── trackers/
│   │   ├── eye_tracker.py             # Calibrated gaze-to-screen mapper
│   │   └── gaze_overlay.py            # Tkinter transparent gaze overlay
│   └── utils/                         # Shared visualization helpers (reserved)
├── models/
│   └── yolov8n.pt                     # Object-detection weights (gitignored)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/driver-vigilance-detection.git
cd driver-vigilance-detection

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** `face-recognition` requires `dlib`, which in turn needs CMake and a C++ compiler.  
> On macOS: `brew install cmake`  
> On Ubuntu: `sudo apt install build-essential cmake`

---

## 🚀 Usage

### Full vigilance monitor (recommended)
```bash
python main.py
```
Launches the complete pipeline: real-time EAR, gaze direction, blink-rate, and status overlay.

### Yawn + eye-closure detector
```bash
python yawn_detector.py
```

### Head-pose (distraction) detector
```bash
python head_position_detector.py
```

Press **ESC** to exit any module.

---

## 📊 How It Works

```
Webcam frame
     │
     ▼
MediaPipe Face Mesh  ──►  468 landmarks + iris points
     │
     ├──► EAR  (left & right eye)  ──► blink detection & rate
     │
     ├──► MAR  (mouth corners)     ──► yawn detection
     │
     └──► solvePnP                 ──► pitch / yaw / roll
                │
                ▼
      Composite Vigilance Score
                │
        ┌───────┴────────┐
      SAFE           ALERT / WARNING
                      (visual + audio)
```

---

## 🔧 Configuration

All thresholds are defined at the top of each module and can be tuned without touching the logic:

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `EAR_THRESHOLD` | `main.py` | `0.19` | Eye closure threshold |
| `BLINK_RPM_THRESHOLD` | `main.py` | `20` | Blinks per minute for fatigue |
| `CONSECUTIVE_FRAMES` | `main.py` | `1` | Frames closed before blink is registered |
| `PITCH_THRESHOLD` | `head_position_detector.py` | `15°` | Max head tilt (down) |
| `YAW_THRESHOLD` | `head_position_detector.py` | `20°` | Max head turn (side) |
| `WARNING_DELAY` | `head_position_detector.py` | `1.5 s` | Grace period before alert |

---

## 📋 Requirements

```
opencv-python>=4.5.0
mediapipe>=0.10.0
numpy>=1.21.0
face-recognition>=1.3.0
dlib>=19.22.0
```

---

## 📄 License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for details.
