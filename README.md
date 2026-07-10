# Real-Time Sign Language Detector

Detects hand-gesture signs from a live webcam feed and builds them into a
spoken sentence — no image classification needed, just 21 hand keypoints per
frame and a lightweight neural network.

## Why landmarks instead of raw images / YOLO?

A CNN trained on raw webcam frames has to relearn "where is the hand" *and*
"what shape is it" every time — sensitive to lighting, background clutter,
and skin tone, and needs thousands of images per class to generalize.

MediaPipe Hands already solves hand *detection* robustly (trained on a huge,
diverse dataset). We reuse that for free and only need to learn the much
simpler mapping: **21 (x, y, z) keypoints → gesture class.** That means:

- Tiny training set (100-300 samples per gesture is enough)
- Runs in real-time on a CPU, no GPU required
- Naturally invariant to background, lighting, and skin tone — MediaPipe's
  detector already handles that

(YOLO is the right tool when you need to *locate* objects in cluttered scenes
with multiple items — here MediaPipe already gives us a clean, localized hand,
so adding YOLO on top would be redundant complexity for this problem.)

## Pipeline

```
Webcam frame
     │
     ▼
MediaPipe Hands ──► 21 (x, y, z) landmarks
     │
     ▼
Normalize (translate to wrist, scale-invariant) ──► 63-dim feature vector
     │
     ▼
MLPClassifier (128 → 64 → softmax) ──► predicted gesture + confidence
     │
     ▼
Stability voting over last 15 frames ──► filters out flicker/noise
     │
     ▼
Hold-to-commit ──► appends word to sentence, cooldown prevents duplicates
     │
     ▼
Optional text-to-speech ──► speaks the sentence
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Collect training data

```bash
python src/collect_data.py
```
- Enter a gesture label (e.g. `hello`), then press **SPACE** repeatedly while
  holding the pose (vary hand angle/distance slightly each time).
- Aim for 150-300 samples per gesture. Press `n` to move to the next label,
  `q` when done. A good starter vocabulary: `hello`, `thanks`, `yes`, `no`,
  `please`, `sorry`, `iloveyou`.

## 2. Train the classifier

```bash
python src/train_model.py
```
Trains an MLP on your collected landmarks, prints accuracy + a per-class
report, and saves the model to `models/`.

## 3. Run real-time detection

```bash
python src/realtime_detect.py
```
- Hold a gesture steadily — once it's stable and confident, it gets added to
  the on-screen sentence.
- `c` = clear sentence, `s` = speak it aloud (requires a working TTS/audio
  setup), `q` = quit.

## Project structure

```
sign-language-detector/
├── requirements.txt
├── README.md
├── data/
│   └── gestures.csv          # created by collect_data.py
├── models/
│   ├── gesture_model.pkl     # created by train_model.py
│   └── label_encoder.pkl
└── src/
    ├── utils.py              # landmark → normalized feature vector
    ├── collect_data.py       # webcam-based data collection tool
    ├── train_model.py        # trains + evaluates the MLP classifier
    └── realtime_detect.py    # live detection, stability voting, TTS
```

## Notes / things to try next
- Add more gestures — the pipeline scales without any code changes.
- Try `RandomForestClassifier` or `XGBoost` as an alternative to the MLP and
  compare accuracy (good for a "model comparison" section in a report).
- Extend to two-hand gestures using `max_num_hands=2` and concatenating both
  landmark vectors (126-dim instead of 63-dim).
- Add dynamic gesture support (e.g. actual "hello" wave) using a small
  sequence model (LSTM) over a rolling window of landmark vectors instead of
  single-frame classification.
