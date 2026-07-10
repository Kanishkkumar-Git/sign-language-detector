"""
realtime_detect.py — live webcam sign language detector.

Usage:
    python src/realtime_detect.py

Features:
    - Real-time hand landmark extraction + gesture classification
    - Stability voting: only accepts a prediction after it's been the most
      common result over the last N frames, to avoid flickering between
      classes on borderline frames
    - Sentence builder: holding a stable gesture appends it to a growing
      sentence (with a cooldown so it doesn't spam the same word)
    - Optional text-to-speech: speaks the sentence out loud

Controls:
    'c' = clear sentence
    's' = speak current sentence (if TTS available)
    'q' = quit
"""

import os
import sys
import time
from collections import deque, Counter

import cv2
import joblib
import mediapipe as mp
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import landmarks_to_vector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "gesture_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

# Tuning knobs
BUFFER_SIZE = 15          # frames to vote over for stability
CONFIDENCE_THRESHOLD = 0.75
HOLD_FRAMES_TO_COMMIT = 20   # how long a stable gesture must persist before it's added to the sentence
COOLDOWN_FRAMES = 25         # frames to wait before the same gesture can be committed again

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


def speak(engine, text):
    if not TTS_AVAILABLE or not text.strip():
        return
    engine.say(text)
    engine.runAndWait()


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"No trained model found at {MODEL_PATH}. Run train_model.py first.")
        return

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    tts_engine = pyttsx3.init() if TTS_AVAILABLE else None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    pred_buffer = deque(maxlen=BUFFER_SIZE)
    sentence = ""
    hold_counter = 0
    cooldown_counter = 0
    last_committed = None
    prev_time = time.time()

    print("Controls: 'c' clear sentence | 's' speak | 'q' quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        stable_label = None
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            vector = landmarks_to_vector(hand_landmarks).reshape(1, -1)
            probs = model.predict_proba(vector)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            label = encoder.inverse_transform([pred_idx])[0]

            if confidence >= CONFIDENCE_THRESHOLD:
                pred_buffer.append(label)
            else:
                pred_buffer.append(None)

            if len(pred_buffer) == BUFFER_SIZE:
                counts = Counter(pred_buffer)
                most_common, count = counts.most_common(1)[0]
                if most_common is not None and count >= BUFFER_SIZE * 0.6:
                    stable_label = most_common
        else:
            pred_buffer.clear()

        # Sentence building logic
        if cooldown_counter > 0:
            cooldown_counter -= 1

        if stable_label is not None and cooldown_counter == 0:
            if stable_label == last_committed:
                hold_counter += 1
            else:
                hold_counter = 1
                last_committed = stable_label

            if hold_counter >= HOLD_FRAMES_TO_COMMIT:
                sentence = (sentence + " " + stable_label).strip()
                hold_counter = 0
                cooldown_counter = COOLDOWN_FRAMES
        else:
            hold_counter = 0

        # FPS
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # UI overlay
        h, w = frame.shape[:2]
        overlay_text = stable_label if stable_label else "..."
        cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.putText(frame, f"Sign: {overlay_text}  ({confidence*100:.0f}%)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.rectangle(frame, (0, h - 50), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, sentence if sentence else "(build a sentence by holding a sign)",
                    (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Real-Time Sign Language Detector", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence = ""
        elif key == ord("s"):
            speak(tts_engine, sentence)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
