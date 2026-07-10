"""
collect_data.py — capture labeled hand-landmark samples from your webcam.

Usage:
    python src/collect_data.py

Controls:
    - Type a label name into the terminal when prompted (e.g. "hello").
    - With the camera window focused, press SPACE to capture a sample of the
      current hand pose under that label.
    - Aim for 150-300 samples per gesture, varying hand angle/distance/lighting
      slightly between captures for a more robust model.
    - Press 'n' to switch to a new label without restarting the script.
    - Press 'q' to quit and save everything to data/gestures.csv.
"""

import csv
import os
import sys

import cv2
import mediapipe as mp

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import landmarks_to_vector, FEATURE_DIM

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)
CSV_PATH = os.path.join(DATA_DIR, "gestures.csv")


def ensure_csv_header():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"f{i}" for i in range(FEATURE_DIM)])


def main():
    ensure_csv_header()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera connection/permissions.")
        return

    label = input("Enter the gesture label to record (e.g. hello): ").strip()
    saved_count = 0

    print("\nSPACE = capture sample | 'n' = new label | 'q' = quit\n")

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            vector = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                vector = landmarks_to_vector(hand_landmarks)

            cv2.putText(frame, f"Label: {label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Saved: {saved_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            status = "Hand detected" if vector is not None else "No hand detected"
            color = (0, 255, 0) if vector is not None else (0, 0, 255)
            cv2.putText(frame, status, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Collect Gesture Data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" ") and vector is not None:
                writer.writerow([label] + vector.tolist())
                saved_count += 1
                f.flush()
            elif key == ord("n"):
                label = input("\nEnter new gesture label: ").strip()
                saved_count = 0
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"\nDone. Data saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
