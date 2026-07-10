"""
train_model.py — train a neural network classifier on collected landmark data.

Usage:
    python src/train_model.py

Reads data/gestures.csv (produced by collect_data.py), trains an MLPClassifier
(a small fully-connected neural network) on the 63-dim landmark feature
vectors, evaluates it on a held-out test split, and saves the trained model +
label encoder to models/.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "gestures.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    if not os.path.exists(CSV_PATH):
        print(f"No data found at {CSV_PATH}. Run collect_data.py first.")
        return

    df = pd.read_csv(CSV_PATH)
    if df["label"].nunique() < 2:
        print("Need at least 2 different gesture labels to train a classifier.")
        return

    print(f"Loaded {len(df)} samples across {df['label'].nunique()} gestures:")
    print(df["label"].value_counts(), "\n")

    X = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=800,
        early_stopping=True,
        random_state=42,
    )

    print("Training...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    joblib.dump(model, os.path.join(MODEL_DIR, "gesture_model.pkl"))
    joblib.dump(encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print(f"\nSaved model to {MODEL_DIR}/gesture_model.pkl")
    print(f"Saved label encoder to {MODEL_DIR}/label_encoder.pkl")


if __name__ == "__main__":
    main()
