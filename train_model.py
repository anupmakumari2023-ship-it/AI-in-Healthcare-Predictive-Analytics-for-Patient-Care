"""
Model Training Script for AI in Healthcare Disease Prediction System.
"""

import os
import csv
import pickle
from model_engine import ClinicalDiseasePredictor

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "symptoms.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "svc.pkl")


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing dataset at {DATA_PATH}")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_names = header[:-1]

        X = []
        y = []
        for row in reader:
            if not row:
                continue
            X.append([int(v) for v in row[:-1]])
            y.append(row[-1].strip())

    print(f"Loaded {len(X)} records across {len(set(y))} disease categories.")
    print(f"Number of symptom features: {len(feature_names)}")

    predictor = ClinicalDiseasePredictor(feature_names, y)
    predictor.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(predictor, f)

    print(f"[✓] Model saved successfully to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
