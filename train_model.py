"""
train_model.py
----------------
This script teaches the computer to look at an image and predict its
SHAPE (circle, square, triangle).

Step by step:
1. Read every image in dataset/ along with its correct label (from labels.csv)
2. Convert each image into a list of numbers (features) the computer can
   learn from: average color, and a simple measure of "roundness" based on
   how many pixels are filled in versus empty
3. Train a classifier (Random Forest) on those numbers
4. Save the trained model so the app can reuse it instantly
"""

import os
import csv
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

DATASET_DIR = "dataset"
IMAGE_SIZE = 64


def extract_features(img: Image.Image) -> list:
    """
    Turn an image into a small list of numbers that describe it:
    - average R, G, B color of the non-background pixels
    - fraction of the image that is filled (helps tell shapes apart)
    - width-to-height ratio of the filled region (roundness clue)
    """
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")
    pixels = np.array(img)

    # background is light gray (245,245,245) - find pixels that are NOT background
    background = np.array([245, 245, 245])
    diff = np.abs(pixels.astype(int) - background).sum(axis=2)
    mask = diff > 30  # True where a shape pixel exists

    filled_fraction = mask.sum() / mask.size

    if mask.sum() > 0:
        avg_color = pixels[mask].mean(axis=0)  # average R,G,B of the shape
        ys, xs = np.where(mask)
        height = ys.max() - ys.min() + 1
        width = xs.max() - xs.min() + 1
        aspect_ratio = width / height

        # "corner-iness": triangles/squares have sharper corners than circles.
        # We approximate this by comparing filled pixels to the bounding box area.
        bbox_area = width * height
        fill_ratio_in_box = mask.sum() / bbox_area
    else:
        avg_color = np.array([0, 0, 0])
        aspect_ratio = 1.0
        fill_ratio_in_box = 0.0

    return [
        avg_color[0], avg_color[1], avg_color[2],
        filled_fraction, aspect_ratio, fill_ratio_in_box
    ]


def main():
    labels_path = os.path.join(DATASET_DIR, "labels.csv")
    X = []
    y_shape = []

    with open(labels_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = os.path.join(DATASET_DIR, row["filename"])
            img = Image.open(img_path)
            features = extract_features(img)
            X.append(features)
            y_shape.append(row["shape"])

    X = np.array(X)
    y_shape = np.array(y_shape)
    print(f"Loaded {len(X)} images with {X.shape[1]} features each")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_shape, test_size=0.2, random_state=42, stratify=y_shape
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nAccuracy on test data:", accuracy_score(y_test, predictions))
    print("\nDetailed report:\n", classification_report(y_test, predictions))

    # Train final model on ALL data for the deployed app
    final_model = RandomForestClassifier(n_estimators=100, random_state=42)
    final_model.fit(X, y_shape)

    joblib.dump(final_model, "model.pkl")
    print("\nSaved model.pkl. Training complete!")


if __name__ == "__main__":
    main()
