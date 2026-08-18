# Image Prediction API (Shape Classifier)

A model that looks at an uploaded image of a simple shape (circle, square,
or triangle) and predicts which one it is. Framed as a prototype for the
kind of onboard image classification a CubeSat camera (ESP32-CAM) could do.

## How it works

1. `generate_dataset.py` — since no internet photo dataset was used, this
   script draws 135 simple shape images (circle/square/triangle, in red,
   green, blue) with random size and position, and saves them to `dataset/`
   with a `labels.csv` file.
2. `train_model.py` — reads every image, extracts simple numeric features
   (average color, filled area, aspect ratio, corner-sharpness proxy), and
   trains a Random Forest classifier to predict the shape. Saves the result
   as `model.pkl`.
3. `app.py` — a Streamlit app that lets a user upload any image, runs the
   same feature extraction, and returns the predicted shape with confidence
   scores — acting as a simple image prediction API with a web interface.

## Run it locally

```bash
pip install -r requirements.txt
python generate_dataset.py   # creates the training images (only needed once)
python train_model.py        # trains the model (only needed once)
streamlit run app.py         # starts the app
```

## Tech stack

- Python
- Pillow (image generation and processing)
- scikit-learn (Random Forest classifier)
- Streamlit (web interface)
- numpy, joblib

## Live demo

(Add your Streamlit Cloud link here after deploying.)
