"""
app.py
------
This is the image prediction app. A user uploads an image, and the
trained model predicts what SHAPE it contains (circle, square, or
triangle), along with a confidence score for each possibility.

This works the same way an "image prediction API" would behind the
scenes: receive an image -> extract features -> run the model ->
return a prediction. Here it's wrapped in a simple web interface so
it's easy to test and demo live.
"""

import streamlit as st
import numpy as np
from PIL import Image
import joblib

st.set_page_config(page_title="Image Prediction API", page_icon="🖼️")

st.title("🖼️ Shape Prediction API")
st.write(
    "Upload an image containing a simple shape (circle, square, or triangle) "
    "on a plain background, and the model will predict which shape it is. "
    "This mirrors how a CubeSat's onboard camera would classify what it sees."
)

IMAGE_SIZE = 64


def extract_features(img: Image.Image) -> list:
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")
    pixels = np.array(img)

    background = np.array([245, 245, 245])
    diff = np.abs(pixels.astype(int) - background).sum(axis=2)
    mask = diff > 30

    filled_fraction = mask.sum() / mask.size

    if mask.sum() > 0:
        avg_color = pixels[mask].mean(axis=0)
        ys, xs = np.where(mask)
        height = ys.max() - ys.min() + 1
        width = xs.max() - xs.min() + 1
        aspect_ratio = width / height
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


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", width=200)

    features = extract_features(image)
    features_array = np.array(features).reshape(1, -1)

    prediction = model.predict(features_array)[0]
    probabilities = model.predict_proba(features_array)[0]

    st.success(f"Predicted shape: **{prediction}**")

    st.write("Confidence for each shape:")
    prob_dict = dict(zip(model.classes_, probabilities))
    for shape, prob in sorted(prob_dict.items(), key=lambda x: -x[1]):
        st.write(f"- {shape}: {prob*100:.1f}%")
        st.progress(float(prob))

st.markdown("---")
st.caption("Built with scikit-learn (Random Forest on extracted image features) and Streamlit.")
