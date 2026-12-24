import json
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request, jsonify

from config import IMG_SIZE, MODEL_PATH, CLASS_NAMES_PATH, LAST_CONV_LAYER
from src.train import build_model
from src.gradcam import make_gradcam_heatmap, overlay_heatmap
from src.recommendations import get_recommendation

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB limit
ALLOWED_EXT = {"jpg", "jpeg", "png"}

with open(CLASS_NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)

# Model architecture banakar trained weights load karte hain
model, _ = build_model(len(CLASS_NAMES))
model.load_weights(MODEL_PATH)

# Grad-CAM ke liye model: input -> (last conv output, predictions)
GRAD_MODEL = tf.keras.Model(
    model.inputs,
    [model.get_layer(LAST_CONV_LAYER).output, model.output],
)


def prettify(name):
    return name.replace("___", " - ").replace("_", " ")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(status="ok"), 200


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Please upload a leaf image."), 400

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify(error="Only JPG or PNG files are allowed."), 400

    try:
        img = Image.open(file.stream).convert("RGB").resize(IMG_SIZE)
    except Exception:
        return jsonify(error="Invalid image file."), 400

    arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    probs = model.predict(arr, verbose=0)[0]

    top_idx = probs.argsort()[::-1][:3]
    best_idx = int(top_idx[0])
    best_class = CLASS_NAMES[best_idx]

    top3 = [
        {"label": prettify(CLASS_NAMES[i]), "confidence": round(float(probs[i]) * 100, 2)}
        for i in top_idx
    ]

    heatmap = make_gradcam_heatmap(arr, GRAD_MODEL, pred_index=best_idx)
    gradcam_b64 = overlay_heatmap(img, heatmap)

    return jsonify(
        prediction=prettify(best_class),
        is_healthy="healthy" in best_class.lower(),
        confidence=round(float(probs[best_idx]) * 100, 2),
        top3=top3,
        recommendation=get_recommendation(best_class),
        gradcam=gradcam_b64,
    )


if __name__ == "__main__":
    app.run(debug=True)