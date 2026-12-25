import json
import io
import base64

import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

from ai_edge_litert.interpreter import Interpreter

from config import IMG_SIZE, CLASS_NAMES_PATH
from src.recommendations import get_recommendation

TFLITE_PATH = "models/plant_disease.tflite"
CAM_WEIGHTS_PATH = "models/cam_weights.npy"
ALLOWED_EXT = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

with open(CLASS_NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)

# Dense weights (1280 x 15) CAM heatmap ke liye
CAM_W = np.load(CAM_WEIGHTS_PATH)

interpreter = Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
IN = interpreter.get_input_details()[0]
OUTS = interpreter.get_output_details()
FEAT_OUT = next(o for o in OUTS if len(o["shape"]) == 4)   # (1, 7, 7, 1280)
PROB_OUT = next(o for o in OUTS if len(o["shape"]) == 2)   # (1, 15)


def run_model(arr):
    interpreter.set_tensor(IN["index"], arr)
    interpreter.invoke()
    feat = interpreter.get_tensor(FEAT_OUT["index"])[0]
    probs = interpreter.get_tensor(PROB_OUT["index"])[0]
    return feat, probs


def make_cam(feat, class_idx):
    # CAM: feature map ka weighted sum, weights = Dense layer ke class weights
    cam = feat @ CAM_W[:, class_idx]          # (7, 7)
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = Image.fromarray(cam.astype(np.float32)).resize(IMG_SIZE, Image.BILINEAR)
    return np.array(cam)                      # (224, 224), values 0..1


def jet(x):
    # matplotlib ke bina jet colormap (approximation)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_heatmap(img, cam, alpha=0.45):
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    blended = (1 - alpha) * base + alpha * jet(cam)
    out = Image.fromarray((blended * 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def prettify(name):
    return name.replace("___", " - ").replace("_", " ")


def json_error(message, status):
    return jsonify(error=message), status


@app.errorhandler(413)
def too_large(_):
    return json_error("File is larger than 5 MB.", 413)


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
        return json_error("Please upload a leaf image.", 400)

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        return json_error("Only JPG or PNG files are allowed.", 400)

    try:
        img = Image.open(file.stream).convert("RGB").resize(IMG_SIZE)
    except Exception:
        return json_error("Invalid image file.", 400)

    try:
        # Model ke andar Rescaling layer hai, isliye raw 0-255 pixels dete hain
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        feat, probs = run_model(arr)

        top_idx = probs.argsort()[::-1][:3]
        best_idx = int(top_idx[0])
        best_class = CLASS_NAMES[best_idx]

        cam = make_cam(feat, best_idx)
        gradcam_b64 = overlay_heatmap(img, cam)

        return jsonify(
            prediction=prettify(best_class),
            is_healthy="healthy" in best_class.lower(),
            confidence=round(float(probs[best_idx]) * 100, 2),
            top3=[
                {
                    "label": prettify(CLASS_NAMES[i]),
                    "confidence": round(float(probs[i]) * 100, 2),
                }
                for i in top_idx
            ],
            recommendation=get_recommendation(best_class),
            gradcam=gradcam_b64,
        )
    except Exception:
        return json_error("Prediction failed on the server. Please try another image.", 500)


if __name__ == "__main__":
    app.run(debug=True)