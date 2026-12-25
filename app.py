import json
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
from ai_edge_litert.interpreter import Interpreter

from tflite_runtime.interpreter import Interpreter

from config import IMG_SIZE, CLASS_NAMES_PATH
from src.recommendations import get_recommendation

TFLITE_PATH = "models/plant_disease.tflite"
ALLOWED_EXT = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

with open(CLASS_NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)

interpreter = Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
IN = interpreter.get_input_details()[0]
OUT = interpreter.get_output_details()[0]


def predict_probs(arr):
    interpreter.set_tensor(IN["index"], arr)
    interpreter.invoke()
    return interpreter.get_tensor(OUT["index"])[0]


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
        probs = predict_probs(arr)

        top_idx = probs.argsort()[::-1][:3]
        best_idx = int(top_idx[0])
        best_class = CLASS_NAMES[best_idx]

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
        )
    except Exception:
        return json_error("Prediction failed on the server. Please try another image.", 500)


if __name__ == "__main__":
    app.run(debug=True)