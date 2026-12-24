# 🌿 Plant Doctor AI

An AI-powered web application that detects plant leaf diseases from photos. Upload a leaf image and the app predicts the disease with a confidence score, shows the top 3 likely classes, suggests a next step, and highlights the leaf area the model focused on using Grad-CAM.

**🔗 Live demo:** [https://plant-disease-detection-8wby.onrender.com](https://plant-disease-detection-8wby.onrender.com)

> The free hosting instance sleeps when idle. The first request may take 30–60 seconds while the model loads.

---

## ✨ Features

- **Disease detection** across 15 classes of Tomato, Potato and Pepper (bell) leaves
- **Confidence score** with top 3 predictions
- **Grad-CAM heatmap** showing which part of the leaf influenced the decision
- **Suggested action** for each detected disease (general guidance)
- **Prediction history** saved in the browser (localStorage) with total, healthy and diseased counts
- **Multi-page UI**: Home, Upload Image, Prediction History and About
- **Responsive design** that works on desktop and mobile

---

## 🧠 How It Works

1. The user uploads a JPG or PNG leaf image (max 5 MB).
2. Flask receives the image and resizes it to 224×224.
3. A **MobileNetV2** model (pre-trained on ImageNet, fine-tuned on PlantVillage) predicts the class probabilities.
4. **Grad-CAM** is computed from the last convolutional layer to produce a heatmap.
5. The result (disease, confidence, top 3, advice and heatmap) is returned as JSON and rendered in the browser.

### Training strategy

| Phase | What is trained | Epochs | Learning rate |
|---|---|---|---|
| Phase 1 | Classification head only (base frozen) | 5 | 1e-3 |
| Phase 2 | Last 30 layers of MobileNetV2 + head | 5 | 1e-5 |

Data augmentation (flip, rotation, zoom, brightness) is applied during training. Early stopping restores the best weights.

---

## 📊 Results

Evaluated on a 20% validation split (4,127 images):

| Metric | Value |
|---|---|
| Overall accuracy | **89.1%** |
| Weighted F1-score | **0.888** |
| Macro F1-score | **0.877** |

**Strongest classes:** Pepper bell healthy, Pepper bell Bacterial spot, Potato Early blight, Tomato Yellow Leaf Curl Virus (F1 > 0.95).

**Weakest class:** Tomato Early blight (recall ~38%). It is often confused with other Tomato diseases, which is a known limitation of visually similar classes.

Full per-class report: [`outputs/classification_report.txt`](outputs/classification_report.txt) and confusion matrix: [`outputs/confusion_matrix.png`](outputs/confusion_matrix.png).

---

## 🗂️ Dataset

**PlantVillage** (Kaggle: [`emmarex/plantdisease`](https://www.kaggle.com/datasets/emmarex/plantdisease))

- 20,638 leaf images
- 15 classes (folders named like `Tomato___Early_blight`)
- Images resized to 224×224 and normalized to [0, 1]

---

## 🛠️ Tech Stack

- **Model:** TensorFlow 2.17, Keras 3.5, MobileNetV2 (transfer learning)
- **Explainability:** Grad-CAM
- **Backend:** Flask, Gunicorn
- **Frontend:** HTML, CSS, JavaScript (no framework)
- **Deployment:** Render
- **Dev tools:** VS Code, Google Colab (T4 GPU for training)

---

## 📁 Project Structure

```
plant-disease-detection/
├── app.py                      # Flask server and /predict endpoint
├── config.py                   # Paths, image size, batch size
├── requirements.txt            # Dependencies for Render
├── .python-version             # Python version (3.11.9)
├── src/
│   ├── train.py                # Dataset loading, model building, training
│   ├── evaluate.py             # Classification report and confusion matrix
│   ├── gradcam.py              # Grad-CAM heatmap and overlay
│   └── recommendations.py      # Disease to suggested action mapping
├── models/
│   ├── plant_disease.weights.h5
│   └── class_names.json
├── outputs/
│   ├── classification_report.txt
│   └── confusion_matrix.png
├── templates/
│   └── index.html              # Multi-page UI
└── static/
    ├── css/style.css
    └── js/main.js              # Upload, prediction, history, routing
```

---

## 🚀 Run Locally

**1. Clone and set up the environment**

```bash
git clone https://github.com/<username>/plant-disease-detection.git
cd plant-disease-detection
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

**2. (Optional) Train the model**

Place the dataset in `data/raw/PlantVillage/`, then run:

```bash
python -m src.train
python -m src.evaluate
```

Training on Google Colab (T4 GPU) takes about 15–25 minutes. Local CPU training takes much longer.

**3. Start the app**

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## ☁️ Deployment

The app is deployed on Render as a Python Web Service.

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120` |
| Health Check Path | `/health` |
| Environment Variable | `PYTHON_VERSION` = `3.11.9` |

**Notes**
- TensorFlow needs more memory than Render's free tier (512 MB). The Starter plan (2 GB) is recommended for reliable performance.
- Free instances sleep when idle, so the first request can take 30–60 seconds.

---

## 🔌 API

### `POST /predict`

Form data: `image` (JPG or PNG file, max 5 MB)

**Response (200):**

```json
{
  "prediction": "Tomato - Early blight",
  "is_healthy": false,
  "confidence": 92.41,
  "top3": [
    {"label": "Tomato - Early blight", "confidence": 92.41},
    {"label": "Tomato - Late blight", "confidence": 5.12},
    {"label": "Tomato - Septoria leaf spot", "confidence": 1.03}
  ],
  "recommendation": {"severity": "Medium", "action": "Remove infected leaves..."},
  "gradcam": "<base64 PNG>"
}
```

### `GET /health`

Returns `{"status": "ok"}`. Used by Render's health check.

---

## ⚠️ Limitations

- Trained on PlantVillage, which has clean, single-leaf, plain-background images. Accuracy can drop on real field photos with cluttered backgrounds, shadows or poor lighting.
- The model can be overconfident on out-of-distribution images. A confidence threshold is recommended for production use.
- Only 15 classes are covered (Tomato, Potato, Pepper bell).
- Treatment suggestions are general guidance. Always confirm with a local Krishi Vigyan Kendra (KVK) or agriculture expert before applying any fungicide.
- Prediction history is stored in the user's browser only, not on the server.

---

## 🔮 Future Improvements

- Confidence threshold with a "clear photo needed" message for low-confidence results
- Retrain with more epochs and class weights to improve Tomato Early blight recall
- Support for more crops and diseases
- Server-side history with a database
- Multi-language UI (Hindi, Marathi)

---

## 🙏 Acknowledgements

- [PlantVillage dataset](https://plantvillage.psu.edu/) (Hughes & Salathé, 2015)
- [MobileNetV2](https://arxiv.org/abs/1801.04381) (Sandler et al., 2018)
- [Grad-CAM](https://arxiv.org/abs/1610.02391) (Selvaraju et al., 2017)

---

## 📜 License

This project is for educational purposes. Add a license (for example MIT) before publishing publicly.

---

**Author:** *Your Name* · [GitHub](https://github.com/<username>) · [LinkedIn](https://linkedin.com/in/<username>)
