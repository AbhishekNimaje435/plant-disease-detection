import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from config import MODEL_PATH
from src.train import build_datasets, build_model


def evaluate():
    _, val_ds, class_names = build_datasets()

    model, _ = build_model(len(class_names))
    model.load_weights(MODEL_PATH)

    y_true, y_pred = [], []
    for x, y in val_ds:
        preds = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(y.numpy(), axis=1))

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(18, 16))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=90, colorbar=False
    )
    plt.tight_layout()
    fig.savefig("outputs/confusion_matrix.png", dpi=120)
    print("Saved outputs/confusion_matrix.png")


if __name__ == "__main__":
    evaluate()