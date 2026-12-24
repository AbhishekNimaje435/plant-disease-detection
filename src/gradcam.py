import io
import base64
import numpy as np
import tensorflow as tf
import matplotlib
from PIL import Image


def make_gradcam_heatmap(img_array, grad_model, pred_index):
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(original_img, heatmap, alpha=0.45):
    """Heatmap ko original image par overlay karke base64 PNG return karta hai."""
    heat = Image.fromarray(np.uint8(255 * heatmap))
    heat = heat.resize(original_img.size, Image.Resampling.BILINEAR)

    colored = matplotlib.colormaps["jet"](np.array(heat) / 255.0)[:, :, :3]
    colored = Image.fromarray(np.uint8(colored * 255))

    blended = Image.blend(original_img.convert("RGB"), colored, alpha)

    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")