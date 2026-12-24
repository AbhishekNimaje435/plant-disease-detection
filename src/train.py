import json
import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from config import *


def build_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    return train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE), class_names


def build_model(num_classes):
    inputs = layers.Input(shape=IMG_SIZE + (3,))

    # Data augmentation (sirf training ke time active hota hai)
    x = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.2),
    ], name="augmentation")(inputs)

    # Normalize pixels (0-1)
    x = layers.Rescaling(1.0 / 255)(x)

    # Transfer learning: ImageNet pre-trained MobileNetV2
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_tensor=x
    )
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base


def train():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    train_ds, val_ds, class_names = build_datasets()

    # Class names turant save (dataset se hi ban jate hain, training ka wait nahi)
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)

    model, base = build_model(len(class_names))

    # Har epoch ke best weights disk par, taaki crash hone par bhi bachen
    best_ckpt = callbacks.ModelCheckpoint(
        "models/best.weights.h5",
        save_weights_only=True,
        monitor="val_accuracy",
        save_best_only=True,
    )

    # Phase 1: sirf head train karo
    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds, validation_data=val_ds, epochs=5,
        callbacks=[
            callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            best_ckpt,
        ],
    )

    # Phase 1 ke baad backup save
    model.save(MODEL_PATH)
    print("Phase 1 model saved (backup)")

    # Phase 2: fine-tuning (last 30 layers, low learning rate)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds, validation_data=val_ds, epochs=5,
        callbacks=[
            callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            best_ckpt,
        ],
    )

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()