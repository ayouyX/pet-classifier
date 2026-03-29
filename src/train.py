import argparse
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import os

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def parse_args():
    parser = argparse.ArgumentParser(description="Train Pet Breed Classifier")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--img_size", type=int, default=128, help="Image size")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "mobilenet"], help="Backbone model")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    return parser.parse_args()

def preprocess(image, label, img_size):
    image = tf.image.resize(image, (img_size, img_size))
    image = image / 255.0
    return image, label

def load_data(img_size, batch_size):
    (train_ds, val_ds), ds_info = tfds.load(
        "oxford_iiit_pet",
        split=["train", "test"],
        as_supervised=True,
        with_info=True
    )
    train_ds = (
        train_ds
        .map(lambda x, y: preprocess(x, y, img_size), num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1024)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        val_ds
        .map(lambda x, y: preprocess(x, y, img_size), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds

def build_model(backbone, img_size, lr):
    if backbone == "resnet50":
        base = keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(img_size, img_size, 3))
    else:
        base = keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=(img_size, img_size, 3))
    
    base.trainable = False
    model = keras.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(37, activation="softmax")
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    args = parse_args()
    print(f"Training with: lr={args.lr}, epochs={args.epochs}, batch={args.batch_size}, model={args.model}")

    train_ds, val_ds = load_data(args.img_size, args.batch_size)
    model = build_model(args.model, args.img_size, args.lr)

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint("models/best_model.keras", save_best_only=True, monitor="val_loss"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    loss, acc = model.evaluate(val_ds)
    print(f"Final val_loss: {loss:.4f} | val_accuracy: {acc:.4f}")
    print("Checkpoint saved: models/best_model.keras")

if __name__ == "__main__":
    main()