"""Train a custom image classifier with MobileNetV2 transfer learning.

The backend's POST /train runs this script as a subprocess:
    python train_model.py --data_dir dataset --output_dir saved_model --img_size 224 --batch 32 --epochs 12

Dataset layouts accepted in --data_dir:
    class_a/*.jpg, class_b/*.jpg ...              (20% is held out for validation)
    train/class_a/..., validation/class_a/...     (explicit split)
A single wrapper folder (e.g. the zip's top-level folder) is skipped automatically.

Writes to --output_dir:
    best_model.h5   the epoch with the best validation accuracy (what /predict loads)
    labels.json     {class_name: index}, used to name the predictions
"""
import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")


def subdirs(path):
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and not d.startswith((".", "__")))


def has_images(path):
    return any(f.lower().endswith(IMAGE_EXTS) for f in os.listdir(path))


def resolve_data_dir(data_dir):
    """Skip a single wrapper folder such as dataset/my_photos/<classes>."""
    dirs = subdirs(data_dir)
    while len(dirs) == 1 and not has_images(os.path.join(data_dir, dirs[0])):
        data_dir = os.path.join(data_dir, dirs[0])
        dirs = subdirs(data_dir)
    return data_dir


def make_generators(data_dir, img_size, batch):
    augment = dict(rotation_range=20, width_shift_range=0.2, height_shift_range=0.2,
                   shear_range=0.2, zoom_range=0.2, horizontal_flip=True, fill_mode="nearest")
    size = (img_size, img_size)
    flow = dict(target_size=size, batch_size=batch, class_mode="categorical")

    train_dir, val_dir = os.path.join(data_dir, "train"), os.path.join(data_dir, "validation")
    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        train = ImageDataGenerator(rescale=1.0 / 255, **augment).flow_from_directory(train_dir, **flow)
        val = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(val_dir, shuffle=False, **flow)
    else:
        train = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2, **augment).flow_from_directory(
            data_dir, subset="training", **flow)
        val = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2).flow_from_directory(
            data_dir, subset="validation", shuffle=False, **flow)
    return train, val


def build_model(num_classes, img_size):
    base = tf.keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
    base.trainable = False  # transfer learning: only the new head is trained
    model = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--output_dir", default="saved_model")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"Dataset folder not found: {args.data_dir}")
    data_dir = resolve_data_dir(args.data_dir)
    train, val = make_generators(data_dir, args.img_size, args.batch)
    if train.num_classes < 2:
        raise SystemExit(f"Need at least 2 class folders, found {train.num_classes} in {data_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "labels.json"), "w") as f:
        json.dump(train.class_indices, f, indent=2)

    model = build_model(train.num_classes, args.img_size)
    best_path = os.path.join(args.output_dir, "best_model.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ]
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)
    print(f"Model saved at {best_path}, labels at {os.path.join(args.output_dir, 'labels.json')}")


if __name__ == "__main__":
    main()
