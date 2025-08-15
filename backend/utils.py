# utils.py
import io
import json
import os
from typing import Tuple

from PIL import Image
import numpy as np
import tensorflow as tf

MODEL_FILENAME = "saved_model/best_model.h5"
LABELS_JSON = "saved_model/labels.json"

def load_labels(labels_path: str = LABELS_JSON) -> dict:
    if not os.path.exists(labels_path):
        return {}
    with open(labels_path, "r") as f:
        idx = json.load(f)
    # flow_from_directory gives mapping {class_name: index}; invert to index->class
    inv = {int(v): k for k, v in idx.items()}
    return inv

def load_model_if_exists(model_path: str = MODEL_FILENAME):
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path)

def preprocess_image_bytes(image_bytes: bytes, target_size: Tuple[int, int]=(224,224)) -> np.ndarray:
    """Load image bytes and return ready-to-predict numpy array shape (1, H, W, C) with values 0..1"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(target_size, Image.BILINEAR)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)
