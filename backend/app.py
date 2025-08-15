# app.py
import os
import shutil
import zipfile
import json
import subprocess
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from utils import load_model_if_exists, load_labels, preprocess_image_bytes

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
SAVED_DIR = BASE_DIR / "saved_model"
MODEL_PATH = SAVED_DIR / "best_model.h5"
LABELS_PATH = SAVED_DIR / "labels.json"
TRAIN_SCRIPT = BASE_DIR / "train.py"

app = FastAPI(title="CamBrain Backend")

# allow local dev CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keep a simple flag if training subprocess has been started and its PID
training_process_info = {"pid": None, "started_at": None}

@app.get("/status")
def status():
    model_exists = MODEL_PATH.exists()
    labels = load_labels(LABELS_PATH) if model_exists else {}
    return {
        "ok": True,
        "model_exists": model_exists,
        "labels": labels,
        "training": training_process_info["pid"] is not None,
        "training_pid": training_process_info["pid"],
        "training_started_at": training_process_info["started_at"],
    }

@app.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a zip file containing the dataset arranged in /class_name/*.jpg
    It will be extracted to backend/dataset/
    """
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip file")

    # ensure dataset directory exists and is empty
    if DATASET_DIR.exists():
        # remove previous dataset (careful)
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    tmp_path = BASE_DIR / "tmp_dataset.zip"
    with tmp_path.open("wb") as f:
        content = await file.read()
        f.write(content)

    try:
        with zipfile.ZipFile(tmp_path, "r") as z:
            z.extractall(DATASET_DIR)
    except zipfile.BadZipFile:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Invalid zip file")

    tmp_path.unlink(missing_ok=True)
    return {"ok": True, "message": f"Dataset extracted to {str(DATASET_DIR)}"}

@app.post("/train")
def start_training(background: Optional[bool] = Form(True)):
    """
    Start training by spawning train.py as separate process.
    Returns immediately with PID and path to logs.
    You can pass form field background=false if you want blocking behavior (not recommended).
    """
    if not TRAIN_SCRIPT.exists():
        raise HTTPException(status_code=500, detail=f"Train script not found: {TRAIN_SCRIPT}")

    # if a training process is already running, prevent duplicate
    pid = training_process_info.get("pid")
    if pid is not None:
        # check if process still alive
        try:
            os.kill(pid, 0)
            return JSONResponse(status_code=409, content={"ok": False, "message": "Training already running", "pid": pid})
        except OSError:
            # process dead; continue
            training_process_info["pid"] = None

    # build command (adjust parameters as desired)
    cmd = [
        "python",
        str(TRAIN_SCRIPT),
        "--data_dir",
        str(DATASET_DIR),
        "--output_dir",
        str(SAVED_DIR),
        "--img_size",
        "224",
        "--batch",
        "32",
        "--epochs",
        "12"
    ]

    if background:
        # spawn subprocess detached (stdout/stderr to files)
        out_log = SAVED_DIR / "train_stdout.log"
        err_log = SAVED_DIR / "train_stderr.log"
        SAVED_DIR.mkdir(parents=True, exist_ok=True)
        fout = open(out_log, "ab")
        ferr = open(err_log, "ab")
        proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr)
        training_process_info["pid"] = proc.pid
        training_process_info["started_at"] = time.time()
        return {"ok": True, "message": "Training started", "pid": proc.pid, "stdout": str(out_log), "stderr": str(err_log)}
    else:
        # blocking call — runs in this process (not recommended)
        proc = subprocess.run(cmd, check=False)
        return {"ok": True, "returncode": proc.returncode}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Predict the uploaded image using saved Keras model (best_model.h5).
    Returns top-3 predictions (label, probability).
    """
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Trained model not found. Train model first.")

    contents = await file.read()
    try:
        x = preprocess_image_bytes(contents, target_size=(224,224))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # lazy load model each request to keep implementation simple (or you can keep it in-memory)
    model = load_model_if_exists(str(MODEL_PATH))
    if model is None:
        raise HTTPException(status_code=500, detail="Failed to load model")

    preds = model.predict(x)  # shape (1, num_classes)
    preds = preds[0].tolist()

    labels_map = load_labels(str(LABELS_PATH))  # index->class

    # prepare top-K
    top_k = sorted(enumerate(preds), key=lambda t: t[1], reverse=True)[:5]
    result = []
    for idx, prob in top_k:
        label = labels_map.get(idx, str(idx))
        result.append({"label": label, "probability": float(prob)})

    return {"ok": True, "predictions": result}

@app.post("/upload-model")
async def upload_model(file: UploadFile = File(...)):
    """
    Upload a Keras .h5 model file to replace current model.
    """
    if not file.filename.endswith(".h5"):
        raise HTTPException(status_code=400, detail="Only .h5 model files accepted")

    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    dest = SAVED_DIR / "best_model.h5"
    with dest.open("wb") as f:
        f.write(await file.read())

    return {"ok": True, "message": f"Model uploaded to {dest}"}

# Simple endpoint to stop training (best effort)
@app.post("/stop-training")
def stop_training():
    pid = training_process_info.get("pid")
    if pid is None:
        return {"ok": False, "message": "No training process running"}
    try:
        os.kill(pid, 9)
    except Exception as e:
        return {"ok": False, "message": f"Failed to kill process: {e}"}
    training_process_info["pid"] = None
    training_process_info["started_at"] = None
    return {"ok": True, "message": f"Killed process {pid}"}
