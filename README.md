# CamBrain

Computer vision in the browser with TensorFlow.js, plus an experimental Python backend for training custom image classifiers.

## What it does

**Frontend (`cambrain/`, React + Vite + TensorFlow.js)** runs entirely in the browser:

- **Image classification:** upload an image or use the webcam; MobileNet returns the top predictions.
- **Object detection:** COCO-SSD finds and labels objects in the webcam feed.
- **Teachable trainer:** capture webcam examples for your own classes, and a KNN classifier on top of MobileNet embeddings learns them on the spot, with no server or retraining.

**Backend (`backend/`, FastAPI + TensorFlow/Keras)** is a work in progress:

- `POST /upload-dataset`: upload a `.zip` of `class_name/*.jpg` folders
- `POST /train`: start training in a background subprocess
- `POST /predict`: classify an uploaded image with the trained model
- `GET /status`, `POST /upload-model`, `POST /stop-training`
- `train_model.py`: MobileNetV2 transfer learning (frozen ImageNet base + new softmax head) with data augmentation

> **Status:** the frontend works on its own. The backend is not wired up yet: `app.py` looks for `train.py` and `best_model.h5`, while the training script is `train_model.py` and saves `cambrain_model.h5`.

## Run

```bash
# Frontend
cd cambrain
npm install
npm run dev

# Backend (optional)
cd backend
python -m venv venv && venv\Scripts\activate   # Windows
pip install -r requirement.txt
uvicorn app:app --reload
```

## Stack

React, Vite, TensorFlow.js (MobileNet, COCO-SSD, KNN classifier), react-webcam · FastAPI, TensorFlow/Keras, Pillow
