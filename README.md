# CamBrain

Computer vision in the browser with TensorFlow.js, plus an experimental Python backend for training custom image classifiers.

## What it does

**Frontend (`cambrain/`, React + Vite + TensorFlow.js)** runs entirely in the browser:

- **Image classification:** upload an image or use the webcam; MobileNet returns the top predictions.
- **Object detection:** COCO-SSD finds and labels objects in the webcam feed.
- **Teachable trainer:** capture webcam examples for your own classes, and a KNN classifier on top of MobileNet embeddings learns them on the spot, with no server or retraining.

**Backend (`backend/`, FastAPI + TensorFlow/Keras)** trains your own classifier on the server:

- `POST /upload-dataset`: upload a `.zip` of `class_name/*.jpg` folders (a single top-level folder in the zip is fine)
- `POST /train`: start training in a background subprocess; a second request while training returns `409`
- `GET /status`: whether training is running, its exit code, and the trained model's class labels
- `POST /predict`: classify an uploaded image with the trained model (top 5 labels with probabilities)
- `POST /upload-model`, `POST /stop-training`
- `train_model.py`: MobileNetV2 transfer learning (frozen ImageNet base + new softmax head) with data augmentation, a 20% validation split (or your own `train/` + `validation/` folders), and early stopping. It saves the best epoch to `saved_model/best_model.h5` and the class names to `saved_model/labels.json`.

You can also run training directly:
```bash
python train_model.py --data_dir dataset --output_dir saved_model --epochs 12
```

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
