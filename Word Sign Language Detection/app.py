
import os
import json
import tempfile
import urllib.request

import cv2
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Sign Language Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_URL = (
    "https://raw.githubusercontent.com/"
    "HiraMohammedK/Projects/main/"
    "Word%20Sign%20Language%20Detection/"
    "sign_language_video_model.h5"
)

MODEL_PATH = "sign_language_video_model.h5"

# Download model if it is not already available.
if not os.path.exists(MODEL_PATH):
    print("Downloading model from GitHub...")

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    print("Model download completed!")

print("Loading label map...")

with open("label_map.json", "r", encoding="utf-8") as f:
    label_data = json.load(f)

if isinstance(label_data, list):
    labels = {i: str(v) for i, v in enumerate(label_data)}
elif isinstance(label_data, dict):
    if all(str(k).isdigit() for k in label_data):
        labels = {int(k): str(v) for k, v in label_data.items()}
    else:
        labels = {int(v): str(k) for k, v in label_data.items()}
else:
    raise ValueError("Unsupported label map format")

print("Classes loaded:", len(labels))

print("Loading TensorFlow model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)


def preprocess_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    indices = np.linspace(
        0, total_frames - 1, 60, dtype=int
    )

    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (224, 224))
        frame = frame.astype(np.float32) / 255.0

        frames.append(frame)

    cap.release()

    if not frames:
        raise ValueError("No readable frames found.")

    while len(frames) < 60:
        frames.append(frames[-1].copy())

    frames = frames[:60]

    return np.expand_dims(
        np.array(frames, dtype=np.float32),
        axis=0
    )


@app.get("/")
def home():
    return {
        "message": "Sign Language Detection API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "classes": len(labels)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_path = None

    try:
        suffix = os.path.splitext(file.filename or "")[1] or ".mp4"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            temp_path = temp.name

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                temp.write(chunk)

        video = preprocess_video(temp_path)

        predictions = model.predict(video, verbose=0)

        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]

        scores = np.asarray(predictions).reshape(-1)

        index = int(np.argmax(scores))

        return {
            "success": True,
            "predicted_class": index,
            "predicted_label": labels.get(
                index, f"Class {index}"
            ),
            "confidence": float(scores[index])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        await file.close()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
