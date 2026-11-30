
import os
import json
import gc
import tempfile
import urllib.request

# Limit CPU thread usage
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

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
    "sign_language_video_model.tflite"
)

MODEL_PATH = "sign_language_video_model.tflite"


# --------------------------------------------------
# DOWNLOAD MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):

    print("Downloading TensorFlow Lite model...")

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_PATH
    )

    print("Model download completed!")


# --------------------------------------------------
# LOAD LABEL MAP
# --------------------------------------------------

print("Loading label map...")

with open("label_map.json", "r", encoding="utf-8") as f:
    label_data = json.load(f)


if isinstance(label_data, list):

    labels = {
        i: str(v)
        for i, v in enumerate(label_data)
    }

elif isinstance(label_data, dict):

    if all(str(k).isdigit() for k in label_data):

        labels = {
            int(k): str(v)
            for k, v in label_data.items()
        }

    else:

        labels = {
            int(v): str(k)
            for k, v in label_data.items()
        }

else:

    raise ValueError("Unsupported label map format")


print("Classes loaded:", len(labels))


# --------------------------------------------------
# LOAD TENSORFLOW LITE MODEL
# --------------------------------------------------

print("Loading TensorFlow Lite model...")

interpreter = tf.lite.Interpreter(
    model_path=MODEL_PATH,
    num_threads=1
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TensorFlow Lite model loaded successfully!")

print("Input shape:", input_details[0]["shape"])
print("Input dtype:", input_details[0]["dtype"])

print("Output shape:", output_details[0]["shape"])


# --------------------------------------------------
# VIDEO PREPROCESSING
# --------------------------------------------------

def preprocess_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise ValueError("Could not open video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise ValueError("Video contains no readable frames.")

    indices = np.linspace(
        0,
        total_frames - 1,
        60,
        dtype=np.int32
    )

    frames = np.empty(
        (1, 60, 224, 224, 3),
        dtype=np.float32
    )

    last_frame = None
    first_valid_index = None

    try:

        for i, index in enumerate(indices):

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = cap.read()

            if success:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                frame = cv2.resize(
                    frame,
                    (224, 224)
                )

                last_frame = frame

                if first_valid_index is None:

                    first_valid_index = i

            elif last_frame is None:

                continue

            np.multiply(
                last_frame,
                np.float32(1.0 / 255.0),
                out=frames[0, i],
                casting="unsafe"
            )

    finally:

        cap.release()

    if first_valid_index is None:

        raise ValueError("No readable frames found.")

    if first_valid_index > 0:

        frames[0, :first_valid_index] = frames[
            0, first_valid_index
        ]

    del last_frame

    return frames


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Sign Language Detection API is running"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": interpreter is not None,
        "classes": len(labels),
        "model_format": "TensorFlow Lite"
    }


# --------------------------------------------------
# VIDEO PREDICTION
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = None
    video = None
    input_data = None
    output_data = None

    try:

        suffix = os.path.splitext(
            file.filename or ""
        )[1] or ".mp4"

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

        print("Video uploaded successfully.")

        # Preprocess video
        print("Preprocessing video...")

        video = preprocess_video(temp_path)

        print("Video preprocessing completed.")

        # Get input tensor details
        input_index = input_details[0]["index"]

        input_dtype = input_details[0]["dtype"]

        input_data = video.astype(
            input_dtype,
            copy=False
        )

        # Run inference
        print("Running TensorFlow Lite inference...")

        interpreter.set_tensor(
            input_index,
            input_data
        )

        interpreter.invoke()

        # Get prediction
        output_data = interpreter.get_tensor(
            output_details[0]["index"]
        )

        scores = np.asarray(
            output_data
        ).reshape(-1)

        index = int(np.argmax(scores))

        confidence = float(scores[index])

        predicted_label = labels.get(
            index,
            f"Class {index}"
        )

        print("Prediction:", predicted_label)
        print("Confidence:", confidence)

        return {
            "success": True,
            "predicted_class": index,
            "predicted_label": predicted_label,
            "confidence": confidence
        }

    except Exception as e:

        print("Prediction error:", str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        await file.close()

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)

        del video
        del input_data
        del output_data

        gc.collect()
