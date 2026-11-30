import gc
import json
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "sign_language_video_model_112.tflite"))
)
LABEL_MAP_PATH = Path(
    os.getenv("LABEL_MAP_PATH", str(BASE_DIR / "label_map_112.json"))
)

# These URLs point to the NEW 112x112 model and its matching label map.
# Upload both files to this folder in your GitHub repository first.
MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://raw.githubusercontent.com/HiraMohammedK/Projects/main/"
    "Word%20Sign%20Language%20Detection/sign_language_video_model_112.tflite",
)
LABEL_MAP_URL = os.getenv(
    "LABEL_MAP_URL",
    "https://raw.githubusercontent.com/HiraMohammedK/Projects/main/"
    "Word%20Sign%20Language%20Detection/label_map_112.json",
)

SEQUENCE_LENGTH = 60
FRAME_WIDTH = 112
FRAME_HEIGHT = 112
NUM_CHANNELS = 3

# Limit CPU thread use on small hosting instances.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

cv2.setNumThreads(0)

app = FastAPI(title="Sign Language Detection API")

interpreter = None
input_details = None
output_details = None
index_to_label = {}
prediction_lock = threading.Lock()


# ---------------------------------------------------------------------
# Download and load model files
# ---------------------------------------------------------------------

def download_if_missing(path: Path, url: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        print(f"Using existing file: {path.name}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".download")

    print(f"Downloading {path.name}...")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            with open(temporary_path, "wb") as output_file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output_file.write(chunk)

        if not temporary_path.exists() or temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty: {path.name}")

        temporary_path.replace(path)
        print(f"Downloaded {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def load_label_map(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        raw_map = json.load(file)

    # The notebook saves {class_name: class_index}.
    if isinstance(raw_map, dict):
        mapping = {
            int(class_index): str(class_name)
            for class_name, class_index in raw_map.items()
        }
    # Also accept a list ordered by class index.
    elif isinstance(raw_map, list):
        mapping = {index: str(name) for index, name in enumerate(raw_map)}
    else:
        raise ValueError("label_map_112.json must contain a JSON object or list.")

    if not mapping:
        raise ValueError("The label map is empty.")

    return mapping


def load_model() -> None:
    global interpreter, input_details, output_details, index_to_label

    print("Downloading/checking model and label files...")
    download_if_missing(MODEL_PATH, MODEL_URL)
    download_if_missing(LABEL_MAP_PATH, LABEL_MAP_URL)

    print("Loading label map...")
    index_to_label = load_label_map(LABEL_MAP_PATH)
    print(f"Classes loaded: {len(index_to_label)}")

    print("Loading TensorFlow Lite model...")
    # Use TensorFlow's interpreter because this model may contain Select TF
    # Ops (Flex), due to its 3D pooling layers. The Render requirements should
    # pin tensorflow-cpu==2.18.1 for this attempted Flex-compatible runtime.
    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        num_threads=1,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    expected_shape = [1, SEQUENCE_LENGTH, FRAME_HEIGHT, FRAME_WIDTH, NUM_CHANNELS]
    actual_shape = input_details[0]["shape"].tolist()

    print("Model input shape:", actual_shape)
    print("Model output shape:", output_details[0]["shape"].tolist())
    print("Model input dtype:", input_details[0]["dtype"])

    if actual_shape != expected_shape:
        raise ValueError(
            "The uploaded TFLite model does not match the new API preprocessing. "
            f"Expected input shape {expected_shape}, got {actual_shape}. "
            "Make sure Render is using sign_language_video_model_112.tflite."
        )

    output_class_count = int(output_details[0]["shape"][-1])
    if output_class_count != len(index_to_label):
        raise ValueError(
            f"Model has {output_class_count} output classes, but label map has "
            f"{len(index_to_label)} entries. Upload the matching label_map_112.json."
        )

    print("Model loaded successfully.")


@app.on_event("startup")
def startup_event():
    load_model()


# ---------------------------------------------------------------------
# Video preprocessing
# ---------------------------------------------------------------------

def video_to_model_input(video_path: str) -> np.ndarray:
    """Match the notebook preprocessing: first 60 frames, RGB, 112x112."""
    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise ValueError("Could not open the uploaded video.")

    frames = []
    try:
        while len(frames) < SEQUENCE_LENGTH:
            success, frame = capture.read()
            if not success:
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            frames.append(frame)
    finally:
        capture.release()

    if len(frames) < SEQUENCE_LENGTH:
        raise ValueError(
            f"The video contains only {len(frames)} readable frames. "
            f"At least {SEQUENCE_LENGTH} frames are required."
        )

    # Training pipeline converts uint8 frames to float32 and divides by 255.
    video_array = np.asarray(frames, dtype=np.float32) / 255.0
    return np.expand_dims(video_array, axis=0)


def prepare_input_for_interpreter(video_batch: np.ndarray) -> np.ndarray:
    """Prepare float input or quantize if the exported model uses integer input."""
    detail = input_details[0]
    target_dtype = detail["dtype"]

    if np.issubdtype(target_dtype, np.floating):
        return video_batch.astype(target_dtype, copy=False)

    scale, zero_point = detail["quantization"]
    if scale <= 0:
        raise ValueError("Invalid quantization scale for the model input.")

    quantized = np.round(video_batch / scale + zero_point)
    limits = np.iinfo(target_dtype)
    return np.clip(quantized, limits.min, limits.max).astype(target_dtype)


def dequantize_output(output: np.ndarray) -> np.ndarray:
    detail = output_details[0]
    if np.issubdtype(output.dtype, np.integer):
        scale, zero_point = detail["quantization"]
        if scale > 0:
            return (output.astype(np.float32) - zero_point) * scale
    return output.astype(np.float32, copy=False)


# ---------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Sign Language Detection API is running",
        "input_resolution": "112x112",
        "frames_per_video": SEQUENCE_LENGTH,
        "classes": len(index_to_label),
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if interpreter is not None else "starting",
        "model_loaded": interpreter is not None,
        "classes": len(index_to_label),
        "input_shape": (
            input_details[0]["shape"].tolist() if input_details else None
        ),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    temporary_video_path = None
    video_batch = None
    prediction = None

    try:
        # Save the uploaded video to a temporary file.
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temporary_video_path = temp_file.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                temp_file.write(chunk)

        if os.path.getsize(temporary_video_path) == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        video_batch = video_to_model_input(temporary_video_path)
        model_input = prepare_input_for_interpreter(video_batch)

        # Prevent simultaneous predictions from multiplying peak RAM usage.
        with prediction_lock:
            interpreter.set_tensor(input_details[0]["index"], model_input)
            interpreter.invoke()
            raw_output = interpreter.get_tensor(output_details[0]["index"])

        probabilities = dequantize_output(raw_output)[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
        predicted_label = index_to_label.get(
            predicted_index, f"class_{predicted_index}"
        )

        prediction = {
            "predicted_class": predicted_label,
            "class_index": predicted_index,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),
        }

        del model_input, raw_output, probabilities
        return prediction

    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        print("Prediction error:", repr(error))
        raise HTTPException(
            status_code=500,
            detail="Video prediction failed. Check the Render logs for details.",
        )
    finally:
        await file.close()

        if temporary_video_path and os.path.exists(temporary_video_path):
            os.remove(temporary_video_path)

        if video_batch is not None:
            del video_batch

        gc.collect()
