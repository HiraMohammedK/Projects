import gc
import json
import os
import tempfile
import threading
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

# Keep CPU/RAM use small on tiny hosting instances.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------
# Render's native runtime has no libGLESv2 / libEGL, which MediaPipe's native
# library needs and we cannot apt-get. So on first start we download the three
# small Debian packages ourselves, unpack them next to this file, and preload
# them before MediaPipe is used. Nothing to configure on Render.
# ---------------------------------------------------------------------
import ctypes
import io
import tarfile

_GL_ROOT = Path(__file__).resolve().parent / "libs" / "root"
_GL_DIR = _GL_ROOT / "usr" / "lib" / "x86_64-linux-gnu"
_GL_VERSION = "1.6.0-1"  # libglvnd in Debian 12 "bookworm" (Render's OS)
_GL_PACKAGES = ("libglvnd0", "libgles2", "libegl1")
_GL_MIRRORS = ("https://deb.debian.org/debian", "https://ftp.debian.org/debian")


def _extract_deb(data: bytes, dest: Path) -> None:
    """Unpack a .deb (an 'ar' archive holding data.tar.*) without dpkg/root."""
    if data[:8] != b"!<arch>\n":
        raise ValueError("not a .deb file")
    pos = 8
    while pos + 60 <= len(data):
        header = data[pos:pos + 60]
        name = header[:16].decode("ascii", "replace").strip()
        size = int(header[48:58].decode("ascii").strip())
        pos += 60
        member = data[pos:pos + size]
        pos += size + (size % 2)
        if name.startswith("data.tar"):
            with tarfile.open(fileobj=io.BytesIO(member), mode="r:*") as tar:
                try:
                    tar.extractall(dest, filter="data")
                except TypeError:  # Python without extraction filters
                    tar.extractall(dest)
            return
    raise ValueError("no data.tar member found in .deb")


def ensure_gl_libs() -> None:
    if not (_GL_DIR / "libGLESv2.so.2").exists():
        _GL_ROOT.mkdir(parents=True, exist_ok=True)
        for pkg in _GL_PACKAGES:
            filename = f"{pkg}_{_GL_VERSION}_amd64.deb"
            for mirror in _GL_MIRRORS:
                url = f"{mirror}/pool/main/libg/libglvnd/{filename}"
                try:
                    print("Downloading", filename, "...", flush=True)
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        _extract_deb(resp.read(), _GL_ROOT)
                    break
                except Exception as err:
                    print("  failed:", url, "-", repr(err), flush=True)
    if _GL_DIR.is_dir():
        for name in ("libGLdispatch.so.0", "libGLESv2.so.2", "libEGL.so.1"):
            try:
                ctypes.CDLL(str(_GL_DIR / name), mode=ctypes.RTLD_GLOBAL)
            except OSError as err:
                print("Could not preload", name, "-", err, flush=True)


try:
    ensure_gl_libs()
except Exception as _err:  # never block startup; MediaPipe will report if still missing
    print("GL library setup skipped:", repr(_err), flush=True)

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

cv2.setNumThreads(1)

# ---------------------------------------------------------------------
# Configuration  (T and feature layout must match the Kaggle notebook)
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Use sign_model.keras (default) or sign_model.tflite - chosen by file extension.
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "sign_model.keras")))
LABEL_MAP_PATH = Path(os.getenv("LABEL_MAP_PATH", str(BASE_DIR / "label_map_final.json")))

# Upload sign_model.keras and label_map.json (from the SAME Kaggle run) to this
# GitHub folder, or set MODEL_URL / LABEL_MAP_URL on Render.
_REPO = ("https://raw.githubusercontent.com/HiraMohammedK/Projects/main/"
         "Word%20Sign%20Language%20Detection/")
MODEL_URL = os.getenv("MODEL_URL", _REPO + MODEL_PATH.name)
LABEL_MAP_URL = os.getenv("LABEL_MAP_URL", _REPO + LABEL_MAP_PATH.name)

# Only used when the installed MediaPipe has no legacy `mp.solutions.holistic`.
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
HAND_PATH = BASE_DIR / "hand_landmarker.task"
POSE_PATH = BASE_DIR / "pose_landmarker_lite.task"

T = 30                 # frames per video fed to the model
FEAT_DIM = 176         # 21*3 + 21*3 + 25*2
IN_DIM = FEAT_DIM * 2  # landmarks + frame-to-frame motion
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

HAS_LEGACY = hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")

# ---------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------

model = None            # Keras model, or
interpreter = None      # TFLite interpreter
input_details = None
output_details = None
index_to_label = {}
detector = None
prediction_lock = threading.Lock()   # MediaPipe + model are not thread-safe


# ---------------------------------------------------------------------
# Download helpers / label map
# ---------------------------------------------------------------------

def download_if_missing(path: Path, url: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        print(f"Using existing file: {path.name}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    print(f"Downloading {path.name}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty: {path.name}")
        tmp.replace(path)
        print(f"Downloaded {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def load_label_map(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        # notebook format {class_name: class_index}; also accept {"0": "name"}
        mapping = {}
        for k, v in raw.items():
            if isinstance(v, int):
                mapping[int(v)] = str(k)
            elif str(k).isdigit():
                mapping[int(k)] = str(v)
    elif isinstance(raw, list):
        mapping = {i: str(n) for i, n in enumerate(raw)}
    else:
        raise ValueError("label_map.json must contain a JSON object or list.")

    if not mapping:
        raise ValueError("The label map is empty.")
    return mapping


# ---------------------------------------------------------------------
# Landmark extraction (same logic as the notebook)
# ---------------------------------------------------------------------

def _arr(lms):
    return np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32).flatten()


class Detector:
    """detect(rgb) -> (left_hand[63], right_hand[63], pose[25,2] or None)"""

    def __init__(self):
        self.legacy = HAS_LEGACY
        if self.legacy:
            self.h = None
            self.reset()
        else:
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
            self.hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mpp.BaseOptions(model_asset_path=str(HAND_PATH)),
                    num_hands=2))
            self.pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mpp.BaseOptions(model_asset_path=str(POSE_PATH))))

    def reset(self):
        # Legacy Holistic keeps tracking state between frames; start every video
        # fresh so one request can never influence the next.
        if self.legacy:
            if self.h is not None:
                self.h.close()
            self.h = mp.solutions.holistic.Holistic(
                static_image_mode=False, model_complexity=0)

    def detect(self, rgb):
        left = np.zeros(63, np.float32)
        right = np.zeros(63, np.float32)
        pose = None
        if self.legacy:
            r = self.h.process(rgb)
            if r.left_hand_landmarks:
                left = _arr(r.left_hand_landmarks.landmark)
            if r.right_hand_landmarks:
                right = _arr(r.right_hand_landmarks.landmark)
            if r.pose_landmarks:
                pose = np.array([[p.x, p.y] for p in r.pose_landmarks.landmark[:25]],
                                dtype=np.float32)
        else:
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(rgb))
            hr = self.hand.detect(img)
            for lms, hd in zip(hr.hand_landmarks, hr.handedness):
                if hd[0].category_name == "Left":
                    left = _arr(lms)
                else:
                    right = _arr(lms)
            pr = self.pose.detect(img)
            if pr.pose_landmarks:
                pose = np.array([[p.x, p.y] for p in pr.pose_landmarks[0][:25]],
                                dtype=np.float32)
        return left, right, pose


def frame_features(left, right, pose):
    if pose is not None:
        center = (pose[11] + pose[12]) / 2.0
        scale = float(np.linalg.norm(pose[11] - pose[12])) + 1e-6
        pose_n = ((pose - center) / scale).flatten()
    else:
        center = np.zeros(2, dtype=np.float32)
        scale = 1.0
        pose_n = np.zeros(50, dtype=np.float32)

    def norm_hand(h):
        if not np.any(h):
            return h
        h = h.reshape(21, 3).copy()
        h[:, :2] = (h[:, :2] - center) / scale
        return h.flatten()

    return np.concatenate([norm_hand(left), norm_hand(right), pose_n]).astype(np.float32)


def add_motion(x):
    d = np.diff(x, axis=0, prepend=x[:1])
    return np.concatenate([x, d], axis=-1)


def _count_frames(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 1:  # some containers (webm, phone recordings) do not report a count
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def video_to_features(video_path: str, det: Detector, mirror: bool = False):
    """Returns (T x 176 features, fraction of sampled frames that show a hand)."""
    n = _count_frames(video_path)
    if n < 1:
        raise ValueError("Could not read any frames from the uploaded video.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    wanted = set(np.linspace(0, n - 1, T).astype(int).tolist())
    feats, hand_flags, i = [], [], 0
    det.reset()
    try:
        while True:
            if not cap.grab():
                break
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    frame = cv2.resize(frame, (256, 256))
                    left, right, pose = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    feats.append(frame_features(left, right, pose))
                    hand_flags.append(bool(np.any(left) or np.any(right)))
            i += 1
    finally:
        cap.release()

    if not feats:
        raise ValueError("Could not read any frames from the uploaded video.")
    while len(feats) < T:  # pad short videos with the last frame
        feats.append(feats[-1])
        hand_flags.append(hand_flags[-1])
    return np.stack(feats[:T]), float(np.mean(hand_flags[:T]))


# ---------------------------------------------------------------------
# Model loading / inference
# ---------------------------------------------------------------------

def load_model() -> None:
    global model, interpreter, input_details, output_details, index_to_label, detector

    print("Downloading/checking model and label files...")
    download_if_missing(MODEL_PATH, MODEL_URL)
    download_if_missing(LABEL_MAP_PATH, LABEL_MAP_URL)
    if not HAS_LEGACY:
        download_if_missing(HAND_PATH, HAND_URL)
        download_if_missing(POSE_PATH, POSE_URL)

    index_to_label = load_label_map(LABEL_MAP_PATH)
    print(f"Classes loaded: {len(index_to_label)}")

    if MODEL_PATH.suffix.lower() == ".tflite":
        print("Loading TensorFlow Lite model...")
        interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH), num_threads=1)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        in_shape = input_details[0]["shape"].tolist()
        n_out = int(output_details[0]["shape"][-1])
    else:
        print("Loading Keras model...")
        model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
        in_shape = [1, *model.input_shape[1:]]
        n_out = int(model.output_shape[-1])

    expected = [1, T, IN_DIM]
    print("Model input shape:", in_shape, "| classes:", n_out)
    if in_shape != expected:
        raise ValueError(
            f"Model input shape {in_shape} does not match the landmark pipeline "
            f"{expected}. Use the model trained by the landmark notebook."
        )
    if n_out != len(index_to_label):
        raise ValueError(
            f"Model has {n_out} output classes but the label map has "
            f"{len(index_to_label)}. Upload the label_map.json from the same run."
        )

    print("MediaPipe backend:",
          "legacy Holistic" if HAS_LEGACY else "Tasks API (Hand + Pose)")
    detector = Detector()

    # warm-up
    run_model(np.zeros((1, T, IN_DIM), np.float32))
    print("Model loaded successfully.")


def run_model(x: np.ndarray) -> np.ndarray:
    if model is not None:
        return model(x, training=False).numpy()[0]

    detail = input_details[0]
    dtype = detail["dtype"]
    if not np.issubdtype(dtype, np.floating):
        scale, zero = detail["quantization"]
        q = np.round(x / scale + zero)
        info = np.iinfo(dtype)
        x = np.clip(q, info.min, info.max).astype(dtype)
    else:
        x = x.astype(dtype, copy=False)
    interpreter.set_tensor(detail["index"], x)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]["index"])
    if np.issubdtype(out.dtype, np.integer):
        scale, zero = output_details[0]["quantization"]
        if scale > 0:
            out = (out.astype(np.float32) - zero) * scale
    return out.astype(np.float32, copy=False)[0]


def predict_video_file(video_path: str, mirror: bool) -> dict:
    with prediction_lock:
        feats, hand_fraction = video_to_features(video_path, detector, mirror)
        if hand_fraction == 0.0:
            raise ValueError(
                "No hands were detected in the video. Make sure the hands and "
                "upper body are clearly visible."
            )
        probs = run_model(add_motion(feats)[None].astype(np.float32))

    order = probs.argsort()[::-1][:3]
    top = [
        {"class": index_to_label.get(int(i), f"class_{int(i)}"),
         "confidence": round(float(probs[i]), 4)}
        for i in order
    ]
    best = int(order[0])
    conf = float(probs[best])
    return {
        "predicted_class": index_to_label.get(best, f"class_{best}"),
        "class_index": best,
        "confidence": conf,
        "confidence_percent": round(conf * 100, 2),
        "top3": top,
        "hands_detected_fraction": round(hand_fraction, 2),
    }


# ---------------------------------------------------------------------
# API
# ---------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Sign Language Detection API", lifespan=lifespan)


@app.get("/")
def home():
    return {
        "message": "Sign Language Detection API is running",
        "pipeline": "MediaPipe landmarks + BiGRU",
        "frames_per_video": T,
        "classes": len(index_to_label),
    }


@app.get("/health")
def health():
    loaded = model is not None or interpreter is not None
    return {
        "status": "healthy" if loaded else "starting",
        "model_loaded": loaded,
        "classes": len(index_to_label),
        "mediapipe_backend": "legacy" if HAS_LEGACY else "tasks",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), mirror: bool = False):
    """Upload a video. Set ?mirror=true if it was recorded with a front/selfie
    camera that mirrors the image (training videos were not mirrored)."""
    if detector is None or (model is None and interpreter is None):
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        size = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video is larger than {MAX_UPLOAD_MB} MB.")
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        # heavy CPU work off the event loop so /health stays responsive
        return await run_in_threadpool(predict_video_file, tmp_path, mirror)

    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        print("Prediction error:", repr(error))
        raise HTTPException(
            status_code=500,
            detail="Video prediction failed. Check the server logs for details.",
        )
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        gc.collect()
