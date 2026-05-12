"""
inference.py - Backend inference module for Cheque Signature Verification System
Integrates: YOLOv8 (signature detection) + SiameseSignatureNet (verification)
"""

import os, math, torch, cv2, numpy as np, base64
from pathlib import Path
from PIL import Image
from torchvision import transforms
from scipy.fft import fft2, fftshift
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.cluster import KMeans

# ─────────────────────────── DEVICE ─────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────── WEIGHT PATHS ────────────────────────────────────
BASE_DIR       = Path(__file__).parent
YOLO_WEIGHTS   = BASE_DIR / "output" / "kaggle" / "working" / "runs" / "detect" / "train" / "weights" / "best.pt"
SIG_WEIGHTS    = BASE_DIR / "best_model.pth"
DIST_THRESH    = 0.1   # ≤ threshold → Genuine

# ─────────────────────────── FEATURE EXTRACTORS ──────────────────────────────
def extract_frequency_features(img_arr):
    fft_img   = fft2(img_arr)
    fft_sh    = fftshift(fft_img)
    magnitude = np.log(np.abs(fft_sh) + 1)
    center    = np.array(magnitude.shape) // 2
    y, x      = np.ogrid[:magnitude.shape[0], :magnitude.shape[1]]
    mask      = (x - center[1])**2 + (y - center[0])**2
    max_r     = min(center)
    bw        = max_r // 8
    bands     = [np.mean(magnitude[(mask >= (i*bw)**2) & (mask < ((i+1)*bw)**2)]) for i in range(8)]
    return np.array(bands)

def extract_gabor_features(img_arr):
    features, freqs, angles = [], [0.1, 0.3, 0.5], [0, 45, 90, 135]
    for freq in freqs:
        for angle in angles:
            kernel   = cv2.getGaborKernel((21,21), 5, np.radians(angle), 2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(img_arr.astype(np.float32), cv2.CV_8UC3, kernel)
            features.extend([np.mean(np.abs(filtered)), np.std(filtered)])
    return np.array(features)

def extract_hu_moments(img_arr):
    m  = cv2.moments(img_arr)
    hu = cv2.HuMoments(m).flatten()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

def extract_texture_features(img_arr):
    kernel = np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]])
    edges  = cv2.filter2D(img_arr.astype(np.float32), -1, kernel)
    gx     = cv2.Sobel(img_arr, cv2.CV_64F, 1, 0, ksize=3)
    gy     = cv2.Sobel(img_arr, cv2.CV_64F, 0, 1, ksize=3)
    gm     = np.sqrt(gx**2 + gy**2)
    return np.array([np.mean(edges), np.std(edges), np.mean(gm), np.std(gm),
                     np.percentile(gm, 25), np.percentile(gm, 75)])

# ─────────────────────────── BASE64 HELPER ──────────────────────────────────
def _to_b64(img_gray_or_bgr: np.ndarray, is_gray=True) -> str:
    """Encode a numpy image array to a base64 PNG data-URI."""
    enc_img = img_gray_or_bgr if not is_gray else img_gray_or_bgr
    ok, buf  = cv2.imencode('.png', enc_img)
    if not ok:
        return ''
    return 'data:image/png;base64,' + base64.b64encode(buf).decode()


# ─────────────────────────── PREPROCESSING (matches training exactly) ─────────
def improved_preprocess_from_array(img_gray, target_size=224):
    """
    Same as improved_preprocess() in the training notebook, but accepts a
    numpy uint8 grayscale array instead of a file path.
    Returns (img_tensor [3,224,224], feat_tensor [45], final_canvas [224,224 uint8])
    """
    blur   = cv2.GaussianBlur(img_gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    cnts, _ = cv2.findContours(255 - thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if cnts:
        valid = [c for c in cnts if cv2.contourArea(c) > 50]
        if valid:
            all_pts  = np.vstack(valid)
            x, y, w, h = cv2.boundingRect(all_pts)
            pad = 20
            x  = max(0, x - pad);  y  = max(0, y - pad)
            w  = min(img_gray.shape[1] - x, w + 2*pad)
            h  = min(img_gray.shape[0] - y, h + 2*pad)
            cropped = img_gray[y:y+h, x:x+w]
        else:
            cropped = img_gray
    else:
        norm   = img_gray / 255.0
        coords = np.column_stack(np.where(norm < 0.98))
        if coords.size == 0:
            cropped = img_gray
        else:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            cropped = img_gray[y_min:y_max+1, x_min:x_max+1]

    h_, w_ = cropped.shape
    ar      = w_ / h_
    if ar > 1:
        nw, nh = target_size, int(target_size / ar)
    else:
        nh, nw = target_size, int(target_size * ar)

    resized   = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)
    final_img = np.ones((target_size, target_size), dtype=np.uint8) * 255
    sy        = (target_size - nh) // 2
    sx        = (target_size - nw) // 2
    final_img[sy:sy+nh, sx:sx+nw] = resized

    pil_img  = Image.fromarray(final_img)
    tf       = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3,1,1) if x.shape[0]==1 else x),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    img_tensor = tf(pil_img)

    feat = np.concatenate([
        extract_frequency_features(final_img),   # 8
        extract_gabor_features(final_img),        # 24
        extract_hu_moments(final_img),            # 7
        extract_texture_features(final_img)       # 6
    ])   # total: 45
    feat_tensor = torch.tensor(feat, dtype=torch.float32)
    # return tensor, feat, AND the final canvas so callers can visualise it
    return img_tensor, feat_tensor, final_img


def cedar_normalise_bgr(img_bgr: np.ndarray):
    """
    Apply CEDAR-style colour normalisation (from preprocess.py) to a BGR array.
    Returns (gray uint8, cedar_gray uint8) — the denoised grayscale AND a
    copy kept for visualisation.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pixels  = img_rgb.reshape((-1, 3))

    small   = cv2.resize(img_rgb, (200, 200))
    kmeans  = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(small.reshape((-1, 3)))

    _, counts  = np.unique(kmeans.labels_, return_counts=True)
    sorted_idx = np.argsort(counts)[::-1]
    dom        = kmeans.cluster_centers_[sorted_idx]
    bg_color   = dom[0]
    fg_color   = dom[1] if len(dom) > 1 else bg_color

    dist_fg  = np.linalg.norm(pixels - fg_color, axis=1)
    dist_bg  = np.linalg.norm(pixels - bg_color, axis=1)
    new_img  = np.ones_like(pixels) * 253
    mask     = (dist_fg + 40 < dist_bg)
    new_img[mask] = [80,80,80]

    cedar_bgr = cv2.cvtColor(new_img.reshape(img_rgb.shape).astype('uint8'),
                              cv2.COLOR_RGB2BGR)
    denoised      = cv2.fastNlMeansDenoisingColored(cedar_bgr, None, 21, 30, 7, 41)
    gray          = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    cedar_vis     = gray.copy()   # grayscale view of the CEDAR output for UI
    return gray, cedar_vis


def preprocess_image_path(path: str):
    """
    Load from file path → CEDAR normalise → improved_preprocess.
    Returns (img_tensor, feat_tensor, step1_b64, step2_b64, step3_b64).
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return preprocess_bgr_array(img)


def preprocess_bgr_array(img_bgr: np.ndarray):
    """
    Same as preprocess_image_path() but from a BGR numpy array.
    Also returns intermediate images for visual debugging:
      step1 = raw crop (BGR)
      step2 = after CEDAR normalisation (grayscale)
      step3 = final 224×224 canvas (grayscale)
    Returns (img_tensor, feat_tensor, step1_b64, step2_b64, step3_b64).
    """
    step1_b64 = _to_b64(img_bgr, is_gray=False)          # raw YOLO crop
    gray, cedar_vis = cedar_normalise_bgr(img_bgr)
    step2_b64 = _to_b64(cedar_vis)                        # after CEDAR
    img_tensor, feat_tensor, final_canvas = improved_preprocess_from_array(gray)
    step3_b64 = _to_b64(final_canvas)                     # 224×224 canvas
    return img_tensor, feat_tensor, step1_b64, step2_b64, step3_b64


# ─────────────────────────── MODEL ARCHITECTURE ──────────────────────────────
class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=16):
        super().__init__()
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class CrossModalTransformerBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model); self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model*4), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_model*4, d_model), nn.Dropout(dropout))

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.ff(x))


class SqueezeExciteTokenGate(nn.Module):
    def __init__(self, n_tokens, reduction=2):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(n_tokens, max(1, n_tokens//reduction)), nn.ReLU(),
                                  nn.Linear(max(1, n_tokens//reduction), n_tokens), nn.Sigmoid())

    def forward(self, x):
        score  = x.mean(dim=-1)
        weight = self.gate(score)
        return x * weight.unsqueeze(-1)


class MultiStreamEncoder(nn.Module):
    SPLITS = {'fft':(0,8),'gabor':(8,32),'hu':(32,39),'texture':(39,45)}

    def __init__(self, d_model=128, dropout=0.1):
        super().__init__()
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(end-start, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
            for name, (start, end) in self.SPLITS.items()
        })

    def forward(self, feat):
        return [self.projectors[n](feat[:, s:e]) for n, (s, e) in self.SPLITS.items()]


class SwinStreamEncoder(nn.Module):
    def __init__(self, d_model=128, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features
        self.proj = nn.Sequential(nn.Linear(feat_dim,512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(512,256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(256, d_model), nn.LayerNorm(d_model))

    def forward(self, img):
        return self.proj(self.backbone(img))


class NovelCrossModalFusion(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        n_tokens = 5
        self.pos_enc         = PositionalEncoding1D(d_model, max_len=n_tokens)
        self.cross_attn_layers = nn.ModuleList([CrossModalTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.se_gate         = SqueezeExciteTokenGate(n_tokens)
        self.token_weights   = nn.Parameter(torch.ones(n_tokens))
        self.out_norm        = nn.LayerNorm(d_model)

    def forward(self, swin_token, handcrafted_tokens):
        all_tokens = torch.stack([swin_token] + handcrafted_tokens, dim=1)
        all_tokens = self.pos_enc(all_tokens)
        for layer in self.cross_attn_layers:
            all_tokens = layer(all_tokens)
        all_tokens = self.se_gate(all_tokens)
        w = F.softmax(self.token_weights, dim=0).view(1,-1,1)
        fused = (all_tokens * w).sum(dim=1)
        return self.out_norm(F.normalize(fused, p=2, dim=1))


class SiameseSignatureNet(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.swin_encoder   = SwinStreamEncoder(d_model, dropout)
        self.stream_encoder = MultiStreamEncoder(d_model, dropout)
        self.fusion         = NovelCrossModalFusion(d_model, n_heads, n_layers, dropout)
        self.sim_head       = nn.Sequential(nn.Linear(d_model,64), nn.GELU(), nn.Dropout(0.1),
                                            nn.Linear(64,32), nn.GELU(), nn.Linear(32,1))

    def encode(self, img, feat):
        return self.fusion(self.swin_encoder(img), self.stream_encoder(feat))

    def forward(self, img1, img2, feat1, feat2):
        e1 = self.encode(img1, feat1); e2 = self.encode(img2, feat2)
        return e1, e2, self.sim_head(torch.abs(e1 - e2))


# ─────────────────────────── MODEL LOADER ────────────────────────────────────
_siamese_model = None
_yolo_model    = None

def load_siamese():
    global _siamese_model
    if _siamese_model is None:
        model = SiameseSignatureNet(d_model=128, n_heads=4, n_layers=2).to(DEVICE)
        ckpt  = torch.load(str(SIG_WEIGHTS), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        _siamese_model = model
    return _siamese_model

def load_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(str(YOLO_WEIGHTS))
    return _yolo_model


# ─────────────────────────── YOLO CROP ───────────────────────────────────────
def crop_signature_from_cheque(cheque_path: str) -> np.ndarray | None:
    """
    Runs YOLO on the cheque image, crops the 'signature' box.
    Returns a BGR numpy array, or None if not found.
    """
    model   = load_yolo()
    results = model.predict(cheque_path, conf=0.25, verbose=False)
    img_bgr = cv2.imread(cheque_path)
    if img_bgr is None:
        raise ValueError(f"Cannot read cheque image: {cheque_path}")

    for r in results:
        boxes = r.boxes
        for i, cls_id in enumerate(boxes.cls.tolist()):
            if int(cls_id) == 7:          # class 7 = 'signature'
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop, (x1, y1, x2, y2)
    return None, None


# ─────────────────────────── MAIN VERIFY FUNCTION ────────────────────────────
@torch.no_grad()
def verify_cheque(cheque_path: str, reference_path: str) -> dict:
    """
    Full pipeline:
      1. YOLO detects signature on cheque → crop
      2. Preprocess both crop and reference (with debug images for the crop)
      3. Siamese network computes distance
      4. Return verdict + scores + debug images
    """
    result = {
        "yolo_detected":  False,
        "signature_box":  None,
        "distance":       None,
        "similarity":     None,
        "verdict":        None,
        "error":          None,
        # Debug preview images (base64 PNG data-URIs)
        "img_crop":       None,   # raw YOLO crop
        "img_cedar":      None,   # after CEDAR normalisation
        "img_final":      None,   # 224×224 canvas fed to model
        "ref_crop":       None,
        "ref_cedar":      None,
        "ref_final":      None,
    }

    # ── Step 1: YOLO ─────────────────────────────────────────────────────────
    try:
        sig_crop, box = crop_signature_from_cheque(cheque_path)
    except Exception as e:
        result["error"] = f"YOLO error: {e}"
        return result

    if sig_crop is None:
        result["error"] = "No signature region detected by YOLO in the cheque image."
        return result

    result["yolo_detected"] = True
    result["signature_box"] = list(box)

    # ── Step 2: Preprocess ───────────────────────────────────────────────────
    try:
        # Cheque crop — full CEDAR pipeline + returns 3 debug images
        img1, feat1, b64_crop, b64_cedar, b64_final = preprocess_bgr_array(sig_crop)
        result["img_crop"]  = b64_crop
        result["img_cedar"] = b64_cedar
        result["img_final"] = b64_final

        # Reference signature
        img2, feat2, r64_crop, r64_cedar, r64_final = preprocess_image_path(reference_path)
        result["ref_crop"]  = r64_crop
        result["ref_cedar"] = r64_cedar
        result["ref_final"] = r64_final
    except Exception as e:
        result["error"] = f"Preprocessing error: {e}"
        return result

    # ── Step 3: Siamese inference ────────────────────────────────────────────
    try:
        model = load_siamese()
        img1  = img1.unsqueeze(0).to(DEVICE)
        img2  = img2.unsqueeze(0).to(DEVICE)
        feat1 = feat1.unsqueeze(0).to(DEVICE)
        feat2 = feat2.unsqueeze(0).to(DEVICE)

        e1, e2, sim = model(img1, img2, feat1, feat2)
        dist        = F.pairwise_distance(e1, e2).item()
        sim_score   = torch.sigmoid(sim).item()
    except Exception as e:
        result["error"] = f"Inference error: {e}"
        return result

    verdict = "Genuine" if dist <= DIST_THRESH else "Forged"
    result.update({
        "distance":   round(dist, 4),
        "similarity": round(sim_score, 4),
        "verdict":    verdict,
    })
    return result
