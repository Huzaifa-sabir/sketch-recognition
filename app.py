"""
Sketch Recognition — Streamlit app.

Upload a picture of a sketch (a clean digital drawing or a phone photo of a
drawing on paper) and the trained ANN shows the name of the thing.

Classes: apple, cat, house, tree, car, fish, star, clock, umbrella, bicycle
Model:   Input(784) -> Dense(256, ReLU) -> Dropout(0.2)
                      -> Dense(128, ReLU) -> Dropout(0.2) -> Dense(10, Softmax)
Weights: model_weights.npz (trained by train.py on Google Quick, Draw!)

Run locally:  streamlit run app.py
Deploy:       push this folder to GitHub, then deploy app.py on
              https://share.streamlit.io (see DEPLOY_STREAMLIT.md)
"""

import io
import json
import os

import numpy as np
import streamlit as st
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:  # photo mode falls back to digital preprocessing
    HAS_CV2 = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = [
    "apple", "cat", "house", "tree", "car",
    "fish", "star", "clock", "umbrella", "bicycle",
]
EMOJI = {
    "apple": "🍎", "cat": "🐱", "house": "🏠", "tree": "🌳", "car": "🚗",
    "fish": "🐟", "star": "⭐", "clock": "🕐", "umbrella": "☂️", "bicycle": "🚲",
}


# ---------------------------------------------------------------------------
# Model (NumPy forward pass — no TensorFlow needed on Streamlit Cloud)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    data = np.load(os.path.join(BASE_DIR, "model_weights.npz"))
    return {k: data[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}


@st.cache_data
def load_metrics():
    path = os.path.join(BASE_DIR, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def predict_proba(weights, x784):
    """x784: float array shape (784,), values 0..1 (white sketch on black)."""
    a1 = np.maximum(x784 @ weights["W1"] + weights["b1"], 0)
    a2 = np.maximum(a1 @ weights["W2"] + weights["b2"], 0)
    z = a2 @ weights["W3"] + weights["b3"]
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ---------------------------------------------------------------------------
# Image preprocessing: any uploaded picture -> 28x28 white-on-black sketch
# (adapted from sketch_recognition.py)
# ---------------------------------------------------------------------------

def flatten_alpha(img):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg.convert("RGB")
    return img.convert("RGB")


def center_and_normalize(crop, target_size=28, inner_size=22, dilate=False):
    """Resize cropped white-on-black sketch, centered on a 28x28 canvas."""
    h, w = crop.shape
    if dilate and HAS_CV2:
        k = max(3, int(round(max(h, w) / 48)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        crop = cv2.dilate(crop.astype(np.uint8), kernel, iterations=1).astype(np.float32)
    elif max(h, w) > 80 and HAS_CV2:
        crop = cv2.dilate(crop.astype(np.uint8),
                          np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)

    scale = inner_size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = Image.fromarray(crop.astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS)

    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = np.array(resized, dtype=np.uint8)

    cf = canvas.astype(np.float32)
    if cf.max() > 0:
        cf = np.clip((cf / cf.max()) * 255.0, 0, 255)
    return (cf.reshape(-1) / 255.0).astype(np.float32), cf.astype(np.uint8)


def preprocess_digital(img, rotate=0):
    """Clean digital drawings (black-on-white or white-on-black)."""
    arr = np.array(flatten_alpha(img).convert("L"), dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(border) > 127:
        arr = 255.0 - arr
    arr = np.where(arr > 25, arr, 0.0)
    if arr.max() > 0:
        arr = np.clip((arr / arr.max()) * 255.0, 0, 255)
    if rotate != 0:
        arr = np.array(
            Image.fromarray(arr.astype(np.uint8)).rotate(rotate, expand=True, fillcolor=0),
            dtype=np.float32)
    mask = arr > 20
    if not np.any(mask):
        return np.zeros(784, np.float32), np.zeros((28, 28), np.uint8)
    rmin, rmax = np.where(np.any(mask, axis=1))[0][[0, -1]]
    cmin, cmax = np.where(np.any(mask, axis=0))[0][[0, -1]]
    return center_and_normalize(arr[rmin:rmax + 1, cmin:cmax + 1], dilate=False)


def preprocess_photo(img, rotate=0, min_area=300):
    """Phone photos of pen/pencil drawings: removes shadows and specks."""
    if not HAS_CV2:
        return preprocess_digital(img, rotate=rotate)
    gray = np.array(flatten_alpha(img).convert("L"))
    # Scale the cleaning to the photo size (tested on simulated phone
    # photos: 75/80 correct vs 64/80 with fixed small parameters)
    h, w = gray.shape
    block = int(min(151, max(41, min(h, w) // 8)))
    block += (block % 2 == 0)  # blockSize must be odd
    min_area = max(min_area, int(0.002 * h * w))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=block, C=18)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    clean = np.zeros_like(bw)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == lbl] = 255
    if rotate != 0:
        clean = np.array(Image.fromarray(clean).rotate(rotate, expand=True, fillcolor=0))
    ys, xs = np.where(clean > 0)
    if len(ys) == 0:
        return np.zeros(784, np.float32), np.zeros((28, 28), np.uint8)
    crop = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    return center_and_normalize(crop, dilate=True)


def predict_image(weights, img, mode="auto", rotate=0):
    """Return (label, confidence, probs, preview28, mode_used)."""
    if mode == "digital":
        x, preview = preprocess_digital(img, rotate=rotate)
        probs = predict_proba(weights, x)
        used = "digital"
    elif mode == "photo":
        x, preview = preprocess_photo(img, rotate=rotate)
        probs = predict_proba(weights, x)
        used = "photo"
    else:  # auto: pick cleaning from the background, not from confidence
        # (photo cleaning can distort a clean digital sketch into a wrong
        # but confident answer, so max-confidence is not a safe selector)
        gray = np.array(flatten_alpha(img).convert("L"), dtype=np.float32)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        bg_level, bg_std = float(np.median(border)), float(border.std())
        looks_like_photo = (127 < bg_level < 235) or bg_std > 8
        first, second = ("photo", "digital") if looks_like_photo else ("digital", "photo")
        results = {}
        for m in (first, second):
            x, preview_m = (preprocess_photo if m == "photo"
                            else preprocess_digital)(img, rotate=rotate)
            results[m] = (predict_proba(weights, x), preview_m)
        probs, preview = results[first]
        used = first
        if probs.max() < 0.40 and results[second][0].max() > probs.max():
            probs, preview = results[second]
            used = second
    top = int(np.argmax(probs))
    return CLASSES[top], float(probs[top]), probs, preview, used


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Sketch Recognition (ANN)", page_icon="✏️",
                       layout="centered")
    weights = load_model()
    metrics = load_metrics()
    test_acc = metrics.get("test_accuracy")

    st.title("✏️ Sketch Recognition")
    st.write(
        "Upload a picture of a sketch and the trained **ANN model** will tell "
        "you the name of the thing. It knows 10 things: "
        + ", ".join(f"{EMOJI[c]} {c}" for c in CLASSES) + "."
    )
    if test_acc:
        st.caption(
            f"Model: 784 → 256 → 128 → 10 ANN, trained on 250,000 Google "
            f"Quick, Draw! sketches. **Test accuracy: {test_acc * 100:.2f}%** "
            f"on {metrics.get('test_samples', 50000):,} unseen sketches."
        )

    with st.sidebar:
        st.header("Settings")
        mode_label = st.radio(
            "Picture type",
            ["Auto (recommended)", "Digital sketch", "Photo of drawing on paper"],
            help="Auto tries both cleanings and keeps the more confident result.",
        )
        mode = {"Auto (recommended)": "auto", "Digital sketch": "digital",
                "Photo of drawing on paper": "photo"}[mode_label]
        rotate = st.slider("Straighten (rotate degrees)", -45, 45, 0,
                           help="Use if the drawing in the photo is tilted.")
        st.divider()
        st.write("**Tips for a good result**")
        st.write("- Draw one thing, big, in the middle of the page\n"
                 "- Dark pen/pencil on plain white paper\n"
                 "- Fill the photo frame with the drawing")

    uploaded = st.file_uploader(
        "Upload a sketch picture (PNG / JPG)",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
    )

    sample_dir = os.path.join(BASE_DIR, "sample_sketches")
    samples = sorted(os.listdir(sample_dir)) if os.path.isdir(sample_dir) else []
    sample_choice = None
    if samples:
        with st.expander("No picture handy? Try a sample sketch"):
            sample_choice = st.selectbox(
                "Sample sketch", ["— none —"] + samples)
            if sample_choice == "— none —":
                sample_choice = None

    img = None
    if uploaded is not None:
        img = Image.open(io.BytesIO(uploaded.getvalue()))
    elif sample_choice:
        img = Image.open(os.path.join(sample_dir, sample_choice))

    if img is None:
        st.info("👆 Upload a picture above — for example a drawing of a cat, "
                "a house, or a bicycle — and the name will appear here.")
    else:
        label, conf, probs, preview, used = predict_image(
            weights, img, mode=mode, rotate=rotate)

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Your picture", use_container_width=True)
        with col2:
            preview_big = Image.fromarray(preview).resize(
                (280, 280), Image.Resampling.NEAREST)
            st.image(preview_big,
                     caption=f"What the model sees (28×28, {used} mode)",
                     use_container_width=True)

        if conf < 0.40:
            st.warning(
                f"🤔 Not sure — closest match is **{EMOJI[label]} {label}** "
                f"({conf * 100:.1f}%). It may not be one of the 10 things, "
                "or the drawing needs to be bigger / clearer.")
        else:
            st.success(f"## {EMOJI[label]} This is a **{label}**")
            st.write(f"Confidence: **{conf * 100:.1f}%**")

        st.write("**Top 3 guesses**")
        order = np.argsort(probs)[::-1][:3]
        for i in order:
            st.write(f"{EMOJI[CLASSES[i]]} {CLASSES[i]} — {probs[i] * 100:.1f}%")
            st.progress(float(probs[i]))

        with st.expander("All 10 class probabilities"):
            for i in np.argsort(probs)[::-1]:
                st.write(f"{CLASSES[i]}: {probs[i] * 100:.2f}%")

    with st.expander("📊 Model performance (for the teacher)"):
        if test_acc:
            st.write(
                f"- **Test accuracy: {test_acc * 100:.2f}%** on "
                f"{metrics.get('test_samples', 0):,} unseen sketches "
                f"(target > 90%)\n"
                f"- Training: {metrics.get('train_samples', 0):,} sketches, "
                f"validation: {metrics.get('validation_samples', 0):,}\n"
                f"- Architecture: {metrics.get('architecture', '')}\n"
                f"- Dataset: {metrics.get('dataset', '')}"
            )
            per_class = metrics.get("per_class", {})
            if per_class:
                st.table({
                    "Class": list(per_class.keys()),
                    "Precision": [f"{v['precision']:.3f}" for v in per_class.values()],
                    "Recall": [f"{v['recall']:.3f}" for v in per_class.values()],
                    "F1-score": [f"{v['f1-score']:.3f}" for v in per_class.values()],
                })
        chart = os.path.join(BASE_DIR, "evaluation_report.png")
        if os.path.exists(chart):
            st.image(chart, caption="Accuracy / loss curves and confusion matrix",
                     use_container_width=True)


if __name__ == "__main__":
    main()
