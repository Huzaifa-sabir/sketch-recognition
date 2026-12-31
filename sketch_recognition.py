"""
Sketch Recognition (ANN) — Complete 10-Class Quick, Draw! Project
=================================================================
Dataset: Google Quick, Draw! (CC BY 4.0)
https://github.com/googlecreativelab/quickdraw-dataset

Model Architecture:
    Input(784) -> Dense(256, ReLU) -> Dropout(0.2)
               -> Dense(128, ReLU) -> Dropout(0.2)
               -> Dense(10, Softmax)

Features:
    - Automatically downloads and prepares the 10 Quick, Draw! classes
    - Trains the ANN model and verifies >90% accuracy on a 50,000-image test set
    - Saves the trained model (.keras) and evaluation chart (accuracy, loss, confusion matrix)
    - Supports predicting external images (both clean digital sketches and shadowed phone photos)
    - Optional rotation straightening and confidence threshold for unknown objects

Usage:
    python sketch_recognition.py --train
    python sketch_recognition.py --predict photo.jpg --mode photo --rotate 0 --threshold 0.60
    python sketch_recognition.py --predict sketch.png --mode digital --save-preview preview.png
    python sketch_recognition.py --interactive
"""

import argparse
import os
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

CLASSES = [
    "apple", "cat", "house", "tree", "car",
    "fish", "star", "clock", "umbrella", "bicycle",
]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
DATA_DIR = "quickdraw_data"
MODEL_PATH = "sketch_ann_model.keras"
REPORT_PATH = "evaluation_report.png"
SAMPLES_PER_CLASS = 25000


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------------------------

def download_and_load_data(data_dir=DATA_DIR, samples_per_class=SAMPLES_PER_CLASS):
    """Download the 10 Quick, Draw! .npy bitmap files (if missing) and load them."""
    os.makedirs(data_dir, exist_ok=True)
    x_list, y_list = [], []

    for idx, label in enumerate(CLASSES):
        file_path = os.path.join(data_dir, f"{label}.npy")
        if not os.path.exists(file_path):
            print(f"Downloading {label}.npy ...")
            urllib.request.urlretrieve(BASE_URL.format(label), file_path)
        data = np.load(file_path)[:samples_per_class]
        x_list.append(data)
        y_list.append(np.full(len(data), idx, dtype=np.int32))
        print(f"Loaded {label:10s}: {len(data):,} samples")

    X = np.concatenate(x_list, axis=0).astype("float32") / 255.0
    y = np.concatenate(y_list, axis=0)
    return X, y


def _flatten_alpha(img):
    """Composite transparent PNG/WebP backgrounds onto solid white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg.convert("RGB")
    return img.convert("RGB")


def _center_and_normalize(crop, target_size=28, inner_size=22, dilate_for_photo=False):
    """Resize cropped white-on-black sketch preserving aspect ratio, centered on 28x28."""
    h, w = crop.shape
    if dilate_for_photo:
        k = max(3, int(round(max(h, w) / 48)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        crop = cv2.dilate(crop.astype(np.uint8), kernel, iterations=1).astype(np.float32)
    elif max(h, w) > 80:
        crop = ndimage.grey_dilation(crop, size=(3, 3))

    scale = inner_size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = Image.fromarray(crop.astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )

    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = np.array(resized, dtype=np.uint8)

    cf = canvas.astype(np.float32)
    if cf.max() > 0:
        cf = np.clip((cf / cf.max()) * 255.0, 0, 255)
    return (cf.reshape(1, -1) / 255.0).astype(np.float32), cf.astype(np.uint8)


def preprocess_digital_sketch(image_path, rotate=0):
    """Preprocess clean digital drawings (black-on-white or white-on-black)."""
    img = _flatten_alpha(Image.open(image_path))
    arr = np.array(img.convert("L"), dtype=np.float32)

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(border) > 127:
        arr = 255.0 - arr

    arr = np.where(arr > 25, arr, 0.0)
    if arr.max() > 0:
        arr = np.clip((arr / arr.max()) * 255.0, 0, 255)

    if rotate != 0:
        arr = np.array(
            Image.fromarray(arr.astype(np.uint8)).rotate(rotate, expand=True, fillcolor=0),
            dtype=np.float32,
        )

    mask = arr > 20
    if not np.any(mask):
        return np.zeros((1, 784), dtype=np.float32), np.zeros((28, 28), dtype=np.uint8)

    rmin, rmax = np.where(np.any(mask, axis=1))[0][[0, -1]]
    cmin, cmax = np.where(np.any(mask, axis=0))[0][[0, -1]]
    return _center_and_normalize(arr[rmin:rmax + 1, cmin:cmax + 1], dilate_for_photo=False)


def preprocess_photo_sketch(image_path, rotate=0, min_area=300, ignore_top_margin=0.0):
    """
    Preprocess phone photos of pen/pencil drawings on paper.
    Removes cast shadows & uneven lighting via adaptive Gaussian thresholding,
    and strips small specks, dust, or bleed-through marks.
    """
    img = _flatten_alpha(Image.open(image_path))
    gray = np.array(img.convert("L"))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=41, C=18,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    clean = np.zeros_like(bw)
    top_cut = int(gray.shape[0] * ignore_top_margin)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area and stats[lbl, cv2.CC_STAT_TOP] >= top_cut:
            clean[labels == lbl] = 255

    if rotate != 0:
        clean = np.array(Image.fromarray(clean).rotate(rotate, expand=True, fillcolor=0))

    ys, xs = np.where(clean > 0)
    if len(ys) == 0:
        return np.zeros((1, 784), dtype=np.float32), np.zeros((28, 28), dtype=np.uint8)

    crop = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    return _center_and_normalize(crop, dilate_for_photo=True)


# ---------------------------------------------------------------------------
# Model Definition, Training & Evaluation
# ---------------------------------------------------------------------------

def build_ann_model(input_dim=784, num_classes=len(CLASSES)):
    """Build the Dense ANN classifier with ReLU, Dropout(0.2), and Softmax(10)."""
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_evaluation_report(history, cm, test_acc, out_path=REPORT_PATH):
    """Save accuracy curve, loss curve, and normalized confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=150)

    axes[0].plot(history.history["accuracy"], label="Train", linewidth=2, color="#2563eb")
    axes[0].plot(history.history["val_accuracy"], label="Validation", linewidth=2, color="#16a34a")
    axes[0].axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.3, label="90% Target")
    axes[0].set_title(f"Accuracy (Test: {test_acc * 100:.2f}%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.75, 1.0)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train", linewidth=2, color="#2563eb")
    axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2, color="#ea580c")
    axes[1].set_title("Cross-Entropy Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    im = axes[2].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_xticks(range(len(CLASSES)))
    axes[2].set_yticks(range(len(CLASSES)))
    axes[2].set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    axes[2].set_yticklabels(CLASSES, fontsize=8)
    axes[2].set_title("Normalized Confusion Matrix", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            val = cm_norm[i, j]
            if val >= 0.05 or i == j:
                axes[2].text(
                    j, i, f"{val * 100:.0f}",
                    ha="center", va="center",
                    color="white" if val > 0.5 else "black",
                    fontsize=7,
                )
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved evaluation chart -> {out_path}")


def train_and_evaluate(model_path=MODEL_PATH, epochs=20, batch_size=256):
    """Run the full training and evaluation pipeline in one go."""
    print("=== Loading Quick, Draw! Dataset ===")
    X, y = download_and_load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    print("\n=== Training ANN Model ===")
    model = build_ann_model()
    model.summary()

    cb = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=cb,
        verbose=1,
    )

    print("\n=== Test Evaluation ===")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}% (Target > 90%: {'PASS' if test_acc > 0.90 else 'FAIL'})")

    y_pred = np.argmax(model.predict(X_test, batch_size=512, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

    save_evaluation_report(history, confusion_matrix(y_test, y_pred), test_acc)
    model.save(model_path)
    print(f"Saved model -> {model_path}")
    return model


# ---------------------------------------------------------------------------
# Inference on External Images & Interactive Mode
# ---------------------------------------------------------------------------

def predict_image(
    image_path,
    model=None,
    model_path=MODEL_PATH,
    mode="photo",
    rotate=0,
    confidence_threshold=0.0,
    save_preview=None,
):
    """Predict a single external image (digital sketch or phone photo)."""
    if model is None:
        model = tf.keras.models.load_model(model_path)

    if mode == "photo":
        x_in, preview = preprocess_photo_sketch(image_path, rotate=rotate)
    else:
        x_in, preview = preprocess_digital_sketch(image_path, rotate=rotate)

    probs = model.predict(x_in, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_label = CLASSES[top_idx]
    top_conf = float(probs[top_idx])

    print(f"\nImage: {image_path} (mode={mode}, rotate={rotate}°)")
    if confidence_threshold > 0 and top_conf < confidence_threshold:
        print(
            f"Result: UNKNOWN / not confidently one of the 10 classes "
            f"(closest: {top_label} at {top_conf * 100:.1f}%)"
        )
    else:
        print(f"Prediction: {top_label} ({top_conf * 100:.1f}%)")

    print("\nProbabilities:")
    for i in order:
        print(f"  {CLASSES[i]:10s}: {probs[i] * 100:6.2f}%")

    if save_preview:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), dpi=130)
        axes[0].imshow(Image.open(image_path))
        axes[0].set_title("Original Image", fontsize=10, fontweight="bold")
        axes[0].axis("off")
        axes[1].imshow(preview, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title(f"28x28 Input\n{top_label} ({top_conf * 100:.1f}%)", fontsize=10, fontweight="bold")
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(save_preview, bbox_inches="tight")
        plt.close()
        print(f"Saved preview -> {save_preview}")

    return top_label, top_conf, probs


def run_interactive(model_path=MODEL_PATH, confidence_threshold=0.60):
    """Train automatically if model is missing, then test images in a loop."""
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path} ...")
        model = tf.keras.models.load_model(model_path)
    else:
        model = train_and_evaluate(model_path=model_path)

    print("\nClasses:", ", ".join(CLASSES))
    print("Type an image path to predict, or 'q' to quit.")
    while True:
        path = input("\nImage path > ").strip().strip('"').strip("'")
        if path.lower() in ("q", "quit", "exit"):
            break
        if not os.path.exists(path):
            print("File not found. Try again.")
            continue
        mode = input("Mode [photo/digital] (default: photo) > ").strip().lower() or "photo"
        if mode not in ("photo", "digital"):
            mode = "photo"
        rot_raw = input("Rotate degrees counter-clockwise (default: 0) > ").strip()
        rotate = float(rot_raw) if rot_raw else 0.0
        predict_image(
            path,
            model=model,
            mode=mode,
            rotate=rotate,
            confidence_threshold=confidence_threshold,
        )


def main():
    parser = argparse.ArgumentParser(description="Complete 10-Class Sketch Recognition (ANN)")
    parser.add_argument("--train", action="store_true", help="Download data, train, evaluate, and save model")
    parser.add_argument("--predict", type=str, default=None, help="Path to an image to predict")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive image testing loop")
    parser.add_argument("--mode", choices=["digital", "photo"], default="photo",
                        help="Preprocessing mode: 'photo' removes shadows, 'digital' is for clean sketches")
    parser.add_argument("--rotate", type=float, default=0.0,
                        help="Counter-clockwise rotation in degrees to straighten tilted sketches")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Optional confidence cutoff (0-1); below this prints UNKNOWN")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to .keras model file")
    parser.add_argument("--save-preview", type=str, default=None,
                        help="Optional path to save side-by-side prediction preview PNG")
    args = parser.parse_args()

    if args.predict:
        predict_image(
            image_path=args.predict,
            model_path=args.model,
            mode=args.mode,
            rotate=args.rotate,
            confidence_threshold=args.threshold,
            save_preview=args.save_preview,
        )
    elif args.interactive:
        run_interactive(model_path=args.model, confidence_threshold=args.threshold or 0.60)
    else:
        train_and_evaluate(model_path=args.model)


if __name__ == "__main__":
    main()