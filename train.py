"""
Train the 10-class Sketch Recognition ANN (Google Quick, Draw!).

Architecture (same as sketch_recognition.py, the TensorFlow version):
    Input(784) -> Dense(256, ReLU) -> Dropout(0.2)
               -> Dense(128, ReLU) -> Dropout(0.2)
               -> Dense(10, Softmax)

Why NumPy here? TensorFlow is ~2 GB installed and is slow / memory-heavy on
Streamlit Community Cloud's free tier. This script trains the identical ANN
with NumPy (Adam, dropout, early stopping, LR reduction) and saves the
weights to model_weights.npz, so app.py only needs NumPy to predict.
sketch_recognition.py is kept in the project as the TensorFlow version.

Data: only the first 25,000 sketches per class are downloaded, using an
HTTP range request (about 20 MB per class instead of the full ~100 MB file).
Dataset: Google Quick, Draw! (CC BY 4.0)
https://github.com/googlecreativelab/quickdraw-dataset

Usage:
    python train.py
"""

import ast
import json
import os
import struct
import urllib.request

import numpy as np

CLASSES = [
    "apple", "cat", "house", "tree", "car",
    "fish", "star", "clock", "umbrella", "bicycle",
]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
DATA_DIR = "quickdraw_data"
SAMPLES_PER_CLASS = 25000
SEED = 42

rng_global = np.random.default_rng(SEED)


# ---------------------------------------------------------------------------
# Data: range-download only the rows we need
# ---------------------------------------------------------------------------

def download_class(label, samples=SAMPLES_PER_CLASS, data_dir=DATA_DIR):
    """Download the first `samples` rows of one Quick, Draw! .npy file."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{label}.npy")
    if os.path.exists(path):
        data = np.load(path)
        if len(data) >= samples:
            return data[:samples]

    url = BASE_URL.format(label)
    # .npy v1 header is 128 bytes total for these files; request header +
    # samples*784 bytes of uint8 pixel data.
    need = 128 + samples * 784
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{need - 1}"})
    print(f"Downloading first {samples:,} {label} sketches (~{need/1e6:.0f} MB) ...")
    with urllib.request.urlopen(req) as resp:
        raw = resp.read()
    if raw[:6] != b"\x93NUMPY":
        raise RuntimeError(f"Unexpected response for {label}: not a .npy file")
    header_len = struct.unpack("<H", raw[8:10])[0]
    header = ast.literal_eval(raw[10:10 + header_len].decode("latin1").strip())
    assert header["descr"] == "|u1" and header["shape"][1] == 784, header
    offset = 10 + header_len
    data = np.frombuffer(raw[offset:offset + samples * 784], dtype=np.uint8)
    data = data.reshape(samples, 784).copy()
    np.save(path, data)
    return data


def load_data(samples_per_class=SAMPLES_PER_CLASS):
    x_list, y_list = [], []
    for idx, label in enumerate(CLASSES):
        data = download_class(label, samples_per_class)
        x_list.append(data)
        y_list.append(np.full(len(data), idx, dtype=np.int64))
        print(f"Loaded {label:10s}: {len(data):,} samples")
    return np.concatenate(x_list), np.concatenate(y_list)


def stratified_split(X, y, test_frac=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = int(len(idx) * test_frac)
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])
    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# ANN in NumPy: 784 -> 256 (ReLU, Dropout 0.2) -> 128 (ReLU, Dropout 0.2) -> 10
# ---------------------------------------------------------------------------

class SketchANN:
    def __init__(self, seed=SEED):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / 784), (784, 256)).astype(np.float32)
        self.b1 = np.zeros(256, np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / 256), (256, 128)).astype(np.float32)
        self.b2 = np.zeros(128, np.float32)
        self.W3 = rng.normal(0, np.sqrt(2 / 128), (128, 10)).astype(np.float32)
        self.b3 = np.zeros(10, np.float32)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        # Adam state
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x, train=False, rng=None):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        mask1 = None
        if train:
            mask1 = (rng.random(a1.shape) > 0.2).astype(np.float32) / 0.8
            a1 = a1 * mask1
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0)
        mask2 = None
        if train:
            mask2 = (rng.random(a2.shape) > 0.2).astype(np.float32) / 0.8
            a2 = a2 * mask2
        z3 = a2 @ self.W3 + self.b3
        z3 = z3 - z3.max(axis=1, keepdims=True)
        e = np.exp(z3)
        probs = e / e.sum(axis=1, keepdims=True)
        cache = (x, z1, a1, mask1, z2, a2, mask2, probs)
        return probs, cache

    def train_batch(self, x, y, lr, rng):
        probs, (x_in, z1, a1, mask1, z2, a2, mask2, _) = self.forward(x, train=True, rng=rng)
        n = len(y)
        dz3 = probs.copy()
        dz3[np.arange(n), y] -= 1
        dz3 /= n
        grads = {}
        grads["W3"] = a2.T @ dz3
        grads["b3"] = dz3.sum(axis=0)
        da2 = dz3 @ self.W3.T
        if mask2 is not None:
            da2 = da2 * mask2
        dz2 = da2 * (z2 > 0)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        if mask1 is not None:
            da1 = da1 * mask1
        dz1 = da1 * (z1 > 0)
        grads["W1"] = x_in.T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        self.t += 1
        for p in self.params:
            g = grads[p].astype(np.float32)
            self.m[p] = 0.9 * self.m[p] + 0.1 * g
            self.v[p] = 0.999 * self.v[p] + 0.001 * g * g
            m_hat = self.m[p] / (1 - 0.9 ** self.t)
            v_hat = self.v[p] / (1 - 0.999 ** self.t)
            setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + 1e-8))

    def predict_proba(self, X_uint8, batch=2048):
        out = []
        for i in range(0, len(X_uint8), batch):
            x = X_uint8[i:i + batch].astype(np.float32) / 255.0
            probs, _ = self.forward(x)
            out.append(probs)
        return np.concatenate(out)

    def evaluate(self, X_uint8, y):
        probs = self.predict_proba(X_uint8)
        pred = probs.argmax(axis=1)
        acc = float((pred == y).mean())
        eps = 1e-12
        loss = float(-np.log(np.clip(probs[np.arange(len(y)), y], eps, 1)).mean())
        return loss, acc, pred

    def get_weights(self):
        return {p: getattr(self, p).copy() for p in self.params}

    def set_weights(self, w):
        for p in self.params:
            setattr(self, p, w[p].copy())


def save_evaluation_report(history, cm, test_acc, out_path="evaluation_report.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=150)
    epochs = range(1, len(history["accuracy"]) + 1)
    axes[0].plot(epochs, history["accuracy"], label="Train", linewidth=2, color="#2563eb")
    axes[0].plot(epochs, history["val_accuracy"], label="Validation", linewidth=2, color="#16a34a")
    axes[0].axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.3, label="90% Target")
    axes[0].set_title(f"Accuracy (Test: {test_acc * 100:.2f}%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.75, 1.0); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["loss"], label="Train", linewidth=2, color="#2563eb")
    axes[1].plot(epochs, history["val_loss"], label="Validation", linewidth=2, color="#ea580c")
    axes[1].set_title("Cross-Entropy Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    im = axes[2].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_xticks(range(len(CLASSES))); axes[2].set_yticks(range(len(CLASSES)))
    axes[2].set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    axes[2].set_yticklabels(CLASSES, fontsize=8)
    axes[2].set_title("Normalized Confusion Matrix", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("True")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            val = cm_norm[i, j]
            if val >= 0.05 or i == j:
                axes[2].text(j, i, f"{val * 100:.0f}", ha="center", va="center",
                             color="white" if val > 0.5 else "black", fontsize=7)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved evaluation chart -> {out_path}")


def save_sample_sketches(X_test, y_test, y_pred, probs, out_dir="sample_sketches", per_class=2):
    """Save clear, correctly-classified test sketches as uploadable PNGs."""
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for c, label in enumerate(CLASSES):
        cand = np.where((y_test == c) & (y_pred == c))[0]
        # Prefer confident, well-filled sketches (not near-empty scribbles)
        cand = sorted(cand, key=lambda i: probs[i, c], reverse=True)[:200]
        cand = sorted(cand, key=lambda i: (X_test[i] > 0).sum(), reverse=True)
        picked = []
        for i in cand:
            if all(abs(int(i) - int(j)) > 50 for j in picked):
                picked.append(i)
            if len(picked) == per_class:
                break
        for k, i in enumerate(picked, 1):
            img = 255 - X_test[i].reshape(28, 28)  # black sketch on white
            big = Image.fromarray(img).resize((560, 560), Image.Resampling.NEAREST)
            # white border so it looks like a drawing on paper
            canvas = Image.new("L", (640, 640), 255)
            canvas.paste(big, (40, 40))
            name = f"{label}_{k}.png"
            canvas.save(os.path.join(out_dir, name))
            saved.append({"file": name, "label": label,
                          "confidence": round(float(probs[i, c]), 4)})
    print(f"Saved {len(saved)} sample sketches -> {out_dir}/")
    return saved


def main(epochs=20, batch_size=256):
    print("=== Loading Quick, Draw! Dataset ===")
    X, y = load_data()
    train_idx, test_idx = stratified_split(X, y, test_frac=0.2)
    # validation = 10% of the training part (same idea as Keras validation_split)
    rng = np.random.default_rng(SEED)
    rng.shuffle(train_idx)
    n_val = int(len(train_idx) * 0.1)
    val_idx, fit_idx = train_idx[:n_val], train_idx[n_val:]
    print(f"Train: {len(fit_idx):,} | Validation: {len(val_idx):,} | Test: {len(test_idx):,}")

    model = SketchANN()
    print("\n=== Training ANN 784 -> 256 -> 128 -> 10 (Dropout 0.2, Adam lr=0.001) ===")
    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    lr = 1e-3
    best_val_acc, best_weights, wait_acc = -1, None, 0
    best_val_loss, wait_loss = float("inf"), 0

    for epoch in range(1, epochs + 1):
        rng.shuffle(fit_idx)
        for i in range(0, len(fit_idx), batch_size):
            b = fit_idx[i:i + batch_size]
            x = X[b].astype(np.float32) / 255.0
            model.train_batch(x, y[b], lr, rng)
        tr_loss, tr_acc, _ = model.evaluate(X[fit_idx[:20000]], y[fit_idx[:20000]])
        va_loss, va_acc, _ = model.evaluate(X[val_idx], y[val_idx])
        history["accuracy"].append(tr_acc); history["val_accuracy"].append(va_acc)
        history["loss"].append(tr_loss); history["val_loss"].append(va_loss)
        print(f"Epoch {epoch:2d}/{epochs}  loss {tr_loss:.4f}  acc {tr_acc*100:.2f}%  "
              f"val_loss {va_loss:.4f}  val_acc {va_acc*100:.2f}%  lr {lr:g}")

        if va_acc > best_val_acc:
            best_val_acc, best_weights, wait_acc = va_acc, model.get_weights(), 0
        else:
            wait_acc += 1
        if va_loss < best_val_loss:
            best_val_loss, wait_loss = va_loss, 0
        else:
            wait_loss += 1
            if wait_loss >= 2:
                lr *= 0.5
                wait_loss = 0
                print(f"  ReduceLROnPlateau: lr -> {lr:g}")
        if wait_acc >= 4:
            print("  EarlyStopping: restoring best weights")
            break

    if best_weights is not None:
        model.set_weights(best_weights)

    print("\n=== Test Evaluation (50,000 unseen sketches) ===")
    test_loss, test_acc, y_pred = model.evaluate(X[test_idx], y[test_idx])
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}% "
          f"(Target > 90%: {'PASS' if test_acc > 0.90 else 'FAIL'})")

    try:
        from sklearn.metrics import classification_report, confusion_matrix
        print("\nClassification Report:")
        print(classification_report(y[test_idx], y_pred, target_names=CLASSES, digits=4))
        cm = confusion_matrix(y[test_idx], y_pred)
        report = classification_report(y[test_idx], y_pred, target_names=CLASSES,
                                       digits=4, output_dict=True)
    except ImportError:
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(y[test_idx], y_pred):
            cm[t, p] += 1
        report = {}

    probs = model.predict_proba(X[test_idx])
    save_evaluation_report(history, cm, test_acc)
    samples = save_sample_sketches(X[test_idx], y[test_idx], y_pred, probs)

    np.savez_compressed("model_weights.npz", classes=np.array(CLASSES),
                        **model.get_weights())
    print("Saved model weights -> model_weights.npz")

    metrics = {
        "classes": CLASSES,
        "architecture": "Input(784) -> Dense(256, ReLU) -> Dropout(0.2) -> "
                        "Dense(128, ReLU) -> Dropout(0.2) -> Dense(10, Softmax)",
        "dataset": "Google Quick, Draw! (CC BY 4.0), 25,000 sketches/class, 10 classes",
        "train_samples": int(len(fit_idx)),
        "validation_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "epochs_run": len(history["accuracy"]),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "per_class": {c: {k: round(float(report[c][k]), 4)
                          for k in ("precision", "recall", "f1-score")}
                      for c in CLASSES} if report else {},
        "history": {k: [round(float(v), 4) for v in vals]
                    for k, vals in history.items()},
        "sample_sketches": samples,
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics -> metrics.json")
    return test_acc


if __name__ == "__main__":
    main()
