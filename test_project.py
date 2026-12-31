"""Quick checks: weights load, sample sketches predict correctly, accuracy > 90%.

Run:  python test_project.py
"""
import json
import os

from PIL import Image

import app as sketch_app

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    weights = sketch_app.load_model.__wrapped__() \
        if hasattr(sketch_app.load_model, "__wrapped__") else sketch_app.load_model()
    print("Weights loaded:", {k: v.shape for k, v in weights.items()})

    with open(os.path.join(BASE, "metrics.json")) as f:
        metrics = json.load(f)
    acc = metrics["test_accuracy"]
    print(f"Test accuracy: {acc * 100:.2f}% on {metrics['test_samples']:,} sketches")
    assert acc > 0.90, "Accuracy target (>90%) not met"

    sample_dir = os.path.join(BASE, "sample_sketches")
    files = sorted(os.listdir(sample_dir))
    correct = 0
    for name in files:
        true_label = name.rsplit("_", 1)[0]
        img = Image.open(os.path.join(sample_dir, name))
        label, conf, _, _, used = sketch_app.predict_image(weights, img, mode="auto")
        ok = label == true_label
        correct += ok
        print(f"{name:16s} true={true_label:9s} pred={label:9s} "
              f"conf={conf * 100:5.1f}% mode={used} {'OK' if ok else 'WRONG'}")
    print(f"Sample sketches: {correct}/{len(files)} correct")
    assert correct == len(files), "Some sample sketches mispredicted"
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
