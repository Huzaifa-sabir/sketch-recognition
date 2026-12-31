# Sketch Recognition (ANN) — 10-Class Quick, Draw! Project

Upload a picture of a sketch → the model shows the **name of the thing**.
Classes: **apple, cat, house, tree, car, fish, star, clock, umbrella, bicycle**

## Result

- **Test accuracy: 93.82%** on 50,000 unseen sketches (target > 90% ✅)
- Test loss: 0.2205
- Best classes: clock (F1 0.968), apple (0.963), house (0.958)
- Hardest class: cat (F1 0.886) — cat sketches vary a lot
- Full per-class scores in `metrics.json`; curves + confusion matrix in
  `evaluation_report.png`

## Dataset

Google Quick, Draw! (CC BY 4.0) — https://github.com/googlecreativelab/quickdraw-dataset
25,000 sketches per class × 10 classes = 250,000 sketches (28×28 grayscale).
Split: 180,000 train / 20,000 validation / 50,000 test.

## Model (simple ANN)

```
Input(784) -> Dense(256, ReLU) -> Dropout(0.2)
           -> Dense(128, ReLU) -> Dropout(0.2)
           -> Dense(10, Softmax)
```
Adam (lr 0.001), sparse categorical cross-entropy, batch 256, 20 epochs,
early stopping + learning-rate reduction on validation plateau.

## Run the Streamlit app (upload picture → name)

```bash
pip install -r requirements.txt
streamlit run app.py
```

To host it free for your teacher, see **DEPLOY_STREAMLIT.md**
(GitHub repo → share.streamlit.io → main file `app.py`).

The app accepts clean digital sketches **and** phone photos of drawings on
paper (Auto mode detects which; shadows/specks are cleaned before the
drawing is resized to the model's 28×28 input). No picture handy? The app
includes 20 sample sketches to try, also in `sample_sketches/`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app — upload a picture, shows the name + confidence |
| `model_weights.npz` | Trained ANN weights (app predicts with NumPy only) |
| `metrics.json` | Accuracy, per-class precision/recall/F1, training history |
| `evaluation_report.png` | Accuracy/loss curves + confusion matrix |
| `train.py` | Downloads data, trains the ANN, saves weights/metrics/samples |
| `sketch_recognition.py` | Same project in TensorFlow/Keras (`--train`, `--predict`, `--interactive`) |
| `sample_sketches/` | 20 test sketches (2 per class) to upload in the demo |
| `test_project.py` | Checks weights, accuracy > 90%, all samples predict correctly |
| `DEPLOY_STREAMLIT.md` | Step-by-step free hosting on Streamlit |
| `EXPLAIN_TO_TEACHER.md` | 2-minute explanation + likely teacher questions |
| `requirements.txt` | App dependencies (light: streamlit, numpy, Pillow, opencv) |
| `requirements-train.txt` | Extra dependencies for retraining |

## Retrain

```bash
pip install -r requirements-train.txt
python train.py        # downloads ~200 MB of sketches, trains, re-saves everything
python test_project.py # verify
```

Note: `train.py` trains the identical ANN architecture in NumPy and saves
`model_weights.npz`, because TensorFlow (~2 GB) is too heavy for Streamlit
Community Cloud's free tier — the hosted app then starts in seconds.
`sketch_recognition.py` is the TensorFlow/Keras version of the same model
if your teacher wants to see Keras code.
