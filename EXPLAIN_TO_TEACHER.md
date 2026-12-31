# How to explain this project to your teacher (2 minutes)

**What it does:** Upload a picture of a sketch → the model shows the name of
the thing. It recognises 10 things: apple, cat, house, tree, car, fish,
star, clock, umbrella, bicycle.

**Dataset:** Google Quick, Draw! (free, CC BY 4.0) — real sketches drawn by
people in Google's game. We used 25,000 sketches per class = 250,000 total.
Split: 180,000 train / 20,000 validation / 50,000 test (test = never seen
during training).

**Model (simple ANN, no CNN):**
- Input: 784 numbers = one 28×28 grayscale sketch, flattened, scaled 0–1
- Hidden layer 1: 256 neurons, ReLU activation, Dropout 0.2
- Hidden layer 2: 128 neurons, ReLU activation, Dropout 0.2
- Output: 10 neurons, Softmax → probability for each of the 10 classes
- Loss: sparse categorical cross-entropy; Optimizer: Adam (lr 0.001)
- Batch size 256, up to 20 epochs, early stopping + learning-rate reduction
  when validation stops improving (prevents overfitting)

**Why dropout?** During training it randomly switches off 20% of neurons so
the network cannot memorise the training sketches; it must learn general
shapes, which improves accuracy on new sketches.

**Preprocessing an uploaded picture:** A phone photo is not 28×28, so the app
(1) removes shadows with adaptive thresholding, (2) removes small specks,
(3) crops to the drawing, (4) resizes it keeping its shape, centred on a
28×28 black canvas with white lines — exactly like the training data.

**Result:** Test accuracy is in `metrics.json` and shown in the app
(target was > 90%). The chart `evaluation_report.png` shows accuracy/loss
curves and the confusion matrix (which classes get mixed up, e.g. cat vs
other animals/shapes).

**Files:**
- `app.py` — Streamlit web app (upload picture → name)
- `train.py` — downloads data, trains the ANN, saves weights + metrics
- `sketch_recognition.py` — the same project written with TensorFlow/Keras
- `model_weights.npz` — trained weights (app predicts with NumPy only, so
  Streamlit hosting is fast and light)
- `sample_sketches/` — 20 test sketches you can upload during the demo

**Likely teacher questions:**
- *Why 28×28?* That is the Quick, Draw! bitmap size; small input = fast ANN.
- *Why not CNN?* The task is simple ANN concepts; a dense ANN already
  passes 90% on these 10 classes. CNN would be the next improvement.
- *How do you know it is not memorising?* 50,000 test sketches were held
  out and never used in training; dropout + early stopping also help.
- *What if I upload something else, like a dog?* The model must pick one of
  its 10 classes, so it shows the closest match with low confidence — the
  app warns when confidence is below 40%.
