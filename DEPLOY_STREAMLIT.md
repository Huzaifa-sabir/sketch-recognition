# Host it on Streamlit (show the teacher a live link)

Streamlit Community Cloud is free and deploys from a GitHub repo.
The app is lightweight (NumPy only, no TensorFlow), so it starts fast.

## Steps (about 5 minutes)

1. **Create a GitHub repo** — e.g. `sketch-recognition` — at https://github.com/new
   (public is easiest; private also works if you connect GitHub to Streamlit).
2. **Upload these files** to the repo (drag-and-drop on GitHub works, or use git):
   - `app.py`  ← the Streamlit app (main file)
   - `model_weights.npz`  ← the trained model
   - `metrics.json`
   - `evaluation_report.png`
   - `requirements.txt`
   - `sample_sketches/` folder (the 20 sample pictures)
   - `.streamlit/config.toml` (optional theme)
   - You can also include `train.py`, `sketch_recognition.py`, `README.md`
     so the teacher can see the training code. Do **not** upload
     `quickdraw_data/` (196 MB) or `.venv/`.
3. Go to **https://share.streamlit.io** and sign in with GitHub.
4. Click **Create app → Deploy a public app from GitHub**.
5. Fill in:
   - Repository: `your-username/sketch-recognition`
   - Branch: `main`
   - Main file path: `app.py`
6. Click **Deploy**. First build takes ~1–2 minutes.
7. You get a link like `https://sketch-recognition.streamlit.app` —
   open it, upload a sketch picture, and it shows the name of the thing.
   Share that link with your teacher.

## Test before deploying (optional, on your own computer)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, upload a picture from `sample_sketches/`
(or a photo of your own drawing), and check the predicted name.

## If something goes wrong

- **App shows an error about a missing file** → make sure `model_weights.npz`
  and `metrics.json` are in the same folder as `app.py` in the repo.
- **Build fails on a package** → check `requirements.txt` was uploaded
  unchanged (streamlit, numpy, Pillow, opencv-python-headless).
- **Prediction is wrong on a photo** → draw bigger with a dark pen, fill the
  photo frame, try "Photo of drawing on paper" mode in the sidebar, and use
  the rotate slider if the drawing is tilted.
