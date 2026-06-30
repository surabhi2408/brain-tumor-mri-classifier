# 📘 Project Explanation — Brain Tumor MRI Classifier

This document explains the **entire project in plain language** — what
problem we're solving, how we built it piece by piece, what tool/library
was used at each step and why, and how everything connects together.
Think of this as the "behind the scenes" story of the project, written so
that even someone new to deep learning can follow along.

---

## 1. The Problem Statement

**What we're trying to do:** Given a brain MRI scan image, automatically
tell whether it shows:

1. **Glioma** — a tumor arising from glial (supportive) brain cells
2. **Meningioma** — a tumor arising from the meninges (the brain's outer
   lining)
3. **Pituitary Tumor** — a tumor in the pituitary gland
4. **No Tumor** — a healthy/normal scan

**Why this is hard:** MRI scans are grayscale, tumors can be small, blurry,
or look similar to normal brain tissue, and different tumor types can
resemble each other. A human radiologist needs years of training to
reliably tell these apart. We want a model that learns this skill from
thousands of labeled example images.

**Why "explainability" matters:** A doctor will never trust a model that
just says "Glioma, 91% confident" with no reasoning. So beyond just
classifying, we also generate a **heatmap (Grad-CAM)** showing *which part
of the scan* made the model think that — exactly what a radiologist would
want to double check.

**The deliverable:** A trained model + a simple web app where you upload an
MRI image and instantly get a prediction, confidence score, and a visual
explanation.

---

## 2. The Overall Strategy (Big Picture)

Instead of designing a neural network from absolute zero (which would need
millions of images and weeks of training), we use **transfer learning**:

> Take a model that has already learned to recognize general image
> patterns (edges, shapes, textures) from 1.4 million ImageNet photos, and
> teach it to specialize on brain MRI scans instead.

This is like hiring someone who already knows how to read X-rays in general
and just teaching them the specific patterns of brain tumors, instead of
teaching someone who has never seen an image before.

We built the project in **layers**, each one a separate Python file with
one clear job — this is called a **modular architecture**. Below is the
order we built things in, and why that order makes sense.

---

## 3. Step-by-Step: How We Built It From Scratch

### Step 1 — `src/config.py` (the settings file)

**What it does:** Stores every constant the project needs in one place —
folder paths, image size (224×224), class names, batch size, learning
rate, number of epochs, which device to use (CPU or GPU).

**Why first:** Every other file needs these settings. Building this first
means we never hard-code a number like `224` or a path like
`"data/train"` more than once — if it ever needs to change, we change it
in exactly one place.

**Library used:** `pathlib` (for clean, OS-independent file paths),
`torch` (just to detect if a GPU is available).

**Analogy:** This is the "control panel" of the whole project.

---

### Step 2 — `src/utils.py` (the toolbox)

**What it does:** Generic helper functions used everywhere:
- `set_seed()` — makes results reproducible (same random numbers every run)
- `get_logger()` — prints nicely formatted, timestamped log messages
- `EarlyStopping` — a class that watches validation loss and tells training
  to stop if the model stops improving (prevents wasted time/overfitting)
- `save_checkpoint()` / `load_checkpoint()` — saves/loads the model's
  learned weights to/from disk
- `save_json()` / `load_json()` — for saving training history, metrics, etc.

**Why second:** Training, evaluation, and prediction all need these
utilities, so we built them before anything that uses them.

**Library used:** Python's built-in `logging`, `json`, `random` modules,
plus `torch` and `numpy` for seeding and saving model weights.

**Analogy:** This is the toolbox every other script reaches into.

---

### Step 3 — `src/transforms.py` (image preprocessing recipes)

**What it does:** Defines how raw images get turned into the exact numeric
format the neural network expects:
- **Training pipeline:** resize to 224×224, then randomly flip, rotate,
  adjust brightness/contrast, slightly shift/scale/rotate, blur, and crop
  — this is **data augmentation**, which artificially creates more variety
  so the model doesn't just memorize the training images.
- **Validation/test pipeline:** just resize and normalize — no randomness,
  because we want consistent, repeatable evaluation.
- **Normalization:** every image's pixel values are rescaled using the
  same mean/std statistics that ImageNet was trained on, because our
  pretrained model expects images in that exact numeric range.

**Why third:** Before loading any data, we need to know *how* it will be
transformed.

**Library used:** **Albumentations** (a fast, MRI-friendly augmentation
library), which outputs PyTorch tensors directly via `ToTensorV2`.

**Analogy:** This is the recipe for "preparing the ingredients" before
cooking — resizing/seasoning every image the same way.

---

### Step 4 — `src/dataset.py` (the data loader)

**What it does:** Walks through the `data/train`, `data/valid`,
`data/test` folders, finds every image inside each class subfolder
(`glioma/`, `meningioma/`, `notumor/`, `pituitary/`), and builds a list of
`(image_path, label)` pairs. When PyTorch asks for an image, this class
reads it from disk with OpenCV, converts it from BGR to RGB color order,
and applies the transform pipeline from Step 3.

We also wrote `get_dataloaders()` which wraps three of these datasets into
PyTorch `DataLoader` objects — these handle batching, shuffling, and
parallel loading automatically.

**Why fourth:** Now that we know how images should be transformed, we can
build the pipeline that actually feeds batches of images to the model.

**Library used:** `torch.utils.data.Dataset`/`DataLoader`, **OpenCV**
(`cv2`) for reading image files.

**Analogy:** This is the "conveyor belt" that feeds prepared images into
the training process, one batch at a time.

---

### Step 5 — `src/model.py` (the brain of the operation)

**What it does:** Builds the actual neural network. We support three
interchangeable backbones:
- **EfficientNet-B0** (our default — small, fast, accurate)
- **ResNet50**
- **DenseNet121**

Each one is loaded **pretrained** on ImageNet via `torchvision.models`,
then we replace its final classification layer (which originally
predicted 1000 ImageNet categories) with a new layer that predicts our 4
tumor categories instead.

We also wrote:
- `freeze_backbone()` — locks all the pretrained layers so only our new
  final layer learns at first (fast, prevents destroying the pretrained
  knowledge)
- `unfreeze_top_layers()` — later unlocks the last few blocks so they can
  fine-tune to MRI-specific patterns
- `get_target_layer()` — tells Grad-CAM exactly which convolutional layer
  to "look at" when generating heatmaps (different for each architecture)

**Why fifth:** Now we have data flowing in (Step 4); we need something to
feed it into.

**Library used:** **torchvision.models** (provides the pretrained
architectures and their ImageNet weights for free).

**Analogy:** This is hiring an experienced employee (pretrained model) and
giving them a short, specific training course (the new final layer) for
our exact job.

---

### Step 6 — `src/metrics.py` (the report card)

**What it does:** Once the model makes predictions, this file calculates:
- **Accuracy** — % of correct predictions
- **Precision / Recall / F1** — more nuanced measures (e.g. precision
  tells us "of all images we said were Glioma, how many really were?")
- **Confusion matrix** — a grid showing exactly which classes get confused
  with which
- **ROC curves & AUC** — how well the model separates each class from the
  rest, across every possible confidence threshold

It also draws and saves these as image plots.

**Why sixth:** We need a way to *measure* whether the model in Step 5 is
any good — built before training so we can use it immediately once
training starts producing results.

**Library used:** **scikit-learn** (`sklearn.metrics`) for the math,
**Matplotlib** for the plots.

**Analogy:** This is the exam grading system — it turns raw answers into a
score and a breakdown of mistakes.

---

### Step 7 — `src/train.py` (teaching the model)

**What it does:** This is where everything from Steps 1–6 comes together.
Training happens in **two phases**:

1. **Phase 1 — Warmup:** Freeze the pretrained backbone (Step 5), train
   only the new final layer for a few epochs. This is fast and gets the
   new layer into a reasonable starting state without disturbing the
   pretrained knowledge.
2. **Phase 2 — Fine-tuning:** Unfreeze the last few backbone blocks and
   continue training the whole thing together, but at a much lower
   learning rate, so we gently adapt the pretrained features to MRI
   images without "forgetting" what they already know.

Other things handled here:
- **Loss function:** `CrossEntropyLoss` (the standard choice for
  multi-class classification) with light label smoothing
- **Optimizer:** `Adam` (adapts the learning rate per-parameter
  automatically)
- **LR Scheduler:** `ReduceLROnPlateau` — automatically lowers the
  learning rate when validation loss stops improving
- **Early stopping:** stops training automatically once the model isn't
  improving anymore (from `utils.py`, Step 2)
- **Mixed precision (AMP):** if a GPU is available, uses 16-bit floating
  point math for parts of training — roughly 2x faster with no real
  accuracy loss
- **Checkpointing:** every time validation loss improves, the model's
  weights are saved to `saved_models/best_model_<arch>.pth`
- **TensorBoard logging:** every epoch's loss/accuracy/F1/learning rate is
  logged so you can watch training progress in a browser graph

**Why seventh:** All the previous pieces (data, model, metrics, utilities)
needed to exist before we could wire them into an actual training loop.

**Library used:** `torch.optim`, `torch.cuda.amp`, `torch.utils.tensorboard`,
**tqdm** (for the live progress bars you see in the terminal).

**Analogy:** This is "school" for the model — Phase 1 is like learning the
basics, Phase 2 is like specializing in a major.

---

### Step 8 — `src/evaluate.py` (the final exam)

**What it does:** Loads the *best* saved checkpoint (not just whatever the
model looked like at the last epoch — the best one we ever saw during
training) and runs it against the **test set** — images the model has
never seen during training or validation. Calculates every metric from
Step 6, saves confusion matrices and ROC curves as images, and times how
fast the model makes predictions (inference latency).

**Why eighth:** Training (Step 7) tells us how the model did on data it
was being tuned against. Evaluation tells us how it performs on truly
unseen data — the number that actually matters.

**Library used:** Same as Step 6 (`scikit-learn`, `matplotlib`), plus
`torch.nn.functional.softmax` to convert raw model outputs into
probabilities.

---

### Step 9 — `src/gradcam.py` (making the model explain itself)

**What it does:** Implements **Grad-CAM** (Gradient-weighted Class
Activation Mapping). In simple terms: it looks at which pixels in the
input image caused the *strongest reaction* in the layer of the network
that's right before the final decision, and turns that into a heatmap
overlay (red = "the model paid the most attention here").

**Why ninth:** Now that we have a trained, evaluated model, we can wrap an
explainability layer around it.

**Library used:** **pytorch-grad-cam** (handles all the gradient math for
us), **OpenCV** for saving the overlay image.

**Analogy:** This is asking the model "why did you decide that?" and
getting back a highlighted picture instead of just a number.

---

### Step 10 — `src/predict.py` (using the model on one new image)

**What it does:** Ties Steps 5, 7, and 9 together into a simple, reusable
function: load an image → preprocess it → run it through the model → get
probabilities for all 4 classes → generate a Grad-CAM heatmap → return
everything in one tidy `PredictionResult` object. Also works as a
command-line tool.

**Why tenth:** This is the first "end user facing" piece — everything
before this was about building and validating the model; this is about
*using* it.

---

### Step 11 — `app.py` (the web interface)

**What it does:** A **Streamlit** app that wraps `predict.py` in a
point-and-click interface: upload an image, click Predict, see the
predicted class, confidence score, a bar chart of all 4 class
probabilities, and the Grad-CAM heatmap — side by side. The sidebar lets
you switch between trained backbones and shows model size, checkpoint
info, and saved test-set performance metrics.

**Why eleventh (last):** This is the final layer — a friendly interface on
top of everything we built. It imports from `src/` rather than duplicating
any logic, which is why we built `src/` first.

**Library used:** **Streamlit** (turns a Python script into a web app with
no HTML/CSS/JS needed), `pandas` for the probability table.

---

### Step 12 — Supporting files

- **`requirements.txt`** — the exact list of libraries needed to run the
  project, so anyone can recreate the same environment with one command.
- **`README.md`** — the public-facing documentation (what the project is,
  how to install/run it).
- **`.gitignore`** — tells Git which files/folders *not* to track (trained
  models, datasets, logs) since these are large, regenerable, or
  machine-specific.

---

## 4. Bonus Features (Built After the Core Pipeline)

Once the core pipeline worked end-to-end, we added four "production
polish" features:

1. **Per-model checkpoints** — originally all three architectures would
   have overwritten the same `best_model.pth` file. We fixed this so each
   architecture gets its own file (`best_model_efficientnet_b0.pth`,
   `best_model_resnet50.pth`, etc.), which is what makes feature #2
   below possible.
2. **`scripts/compare_models.py`** — automatically evaluates every
   architecture that has a saved checkpoint and builds a single
   leaderboard table (accuracy, F1, parameter count, model size,
   inference speed) so you can pick the best trade-off for your use case.
3. **Test Time Augmentation (TTA)** — instead of predicting from a single
   view of the image, the model predicts on several slightly altered
   versions (flipped, rotated) and averages the results — usually a small
   accuracy boost at the cost of more compute. Added to `predict.py`,
   `evaluate.py`, and the Streamlit app as an optional toggle.
4. **`src/export_onnx.py`** — converts a trained PyTorch model into the
   **ONNX** format, an open standard that lets the model run on other
   platforms/languages (not just Python/PyTorch) — useful for deployment.
5. **`Dockerfile`** — packages the Streamlit app and its dependencies into
   a container image so it can run identically on any machine that has
   Docker installed, without manually installing Python packages.

---

## 5. How We "Tested" Each Piece Along the Way

Since this project was built file-by-file rather than all at once, each
file was checked before moving to the next one, in three ways:

1. **Self-test blocks** — most files have an `if __name__ == "__main__":`
   block at the bottom (e.g. `config.py`, `dataset.py`, `model.py`) that
   runs a small sanity check when you execute that file directly, like
   "can I build this model without errors?" or "do the dataloaders return
   the right number of batches?"
2. **Syntax/import compilation** — after every batch of files, we ran
   `python -m py_compile` across the whole project to catch typos, broken
   imports, or syntax errors immediately rather than discovering them
   during a long training run.
3. **Logical dependency order** — by building `config → utils → transforms
   → dataset → model → metrics` *before* `train.py`, every piece `train.py`
   depends on was already verified to work in isolation, so when we wired
   them together, only the *new* integration logic could be the source of
   bugs.

> Note: actually *training* the model requires the real Kaggle dataset,
> which isn't included in this repository (see Section 6, Step 2) — so
> full end-to-end training/accuracy testing happens on your machine once
> you add the dataset.

---

## 6. How to Run This Project

Follow these steps in order.

### Step 1 — Install Python and set up a virtual environment

You need **Python 3.11+**. Then, from inside the `BrainTumorClassifier`
folder:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

This installs PyTorch, torchvision, OpenCV, Albumentations, Grad-CAM,
Streamlit, scikit-learn, and everything else listed in
`requirements.txt`.

### Step 2 — Get the dataset

Download the **Kaggle Brain Tumor MRI Dataset** (search "Brain Tumor MRI
Dataset" on kaggle.com — it has the 4 classes: glioma, meningioma,
notumor, pituitary). Arrange the images like this:

```
BrainTumorClassifier/data/
├── train/
│   ├── glioma/        (put glioma training images here)
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── valid/
│   ├── glioma/         (a smaller held-out validation set, same 4 folders)
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── test/
    ├── glioma/          (a separate, never-trained-on test set)
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

If the Kaggle download only has `train`/`test`, just move ~10-15% of each
`train/<class>` folder into the matching `valid/<class>` folder.

### Step 3 — Train a model

```bash
python -m src.train --model efficientnet_b0
```

This will take a while (longer on CPU, faster on GPU). Watch the terminal
for live progress bars and loss/accuracy numbers each epoch. When it's
done, you'll have:
- `saved_models/best_model_efficientnet_b0.pth` (the trained weights)
- `saved_models/training_history_efficientnet_b0.json`
- `outputs/plots/training_curves_efficientnet_b0.png`

You can repeat this with `--model resnet50` or `--model densenet121` to
train the other backbones too.

### Step 4 — Evaluate it on the test set

```bash
python -m src.evaluate --model efficientnet_b0
```

This prints accuracy/precision/recall/F1 and saves confusion matrices +
ROC curves into `outputs/`.

### Step 5 — Try a single prediction from the command line

```bash
python -m src.predict --image path\to\some\mri_scan.jpg --model efficientnet_b0
```

Prints the predicted class, confidence, and saves a Grad-CAM image into
`outputs/gradcam/`.

### Step 6 — Launch the web app (the easiest way to use it)

```bash
streamlit run app.py
```

This opens a browser window. Upload an MRI image, click **Predict**, and
you'll see the result, probability chart, and Grad-CAM heatmap right
there.

### Step 7 (optional) — Bonus tools

```bash
# Compare all trained models in one table
python scripts/compare_models.py

# Export a model to ONNX format
python -m src.export_onnx --model efficientnet_b0

# Run evaluation/prediction with Test Time Augmentation
python -m src.evaluate --model efficientnet_b0 --tta
python -m src.predict --image path\to\scan.jpg --tta

# Watch training progress live in a browser
tensorboard --logdir logs/tensorboard

# Run the app inside Docker instead of locally
docker build -t brain-tumor-classifier .
docker run -p 8501:8501 -v "%cd%/saved_models:/app/saved_models" brain-tumor-classifier
```

That's it — from a folder of MRI images to a trained, explainable,
web-accessible classifier.
