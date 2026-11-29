# Muhirwa Cassava Leaf Check

A lightweight, offline-capable prototype that looks at a phone photo of one cassava leaf and gives a first check for four cassava problems, plus short, low-cost advice in **English and Kinyarwanda**. When it is not sure, it says so and asks for a new photo instead of guessing.

Built by **Sylver Muhirwa**. Research prototype. **Not tested with farmers. Not a replacement for an extension officer.**

**Try it online:** [muhirwa-cassava-check.streamlit.app](https://muhirwa-cassava-check.streamlit.app). It runs on free hosting, so the first visit after a quiet period can take a moment to wake up. The heatmap option is only available when you run the app on your own computer.

## Why this project

Cassava is a staple crop for millions of families in East Africa. Diseases such as Cassava Mosaic Disease and Cassava Brown Streak Disease can destroy a harvest before farmers recognise them, and extension officers are few. This project asks a narrow question: can a small model that runs on an ordinary CPU give a useful first check, and, just as important, know when not to answer?

## What it does

1. **Photo quality check.** Rejects blurry, too dark or too bright photos before any prediction.
2. **Classification.** EfficientNet-B0 (4.01M parameters), exported to ONNX (16 MB), five answers: CBB, CBSD, CGM, CMD or Healthy.
3. **Calibrated confidence.** A temperature (T = 1.5, fitted on the validation set) makes the confidence number match how often the model is right.
4. **Safety rules.** Below 60% confidence the app says "not sure". The answer "Healthy" needs at least 80%, because calling a sick plant healthy is the most costly mistake.
5. **Grad-CAM heatmap** (optional) showing where on the photo the model looked.
6. **Advice in English and Kinyarwanda** for each result.

## Results

Data: 21,397 field photos, split 80/10/10 with a fixed seed (train 17,117 / validation 2,137 / test 2,140) after removing 3 near-duplicate photos that crossed splits. The test set was used once, at the end.

### Final test set (2,140 photos), chosen model

| Class | Recall | Precision | Photos |
|---|---|---|---|
| CBB (Bacterial Blight) | 0.541 | 0.573 | 109 |
| CBSD (Brown Streak) | 0.726 | 0.795 | 219 |
| CGM (see note below) | 0.748 | 0.784 | 238 |
| CMD (Mosaic) | 0.954 | 0.944 | 1,316 |
| Healthy | 0.705 | 0.650 | 258 |

Model alone: accuracy **0.857**, macro-F1 **0.741**. 5.2% of sick leaves (98 of 1,882) were called Healthy.

**With the app's safety rules:** 81.4% of photos get a confident answer, 92.7% of those are correct, about 6 in 100 photos get a wrong confident answer, and **0.6% of sick leaves (11 of 1,882) get a confident "Healthy"**. The remaining photos get "not sure" or "retake the photo". Validation gave 82.4% / 92.7% / 6.0 / 0.7%, so the result did not depend on tuning to the validation set.

CBB has only 109 test photos, so its recall is uncertain by roughly +/- 9 points.

### How the model was chosen (validation set)

| Run | Change | Accuracy | Macro-F1 | Sick leaves called Healthy |
|---|---|---|---|---|
| Baseline | 5 epochs | 0.841 | 0.721 | 8.1% |
| Run 2 (chosen) | 12 epochs | 0.864 | 0.752 | 5.4% |
| Run 3 | 12 epochs, balanced sampling, label smoothing | 0.860 | 0.760 | 6.6% |
| Average of Run 2 and 3 | ensemble | 0.869 | 0.765 | 5.8% |

Run 2 was chosen because it made the fewest dangerous mistakes, and because one model is smaller and faster than an ensemble. The differences between runs are small and partly inside the epoch-to-epoch noise, so no single run is claimed to be clearly best.

![Accuracy against coverage on the validation set](assets/coverage_vs_accuracy.png)

*Accuracy of the answers given, as the app answers fewer photos (validation set, before calibration).*

### Calibration and speed

- Calibration error on validation: 5.1% before, 1.5% after temperature scaling.
- ONNX Runtime on one laptop CPU (Intel i7-1255U): median 18 ms per photo. **No phone has been measured**, so no phone speed is claimed.

## How to run it

Tested with Python 3.13 on Windows 11.

```
git clone https://github.com/sylvermuhirwa/crop-disease-detection.git
cd crop-disease-detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`. The app opens at `http://localhost:8501`.

The heatmap option needs PyTorch, timm and the PyTorch weights file (`models/run2_longer_best.pt`), which are not part of the default install. Without them the app works and the heatmap option is hidden.

## How it was built

- **Training:** free Kaggle notebooks (Tesla T4). Transfer learning from ImageNet weights with `timm`, AdamW, a one-cycle learning-rate schedule and mixed precision. Augmentation on training photos only (crop, flips, rotation, brightness and contrast, blur). No colour-hue changes, because leaf colour is a clue.
- **Evaluation:** macro-F1 and per-class recall, because 61.5% of the photos are one disease and plain accuracy would hide the rare classes.
- **Guardrail design:** thresholds chosen on the validation set only (`scripts/guardrail_analysis.py`, `scripts/calibration.py`, `scripts/choose_thresholds.py`), then checked once on the test set (`scripts/final_test_eval.py`).
- **Photo-quality check:** variance of the Laplacian (sharpness) and mean brightness (`app/quality.py`). Thresholds were set from 14 photos and are provisional.
- **Full log of every step, result and decision:** [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md).
- **Training notebook:** [notebooks/cassava_training_kaggle.ipynb](notebooks/cassava_training_kaggle.ipynb). Training ran over several Kaggle sessions (some sessions crashed and were restarted), so not every cell's output is saved in it. The results of every run are recorded in the project log.
```
app/        Streamlit app, engine, quality check, advice and translation files
scripts/    export to ONNX, calibration, thresholds, Grad-CAM demo, final evaluation
results/    calibration, saved predictions on validation and test sets
models/     ONNX model used by the app
docs/       project log and training histories
notebooks/  Kaggle training notebook (the code that trained the models)
```

## Limitations (please read)

- **Non-cassava photos are not rejected.** The model only has five answers. In a small test with 14 photos of other leaves and objects, 4 got a confident answer (for example an avocado leaf and a banana leaf were called Healthy). A distance check in the model's feature space did not separate them (it rejected 1 of 14). The app therefore shows a notice that it only checks cassava leaves.
- **The data comes from one source (Uganda).** Results may be different for Rwandan fields and phone cameras. The labels are noisy: one pair of identical photos had two different labels.
- **Weak classes.** CBB recall is about 0.54, and about a third of "Healthy" answers from the model alone are wrong. The safety rules reduce the dangerous mistakes by sending more photos to "not sure".
- **The class called CGM is unclear.** The Kaggle label file names it "Cassava Green Mottle", while TensorFlow Datasets describes the same class as "Cassava Green Mite", and the two are different kinds of problem. The app therefore gives no treatment advice for it and sends the farmer to an extension officer.
- **No severity grading, no field trial, no test on real phone photos from Rwanda, no test with farmers.** The photo-quality thresholds come from 14 photos, and the heatmaps are a qualitative check on 14 photos only.
- **Advice texts** are written from published sources (IITA, journal papers and extension factsheets, listed in `app/advice.json`). They have **not been reviewed by an agronomist**.
- **Kinyarwanda** text was translated by the author, a native speaker, and has **not been reviewed by an agricultural expert**.

## Data and terms

The model was trained on the Cassava Leaf Disease Classification competition data (Kaggle), collected by Makerere University and NaCRRI in Uganda. The competition data is for non-commercial use, which includes academic research and education. This project is a non-commercial research prototype, and **no dataset images are included in this repository**.

## AI assistance

I built this project with guidance and code review from an AI assistant (Claude). I ran every step myself and made the decisions recorded in the project log.

## Possible next steps

A dedicated "not a cassava leaf" class, testing with phone photos from Rwandan farms, review of the advice and the Kinyarwanda by an extension officer, a MobileNetV3 comparison, and a larger input size.