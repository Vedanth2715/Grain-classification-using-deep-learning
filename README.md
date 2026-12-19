<<<<<<< HEAD
# AI-Based Grain Classification System Using Deep Learning

A complete, production-quality machine learning project that classifies grain kernel images into five categories — **Rice**, **Wheat**, **Maize**, **Barley**, and **Oats** — using deep learning. Built for college mini-project demonstration with the full ML workflow from dataset collection to deployment.

---

## Project Overview

This system implements the complete machine learning pipeline required for academic projects:

1. **Dataset Collection** — Automated download and augmentation of grain kernel images
2. **Data Preprocessing** — Quality filtering, resizing, normalization, label encoding
3. **Data Splitting** — 70% train / 15% validation / 15% test
4. **Model Selection** — Comparison of three architectures
5. **Model Training** — Custom CNN, MobileNetV2, ResNet50 with early stopping
6. **Model Testing** — Evaluation on held-out test set
7. **Model Evaluation** — Confusion matrix, ROC curves, classification reports
8. **Prediction** — Inference on completely unseen images via CLI and web app

---

## Features

- **Three-model comparison** — Custom CNN, MobileNetV2 (transfer learning), ResNet50 (transfer learning)
- **Automatic best-model selection** — Saves only the highest-performing model
- **Data augmentation** — Rotation, zoom, brightness, shear, flip, width/height shift
- **Quality filtering** — Removes duplicates, corrupted, blurred, and low-quality images
- **Comprehensive evaluation** — Confusion matrix, ROC curves, accuracy/loss graphs
- **Flask web application** — Upload, preview, predict with confidence scores and class probabilities
- **Prediction history** — Session-based history in the web interface
- **Cross-platform** — Runs on Windows, macOS, and Linux with Python 3.11

---

## Folder Structure

```
grain-classification/
├── dataset/                  # Raw grain images (5 class folders)
│   ├── Rice/
│   ├── Wheat/
│   ├── Maize/
│   ├── Barley/
│   └── Oats/
├── new_test_images/          # Place unseen images here for prediction
├── outputs/                  # Generated graphs, reports, and logs
├── saved_models/             # Trained model artifacts
├── data/processed/           # Preprocessed train/val/test splits
├── src/
│   ├── models/               # Model architectures
│   │   ├── custom_cnn.py     # Custom CNN builder
│   │   ├── mobilenet_model.py
│   │   └── resnet_model.py
│   └── utils/                # Shared utilities
│       ├── config.py         # Central configuration
│       ├── image_utils.py    # Image validation and preprocessing
│       ├── metrics.py        # Evaluation metrics and plotting
│       ├── training_utils.py # Training helpers and data generators
│       └── logging_setup.py  # Logging configuration
├── templates/                # Flask HTML templates
├── static/                   # CSS, JavaScript, uploaded images
├── collect_dataset.py        # Stage 1: Dataset collection
├── preprocess.py             # Stage 2-3: Preprocessing and splitting
├── train.py                  # Stage 4-5: Model training and comparison
├── evaluate.py               # Stage 6-7: Model evaluation
├── predict.py                # Stage 8: Prediction on unseen images
├── app.py                    # Flask web application
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## Technologies Used

| Category | Technology |
|----------|-----------|
| Deep Learning | TensorFlow 2.x, Keras |
| Image Processing | OpenCV, Pillow |
| Data Science | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Framework | Flask |
| Utilities | tqdm, pathlib, logging |

---

## Python Version

**Python 3.11** is required. Verify your installation:

```bash
python --version
# Python 3.11.x
```

---

## Virtual Environment Setup

### Windows

```cmd
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Installation & Running

Follow these steps in order after activating your virtual environment:

### Step 1: Collect Dataset

Downloads and generates ~1000 grain kernel images per class (5000 total):

```bash
python collect_dataset.py
```

For a quick demo with 100 images per class:

```bash
python collect_dataset.py --demo
```

You can also manually place your own grain images in `dataset/<ClassName>/` folders.

### Step 2: Preprocess Data

Filters, resizes, normalizes, and splits the dataset:

```bash
python preprocess.py
```

For synthetic/demo data, skip blur filtering:

```bash
python preprocess.py --skip-quality-filter
```

### Step 3: Train Models

Trains and compares all three models, saves the best one:

```bash
python train.py
```

Quick test with fewer epochs:

```bash
python train.py --epochs 5
```

### Step 4: Evaluate Model

Generates confusion matrix, ROC curves, and classification report:

```bash
python evaluate.py
```

### Step 5: Predict on New Images

Place unseen images in `new_test_images/` and run:

```bash
python predict.py
```

### Step 6: Run Flask Web App

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Complete Command Reference

### Windows

```cmd
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python collect_dataset.py
python preprocess.py --skip-quality-filter
python train.py
python evaluate.py
python predict.py
python app.py
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python collect_dataset.py
python preprocess.py --skip-quality-filter
python train.py
python evaluate.py
python predict.py
python app.py
```

---

## Project Workflow

```
collect_dataset.py  -->  preprocess.py  -->  train.py
                                                |
                           app.py  <--  evaluate.py
                                                |
                                          predict.py
```

---

## Model Comparison

Three models are trained and compared automatically:

| Model | Architecture | Strategy |
|-------|-------------|----------|
| **Custom CNN** | 4 Conv blocks + Dense layers | Trained from scratch |
| **MobileNetV2** | MobileNetV2 base + custom head | Transfer learning (ImageNet) |
| **ResNet50** | ResNet50 base + custom head | Transfer learning (ImageNet) |

Comparison metrics: Accuracy, Precision, Recall, F1 Score, Validation Accuracy, Validation Loss, Training Time.

The best model (highest validation accuracy, then F1 score) is saved as `saved_models/best_model.keras`.

---

## Output Files

| File | Location | Description |
|------|----------|-------------|
| `best_model.keras` | `saved_models/` | Best performing model |
| `training_history.pkl` | `saved_models/` | Training history for all models |
| `label_encoder.pkl` | `saved_models/` | Sklearn label encoder |
| `class_names.json` | `saved_models/` | Class name mapping |
| `confusion_matrix.png` | `outputs/` | Confusion matrix heatmap |
| `accuracy_curve.png` | `outputs/` | Training/validation accuracy |
| `loss_curve.png` | `outputs/` | Training/validation loss |
| `roc_curve.png` | `outputs/` | ROC curves (one-vs-rest) |
| `classification_report.txt` | `outputs/` | Detailed metrics report |
| `model_comparison.csv` | `outputs/` | Model comparison table |
| `prediction_results.csv` | `outputs/` | Predictions on new images |
| `training.log` | `outputs/` | Training log file |

---

## Future Improvements

- Fine-tune transfer learning base layers for higher accuracy
- Add support for diseased/damaged grain detection
- Implement real-time camera capture in the web app
- Deploy as a Docker container for cloud hosting
- Add model explainability (Grad-CAM visualizations)
- Support additional grain types (Sorghum, Millet, Rye)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Author

**College Mini Project — AI-Based Grain Classification System**

Developed as a complete machine learning workflow demonstration covering dataset collection through model deployment.
=======
# Grain-classification-using-deep-learning
>>>>>>> 0e2362ebed95d0006a88bd957a8caea3a091ef35
