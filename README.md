# ARA 7.0 — Road Damage Segmentation

Deep Learning project for **road damage segmentation** using **UNet++**, **UNet**, and **EfficientNet encoders** with:

- 5-Fold Cross Validation
- Ensemble Prediction
- Threshold & Postprocessing Tuning
- Mixed Precision Training (AMP)
- Albumentations Augmentation
- PyTorch + segmentation_models_pytorch

This project is optimized for **local execution on Windows (VS Code)** and supports both **CPU** and **CUDA GPU** environments.

---

## 📌 Features

- ✅ UNet++ with EfficientNet-B2 encoder
- ✅ UNet with EfficientNet-B4 encoder
- ✅ 5-Fold Stratified Cross Validation
- ✅ Ensemble inference
- ✅ Automatic threshold tuning
- ✅ Morphological postprocessing
- ✅ Dice + BCE + Lovasz combined loss
- ✅ AMP (Automatic Mixed Precision)
- ✅ Reproducible training pipeline
- ✅ Local VS Code friendly notebook

---

## 🧠 Model Architecture

### Models Used

| Model | Encoder |
|---|---|
| UNet++ | EfficientNet-B2 |
| UNet | EfficientNet-B4 |

### Training Strategy

- Encoder freezing at early epochs
- Fine-tuning after epoch 22
- OneCycleLR Scheduler
- Stratified K-Fold based on mask coverage
- Ensemble weighting for final prediction

---

## 📂 Project Structure

```bash
project-root/
│
├── ara_vscode.ipynb
├── requirements.txt
├── README.md
│
├── folderdata/
│   └── dataset/
│       └── dataset/
│           ├── train/
│           │   ├── images/
│           │   └── mask/
│           │
│           └── test/
│               └── images/
│
└── weights_kfold5/
```

---

## 📦 Installation

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/REPOSITORY_NAME.git
cd REPOSITORY_NAME
```

### 2. Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / MacOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Notebook

Open the notebook:

```bash
ara_vscode.ipynb
```

Run all cells sequentially.

The notebook automatically:

- Detects CPU/GPU
- Configures batch size
- Creates folds
- Trains models
- Tunes thresholds
- Saves best weights

---

## 🖥️ Hardware Support

### CPU Mode

The notebook automatically switches to safe CPU settings:

```python
BATCH_SIZE = 2
NUM_WORKERS = 0
```

### GPU Mode (CUDA)

If CUDA is available:

```python
BATCH_SIZE = 8
NUM_WORKERS = 4
```

---

## 📊 Dataset

Dataset structure:

```bash
dataset/
├── train/
│   ├── images/
│   └── mask/
│
└── test/
    └── images/
```

### Training Data

- Train Images: 498
- Train Masks: 498
- Test Images: 295

---

## 🔍 Exploratory Data Analysis (EDA)

The notebook includes:

- Mask coverage distribution
- Damage component analysis
- Overlay visualization
- Small vs large damage comparison

---

## 🧪 Loss Function

Combined segmentation loss:

```python
0.4 * Dice Loss
0.3 * BCE Loss
0.3 * Lovasz Loss
```

---

## 🛠️ Data Augmentation

Using Albumentations:

- Horizontal Flip
- Shift / Scale / Rotate
- Brightness & Contrast
- Gaussian Noise
- Motion Blur

---

## 📈 Validation Strategy

### 5-Fold Stratified K-Fold

Stratification based on mask coverage:

```python
bins = np.digitize(coverages, bins=[0.001, 0.01, 0.05])
```

---

## 💾 Output

Best model weights are automatically saved:

```bash
weights_kfold5/
```

Generated files:

- `.pt` model weights
- `.npz` validation predictions
- tuned thresholds
- best postprocessing parameters

---

## 📚 Main Libraries

- PyTorch
- segmentation_models_pytorch
- timm
- Albumentations
- OpenCV
- scikit-learn
- NumPy
- Pandas

---

## ⚡ Notes

- Colab-specific commands were removed.
- Designed for VS Code local execution.
- Works on Windows/Linux.
- GPU is highly recommended for faster training.

---

## 📄 License

This project is intended for educational, research, and competition purposes.

---

## 👨‍💻 Author

Felix Ryan Agusta  
Student of Data Science — Politeknik Elektronika Negeri Surabaya
