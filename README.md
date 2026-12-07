# ♻️ Waste Classification using a Convolutional Neural Network (CNN)

A lightweight deep-learning model that looks at a photograph of a waste item and classifies it as **Organic (O)** or **Recyclable (R)**. The network has only **109,889 trainable parameters**, reaches **92.72% accuracy** on an unseen test set, and comes with error analysis, feature-map visualisation and Grad-CAM explanations.

> B.Tech Project · Department of AI & ML and Cyber Security · COER University, Roorkee · Session 2026–27

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Results](#-key-results)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Training Setup](#-training-setup)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [How to Run](#-how-to-run)
- [Predicting on a New Image](#-predicting-on-a-new-image)
- [Explainability](#-explainability)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)

---

## 🔎 Overview

Correct segregation of waste at the source is essential for composting and recycling, but manual sorting is slow, inconsistent and unsafe for workers. This project trains a compact CNN **from scratch** (no pre-trained backbone) to automate the first step: separating organic waste from recyclable waste.

**Highlights**
- Binary image classification: Organic vs Recyclable
- Augmentation built into the model (random flip and rotation)
- Global Average Pooling + Dropout for strong regularisation
- Early stopping, learning-rate scheduling and checkpointing
- Evaluation with accuracy, precision, recall, F1, confusion matrix, ROC-AUC and average precision
- Misclassification analysis, feature-map visualisation and Grad-CAM
- Trained model saved for reuse (`.keras` format)

---

## 📊 Key Results

Evaluated on the 2,513 test images that were never used for training or tuning.

| Metric | Value |
|---|---|
| Test accuracy | **92.72%** |
| Test loss | 0.2155 |
| Macro F1-score | 0.9258 |
| Weighted F1-score | 0.9270 |
| ROC-AUC | **0.9709** |
| Average precision | 0.9636 |
| Trainable parameters | 109,889 (~429 KB) |

**Class-wise performance**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Organic (O) | 0.9194 | 0.9529 | 0.9359 | 1,401 |
| Recyclable (R) | 0.9378 | 0.8948 | 0.9158 | 1,112 |

**Confusion matrix** (Recyclable = positive class)

| Actual \ Predicted | Organic | Recyclable |
|---|---|---|
| Organic | 1,335 | 66 |
| Recyclable | 117 | 995 |

2,330 of 2,513 images were classified correctly. About 10.5% of recyclable items are predicted as organic, versus 4.7% in the opposite direction.

---

## 🗂 Dataset

- **Source:** public *Waste Classification Data* on Kaggle (Organic / Recyclable images). Please verify the exact dataset page and license before redistributing.
- **Structure:**

```
DATASET/
├── TRAIN/
│   ├── O/   (organic)
│   └── R/   (recyclable)
└── TEST/
    ├── O/
    └── R/
```

| Partition | Organic | Recyclable | Total |
|---|---|---|---|
| Training (85% of TRAIN) | 10,699 | 8,481 | 19,180 |
| Validation (15% of TRAIN) | 1,866 | 1,518 | 3,384 |
| Test (TEST folder) | 1,401 | 1,112 | 2,513 |

The dataset is **not** included in this repository. Download it and place the archive as described in [How to Run](#-how-to-run).

---

## 🧠 Model Architecture

| Layer | Output shape | Params |
|---|---|---|
| Input + Rescaling (1/255) | 128×128×3 | 0 |
| RandomFlip (horizontal) | 128×128×3 | 0 |
| RandomRotation (0.05) | 128×128×3 | 0 |
| Conv2D 32, 3×3, ReLU | 126×126×32 | 896 |
| MaxPooling2D 2×2 | 63×63×32 | 0 |
| Conv2D 64, 3×3, ReLU | 61×61×64 | 18,496 |
| MaxPooling2D 2×2 | 30×30×64 | 0 |
| Conv2D 128, 3×3, ReLU | 28×28×128 | 73,856 |
| MaxPooling2D 2×2 | 14×14×128 | 0 |
| GlobalAveragePooling2D | 128 | 0 |
| Dense 128, ReLU | 128 | 16,512 |
| Dropout (0.3) | 128 | 0 |
| Dense 1, Sigmoid | 1 | 129 |
| **Total** | | **109,889** |

The sigmoid output is the probability that the item is **Recyclable**; a threshold of 0.5 gives the class label (O = 0, R = 1).

---

## ⚙️ Training Setup

| Setting | Value |
|---|---|
| Image size | 128 × 128 RGB |
| Batch size | 32 |
| Train / validation split | 85% / 15% (seed 42) |
| Optimiser | Adam, initial LR 0.001 |
| Loss | Binary cross-entropy |
| Metrics | Accuracy, Precision, Recall |
| Dropout | 0.3 |
| EarlyStopping | monitor `val_loss`, patience 4, restore best weights |
| ReduceLROnPlateau | factor 0.2, patience 2, min LR 1e-5 |
| ModelCheckpoint | save best model by `val_loss` |
| Epochs | 20 per stage, two consecutive stages |

Training used a GPU-enabled Google Colab runtime with TensorFlow 2.x and Keras.

---

## 📁 Project Structure

Suggested layout for the repository:

```
.
├── Waste_Classification_CNN.ipynb   # Full notebook: data audit, training, evaluation, Grad-CAM
├── waste_classification_cnn.keras   # Saved trained model (add after training)
├── class_names.json                 # ["O", "R"]
├── requirements.txt
├── images/                          # Figures used in this README (optional)
├── report/
│   └── Waste_Classification_Project_Report.docx
└── README.md
```

---

## 🛠 Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**`requirements.txt`** (suggested)

```
tensorflow
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
pillow
jupyter
```

---

## ▶️ How to Run

### Option A: Google Colab (as used in the project)
1. Upload the dataset archive (`archive.zip`) to Google Drive.
2. Open `Waste_Classification_CNN.ipynb` in Google Colab.
3. Set **Runtime → Change runtime type → GPU**.
4. Update the Drive path to `archive.zip` in the data-loading cell.
5. Run all cells in order. The notebook mounts Drive, extracts the data, audits the classes, trains the model, evaluates it on the test set and saves the model.

### Option B: Local machine
1. Download and extract the dataset so that the `TRAIN` and `TEST` folders exist.
2. Edit the dataset path in the notebook.
3. Launch Jupyter and run all cells:

```bash
jupyter notebook Waste_Classification_CNN.ipynb
```

---

## 🔮 Predicting on a New Image

```python
import json
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("waste_classification_cnn.keras")
class_names = json.load(open("class_names.json"))   # ["O", "R"]

img = tf.keras.utils.load_img("sample.jpg", target_size=(128, 128))
x = tf.keras.utils.img_to_array(img)[None, ...]      # rescaling is inside the model

p_recyclable = float(model.predict(x)[0][0])
label = class_names[1] if p_recyclable >= 0.5 else class_names[0]
print(f"Prediction: {label}  |  P(Recyclable) = {p_recyclable:.4f}")
```

Tip: treat probabilities between roughly 0.3 and 0.7 as *uncertain* and send them for human review.

---

## 👁 Explainability

The notebook includes:
- **Feature maps** of the three convolutional layers for a sample image
- **Misclassified-image gallery** with the model's confidence
- **Grad-CAM** heat maps computed on the last convolutional layer (`conv2d_2`)

These show that early layers react to edges and colour boundaries, deeper layers to more localised patterns, and that the model can be sensitive to packaging, text and background cues.

---

## ⚠️ Limitations

- Binary task only (organic vs recyclable); no finer material classes.
- Web-style photographs of single items; real bins and conveyor belts are untested.
- Single training run with one seed, so no confidence intervals.
- Validation split is random within the training folder, so near-duplicate images may inflate validation scores.
- Some errors are made with high confidence; probabilities are not calibrated.
- Main error type found: packaged or unusually coloured vegetables predicted as recyclable.

---

## 🚀 Future Work

- Compare with transfer learning (MobileNetV2, ResNet, EfficientNet)
- Higher resolution, batch normalisation and residual connections
- Multi-class recognition (plastic, glass, metal, paper, e-waste, hazardous)
- Class weighting, threshold tuning and probability calibration
- Multiple-seed / k-fold evaluation and dataset de-duplication
- Real-world data and object detection for several items per frame
- Quantisation and deployment on smart bins and mobile devices

---

## 🙏 Acknowledgements

- Project guide and department faculty, COER University
- Creators of the public waste-classification dataset
- TensorFlow, Keras, scikit-learn, Matplotlib, Seaborn and Plotly communities
- Google Colab for GPU resources

---

## 📄 License

Add your preferred license here (for example MIT) and include a `LICENSE` file. Check the dataset's own license before redistributing any images.

---

## 👤 Author

* Shishant * 
Guide: * Supriya Shukla *
📧 shishant45.2025@gmail.com · 🔗 Linkedin : https://www.linkedin.com/in/shishant-044aa9387/
