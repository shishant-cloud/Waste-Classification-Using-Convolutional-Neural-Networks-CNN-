# 🗂 Dataset Description: Waste Classification Data

## 🔗 Dataset Link

**Kaggle:** https://www.kaggle.com/datasets/techsash/waste-classification-data

| Item | Details |
|---|---|
| Dataset name | Waste Classification Data |
| Author | Sashaank Sekar (Kaggle user: `techsash`) |
| Platform | Kaggle |
| Task | Binary image classification |
| Classes | Organic (`O`) and Recyclable (`R`) |
| Total images | 25,077 |
| Image type | Colour (RGB) photographs, `.jpg` |
| Predefined split | `TRAIN` and `TEST` folders |

> The dataset is **not** stored in this repository. Please download it from the Kaggle link above and follow its license and terms of use.

---

## 📖 About the Dataset

This dataset contains photographs of everyday waste items labelled into two categories:

- **Organic (O):** biodegradable items such as food, fruit, vegetables, plants, flowers and garden waste.
- **Recyclable (R):** dry items such as cups, cans, bottles, packaging, paper, magazines, cutlery and containers.

It is widely used for beginner and intermediate computer-vision projects on waste segregation, smart bins and sustainable waste management.

---

## 📁 Folder Structure

After extracting the downloaded archive, the data is organised as:

```
DATASET/
├── TRAIN/
│   ├── O/        # organic images
│   └── R/        # recyclable images
└── TEST/
    ├── O/
    └── R/
```

The notebook searches the extracted folder recursively and locates the `TRAIN` and `TEST` directories automatically.

---

## 📊 Class Distribution (as audited in this project)

| Folder | Organic (O) | Recyclable (R) | Total |
|---|---|---|---|
| TRAIN | 12,565 | 9,999 | 22,564 |
| TEST | 1,401 | 1,112 | 2,513 |
| **Overall** | **13,966** | **11,111** | **25,077** |

- Organic images are about **55.7%** of the training folder and **55.8%** of the test folder, so the data is **moderately imbalanced**. Accuracy alone is therefore not enough, and class-wise precision, recall and F1-score are reported.

### How the data was split in this project

| Partition | Source | Organic | Recyclable | Total |
|---|---|---|---|---|
| Training | 85% of `TRAIN` (seed 42) | 10,699 | 8,481 | 19,180 |
| Validation | 15% of `TRAIN` (seed 42) | 1,866 | 1,518 | 3,384 |
| Test | `TEST` folder (never used for training or tuning) | 1,401 | 1,112 | 2,513 |

---

## ⚙️ Preprocessing Used in This Project

| Step | Setting |
|---|---|
| Resize | 128 × 128 pixels |
| Colour mode | RGB (3 channels) |
| Batch size | 32 |
| Label encoding | Binary: `O = 0`, `R = 1` |
| Pixel scaling | Divided by 255 inside the model (range 0 to 1) |
| Augmentation (training only) | Random horizontal flip, random rotation (±5% of a full turn) |
| Test data order | Not shuffled, so predictions align with labels |

---

## ⬇️ How to Download

### Option 1: Manual
1. Open the Kaggle link above and sign in.
2. Click **Download** and extract the ZIP file.
3. Make sure the `TRAIN` and `TEST` folders are available and update the dataset path in the notebook.

### Option 2: Kaggle CLI
```bash
pip install kaggle
# Place your kaggle.json API token in ~/.kaggle/ (Kaggle > Settings > API > Create New Token)
kaggle datasets download -d techsash/waste-classification-data
unzip waste-classification-data.zip -d DATASET
```

### Option 3: Google Colab (as used in the project)
Upload `archive.zip` to Google Drive, mount Drive in Colab and extract it:
```python
from google.colab import drive
drive.mount('/content/drive')

import zipfile
with zipfile.ZipFile('/content/drive/MyDrive/archive.zip') as z:
    z.extractall('/content/dataset')
```

---

## 💻 Loading the Data (TensorFlow / Keras)

```python
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory(
    "DATASET/TRAIN", validation_split=0.15, subset="training",
    seed=42, image_size=(128, 128), batch_size=32, label_mode="binary")

val_ds = tf.keras.utils.image_dataset_from_directory(
    "DATASET/TRAIN", validation_split=0.15, subset="validation",
    seed=42, image_size=(128, 128), batch_size=32, label_mode="binary")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "DATASET/TEST", image_size=(128, 128), batch_size=32,
    label_mode="binary", shuffle=False)
```

---

## 🔄 Related Versions of the Dataset

Other versions derived from this data exist, so please make sure you cite the one you use. The counts in this project (25,077 images) correspond to the **original Kaggle version** linked above.

- **Waste Classification Data v2** (Kaggle, by `sapal6`): extension with an additional non-recyclable category.
- **Waste Classification Dataset** (Mendeley Data, Nnamoko): restructured and cleaned version with fewer images.

---

## ⚠️ Notes and Limitations

- Images are web-style photographs, mostly of single items on clean or simple backgrounds; performance on real bins or conveyor belts may differ.
- Packaged or labelled food items (for example carrots in packaging) can look similar to recyclable items and cause errors.
- Web-collected data can contain near-duplicate images, which may make validation scores slightly optimistic when the split is random.
- Labels are coarse (two classes). Hazardous waste and non-recyclable waste are not represented.
- Check the dataset's license and terms on the Kaggle page before redistributing the images or using them commercially.

---

## 📚 Citation

**APA**
> Sekar, S. (2019). *Waste Classification Data* [Data set]. Kaggle. https://www.kaggle.com/datasets/techsash/waste-classification-data

**BibTeX**
```bibtex
@misc{sekar_waste_classification_data,
  author       = {Sekar, Sashaank},
  title        = {Waste Classification Data},
  year         = {2019},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/techsash/waste-classification-data}}
}
```

> Please verify the publication year on the Kaggle page and adjust the citation if needed.

---

## 🙏 Credits

Dataset created and shared by **Sashaank Sekar** on Kaggle. All rights remain with the original author and the image owners. This repository only documents how the dataset was used in the *Waste Classification using CNN* project. 
