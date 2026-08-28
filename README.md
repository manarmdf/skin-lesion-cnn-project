# Skin Lesion Classification using a Custom CNN (HAM10000)

A convolutional neural network built **from scratch** (no transfer learning) to classify dermatoscopic images into 7 categories of skin lesions, trained on the **HAM10000** dataset — a step toward AI-assisted early detection of skin cancer.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

Skin cancer is one of the most common cancers worldwide, and early detection significantly improves treatment outcomes. This project explores whether a lightweight, custom-built CNN can learn to distinguish between seven types of skin lesions directly from dermatoscopic images, without relying on large pretrained backbones like VGG16 or ResNet.

## Dataset

**[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)** ("Human Against Machine with 10000 training images") — 10,015 dermatoscopic images collected from the Department of Dermatology at the Medical University of Vienna and a dermatology clinic in Queensland, Australia.

| Class | Description |
|---|---|
| `akiec` | Actinic keratoses and intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

## Preprocessing Pipeline

- **Linked images to metadata** (lesion ID, diagnosis, anatomical location)
- **Removed corrupted / unreadable images** to prevent training crashes
- **Split by `lesion_id`** (not by image) to prevent data leakage — images of the same lesion never appear in both train and test sets
- **Resized** all images to 128×128 and **normalized** pixel values to [0, 1]
- **Data augmentation**: rotation, horizontal flip, width/height shift, zoom
- **Class weighting** to counter severe class imbalance (e.g. `nv` has 663 test samples vs. `vasc`'s 14)

**Split:** 80% train / 10% validation / 10% test, split at the lesion level.

## Model Architecture

A custom CNN with 4 convolutional blocks:

```
Input (128×128×3)
 → [Conv 32 (3×3) → BatchNorm → ReLU → MaxPool] 
 → [Conv 64 (3×3) → BatchNorm → ReLU → MaxPool] 
 → [Conv 128 (3×3) → BatchNorm → ReLU → MaxPool] 
 → [Conv 256 (3×3) → BatchNorm → ReLU → MaxPool] 
 → Flatten 
 → Dense (256, ReLU) → Dropout (0.3) 
 → Dense (7, Softmax)
```

**Why build from scratch instead of transfer learning?** To keep full control over the architecture — filter sizes, depth, and regularization — and tailor the network specifically to the low-level textures and color patterns unique to dermatoscopic images.

- **Loss:** Categorical Cross-Entropy
- **Optimizer:** Adam (learning rate = 0.0005)
- **Regularization:** Dropout (0.3), Batch Normalization, Data Augmentation

## Hyperparameter Tuning (5-Fold Cross-Validation)

Grid search over learning rate and dropout rate:

| Learning Rate | Dropout | Mean Validation Accuracy |
|---|---|---|
| **0.0005** | **0.3** | **0.7007** ✅ Best |
| 0.0005 | 0.5 | 0.6858 |
| 0.001 | 0.3 | 0.6881 |
| 0.001 | 0.5 | 0.6834 |

## Results

**Overall test accuracy: 59%** (1,035 test images)

<p align="center">
  <img src="assets/training_curves.png" alt="Training and validation loss/accuracy curves" width="700">
</p>

<p align="center">
  <img src="assets/classification_report.png" alt="Per-class precision, recall, and F1-score" width="500">
</p>

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix across all 7 classes" width="500">
</p>

### Key observations

- The model performs strongly on the majority class (`nv`, F1 = 0.75) but struggles on visually similar or underrepresented classes — particularly **melanoma (`mel`)** and **actinic keratoses (`akiec`)**, which are frequently confused with `nv` and `bcc` due to overlapping shape and color features.
- Rare classes (`df`, `vasc`) suffer from limited training samples despite class weighting.
- The weighted average F1-score (0.63) is notably higher than the macro average (0.41), confirming the class imbalance is the main bottleneck rather than the architecture itself.

## Challenges & Solutions

| Challenge | Solution |
|---|---|
| Corrupted images crashing training | Added a data-filtering/validation step before training |
| Long training time (6–8 hrs/run) | Switched to Google Colab Pro for faster GPU access |
| Severe class imbalance | Applied class weighting during training |
| Risk of data leakage | Split strictly by `lesion_id`, not image ID |

## Possible Next Steps

- Compare against transfer-learning baselines (EfficientNet, ResNet50) to quantify the accuracy trade-off of training from scratch
- Apply focal loss or oversampling to further address class imbalance on `mel`/`akiec`
- Add Grad-CAM visualizations to interpret which regions of an image drive each prediction

## Tech Stack

`Python` · `TensorFlow / Keras` · `NumPy` · `Pandas` · `Scikit-learn` · `Matplotlib`

## How to Run

```bash
git clone <your-repo-url>
cd skin-lesion-cnn-project
pip install -r requirements.txt
jupyter notebook skin_lesion_cnn.ipynb
```

---

*This project was completed as part of a Neural Networks & Deep Learning course. The write-up above summarizes the original coursework for portfolio purposes.*
