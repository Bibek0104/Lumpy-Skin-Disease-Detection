# An Attention-Enhanced Hybrid CNN-Transformer Framework for Automated Detection of Lumpy Skin Disease in Cattle

## Project Overview

Lumpy Skin Disease (LSD) is a viral disease affecting cattle and can cause significant economic losses in the livestock industry. Early identification is important for disease management and prevention.

This project explores deep learning-based image classification techniques for automated detection of Lumpy Skin Disease in cattle.

Multiple deep learning architectures are implemented and evaluated, including EfficientNetB0, CBAM-enhanced EfficientNetB0, Transformer-based models, and a hybrid CNN-Transformer architecture.

The experiments investigate model performance under both group-aware random splitting and source-held-out evaluation.

**The EfficientNetB0 baseline was selected as the primary model based on its stronger LSD recall, F1-score, and ROC-AUC in the source-held-out evaluation.**

---

## Project Objectives

- Develop an automated image-based system for detecting Lumpy Skin Disease in cattle.
- Combine publicly available cattle skin image datasets.
- Perform duplicate detection and data cleaning.
- Implement and compare different deep learning architectures.
- Evaluate model generalization using a source-held-out test dataset.
- Apply Grad-CAM to visualize image regions influencing model predictions.

---

## Dataset Information

The project uses publicly available images collected from three sources:

1. **Zenodo:** [Lumpy Skin Disease Dataset](https://zenodo.org/records/11003967)
2. **Mendeley Data:** [Lumpy Skin Images Dataset](https://doi.org/10.17632/w36hpf86j2.1)
3. **Kaggle:** Cattle image datasets containing healthy, Lumpy Skin Disease, and Foot-and-Mouth Disease categories.

### Dataset Preprocessing

The following preprocessing operations were performed:

- Image inventory and integrity verification.
- Exact duplicate detection using MD5 hashing.
- Near-duplicate identification using perceptual hashing (pHash).
- Image grouping to prevent duplicate leakage across dataset splits.
- Label standardization.
- Removal of conflicting image groups.
- Exclusion of Foot-and-Mouth Disease images from the primary binary classification task.

### Final Dataset Distribution

| Class | Number of Images |
|---|---:|
| Lumpy Skin Disease (LSD) | 1,830 |
| Normal | 2,663 |
| **Total** | **4,493** |

The final binary dataset contains 3,110 image groups.

**Note:** The original datasets are not included in this repository. Users must obtain the datasets from their respective sources and organize them according to the paths expected by the notebook.

---

## Model Architectures

Four main architectures were investigated.

### 1. EfficientNetB0 (Baseline)

- ImageNet-pretrained EfficientNetB0.
- Transfer learning for binary classification.
- Final classification layer modified for two classes.
- Selected as the primary model.

### 2. EfficientNetB0 + CBAM

- EfficientNetB0 feature extraction.
- Convolutional Block Attention Module (CBAM).
- Channel and spatial attention mechanisms.
- Global average pooling and classification layer.

### 3. EfficientNetB0 + Transformer

- EfficientNetB0 convolutional feature extraction.
- Feature projection to 256 dimensions.
- 49 image tokens with positional embeddings.
- Two Transformer encoder layers.
- Four attention heads.

### 4. Hybrid CNN-Transformer

- EfficientNetB0 feature extraction.
- CBAM attention module.
- Feature projection to 256 dimensions.
- Transformer encoder with two layers and four attention heads.
- Final binary classification.

The hybrid architecture combines convolutional feature extraction, attention mechanisms, and Transformer-based feature modelling.

---

## Experimental Methodology

Two experimental settings were conducted.

### Experiment 1: Group-Aware Random Split

The dataset was divided into:

| Subset | Images |
|---|---:|
| Training | 3,180 |
| Validation | 644 |
| Testing | 669 |
| **Total** | **4,493** |

- Training: 70%
- Validation: 15%
- Testing: 15%

Image groups were kept separate across the three subsets to prevent duplicate leakage.

### Experiment 2: Zenodo Source-Held-Out Evaluation

In this experiment, Zenodo images were reserved exclusively for external testing.

| Subset | Images |
|---|---:|
| Training | 1,881 |
| Validation | 332 |
| External Testing (Zenodo) | 1,000 |
| **Total** | **3,213** |

The training and validation sets were constructed using non-Zenodo image groups.

This experiment was designed to investigate the effect of dataset-source differences on model performance. It does not represent independent clinical validation.

---

## Experimental Results

### Experiment 1: Validation Performance

| Model | Accuracy (%) | ROC-AUC (%) | LSD Precision (%) | LSD Recall (%) | LSD F1 (%) |
|---|---:|---:|---:|---:|---:|
| EfficientNetB0 | 96.27 | 98.52 | 97.35 | 93.80 | 95.54 |
| EfficientNetB0 + CBAM | 94.10 | 98.41 | 94.03 | 91.97 | 92.99 |
| EfficientNetB0 + Transformer | 94.10 | 97.67 | 93.70 | 92.34 | 93.01 |

EfficientNetB0 achieved the strongest validation performance among the three evaluated architectures.

### Experiment 2: Zenodo External Test Performance

| Metric | EfficientNetB0 | Hybrid CNN-Transformer |
|---|---:|---:|
| Accuracy | 89.10% | 89.20% |
| ROC-AUC | 96.17% | 94.51% |
| LSD Precision | 78.93% | 81.46% |
| LSD Recall | **89.21%** | 85.08% |
| LSD F1-score | **83.76%** | 83.23% |
| Normal Recall | 89.05% | 91.09% |

### Model Selection

EfficientNetB0 was selected as the primary model because it achieved:

- Higher LSD recall.
- Higher LSD F1-score.
- Higher ROC-AUC.
- Fewer missed LSD images on the external test dataset.

Although the hybrid model achieved marginally higher overall accuracy, EfficientNetB0 demonstrated stronger performance on the LSD detection metrics prioritized in this study.

---

## Model Explainability Using Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was used to visualize image regions that influenced EfficientNetB0 predictions.

The external test predictions were categorized into:

- True Positive (TP)
- False Positive (FP)
- True Negative (TN)
- False Negative (FN)

Three representative images were selected from each category for visualization.

Grad-CAM provides visual insights into model behaviour. These visualizations do not establish that the highlighted regions correspond to medically confirmed lesions.

---

## Technologies and Libraries

The project was implemented using:

- Python
- Google Colab
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PIL (Pillow)
- OpenCV

### Main Training Configuration

| Parameter | Configuration |
|---|---|
| Input Image Size | 224 × 224 |
| Optimizer | AdamW |
| Loss Function | Weighted Cross-Entropy |
| Learning Rate (Baseline) | 0.0001 |
| Weight Decay (Baseline) | 0.0001 |
| Maximum Epochs | 15 |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Pretrained Weights | ImageNet |
| Classification Classes | LSD, Normal |

---

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bibek0104/Lumpy-Skin-Disease-Detection.git
```

### Step 2: Open the Notebook

Open `LUMPY_SKIN_PROJECT.ipynb` using Google Colab.

### Step 3: Prepare the Dataset

Download the required datasets from their original sources.

Organize the image folders according to the directory structure and paths specified in the notebook.

### Step 4: Configure Google Drive

Mount Google Drive in Google Colab and configure the project directory.

### Step 5: Install Dependencies

The notebook uses PyTorch and common Python machine learning libraries. Install any missing dependencies in the Colab environment as required.

### Step 6: Execute the Notebook

Run the notebook cells in their intended order to perform:

1. Dataset preparation.
2. Duplicate detection and removal.
3. Dataset splitting.
4. Model construction.
5. Model training.
6. Performance evaluation.
7. Model comparison.
8. Grad-CAM visualization.

**Note:** Training time depends on the available hardware. The experiments were conducted in Google Colab, and CPU execution can require considerably more time.

---

## Repository Structure

```text
Lumpy-Skin-Disease-Detection/
│
├── LUMPY_SKIN_PROJECT.ipynb
│
├── README.md
│
└── .gitignore
```

The notebook contains the implementation of dataset preprocessing, model development, training, evaluation, and explainability.

---

## Limitations

- The study uses publicly available datasets collected from different sources.
- Dataset-source differences may influence model performance.
- External evaluation was conducted using a single held-out dataset source.
- The system performs binary image classification rather than comprehensive clinical diagnosis.
- Further evaluation using larger, diverse, and veterinary-verified datasets is necessary.

**This project is intended for research and preliminary screening support. It is not a replacement for professional veterinary diagnosis.**

---

## Future Work

- Collect larger and more diverse veterinary image datasets.
- Evaluate the models using multiple independent external datasets.
- Investigate multi-class disease severity classification.
- Explore object detection and lesion localization.
- Improve model robustness and prediction calibration.
- Conduct veterinary expert evaluation of explainability results.

---

## Citation

If you use this project in your research, please cite the associated research paper once it is published.

**Project Repository:**

https://github.com/Bibek0104/Lumpy-Skin-Disease-Detection

---

## Authors

**Project:** An Attention-Enhanced Hybrid CNN-Transformer Framework for Automated Detection of Lumpy Skin Disease in Cattle.

**Repository:** [Bibek0104/Lumpy-Skin-Disease-Detection](https://github.com/Bibek0104/Lumpy-Skin-Disease-Detection)

---

## Acknowledgment

The authors acknowledge the contributors of the publicly available datasets hosted on Kaggle, Mendeley Data, and Zenodo.

We also acknowledge the open-source communities behind PyTorch, Torchvision, Scikit-learn, and other libraries used in this research.
