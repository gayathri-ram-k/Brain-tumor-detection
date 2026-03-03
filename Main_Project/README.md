# IEEE Brain Tumor Detection System

This repository provides an end-to-end framework for multi-class Brain Tumor Classification (Glioma, Meningioma, Pituitary, Notumor) utilizing PyTorch (EfficientNet-B2) and deployed via Django. It includes advanced Grad-CAM explainability, generating bounding boxes and high-resolution IEEE-ready plotting metrics.

## 1. Environment Setup

It is highly recommended to use a virtual environment.
```bash

python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate # Linux/Mac

pip install -r requirements.txt
```

## 2. Dataset Preparation

1. Download the Kaggle Brain Tumor Classification MRI dataset. 
   *(URL: https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)*
2. Extract the dataset and arrange the images such that the directory structure mirrors the following exactly:

```text
c:\ml_projects\trail1_brain_tumor\IEEE_Project\data\raw\
    ├── glioma\
    ├── meningioma\
    ├── notumor\
    └── pituitary\
```
*Ensure there are NO nested folders. The images must be directly inside these four class folders.*

## 3. PyTorch Backend execution

Navigate to the `src/` directory.

### A. Training the Model
```bash
cd src
python train.py --epochs 30 --batch_size 32
```
This will:
- Read data from `../data/raw`.
- Dynamically split data into Train/Val/Test (70/15/15).
- Train an EfficientNet-B2 model.
- Save the best weights to `results/models/best_efficientnet_b2.pth`.
- Generate 300 DPI loss/accuracy curves in `results/figures/`.

### B. Evaluating the Model
```bash
python evaluate.py
```
This evaluates the saved model on the unseen Test set and generates:
- `confusion_matrix.png` (300 DPI)
- `roc_curve.png` (300 DPI)
- `metrics_report.txt` containing Accuracy, Precision, Recall, and F1-Score.

## 4. Django Frontend Web Application

Once the model `best_efficientnet_b2.pth` is present in `results/models/`, you can launch the medical diagnostic UI.

```bash
cd ../frontend

# Apply migrations
python manage.py migrate

# Start development server
python manage.py runserver
```

Open a browser and navigate to `http://127.0.0.1:8000`.
- Upload any MRI image.
- The system will run inference.
- It will return the Predicted Class, Confidence Percentage, and side-by-side view of the original MRI and the Grad-CAM Activation Heatmap overlay with bounding boxes.

## 5. Publications Material

Access `docs/research_templates.md` for pre-formatted methodology, ablation, and comparison templates intended for importing rapidly into your IEEE manuscript.
