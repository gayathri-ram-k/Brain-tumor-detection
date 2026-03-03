import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from dataset import create_dataloaders
from model import EfficientNetB2Classifier

def evaluate_model():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../data/raw')
    parser.add_argument('--model_path', type=str, default='../results/models/best_efficientnet_b2.pth')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--fig_dir', type=str, default='../results/figures')
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    _, _, test_loader, class_to_idx = create_dataloaders(args.data_dir, batch_size=args.batch_size)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    
    # Init Model
    model = EfficientNetB2Classifier(num_classes=4, pretrained=False)
    
    # Load Weights safely
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded weights from {args.model_path}")
    else:
        print(f"Warning: {args.model_path} not found. Running with untrained weights for testing structure.")
        
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    print("Evaluating Test Set...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # --- Metrics Computation ---
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')

    print(f"\n--- Evaluation Results ---")
    print(f"Accuracy : {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall   : {recall*100:.2f}%")
    print(f"F1-Score : {f1*100:.2f}%")

    with open(os.path.join(args.fig_dir, "metrics_report.txt"), "w") as f:
        f.write(f"Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"Precision: {precision*100:.2f}%\n")
        f.write(f"Recall: {recall*100:.2f}%\n")
        f.write(f"F1-Score: {f1*100:.2f}%\n")

    # --- Confusion Matrix (300 DPI) ---
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6), dpi=300)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, annot_kws={"size": 14})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(args.fig_dir, 'confusion_matrix.png'))
    plt.close()

    # --- Multi-class ROC Curve (300 DPI) ---
    y_test_bin = label_binarize(all_labels, classes=[0, 1, 2, 3])
    all_probs = np.array(all_probs)
    
    plt.figure(figsize=(8,6), dpi=300)
    colors = ['aqua', 'darkorange', 'cornflowerblue', 'green']
    for i, color in zip(range(4), colors):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f'ROC curve of class {class_names[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('Receiver Operating Characteristic', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(args.fig_dir, 'roc_curve.png'))
    plt.close()

    print(f"Plots saved to {args.fig_dir}")

if __name__ == '__main__':
    evaluate_model()
