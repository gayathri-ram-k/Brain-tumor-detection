import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

from dataset import create_dataloaders
from model import EfficientNetB2Classifier


# ---------------- IEEE STYLE ---------------- #

def ieee_style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300
    })


def plot_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    ieee_style()
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    # Loss Curve
    plt.figure()
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve_ieee.png"))
    plt.close()

    # Accuracy Curve
    plt.figure()
    plt.plot(epochs, train_accs, label="Train Accuracy", linewidth=2)
    plt.plot(epochs, val_accs, label="Validation Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_curve_ieee.png"))
    plt.close()


def plot_conf_matrix(y_true, y_pred, class_names, save_dir):
    ieee_style()
    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_ieee.png"))
    plt.close()


def plot_roc_curve(y_true, y_probs, class_names, save_dir):
    ieee_style()
    num_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure()
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2,
                 label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curve_ieee.png"))
    plt.close()


# ---------------- TRAIN ---------------- #

def train():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../data/raw")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)  # safer for MX450
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--save_dir", default="../results/models")
    parser.add_argument("--fig_dir", default="../results/figures")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    train_loader, val_loader, test_loader, class_to_idx = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=2
    )

    class_names = list(class_to_idx.keys())
    num_classes = len(class_names)

    model = EfficientNetB2Classifier(
        num_classes=num_classes,
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=2)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    early_stop_counter = 0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(args.epochs):

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 40)

        for phase in ["train", "val"]:

            if phase == "train":
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0
            running_corrects = 0
            total = 0

            for inputs, labels in loader:

                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()

                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = torch.argmax(outputs, 1)

                if phase == "train":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += (preds == labels).sum().item()
                total += inputs.size(0)

            epoch_loss = running_loss / total
            epoch_acc = 100 * running_corrects / total

            print(f"{phase.upper()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

            if phase == "train":
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc)
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc)
                scheduler.step(epoch_loss)

                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    torch.save(model.state_dict(),
                               os.path.join(args.save_dir, "best_model.pth"))
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1

        if early_stop_counter >= args.patience:
            print("Early stopping triggered.")
            break

    print("\nTraining Complete.")

    # ---------------- TEST ---------------- #

    print("\nEvaluating on Test Set...")
    model.load_state_dict(torch.load(
        os.path.join(args.save_dir, "best_model.pth"),
        map_location=device
    ))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    plot_curves(train_losses, val_losses, train_accs, val_accs, args.fig_dir)
    plot_conf_matrix(all_labels, all_preds, class_names, args.fig_dir)
    plot_roc_curve(np.array(all_labels), np.array(all_probs), class_names, args.fig_dir)

    print("\nAll IEEE graphs saved successfully.")


if __name__ == "__main__":
    train()