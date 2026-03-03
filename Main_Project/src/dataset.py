import os
import glob
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class BrainTumorDataset(Dataset):
    """
    Custom PyTorch Dataset for Brain Tumor Classification.
    Returns: image tensor, integer label.
    """
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_data_transforms():
    """
    Returns dictionaries of transformations for training, validation, and testing.
    Uses 260x260 image size for EfficientNet-B2.
    """
    # ImageNet mean and std
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((260, 260)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((260, 260)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return {"train": train_transform, "val": val_test_transform, "test": val_test_transform}

def create_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Scans the data directory, performs a stratified 70/15/15 split, 
    and returns DataLoaders for train, val, and test.
    """
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    filepaths = []
    labels = []

    # Gather data from the raw directory safely mapping to class labels
    for cls_name in classes:
        cls_dir = os.path.join(data_dir, cls_name)
        if not os.path.exists(cls_dir):
            continue
            
        # Ensure only relevant image extensions are picked
        extensions = ('*.png', '*.jpg', '*.jpeg')
        cls_files = []
        for ext in extensions:
            cls_files.extend(glob.glob(os.path.join(cls_dir, ext)))
            cls_files.extend(glob.glob(os.path.join(cls_dir, ext.upper()))) # Handle uppercase extensions
        
        filepaths.extend(cls_files)
        labels.extend([class_to_idx[cls_name]] * len(cls_files))

    if len(filepaths) == 0:
        raise ValueError(f"No images found in {data_dir}. Ensure structure is data/raw/<class_name>/<images>")

    # Stratified Split: Train(70%), Temp(30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        filepaths, labels, test_size=0.30, stratify=labels, random_state=42
    )
    # Split Temp into Val(15%) and Test(15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    transforms_dict = get_data_transforms()

    train_dataset = BrainTumorDataset(X_train, y_train, transform=transforms_dict['train'])
    val_dataset = BrainTumorDataset(X_val, y_val, transform=transforms_dict['val'])
    test_dataset = BrainTumorDataset(X_test, y_test, transform=transforms_dict['test'])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Dataset Split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return train_loader, val_loader, test_loader, class_to_idx
