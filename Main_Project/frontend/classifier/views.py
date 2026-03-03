import os
import sys
import torch
from PIL import Image
import numpy as np
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings

# Add src to path to import PyTorch modules
sys.path.append(os.path.join(settings.BASE_DIR.parent, 'src'))
from model import EfficientNetB2Classifier
from dataset import get_data_transforms
from gradcam import GradCAM, apply_gradcam_overlay

# Global model loading (loaded once when server starts)
MODEL_PATH = os.path.join(settings.BASE_DIR.parent, 'results', 'models', 'best_efficientnet_b2.pth')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Classes dictionary based on alphabetical order of training
CLASSES = {0: 'GLIOMA', 1: 'MENINGIOMA', 2: 'NOTUMOR', 3: 'PITUITARY'}

try:
    model = EfficientNetB2Classifier(num_classes=4, pretrained=False)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}. Using untrained weights.")
    model = model.to(DEVICE)
    model.eval()
    
    grad_cam = GradCAM(model)
except Exception as e:
    print(f"Error loading model: {e}")
    model, grad_cam = None, None

transforms_dict = get_data_transforms()
val_transform = transforms_dict['val']

def predict_image(image_path):
    # Process image
    image = Image.open(image_path).convert("RGB")
    original_image_arr = np.array(image)
    
    # Transform
    input_tensor = val_transform(image).unsqueeze(0).to(DEVICE)
    
    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)
        
    class_idx = pred.item()
    confidence = conf.item() * 100
    class_name = CLASSES.get(class_idx, "Unknown")
    
    # Generate Grad-CAM
    # requires gradients so we must temporarily enable grad
    with torch.enable_grad():
        heatmap = grad_cam.generate_heatmap(input_tensor, class_idx)
        
    # Apply overlay
    # Save the gradcam overlay in same directory
    base_dir, filename = os.path.split(image_path)
    filename_no_ext, ext = os.path.splitext(filename)
    
    overlay_filename = f"{filename_no_ext}_gradcam{ext}"
    overlay_path = os.path.join(base_dir, overlay_filename)
    
    overlay_img, bboxes = apply_gradcam_overlay(original_image_arr, heatmap, save_path=overlay_path)
    
    return class_name, confidence, overlay_filename

def index(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('mri_image'):
        uploaded_file = request.FILES['mri_image']
        fs = FileSystemStorage()
        
        # Save original file
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_url = fs.url(filename)
        file_path = fs.path(filename)
        
        if model is None:
            context['error'] = "Model is not loaded."
            return render(request, 'classifier/index.html', context)
            
        try:
            # Predict and Generate Grad-CAM
            class_name, confidence, overlay_filename = predict_image(file_path)
            overlay_url = fs.url(overlay_filename)
            
            context['original_image'] = file_url
            context['gradcam_image'] = overlay_url
            context['prediction'] = class_name
            context['confidence'] = f"{confidence:.2f}"
            
        except Exception as e:
            context['error'] = f"Error processing image: {str(e)}"
            
    return render(request, 'classifier/index.html', context)
