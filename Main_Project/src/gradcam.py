import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def generate_heatmap(self, input_image, class_idx=None):
        """
        Runs forward block, calculates gradients, and generates heatmap 
        from the output activations.
        input_image: 1x3x260x260 tensor
        class_idx: target class index
        """
        # Forward pass
        output = self.model(input_image)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Target for backprop
        target = output[0][class_idx]
        target.backward(retain_graph=True)
        
        # Get gradients and activations saved in hooks
        gradients = self.model.get_activations_gradient()
        activations = self.model.get_activations()
        
        if gradients is None or activations is None:
            raise ValueError("Hooks failed. No gradients or activations captured.")
            
        # Global average pooling on gradients
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
        
        # Weight activations by the pooled gradients
        activations = activations.detach()
        for i in range(activations.size(1)):
            activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average the channels
        heatmap = torch.mean(activations, dim=1).squeeze()
        
        # ReLU on heatmap to discard negative values
        heatmap = torch.relu(heatmap)
        
        # Normalize heatmap to [0, 1]
        if torch.max(heatmap) > 0:
            heatmap /= torch.max(heatmap)
            
        return heatmap.cpu().numpy()

def apply_gradcam_overlay(original_image, heatmap, save_path=None):
    """
    Overlays the heatmap onto the original image and draws a red bounding box 
    around the most salient tumor area.
    original_image: PIL Image or numpy array RGB
    heatmap: 2D numpy array [0, 1]
    save_path: path to save the overlaid image (optional)
    """
    if not isinstance(original_image, np.ndarray):
        original_image = np.array(original_image)
    
    # Resize heatmap to match original image dimensions
    heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    
    # Convert heatmap back to RGB colormap
    heatmap_colored = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    
    # Create overly
    overlay = cv2.addWeighted(original_image, 0.6, heatmap_colored, 0.4, 0)
    
    # --- Generate Bounding Box ---
    # Threshold heatmap to find main tumor cluster
    threshold = 0.6  # Top 40% of activation
    binary_map = (heatmap_resized > threshold).astype(np.uint8) * 255
    
    # Find contours
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    if contours:
        # Find largest contour as main tumor region
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 100: # filter noise
            x, y, w, h = cv2.boundingRect(largest_contour)
            bboxes.append((x, y, w, h))
            # Draw red bounding box (thickness 3)
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (255, 0, 0), 3) # Note: OpenCV uses BGR natively, but assuming original_image is RGB here it becomes Red. Wait, if cv2 returns BGR from applyColorMap, but original is RGB... let's standardize.
    
    # Correction: OpenCV uses BGR, but Matplotlib and PIL use RGB. We must be consistent.
    # original_image is RGB
    # applyColorMap returns BGR.
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(original_image, 0.6, heatmap_colored_rgb, 0.4, 0)
    if bboxes:
        x, y, w, h = bboxes[0]
        # Draw red in RGB -> (255, 0, 0)
        cv2.rectangle(overlay, (x, y), (x+w, y+h), (255, 0, 0), 3)
    
    # Save the output if a path is provided
    if save_path:
        # Save as RGB
        from PIL import Image
        Image.fromarray(overlay).save(save_path, format="PNG", optimize=True, dpi=(300, 300))
        
    return overlay, bboxes
