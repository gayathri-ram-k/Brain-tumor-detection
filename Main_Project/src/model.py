import torch
import torch.nn as nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights

class EfficientNetB2Classifier(nn.Module):
    """
    EfficientNet-B2 model tailored for 4-class MRI Brain Tumor Classification.
    Includes hooks for Grad-CAM feature extraction from the final conv layer.
    """
    def __init__(self, num_classes=4, pretrained=True):
        super(EfficientNetB2Classifier, self).__init__()
        
        # Load pre-trained EfficientNet-B2
        weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b2(weights=weights)
        
        # Replace the classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=False),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.3, inplace=False),
            nn.Linear(512, num_classes)
        )

        # Gradients and Intermediates for Grad-CAM
        self.gradients = None
        self.activations = None
        
        # Register hooks for Grad-CAM on the final conv layer
        # EfficientNet-B2 features[-1] contains the final Conv2dNormActivation block
        # specifically features[-1][0] is the Conv2d layer we want
        target_layer = self.backbone.features[-1]
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def forward(self, x):
        return self.backbone(x)

    def get_activations(self):
        """Returns the activations from the target layer (forward pass required first)"""
        return self.activations

    def get_activations_gradient(self):
        """Returns the gradients of the target layer (backward pass required first)"""
        return self.gradients
