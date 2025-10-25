import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# --- Small CNN version ---
class GlaucomaCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(GlaucomaCNN, self).__init__()
        # Store layers as members for Grad-CAM access in app.py
        self.conv1 = nn.Conv2d(3, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1)
        
        # Input features calculation remains the same for 224x224 input
        self.fc1 = nn.Linear(64*26*26, 128) 
        # Output size set to num_classes (3)
        self.fc2 = nn.Linear(128, num_classes) 

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Pretrained ResNet50 version ---
class GlaucomaResNet(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super(GlaucomaResNet, self).__init__()
        # --- CRITICAL FIX: Store model as a sub-module for easy Grad-CAM target access ---
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        # Replace the final fully connected layer for num_classes
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.model(x)

# --- Factory function to choose model ---
def get_model(model_type="resnet", num_classes=3):
    """
    Initializes and returns the specified PyTorch model, configured for num_classes.
    """
    if model_type.lower() == "cnn":
        return GlaucomaCNN(num_classes=num_classes)
    elif model_type.lower() == "resnet":
        return GlaucomaResNet(num_classes=num_classes)
    else:
        raise ValueError("Invalid model_type. Choose 'cnn' or 'resnet'.")