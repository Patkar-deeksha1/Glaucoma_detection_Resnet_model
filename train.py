import torch
import torch.nn as nn
import torch.optim as optim
from dataloader import get_loaders
# NOTE: Assuming preprocess.py exists and works
from preprocess import get_transforms 
from model import get_model
import os

# ----------------- Hyperparameters -----------------
batch_size = 16
lr = 1e-4
epochs = 10
model_type = "resnet"  # choose "cnn" or "resnet"
train_csv = "train_labels.csv"
test_csv = "test_labels.csv"
model_save_path = f"output/models/glaucoma_{model_type}.pth"

# ----------------- Data -----------------
train_transform, test_transform = get_transforms()

# Unpack both loaders
train_loader, test_loader = get_loaders(
    train_csv=train_csv,
    test_csv=test_csv,
    batch_size=batch_size,
    train_transform=train_transform,
    test_transform=test_transform
)

# ----------------- Model, Loss, Optimizer -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model(model_type=model_type, num_classes=3).to(device)
# --- CRITICAL FIX: Use BCEWithLogitsLoss for Multi-Label Classification (3 independent diseases) ---
criterion = nn.BCEWithLogitsLoss() 
optimizer = optim.Adam(model.parameters(), lr=lr)

# ----------------- Training Loop -----------------
for epoch in range(epochs):
    model.train()
    running_loss = 0
    # NOTE: Labels must now be a tensor of size [batch_size, 3]
    for imgs, labels in train_loader: 
        imgs, labels = imgs.to(device), labels.to(device)
        
        # Ensure labels are float for BCEWithLogitsLoss
        labels = labels.float() 
        
        optimizer.zero_grad()
        outputs = model(imgs)
        
        # outputs size: [batch_size, 3], labels size: [batch_size, 3]
        loss = criterion(outputs, labels) 
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

# ----------------- Save Model -----------------
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
torch.save(model.state_dict(), model_save_path)
print(f"{model_type.upper()} model saved at {model_save_path}")