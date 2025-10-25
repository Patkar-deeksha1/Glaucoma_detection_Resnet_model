import torch
from dataloader import get_loaders
from preprocess import get_transforms
from model import get_model
import numpy as np
from sklearn.metrics import classification_report

# ----------------- Settings -----------------
batch_size = 16
model_type = "resnet"  # must match the trained model
train_csv = "train_labels.csv"
test_csv = "test_labels.csv"
model_path = f"output/models/glaucoma_{model_type}.pth"
DETECTION_THRESHOLD = 0.5 # Threshold for binary detection in multi-label task

# ----------------- Device -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------- Data -----------------
_, test_transform = get_transforms()

# Unpack both loaders; we only use test_loader here
_, test_loader = get_loaders(
    train_csv=train_csv,       # required by function, even if not used here
    test_csv=test_csv,
    batch_size=batch_size,
    train_transform=None,
    test_transform=test_transform
)

# ----------------- Load Model -----------------
model = get_model(model_type=model_type, num_classes=3).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ----------------- Evaluation (Fixed for Multi-Label) -----------------
all_labels = []
all_preds = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        
        outputs = model(imgs)
        
        # Apply sigmoid to get probabilities for multi-label
        probs = torch.sigmoid(outputs)
        
        # Determine detection based on threshold
        predicted = (probs > DETECTION_THRESHOLD).float()
        
        all_labels.append(labels.cpu().numpy())
        all_preds.append(predicted.cpu().numpy())

# Aggregate results
all_labels = np.concatenate(all_labels, axis=0)
all_preds = np.concatenate(all_preds, axis=0)

# Calculate accuracy based on instance-level match (all 3 labels match)
correct_instances = (all_preds == all_labels).all(axis=1).sum()
total_instances = all_labels.shape[0]

# Generate detailed classification report for each label/disease
DISEASE_LABELS = ["Glaucoma", "Diabetic Retinopathy (DR)", "Age-related Macular Degeneration (AMD)"]
print("\n--- Multi-Label Classification Report ---")
for i, disease in enumerate(DISEASE_LABELS):
    print(f"\n--- {disease} ---")
    print(classification_report(all_labels[:, i], all_preds[:, i], target_names=["Not Present", "Present"], zero_division=0))


print(f"{model_type.upper()} Instance-Match Accuracy: {100 * correct_instances / total_instances:.2f}%")