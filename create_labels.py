import os
import csv

# Path to your dataset folder
dataset_dir = "./dataset/drishtiGS"

# List of valid image extensions
valid_extensions = [".jpg", ".jpeg", ".png", ".tif"]

# Function to recursively get all image files
def get_all_images(directory):
    image_paths = []
    for root, _, files in os.walk(directory):  # os.walk traverses subfolders
        for file in files:
            if any(file.lower().endswith(ext) for ext in valid_extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths

# Get all images
images = get_all_images(dataset_dir)

if not images:
    raise ValueError(f"No images found in {dataset_dir}!")

# Create CSV labels file
labels_file = "labels.csv"
with open(labels_file, "w", newline="") as f:
    writer = csv.writer(f)
    # --- CRITICAL FIX: Multi-label header required for dataloader.py ---
    writer.writerow(["image_path", "label_glaucoma", "label_dr", "label_amd"]) 
    
    for img_path in images:
        # NOTE: This assigns DUMMY LABELS (1 for Glaucoma, 0 for others). 
        # YOU MUST REPLACE THIS LOGIC to correctly parse labels from paths 
        # or another source, e.g., using 0 or 1 for each disease flag.
        
        # Temporary Dummy Labels: Assume only Glaucoma is present for all
        glaucoma_label = 1 
        dr_label = 0
        amd_label = 0

        writer.writerow([img_path, glaucoma_label, dr_label, amd_label])

print(f"Found {len(images)} images. Labels saved to {labels_file}.")
print("WARNING: Labels are DUMMY (Glaucoma=1, DR=0, AMD=0). You MUST manually correct/split labels.csv.")