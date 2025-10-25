from flask import Flask, render_template, request, url_for
import torch
import torch.nn.functional as F
import os
from PIL import Image
from torchvision import transforms
import numpy as np
import uuid
import sys
import random

# --- IMPORT PyTorch Grad-CAM Utilities ---
# NOTE: Placeholders are provided as the PyTorch GradCAM implementation was not in the files.
try:
    # Assuming these classes exist in a separate file (e.g., 'grad_cam_pytorch.py')
    from grad_cam_pytorch import GradCAM, show_cam_on_image 
    GRAD_CAM_IMPORTED = True
except ImportError:
    print("WARNING: Could not import PyTorch GradCAM utility. Grad-CAM will not be generated.", file=sys.stderr)
    # Define placeholder functions if import fails
    def GradCAM(*args, **kwargs):
        class DummyCam:
            def __init__(self, **kwargs): pass
            # Output grayscale heatmap placeholder
            def __call__(self, input_tensor, **kwargs): return [np.ones((224, 224))*0.5] 
        return DummyCam
    def show_cam_on_image(img, cam, use_rgb=True):
        # Return a red square as a visual indicator of failure/placeholder use
        return (np.zeros((224, 224, 3), dtype=np.uint8) + np.array([255, 100, 100], dtype=np.uint8)) 
    GRAD_CAM_IMPORTED = False

# --- MODEL IMPORT ---
try:
    from model import get_model
    MODEL_IMPORTED = True
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import model.py. Ensure it exists and has 'get_model'. Error: {e}", file=sys.stderr)
    MODEL_IMPORTED = False

# --- FLASK APP ---
app = Flask(__name__)

# --- CONSTANTS ---
DISEASE_LABELS = ["Glaucoma", "Diabetic Retinopathy (DR)", "Age-related Macular Degeneration (AMD)"]
NUM_DISEASES = len(DISEASE_LABELS) # 3 classes
CONFIDENCE_THRESHOLD = 0.5
REFERRAL_THRESHOLD = 0.4 # Entropy score threshold for expert review
DEFAULT_MODEL = 'resnet'
SUPPORTED_MODELS = ['resnet', 'cnn']
MC_DROPOUT_SAMPLES = 8 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UPLOAD_FOLDER = 'static/uploads'
CAM_FOLDER = 'static/cams'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['CAM_FOLDER'] = CAM_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CAM_FOLDER, exist_ok=True)

MODEL_CACHE = {}

# --- MODEL LOADER ---
def load_model_from_cache(model_type):
    """
    Loads model from cache or disk. If weights are missing, loads the model structure 
    with random weights instead of relying on the full dummy mode fallback.
    """
    if not MODEL_IMPORTED:
        print("CRITICAL: Cannot load any model. Returning None.")
        return None

    if model_type not in MODEL_CACHE:
        model_path = os.path.join(os.getcwd(), "output", "models", f"glaucoma_{model_type}.pth")
        
        try:
            # 1. Initialize the model structure using NUM_DISEASES (3)
            model = get_model(model_type=model_type, num_classes=NUM_DISEASES).to(device)
            
            # --- CORRECTION: Store model type on the instance for easy access in Grad-CAM ---
            model.model_type = model_type
            
            # 2. Attempt to load trained weights
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict)
                print(f"INFO: Loaded trained weights for {model_type}.")
            else:
                # 3. If weights are missing, still load the model structure with random weights
                print(f"WARNING: Model weights not found for {model_type}. Using **UNTRAINED** random weights.")
            
            model.eval()
            MODEL_CACHE[model_type] = model
            
        except Exception as e:
            print(f"Error loading model {model_type}: {e}", file=sys.stderr)
            return None
            
    return MODEL_CACHE.get(model_type)

# --- TRANSFORM (Unchanged) ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])

# --- DUMMY RESULTS (Fallback only if model.py fails to import) (Unchanged) ---
def generate_dummy_results():
    dummy_results = {}
    present_diseases = []
    
    confidences = [random.uniform(0.05, 0.95) for _ in DISEASE_LABELS]
    
    for i, disease in enumerate(DISEASE_LABELS):
        confidence = confidences[i]
        is_detected = confidence >= CONFIDENCE_THRESHOLD
        dummy_results[disease] = {"status": "Detected" if is_detected else "Not Detected",
                                 "confidence": f"{confidence*100:.2f}%"}
        if is_detected:
            present_diseases.append(disease)
    
    avg_conf = np.mean(confidences)
    entropy_score = 1.0 - (2.0 * np.abs(avg_conf - 0.5)) 
    
    referral_status = "REQUIRES EXPERT REVIEW" if entropy_score > REFERRAL_THRESHOLD else None
    
    if len(present_diseases)>1:
        comorbidity_profile = f"HIGH COMORBIDITY RISK: Detected {len(present_diseases)} conditions ({', '.join(present_diseases)})."
    elif len(present_diseases)==1:
        comorbidity_profile = f"Single detection: {present_diseases[0]}. Routine follow-up."
    else:
        comorbidity_profile = "No significant disease findings."
        
    return dummy_results, f"{entropy_score:.3f}", referral_status, comorbidity_profile

# --- GRAD-CAM IMPLEMENTATION (FIXED) ---
def generate_gradcam_pytorch(model, original_image, input_tensor, unique_id):
    """
    Generates and saves the Grad-CAM visualization.
    Returns the URL to the saved CAM image.
    """
    if not GRAD_CAM_IMPORTED:
        cam_filename = f"gradcam_{unique_id}.png"
        save_path = os.path.join(app.config['CAM_FOLDER'], cam_filename)
        # Use placeholder logic (red square)
        Image.fromarray(np.uint8(np.zeros((224, 224, 3)) + np.array([255, 100, 100], dtype=np.uint8))).save(save_path)
        return url_for('static', filename=f'cams/{cam_filename}')

    # Determine the target layer based on model type
    target_layer = None
    if model.model_type == 'resnet': 
        # For ResNet, layer4 is the final convolutional block.
        target_layer = model.model.layer4[-1] 
    elif model.model_type == 'cnn':
        # For GlaucomaCNN, 'conv3' is the final convolutional layer
        target_layer = model.conv3

    if target_layer is None:
        print("WARNING: Could not identify target layer for Grad-CAM.", file=sys.stderr)
        return url_for('static', filename='cams/placeholder_cam.png')

    try:
        cam_generator = GradCAM(model=model, target_layer=target_layer, use_cuda=torch.cuda.is_available())
        
        # Get the predicted class index (highest output logit for CAM target)
        with torch.no_grad():
            outputs = model(input_tensor)
            # Find the index of the highest logit output
            target_category = torch.argmax(outputs, dim=1).item() 
        
        # Generate the grayscale heatmap
        grayscale_cam = cam_generator(input_tensor=input_tensor, target_category=target_category)[0]
        
        # Resize original image to 224x224 and normalize for overlay
        rgb_image = np.array(original_image.resize((224, 224))) / 255.0
        
        # Overlay the heatmap
        cam_image = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)
        
        # Save the result
        cam_filename = f"gradcam_{unique_id}.png"
        save_path = os.path.join(app.config['CAM_FOLDER'], cam_filename)
        Image.fromarray(cam_image.astype(np.uint8)).save(save_path)
        
        return url_for('static', filename=f'cams/{cam_filename}')
    
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}", file=sys.stderr)
        return url_for('static', filename='cams/error_cam.png')


# --- MC DROPOUT (Unchanged) ---
def calculate_uncertainty(model, input_tensor, T=MC_DROPOUT_SAMPLES):
    """Calculates predictive mean and entropy for a multi-label model (3 classes)."""
    model.train() 
    predictions = []
    
    with torch.no_grad():
        for _ in range(T):
            output = model(input_tensor)
            # Use Sigmoid to get probabilities for multi-label uncertainty calculation
            prob = torch.sigmoid(output).squeeze().cpu().numpy() 
            predictions.append(prob)
            
    avg_prob = np.mean(predictions, axis=0) 
    
    epsilon = 1e-10 
    # Binary Cross-Entropy based entropy for multi-label (sigmoid outputs)
    entropies = -(avg_prob * np.log(avg_prob + epsilon) + 
                  (1 - avg_prob) * np.log(1 - avg_prob + epsilon))
                  
    # Max entropy across the 3 disease predictions
    entropy_score = np.max(entropies) 

    model.eval() 
    return avg_prob, entropy_score

# --- FLASK ROUTES (Unchanged) ---
@app.route("/", methods=['GET'])
def index():
    return render_template("index.html", 
                            disease_results=None, 
                            comorbidity_profile="Upload an image to start analysis.",
                            uncertainty="N/A",
                            referral_status=None,
                            image_url=None,
                            cam_url=None,
                            model_type=DEFAULT_MODEL,
                            error_message=None,
                            warning=None,
                            REFERRAL_THRESHOLD=REFERRAL_THRESHOLD,
                            SUPPORTED_MODELS=SUPPORTED_MODELS)

@app.route("/predict", methods=['POST'])
def predict():
    model_type = request.form.get('model_select', DEFAULT_MODEL)
    if model_type not in SUPPORTED_MODELS:
        model_type = DEFAULT_MODEL

    if 'file' not in request.files or request.files['file'].filename=='':
        return render_template("index.html", error_message="No image selected.", model_type=model_type, REFERRAL_THRESHOLD=REFERRAL_THRESHOLD, SUPPORTED_MODELS=SUPPORTED_MODELS)

    file = request.files['file']
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        return render_template("index.html", error_message="Unsupported file format. Please upload a JPEG, PNG, or WEBP image.", model_type=model_type, REFERRAL_THRESHOLD=REFERRAL_THRESHOLD, SUPPORTED_MODELS=SUPPORTED_MODELS)

    ext = file.filename.rsplit('.',1)[1].lower()
    unique_id = str(uuid.uuid4())
    uploaded_image_fs_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_id + '.' + ext)
    
    try:
        file.save(uploaded_image_fs_path)
        image_url = url_for('static', filename=f'uploads/{unique_id}.{ext}') 
        original_image = Image.open(uploaded_image_fs_path).convert("RGB")

        model = load_model_from_cache(model_type)
        
        # --- DUMMY MODE FALLBACK (Only triggers if model.py import failed or failed to load structure) ---
        if model is None:
            dummy_results, uncertainty_score, referral_status, comorbidity_profile = generate_dummy_results()
            return render_template("index.html",
                                 disease_results=dummy_results,
                                 warning="Running in DUMMY mode (Model structure failed to load).",
                                 image_url=image_url,
                                 model_type=model_type,
                                 comorbidity_profile=comorbidity_profile,
                                 uncertainty=uncertainty_score,
                                 referral_status=referral_status,
                                 REFERRAL_THRESHOLD=REFERRAL_THRESHOLD,
                                 SUPPORTED_MODELS=SUPPORTED_MODELS)

        # --- REAL PREDICTION ---
        input_tensor = transform(original_image).unsqueeze(0).to(device)

        # MC Dropout Uncertainty Calculation
        avg_prob, entropy_score = calculate_uncertainty(model, input_tensor)

        disease_results = {}
        present_diseases=[]
        for i,disease in enumerate(DISEASE_LABELS):
            confidence = avg_prob[i]
            is_detected = confidence >= CONFIDENCE_THRESHOLD
            disease_results[disease] = {"status":"Detected" if is_detected else "Not Detected",
                                            "confidence": f"{confidence*100:.2f}%"}
            if is_detected:
                present_diseases.append(disease)

        referral_status = "REQUIRES EXPERT REVIEW" if entropy_score > REFERRAL_THRESHOLD else None
        if len(present_diseases)>1:
            comorbidity_profile = f"HIGH COMORBIDITY RISK: Detected {len(present_diseases)} conditions ({', '.join(present_diseases)})."
        elif len(present_diseases)==1:
            comorbidity_profile = f"Single detection: {present_diseases[0]}. Routine follow-up."
        else:
            comorbidity_profile = "No significant disease findings."

        # --- FIX: Generate and save Grad-CAM, get the correct URL ---
        cam_url = generate_gradcam_pytorch(model, original_image, input_tensor, unique_id)
        
        # Check if a specific warning about untrained weights should be displayed
        current_warning = None
        if not os.path.exists(os.path.join(os.getcwd(), "output", "models", f"glaucoma_{model_type}.pth")):
             current_warning = f"Prediction using {model_type.upper()} model with **UNTRAINED** random weights."
        
        return render_template("index.html",
                                 disease_results=disease_results,
                                 comorbidity_profile=comorbidity_profile,
                                 uncertainty=f"{entropy_score:.3f}",
                                 referral_status=referral_status,
                                 image_url=image_url,
                                 cam_url=cam_url, 
                                 model_type=model_type,
                                 warning=current_warning,
                                 REFERRAL_THRESHOLD=REFERRAL_THRESHOLD,
                                 SUPPORTED_MODELS=SUPPORTED_MODELS)
    except Exception as e:
        if os.path.exists(uploaded_image_fs_path):
            os.remove(uploaded_image_fs_path)
            
        print(f"Prediction Error: {e}", file=sys.stderr)
        return render_template("index.html", error_message=f"A processing error occurred: {e}", model_type=model_type, REFERRAL_THRESHOLD=REFERRAL_THRESHOLD, SUPPORTED_MODELS=SUPPORTED_MODELS)

# --- RUN APP ---
if __name__ == "__main__":
    for model_name in SUPPORTED_MODELS:
        load_model_from_cache(model_name)
    app.run(debug=True)