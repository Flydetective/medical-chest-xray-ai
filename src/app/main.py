from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
from torchvision import transforms
import io
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.models.cnn_models import get_model
from src.rag.rag_engine import RAGEngine
from src.data.dataset import get_labels_list

app = FastAPI(title="Chest X-Ray Analyzer")

import base64
import cv2
import numpy as np
from src.evaluation.gradcam import GradCAM

# ... existing imports ...

# Global variables
model = None
grad_cam = None # New
rag_engine = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = get_labels_list()

@app.on_event("startup")
async def startup_event():
    global model, rag_engine, grad_cam
    
    # Load Model (Defaulting to ResNet18)
    model_path = "checkpoints/resnet18/best_model.pth"
    model = get_model('resnet18', num_classes=14)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}. Using random weights.")
    
    model.to(device)
    model.eval()
    
    # Initialize GradCAM (Targeting layer4 of ResNet)
    # Note: This assumes ResNet18. For other models, logic usually differs.
    try:
        target_layer = model.layer4[-1]
        grad_cam = GradCAM(model, target_layer)
        print("GradCAM initialized.")
    except Exception as e:
        print(f"Failed to initialize GradCAM: {e}")
    
    # Initialize RAG
    rag_engine = RAGEngine()
    # rag_engine.build_index() 
    rag_engine.load_index()
    rag_engine.setup_llm_chain()

@app.get("/")
def read_root():
    return {"message": "Welcome to the Chest X-Ray Analysis API"}

def transform_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(image).unsqueeze(0), image # Return original PIL image too

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    tensor, original_pil = transform_image(image_bytes)
    tensor = tensor.to(device)
    
    # Prediction
    # We must use grad_cam.generate_heatmap which handles forward/backward
    # But for just prediction we used model(tensor).
    # To be efficient, we can use model(tensor) for prediction, then if we need heatmap, run grad_cam.
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.sigmoid(outputs).cpu().numpy()[0]
    
    # Thresholding
    threshold = 0.5
    detected_indices = np.where(probs > threshold)[0]
    detected_findings = [LABELS[i] for i in detected_indices]
    
    results = {label: float(prob) for label, prob in zip(LABELS, probs)}
    
    # GradCAM
    heatmap_b64 = None
    if grad_cam:
        try:
            # Target the highest probability class
            target_class_idx = np.argmax(probs)
            
            # Generate heatmap
            # Note: generate_heatmap does its own forward pass with gradients enabled
            heatmap = grad_cam.generate_heatmap(tensor, class_idx=target_class_idx)
            
            # Prepare original image for overlay
            # Resize original PIL to 224x224 to match tensor transform, or keep original size?
            # Tensor transform resized it to 224x224. Heatmap is 224x224 (roughly).
            # Best to use the resized version for perfect alignment.
            img_resized = original_pil.resize((224, 224))
            img_np = np.array(img_resized)
            
            overlay = GradCAM.overlay_heatmap(img_np, heatmap)
            
            # Encode to base64
            _, buffer = cv2.imencode('.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            
        except Exception as e:
            print(f"GradCAM generation failed: {e}")
            import traceback
            traceback.print_exc()

    # RAG Interpretation
    explanation = "No findings detected."
    if detected_findings:
        explanation = rag_engine.query(detected_findings)
    elif rag_engine:
         # Optional: Query for "Normal" but for now leave as is
         pass

    return {
        "predictions": results,
        "detected_findings": detected_findings,
        "interpretation": explanation,
        "heatmap": heatmap_b64,
        "disclaimer": "This is an AI-generated summary and not a medical diagnosis."
    }
