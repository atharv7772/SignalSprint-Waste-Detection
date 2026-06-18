
import pickle
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

def load_model():
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path  = os.path.join(current_dir, "model.pkl")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        model.eval()
        return model
    except Exception as e:
        return None

def predict(model, image_path):
    # If model failed to load, default to 0
    if model is None:
        return 0

    try:
        transform = transforms.Compose([
            transforms.Resize((512, 512)),  # exactly as required
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        img    = Image.open(image_path).convert("RGB")
        tensor = transform(img).unsqueeze(0)  # no .to(DEVICE) — CPU only

        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)
            overflow_prob = probs[0][1].item()

        # 0.45 threshold — same as your val set evaluation
        return 1 if overflow_prob >= 0.45 else 0

    except Exception:
        return 0
