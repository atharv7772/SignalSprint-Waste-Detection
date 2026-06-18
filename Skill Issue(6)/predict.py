import os
import torch
import numpy as np
from PIL import Image

try:
    import open_clip
except ImportError:
    pass 

def load_model():
    current_dir  = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(current_dir, "model.pkl")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained=None, 
        device="cpu"
    )
    
    state_dict = torch.load(
        weights_path,
        map_location=torch.device("cpu"),
        weights_only=False 
    )
    model.load_state_dict(state_dict)
    model.eval()
    
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return (model, preprocess, tokenizer)

def predict(model_tuple, image_path):
    model, preprocess, tokenizer = model_tuple

    try:
        if isinstance(image_path, str):
            img = Image.open(image_path).convert("RGB")
        elif isinstance(image_path, Image.Image):
            img = image_path.convert("RGB")
        else:
            img = Image.fromarray(np.uint8(image_path)).convert("RGB")
    except Exception:
        return 0 

    image = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        img_f = model.encode_image(image)
        img_f = img_f / img_f.norm(dim=-1, keepdim=True)

        # STAGE 1: Extreme Bin Check
        s1 = tokenizer([
            "a street, floor, or pile of garbage without any bin",
            "a clear, prominent physical plastic dustbin or metal dumpster"
        ])
        tf1 = model.encode_text(s1)
        tf1 = tf1 / tf1.norm(dim=-1, keepdim=True)
        p1  = (100.0 * img_f @ tf1.T).softmax(dim=-1)[0][1].item()

        # STAGE 2: Extreme Spill Check
        s2 = tokenizer([
            "a perfectly clean dustbin area with absolutely no trash on the ground",
            "a dustbin with obvious, massive amounts of scattered garbage and trash bags spilling onto the ground"
        ])
        tf2 = model.encode_text(s2)
        tf2 = tf2 / tf2.norm(dim=-1, keepdim=True)
        p2  = (100.0 * img_f @ tf2.T).softmax(dim=-1)[0][1].item()

        # ==========================================
        # THE DIAMOND LOCK
        # Protect the 72% baseline. 
        # Only guess 1 if S1 >= 85% AND S2 >= 85%.
        # ==========================================
        if p1 >= 0.85 and p2 >= 0.85:
            return 1
            
        return 0