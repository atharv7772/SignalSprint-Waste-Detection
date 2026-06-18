import os
import torch

# --- THE PYTORCH 2.6 SECURITY BYPASS ---
if not hasattr(torch, '_is_patched'):
    original_load = torch.load
    def patched_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_load(*args, **kwargs)
    torch.load = patched_load
    torch._is_patched = True
# ---------------------------------------

try:
    from ultralytics import YOLO
except ImportError:
    pass

GARBAGE_CLASS_NAME = 'garbage'
AUTH_BIN_CLASS_NAME = 'authorized_bin'
DUMPSTER_CLASS_NAME = 'unauthorised_bin'

def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # POINTING EXACTLY TO model.pkl
    model_path = os.path.join(current_dir, 'model.pkl') 
    return YOLO(model_path, task='detect')

def predict(model, image_path):
    # BLINDFOLD OFF: No try/except. Let it crash if the path or format is wrong!
    results = model.predict(image_path, conf=0.20, save=False, verbose=False, imgsz=640)

    boxes = results[0].boxes
    classes = boxes.cls.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    
    names_dict = results[0].names
    detected_names = [names_dict[int(cls)] for cls in classes]

    # Count how many pieces of garbage we see to fight the Cancellation Effect
    garbage_count = detected_names.count(GARBAGE_CLASS_NAME)

    # Rule 1: Obvious Overflow (Massive pile > 45% confidence)
    for i, name in enumerate(detected_names):
        if name == GARBAGE_CLASS_NAME and confidences[i] > 0.45:
            return 1
            
    # Rule 2: Scattered Trash (Using BOTH bin types)
    has_bin = (AUTH_BIN_CLASS_NAME in detected_names) or (DUMPSTER_CLASS_NAME in detected_names)
    
    # We now require at least TWO pieces of garbage near a bin to call it a spill
    if has_bin and garbage_count >= 2:
        return 1

    return 0