import sys
sys.path.insert(0, r"C:/Users/Admin/Downloads/NANOVISION-AI/backend")
from app.inference import load_model, model_status
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Model status:", model_status())

model = load_model()
print("STRICT CHECKPOINT LOAD: SUCCESS")
print("Parameters:", sum(p.numel() for p in model.parameters()))
