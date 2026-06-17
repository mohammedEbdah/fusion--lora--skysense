import torch
from pathlib import Path
import json

from fusion_lora.earthgpt_fuse_classifier_clip_lora import EarthGPTFuseClassifierClipLoRA

# ----------------------------
# 1. Settings
# ----------------------------
checkpoint_path = "checkpoints/benet_clip_visual_lora_e15_bs8/last.pth"
sample_path = "datasets/bigearthnet_s2/test_tensors/sample_000001.pt"
labels_csv = "datasets/bigearthnet_s2/test_labels.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# 2. Load class names
# ----------------------------
import pandas as pd
df = pd.read_csv(labels_csv)
class_names = df.columns[1:].tolist()

# ----------------------------
# 3. Load model
# ----------------------------
model = EarthGPTFuseClassifierClipLoRA(num_classes=len(class_names))
ckpt = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(ckpt, strict=False)

model = model.to(device)
model.eval()


obj = torch.load(sample_path)

# handle both possible cases: tensor OR dict
if isinstance(obj, torch.Tensor):
    img = obj  # already [6, H, W]
elif isinstance(obj, dict):
    # if you ever saved dicts, we recover the right key
    if "image" in obj:
        img = obj["image"]
    elif "x" in obj:
        img = obj["x"]
    else:
        raise KeyError(f"Don't know which key holds the image in {sample_path}")
else:
    raise TypeError(f"Unsupported type in {sample_path}: {type(obj)}")

if img.ndim != 3:
    raise ValueError(f"Expected image tensor [C,H,W], got shape {img.shape}")

sample = img.unsqueeze(0).to(device)  # [1, 6, H, W]


# ----------------------------
# 5. Inference
# ----------------------------
batch = {
    "image": sample,  # [1, 6, H, W]
    # dummy labels just to match the interface; they are not used during inference
    "labels": torch.zeros(1, len(class_names), device=device)
}

with torch.no_grad():
    out = model(batch)
    logits = out["logits"]          # [1, C]
    probs = torch.sigmoid(logits)[0].cpu().numpy()

# ----------------------------
# 6. Get prediction
# ----------------------------
threshold = 0.5
predicted_indices = [i for i, p in enumerate(probs) if p >= threshold]
predicted_classes = [class_names[i] for i in predicted_indices]

# Load ground truth for this sample
sample_id = Path(sample_path).stem
gt_row = df[df["filename"] == sample_id].iloc[0]
gt_classes = [class_names[i] for i, v in enumerate(gt_row[1:].tolist()) if v == 1]

# ----------------------------
# 7. Print results
# ----------------------------
print("\n=== INFERENCE RESULT ===")
print("Sample:", sample_id)
print("Ground Truth:", gt_classes)
print("Predicted:", predicted_classes)
print("\nRaw probabilities:")
for cls, p in zip(class_names, probs):
    print(f"{cls:50s} : {p:.3f}")
