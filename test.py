import os
import time
import json
import torch
import psutil
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

def get_model_size(model_dir):
    total_size = 0
    for dirpath, _, filenames in os.walk(model_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size / (1024 * 1024)  # Convert bytes → MB

# CONFIGURATION
MODEL_DIR = "deepfake_final_model"
TEST_DIR = "test"
OUTPUT_JSON = "tejas.hs.k999_prediction.json"
BATCH_SIZE = psutil.cpu_count(logical=False)
NUM_THREADS = psutil.cpu_count(logical=True)

# DEVICE SETUP
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
torch.set_num_threads(NUM_THREADS)
print(f"Running on device: {device} (threads={NUM_THREADS})")

# LOAD MODEL + PROCESSOR
print(f"\nLoading model from {MODEL_DIR}")
processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForImageClassification.from_pretrained(MODEL_DIR)

# MODEL OPTIMIZATION (CPU SPECIAL)
if device == "cpu":
    try:
        print("Applying INT8 dynamic quantization for CPU...")
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        print("Quantization applied!")
    except Exception as e:
        print(f"Quantization skipped: {e}")
    try:
        model = torch.jit.trace(model, torch.randn(1, 3, 224, 224))
        print("TorchScript compiled successfully!")
    except Exception as e:
        print(f"TorchScript trace skipped: {e}")
else:
    model = model.to(device)
    print("Using full precision on non-CPU device.")
model.eval()
torch.set_grad_enabled(False)
# LABEL MAPPING
label_map = {0: "real", 1: "fake"}
if getattr(model.config, "id2label", None):
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    if any("real" in v for v in id2label.values()) and any("fake" in v for v in id2label.values()):
        label_map = {k: ("real" if "real" in v else "fake") for k, v in id2label.items()}
        print("Using model-based label mapping:", label_map)
# LOAD TEST IMAGES
image_paths = [
    os.path.join(TEST_DIR, f)
    for f in os.listdir(TEST_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
]
if not image_paths:
    raise ValueError(f"No test images found in '{TEST_DIR}'!")
print(f"\nFound {len(image_paths)} images in '{TEST_DIR}'")
# EVALUATION LOOP
results = []
print("\nStarting inference...")
start_time = time.time()
for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Evaluating", ncols=90):
    batch_paths = image_paths[i:i+BATCH_SIZE]
    batch_images = []
    valid_names = []
    for img_path in batch_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            batch_images.append(img)
            valid_names.append(os.path.basename(img_path))
        except Exception as e:
            print(f"Error reading {img_path}: {e}")
    if not batch_images:
        continue
    try:
        inputs = processor(images=batch_images, return_tensors="pt").to(device)
    except Exception as e:
        print(f"Processor error for batch {i}: {e}")
        continue
    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(**inputs)
        else:
            outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=-1)
    pred_indices = probs.argmax(dim=-1)
    for idx, pred_idx in enumerate(pred_indices):
        pred_label = label_map.get(pred_idx.item(), f"label_{pred_idx.item()}")
        results.append({
            "index": len(results) + 1,
            "prediction": pred_label
        })
end_time = time.time()

# PERFORMANCE METRICS
total_images = len(results)
duration = end_time - start_time
print(f"\nInference completed in {duration:.2f} seconds.")
print(f"Throughput: {total_images / duration:.2f} images/sec")
print(f"Average latency per image: {duration / total_images:.4f} sec")

# SAVE RESULTS (Compact JSON)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=4)
print(f"Saved {len(results)} predictions to {OUTPUT_JSON}")
print(f"Predictions saved successfully.")
model_size = get_model_size("deepfake_final_model")
print(f"Model size: {model_size:.2f} MB")