import os
import random
import json
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import AutoImageProcessor, AutoProcessor, AutoModelForImageClassification
from torchvision import transforms
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Configuration
MODEL_NAME = "Hemg/Deepfake-Detection"
DATA_DIR = "train"
OUTPUT_JSON = "deepfake_predictions_final.json"
MODEL_OUTPUT_DIR = "./deepfake_final_model"
SEED = 42

TRAIN_SPLIT = 0.8
NUM_EPOCHS = 10  
BATCH_SIZE = 8
INITIAL_LR = 2e-5
WEIGHT_DECAY = 0.01
NUM_WORKERS = 0

# Early stopping parameters
PATIENCE = 3 
MIN_DELTA = 0.001

# Progressive unfreezing
FREEZE_BACKBONE = True 
UNFREEZE_AFTER_EPOCH = 2
WARMUP_LR_AFTER_UNFREEZE = 1e-6
WARMUP_EPOCHS_AFTER_UNFREEZE = 1 

# Seed fixes
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Helpers
def collect_images(folder):
    imgs = []
    for f in os.listdir(folder):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            imgs.append(os.path.join(folder, f))
    return imgs


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



# Load model and processor
print("Loading model and processor")
try:
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
except Exception:
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                      else "cpu")
model.to(device)

# Model label mapping
label2id = {k.lower(): int(v) for k, v in model.config.label2id.items()}
id2label = {int(k): v for k, v in model.config.id2label.items()}

print(f"label2id: {label2id}")
print(f"id2label: {id2label}")

# Freeze backbone initially (progressive unfreezing strategy)
if FREEZE_BACKBONE:
    for name, param in model.named_parameters():
        if 'classifier' not in name and 'head' not in name:
            param.requires_grad = False
    print(f"Backbone frozen. Trainable params: {count_trainable_params(model):,}")


# Build dataset
classes = list(label2id.keys())
all_items = []
for cls in classes:
    folder = os.path.join(DATA_DIR, cls)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Expected folder: {folder}")
    imgs = collect_images(folder)
    for p in imgs:
        all_items.append((p, cls))

if not all_items:
    raise RuntimeError("No images found. Check DATA_DIR and subfolders.")

# Stratified split
by_label = {}
for p, lbl in all_items:
    by_label.setdefault(lbl, []).append(p)

train_list, val_list = [], []
for lbl, paths in by_label.items():
    random.shuffle(paths)
    split = int(len(paths) * TRAIN_SPLIT)
    train_list += [(p, lbl) for p in paths[:split]]
    val_list += [(p, lbl) for p in paths[split:]]

random.shuffle(train_list)
random.shuffle(val_list)

print(f"Train: {len(train_list)} | Validation: {len(val_list)}")
print(f"Using device: {device}")

# Dataset and DataLoader
class DeepfakeDataset(Dataset):
    def _init_(self, data, processor, label2id, is_train=False):
        self.data = data
        self.processor = processor
        self.label2id = label2id
        self.is_train = is_train

        # Stronger data augmentation for training (PIL Image transforms)
        if is_train:
            self.pil_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(20),
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.1
                ),
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            ])
            # RandomErasing is applied after converting to tensor
            self.tensor_transform = transforms.RandomErasing(p=0.3, scale=(0.02, 0.15))
        else:
            self.pil_transform = None
            self.tensor_transform = None

    def _len_(self):
        return len(self.data)

    def _getitem_(self, idx):
        path, label_str = self.data[idx]
        image = Image.open(path).convert("RGB")

        # Apply PIL augmentations if training
        if self.is_train and self.pil_transform:
            image = self.pil_transform(image)

        # Process image with processor (converts to tensor)
        inputs = self.processor(images=image, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in inputs.items()}

        # Apply tensor-based augmentation (RandomErasing) after processing
        if self.is_train and self.tensor_transform and 'pixel_values' in item:
            item['pixel_values'] = self.tensor_transform(item['pixel_values'])

        item["labels"] = torch.tensor(self.label2id[label_str], dtype=torch.long)
        item["image_path"] = path
        return item


train_ds = DeepfakeDataset(train_list, processor, label2id, is_train=True)
val_ds = DeepfakeDataset(val_list, processor, label2id, is_train=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Evaluation function
def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "image_path")}
            labels = batch["labels"].to(device)

            outputs = model(**inputs)
            logits = outputs.logits
            loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            all_preds += preds.cpu().tolist()
            all_labels += labels.cpu().tolist()
            total_loss += loss.item() * labels.size(0)

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / len(all_labels)
    return acc, avg_loss

# Optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='max',  
    factor=0.5,  # Reduce LR by 0.5
    patience=1,  
    min_lr=1e-7
)
criterion = nn.CrossEntropyLoss()

# Train loop with progressive unfreezing and LR scheduling

best_val_acc = 0
patience_counter = 0
best_model_state = None
backbone_unfrozen = False
warmup_mode = False
target_lr = INITIAL_LR

print("Starting training with progressive unfreezing and LR scheduling...")
for epoch in range(1, NUM_EPOCHS + 1):
    if FREEZE_BACKBONE and not backbone_unfrozen and epoch > UNFREEZE_AFTER_EPOCH:
        print(f"\n Unfreezing backbone at epoch {epoch}")
        for param in model.parameters():
            param.requires_grad = True
        backbone_unfrozen = True
        print(f"Trainable params: {count_trainable_params(model):,}")
        target_lr = optimizer.param_groups[0]['lr']  # Save current LR
        optimizer = AdamW(model.parameters(), lr=WARMUP_LR_AFTER_UNFREEZE, weight_decay=WEIGHT_DECAY)
        warmup_mode = True
        print(
            f"Starting warmup: LR {WARMUP_LR_AFTER_UNFREEZE:.2e} → {target_lr:.2e} over {WARMUP_EPOCHS_AFTER_UNFREEZE} epoch(s)\n")
    if warmup_mode and epoch <= UNFREEZE_AFTER_EPOCH + WARMUP_EPOCHS_AFTER_UNFREEZE:
        progress = (epoch - UNFREEZE_AFTER_EPOCH) / WARMUP_EPOCHS_AFTER_UNFREEZE
        current_lr = WARMUP_LR_AFTER_UNFREEZE + progress * (target_lr - WARMUP_LR_AFTER_UNFREEZE)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
        print(f"Warmup progress: {progress * 100:.0f}% | LR: {current_lr:.2e}")
    elif warmup_mode and epoch > UNFREEZE_AFTER_EPOCH + WARMUP_EPOCHS_AFTER_UNFREEZE:
        warmup_mode = False
        print(f"Warmup complete. Resuming normal training.\n")

    # Training phase
    model.train()
    total_loss, correct, total = 0, 0, 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} [Train]")
    for batch in loop:
        inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "image_path")}
        labels = batch["labels"].to(device)
        outputs = model(**inputs)
        logits = outputs.logits
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        loop.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]['lr'])
    train_acc = correct / total
    train_loss = total_loss / total
    # Validation phase
    val_acc, val_loss = evaluate(model, val_loader, device)
    # Step scheduler based on validation accuracy 
    if not warmup_mode:
        scheduler.step(val_acc)
    print(f"Epoch {epoch} — Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
    # Check for overfitting
    if train_acc - val_acc > 0.15:
        print(f"Warning: Possible overfitting detected (train-val gap: {train_acc - val_acc:.4f})")
    # Early stopping check
    if val_acc > best_val_acc + MIN_DELTA:
        print(f"Validation accuracy improved from {best_val_acc:.4f} to {val_acc:.4f}")
        best_val_acc = val_acc
        patience_counter = 0
        # Save best model state
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1
        print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch}")
            break

# Load best model
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    model.to(device)
    print(f"\nLoaded best model with validation accuracy: {best_val_acc:.4f}")
# Final Evaluation
print("\nFinal evaluation on validation set:")
model.eval()
all_preds, all_labels, all_paths, all_probs = [], [], [], []

with torch.no_grad():
    for batch in tqdm(val_loader, desc="Validation"):
        inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "image_path")}
        labels = batch["labels"].to(device)
        paths = batch["image_path"]
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_preds += preds.cpu().tolist()
        all_labels += labels.cpu().tolist()
        all_paths += paths
        all_probs += probs.cpu().tolist()
acc = accuracy_score(all_labels, all_preds)
print(f"\n{'=' * 60}")
print(f"Final Validation Accuracy: {acc:.4f}")
print(f"{'=' * 60}\n")
print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=list(label2id.keys()), zero_division=0))

# Calculate per-class accuracy
for cls_name, cls_id in label2id.items():
    cls_mask = [l == cls_id for l in all_labels]
    cls_correct = sum((p == l and l == cls_id) for p, l in zip(all_preds, all_labels))
    cls_total = sum(cls_mask)
    cls_acc = cls_correct / cls_total if cls_total > 0 else 0
    print(f"  {cls_name.capitalize()} Accuracy: {cls_acc:.4f} ({cls_correct}/{cls_total})")

# Saving results to JSON
results = []
for i, (pth, pred, true, prob) in enumerate(zip(all_paths, all_preds, all_labels, all_probs), 1):
    results.append({
        "index": i,
        "image_path": pth,
        "true_label": id2label[true],
        "predicted_label": id2label[pred],
        "probabilities": {id2label[j]: round(float(prob[j]), 4) for j in range(len(prob))},
        "correct": pred == true,
        "confidence": round(float(max(prob)), 4)
    })
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved predictions to {OUTPUT_JSON}")
# Save final model
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
model.cpu().save_pretrained(MODEL_OUTPUT_DIR)
processor.save_pretrained(MODEL_OUTPUT_DIR)
print(f"Model saved to {MODEL_OUTPUT_DIR}")
print("Done!")
# Calibration testing
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
# Convert lists to numpy arrays
probs = np.array(all_probs)
y_true = np.array(all_labels)
y_prob = probs[:, 1]  # Assuming class 1 = "real"
# Brier Score
brier = brier_score_loss(y_true, y_prob)
print(f"\nBrier score: {brier:.4f} (lower is better)")
# Calibration Curve
prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
print("\nCalibration bins:")
for p_hat, p_true in zip(prob_pred, prob_true):
    print(f"  Pred conf = {p_hat:.2f} | True acc = {p_true:.2f}")
# Expected Calibration Error
def expected_calibration_error(y_true, y_prob, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob > low) & (y_prob <= high)
        if not np.any(mask):
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return ece
ece = expected_calibration_error(y_true, y_prob, n_bins=15)
print(f"Expected Calibration Error (ECE): {ece:.4f}")

# Visualization
plt.figure(figsize=(5, 5))
plt.plot(prob_pred, prob_true, marker='o', label='Model')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
plt.title("Calibration Curve")
plt.xlabel("Predicted Confidence")
plt.ylabel("True Accuracy")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()