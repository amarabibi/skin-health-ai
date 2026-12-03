import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

# CONFIGURATION
SEED = 42
IMG_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 15
DEVICE = torch.device("cpu")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "data/references/clean_manifest.csv")
OUTPUT = os.path.join(ROOT, "outputs/mobilenetv2")

os.makedirs(OUTPUT + "/graphs", exist_ok=True)
os.makedirs(OUTPUT + "/checkpoints", exist_ok=True)
os.makedirs(OUTPUT + "/reports", exist_ok=True)
os.makedirs(OUTPUT + "/confusion_matrices", exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.set_num_threads(4)

print("=" * 50)
print("EXPERIMENT 02: MOBILENETV2")
print("=" * 50)
print("Device:", DEVICE)

# LOAD DATASET
df = pd.read_csv(MANIFEST)

assert len(df) > 0
assert df["path"].map(os.path.isfile).all()

class_names = sorted(df["label"].unique())

class_to_idx = {
    name: i for i, name in enumerate(class_names)
}

df["class_id"] = df["label"].map(class_to_idx)

print("\nDataset:")
print(df["label"].value_counts())

# SAME DATA SPLIT AS CUSTOM CNN
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["class_id"],
    random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["class_id"],
    random_state=SEED
)

print("\nTraining:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# IMAGE TRANSFORMS
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

class SkinDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.data = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image = Image.open(row["path"]).convert("RGB")
        image = self.transform(image)

        return image, int(row["class_id"])


train_ds = SkinDataset(train_df, train_transform)
val_ds = SkinDataset(val_df, test_transform)
test_ds = SkinDataset(test_df, test_transform)

generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# MOBILENETV2 ARCHITECTURE
print("\nCreating MobileNetV2...")

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

model = model.to(DEVICE)

parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", f"{parameters:,}")

# CLASS WEIGHTS
class_counts = train_df["class_id"].value_counts().sort_index()

weights = len(train_df) / (
    len(class_names) * class_counts.values
)

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0005
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# TRAINING FUNCTION
def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# TRAINING
history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_val_loss = float("inf")
patience = 4
waiting = 0

checkpoint_path = OUTPUT + "/checkpoints/best_mobilenetv2.pth"

print("\n========== TRAINING STARTED ==========\n")

for epoch in range(EPOCHS):

    train_loss, train_acc = run_epoch(
        train_loader, True
    )

    val_loss, val_acc = run_epoch(
        val_loader, False
    )

    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.4f}",
        flush=True
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        waiting = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "class_to_idx": class_to_idx,
            "img_size": IMG_SIZE
        }, checkpoint_path)

        print("Best checkpoint saved.")

    else:
        waiting += 1

    if waiting >= patience:
        print("Early stopping.")
        break

# SAVE TRAINING HISTORY
pd.DataFrame(history).to_csv(
    OUTPUT + "/reports/training_history.csv",
    index=False
)

# TRAINING GRAPHS
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(history["train_accuracy"], label="Training")
axes[0].plot(history["val_accuracy"], label="Validation")
axes[0].set_title("MobileNetV2 Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid()

axes[1].plot(history["train_loss"], label="Training")
axes[1].plot(history["val_loss"], label="Validation")
axes[1].set_title("MobileNetV2 Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.savefig(OUTPUT + "/graphs/training_curves.png", dpi=200)
plt.close()

# LOAD BEST MODEL
checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# TEST EVALUATION
y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.numpy())

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\n========== TEST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("\n", report)

with open(OUTPUT + "/reports/classification_report.txt", "w") as f:
    f.write(report)
    f.write(f"\nAccuracy: {accuracy:.4f}")
    f.write(f"\nMacro F1: {macro_f1:.4f}")

# CONFUSION MATRIX
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 7))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=35,
    colorbar=False
)

plt.title("MobileNetV2 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT + "/confusion_matrices/confusion_matrix.png",
    dpi=200
)

plt.close()

# SAVE RESULTS
results = {
    "model": "MobileNetV2",
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "classes": class_names,
    "training_images": len(train_df),
    "validation_images": len(val_df),
    "testing_images": len(test_df)
}

with open(OUTPUT + "/reports/results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== EXPERIMENT 02 COMPLETE ==========")
print("Checkpoint:", checkpoint_path)
print("Graphs:", OUTPUT + "/graphs/")
print("Reports:", OUTPUT + "/reports/")
print("Confusion matrix:", OUTPUT + "/confusion_matrices/")
