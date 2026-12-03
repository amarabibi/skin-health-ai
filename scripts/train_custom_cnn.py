import os
import csv
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
IMG_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "data/references/clean_manifest.csv")

OUTPUT = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

print("=" * 50)
print("SKIN HEALTH AI - CUSTOM CNN TRAINING")
print("=" * 50)
print("Device:", DEVICE)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(MANIFEST)

assert len(df) > 0, "Dataset is empty!"
assert df["path"].map(os.path.isfile).all(), "Missing image files!"

class_names = sorted(df["label"].unique())

class_to_idx = {
    name: index
    for index, name in enumerate(class_names)
}

df["class_id"] = df["label"].map(class_to_idx)

print("\nDataset distribution:")
print(df["label"].value_counts())

print("\nClasses:", class_names)
print("Total images:", len(df))

# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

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

print("\nDataset splitting:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# ==========================================
# 4. IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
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

        label = int(row["class_id"])

        return image, label


train_ds = SkinDataset(train_df, train_transform)
val_ds = SkinDataset(val_df, test_transform)
test_ds = SkinDataset(test_df, test_transform)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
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

# ==========================================
# 5. CUSTOM CNN ARCHITECTURE
# ==========================================

class CustomCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = CustomCNN(len(class_names)).to(DEVICE)

print("\nModel architecture:")
print(model)

parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nTrainable parameters:", f"{parameters:,}")

# ==========================================
# 6. CLASS WEIGHTS
# ==========================================

class_counts = train_df["class_id"].value_counts().sort_index()

weights = len(train_df) / (
    len(class_names) * class_counts.values
)

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ==========================================
# 7. TRAINING FUNCTIONS
# ==========================================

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


# ==========================================
# 8. MODEL TRAINING
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_val_loss = float("inf")
patience = 4
epochs_without_improvement = 0

checkpoint_path = os.path.join(
    OUTPUT, "checkpoints", "best_custom_cnn.pth"
)

os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

print("\n========== TRAINING STARTED ==========\n")

for epoch in range(EPOCHS):

    train_loss, train_acc = run_epoch(
        train_loader, training=True
    )

    val_loss, val_acc = run_epoch(
        val_loader, training=False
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
        epochs_without_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "class_to_idx": class_to_idx,
            "img_size": IMG_SIZE
        }, checkpoint_path)

        print("Best model checkpoint saved.")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("\nEarly stopping triggered.")
        break


# ==========================================
# 9. SAVE TRAINING HISTORY
# ==========================================

history_path = os.path.join(
    OUTPUT, "reports", "training_history.csv"
)

os.makedirs(os.path.dirname(history_path), exist_ok=True)

pd.DataFrame(history).to_csv(history_path, index=False)

# ==========================================
# 10. TRAINING GRAPHS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(history["train_accuracy"], label="Training")
axes[0].plot(history["val_accuracy"], label="Validation")
axes[0].set_title("CNN Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid()

axes[1].plot(history["train_loss"], label="Training")
axes[1].plot(history["val_loss"], label="Validation")
axes[1].set_title("CNN Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid()

plt.tight_layout()

graph_path = os.path.join(
    OUTPUT, "graphs", "training_curves.png"
)

os.makedirs(os.path.dirname(graph_path), exist_ok=True)

plt.savefig(graph_path, dpi=200)
plt.close()

# ==========================================
# 11. LOAD BEST MODEL
# ==========================================

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ==========================================
# 12. FINAL TEST EVALUATION
# ==========================================

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images.to(DEVICE))

        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())


accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")

print("Test Accuracy:", round(accuracy, 4))
print("Macro F1-score:", round(macro_f1, 4))

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT:")
print(report)

report_path = os.path.join(
    OUTPUT, "reports", "classification_report.txt"
)

with open(report_path, "w") as f:
    f.write(report)
    f.write(f"\nTest Accuracy: {accuracy:.4f}")
    f.write(f"\nMacro F1-score: {macro_f1:.4f}")

# ==========================================
# 13. CONFUSION MATRIX
# ==========================================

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

plt.title("Custom CNN - Confusion Matrix")
plt.tight_layout()

cm_path = os.path.join(
    OUTPUT, "confusion_matrices", "custom_cnn_cm.png"
)

os.makedirs(os.path.dirname(cm_path), exist_ok=True)

plt.savefig(cm_path, dpi=200)
plt.close()

# ==========================================
# 14. SAVE RESULTS
# ==========================================

results = {
    "model": "Custom CNN",
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "classes": class_names,
    "training_images": len(train_df),
    "validation_images": len(val_df),
    "testing_images": len(test_df)
}

with open(
    os.path.join(OUTPUT, "reports", "results.json"), "w"
) as f:
    json.dump(results, f, indent=4)

print("\n========== EXPERIMENT COMPLETED ==========")
print("Best model:", checkpoint_path)
print("Training graphs:", graph_path)
print("Confusion matrix:", cm_path)
print("Classification report:", report_path)
print("Experiment results saved successfully.")
