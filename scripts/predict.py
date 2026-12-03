import sys
import os
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms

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
        return self.classifier(self.features(x))


root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

checkpoint_path = root + "/outputs/checkpoints/best_custom_cnn.pth"

if len(sys.argv) < 2:
    print("Usage: python scripts/predict.py IMAGE_PATH")
    sys.exit(1)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["class_names"]

model = CustomCNN(len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

image = Image.open(sys.argv[1]).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

image = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)[0]

print("\n===== SKIN HEALTH AI PREDICTION =====")

for i, name in enumerate(classes):
    print(f"{name}: {probabilities[i].item()*100:.2f}%")

prediction = probabilities.argmax().item()

print("\nPredicted category:", classes[prediction])
print("Model: Custom CNN")
print("Test accuracy: 54.07%")

print("\nEducational demonstration only, not a medical diagnosis.")
