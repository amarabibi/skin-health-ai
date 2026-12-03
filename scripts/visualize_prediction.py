import os
import sys
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

class CustomCNN(nn.Module):
    def __init__(self, n):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128,192,3,padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1,1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(192,128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,n)
        )

    def forward(self,x):
        return self.classifier(self.features(x))


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

checkpoint = torch.load(
    ROOT + "/outputs/checkpoints/best_custom_cnn.pth",
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["class_names"]

model = CustomCNN(len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

path = sys.argv[1]

original = Image.open(path).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

tensor = transform(original).unsqueeze(0)

with torch.no_grad():
    output = model(tensor)
    scores = torch.softmax(output,dim=1)[0].numpy()

prediction = scores.argmax()

fig, axes = plt.subplots(1,2,figsize=(13,6))

axes[0].imshow(original)
axes[0].set_title("Original Facial Skin Image")
axes[0].axis("off")

axes[1].barh(classes,scores*100)
axes[1].set_xlabel("Model Score (%)")
axes[1].set_title("Custom CNN Classification Results")
axes[1].invert_yaxis()

for i, score in enumerate(scores):
    axes[1].text(score*100+1,i,f"{score*100:.2f}%")

plt.suptitle(
    "Skin Health AI - Experimental Prediction",
    fontsize=15
)

plt.tight_layout()

output_path = ROOT + "/outputs/predictions/prediction_result.png"

plt.savefig(output_path,dpi=200)
plt.close()

print("Predicted category:",classes[prediction])
print("Visualization saved:",output_path)
