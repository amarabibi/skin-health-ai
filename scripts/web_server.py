import os
import json
import base64
import io

import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from torchvision import transforms
from http.server import HTTPServer, SimpleHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = ROOT + "/outputs/checkpoints/best_custom_cnn.pth"

torch.set_num_threads(4)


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


print("Loading Custom CNN...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["class_names"]

model = CustomCNN(len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

print("CNN loaded:", classes)


def generate_gradcam(tensor, original, class_index):

    activation = {}

    def capture_activation(module, inputs, output):
        activation["features"] = output

    # Final convolutional layer
    layer = model.features[12]

    hook = layer.register_forward_hook(capture_activation)

    model.zero_grad()

    with torch.enable_grad():

        input_tensor = tensor.clone().detach().requires_grad_(True)

        output = model(input_tensor)

        score = output[0, class_index]

        gradients = torch.autograd.grad(
            score,
            activation["features"]
        )[0]

        features = activation["features"].detach()

        weights = gradients.mean(dim=(2,3), keepdim=True)

        cam = torch.relu(
            (weights * features).sum(dim=1, keepdim=True)
        )

        cam = torch.nn.functional.interpolate(
            cam,
            size=(160,160),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0,0].detach().numpy()

    hook.remove()

    # Normalize heatmap
    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    # Simple RGB heatmap
    red = np.clip(1.5 * cam, 0, 1)
    green = np.clip(1.5 - np.abs(2 * cam - 1) * 1.5, 0, 1)
    blue = np.clip(1.0 - 1.5 * cam, 0, 1)

    heatmap = np.stack([red, green, blue], axis=2)
    heatmap = (heatmap * 255).astype(np.uint8)

    heatmap_image = Image.fromarray(heatmap).resize(
        original.size,
        Image.Resampling.BILINEAR
    )

    original = original.convert("RGB")

    overlay = Image.blend(
        original,
        heatmap_image,
        0.40
    )

    def encode(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode()

    return encode(heatmap_image), encode(overlay)


class SkinHealthHandler(SimpleHTTPRequestHandler):

    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=ROOT,**kwargs)

    def do_POST(self):

        if self.path != "/predict":
            self.send_error(404)
            return

        try:

            length = int(self.headers.get("Content-Length",0))

            if length <= 0 or length > 10*1024*1024:
                raise ValueError("Invalid image size.")

            data = json.loads(self.rfile.read(length))

            image_data = data["image"].split(",",1)[1]

            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )

            original = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            tensor = transform(original).unsqueeze(0)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output,dim=1)[0]

            prediction = probabilities.argmax().item()

            heatmap, overlay = generate_gradcam(
                tensor,
                original,
                prediction
            )

            result = {
                "prediction": classes[prediction],
                "scores": {
                    name: round(
                        probabilities[i].item()*100,2
                    )
                    for i,name in enumerate(classes)
                },
                "model": "Custom CNN",
                "test_accuracy": "54.07%",
                "heatmap": heatmap,
                "overlay": overlay,
                "warning": "Experimental classification only. Not a medical diagnosis."
            }

            response = json.dumps(result).encode()

            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(response)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(response)

        except Exception as error:

            response = json.dumps({
                "error":str(error)
            }).encode()

            self.send_response(400)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(response)))
            self.end_headers()
            self.wfile.write(response)


server = HTTPServer(
    ("127.0.0.1",8000),
    SkinHealthHandler
)

print("\n================================")
print("SKIN HEALTH AI - GRAD-CAM SERVER")
print("================================")
print("Website: http://127.0.0.1:8000/presentation/index.html")
print("Grad-CAM: ENABLED")
print("Press CTRL+C to stop.")

try:
    server.serve_forever()
except KeyboardInterrupt:
    server.server_close()
    print("Server stopped.")
