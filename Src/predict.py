import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os

classes = ['acne', 'akiec', 'bcc', 'bkl', 'dermat', 'df', 'eczema', 'mel', 'normals', 'nv', 'vasc']


img_size = 224

transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

#load model
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "..", "skin_cancer_resnet18.pth")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

model = load_model()


#predict
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        exit()

    image_file = sys.argv[1]
    result = predict(image_file)
    print("Predicted class:", result)