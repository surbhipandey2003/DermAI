import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms, datasets
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt

#data
train_dir = "dataset/train"
val_dir = "dataset/val"
test_dir = "dataset/test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


#image processing
img_size = 224

train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
])

val_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

test_transforms = val_transforms

#datasets
train_ds = datasets.ImageFolder(train_dir, transform=train_transforms)
val_ds = datasets.ImageFolder(val_dir, transform=val_transforms)
test_ds = datasets.ImageFolder(test_dir, transform=test_transforms)

classes = train_ds.classes
print("Classes:", classes)

#class weights
class_counts = [0] * len(classes)
for _, label in train_ds.samples:
    class_counts[label] += 1

print("Class counts:", class_counts)


class_weights = 1. / torch.sqrt(torch.tensor(class_counts, dtype=torch.float))
class_weights = class_weights / class_weights.sum() * len(classes)
print("Class weights:", class_weights)


sample_weights = [class_weights[label] for _, label in train_ds.samples]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

model = models.resnet18(weights="DEFAULT")

for param in model.parameters():
    param.requires_grad = False

num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(classes))
model.to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

#functions for training
def train_model(epochs=8):
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        model.train()
        running_loss = 0.0

        for imgs, labels in tqdm(train_loader, desc="Training"):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        val_loss = validate()
        print(f"Train Loss: {running_loss/len(train_loader):.4f} | Val Loss: {val_loss:.4f}")

        history["train_loss"].append(running_loss/len(train_loader))
        history["val_loss"].append(val_loss)

    return history

#validation function
def validate():
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

    return running_loss / len(val_loader)

#evaluation function
def evaluate_model():
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)

            preds.extend(predicted.cpu().numpy())
            trues.extend(labels.numpy())

    acc = accuracy_score(trues, preds)
    print("\n📌 Overall Accuracy:", acc)

    print("\n📌 Classification Report:")
    print(classification_report(trues, preds, target_names=classes, zero_division=0))


if __name__ == "__main__":
    epochs = 8
    history = train_model(epochs=epochs)

    torch.save(model.state_dict(), "skin_cancer_resnet18.pth")
    print("\nModel saved as skin_cancer_resnet18.pth")


    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig("loss_curve.png")
    print("Loss curve saved as loss_curve.png")

    evaluate_model()
