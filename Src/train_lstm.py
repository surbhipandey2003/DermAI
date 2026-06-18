import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))

from symptom_lstm import SymptomLSTM, RISK_WEIGHTS, NUM_CLASSES, CLASS_NAMES

#Config
SAMPLES_PER_CLASS = 400
EPOCHS            = 40
BATCH_SIZE        = 64
LR                = 1e-3
NOISE_STD         = 0.12    
SAVE_PATH         = os.path.join(os.path.dirname(__file__), "..", "symptom_lstm.pth")
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"

#Data generation

def generate_dataset(samples_per_class: int, noise_std: float):
    X_list, y_list = [], []

    for cls_idx in range(NUM_CLASSES):
        probs = RISK_WEIGHTS[:, cls_idx].numpy()

        for _ in range(samples_per_class):
            sample = np.random.binomial(1, probs).astype(np.float32)
            sample += np.random.normal(0, noise_std, size=sample.shape)
            sample = np.clip(sample, 0.0, 1.0)
            X_list.append(sample)
            y_list.append(cls_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64) 

    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def train():
    print(f"[Train LSTM] Device: {DEVICE}")
    print(f"[Train LSTM] Samples per class: {SAMPLES_PER_CLASS} × {NUM_CLASSES} = {SAMPLES_PER_CLASS*NUM_CLASSES}")

    X, y = generate_dataset(SAMPLES_PER_CLASS, NOISE_STD)

    #Split 80/20
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    X_train_t = torch.tensor(X_train).unsqueeze(-1)
    X_val_t   = torch.tensor(X_val).unsqueeze(-1)
    y_train_t = torch.tensor(y_train)
    y_val_t   = torch.tensor(y_val)

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t,   y_val_t)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    #Model
    model     = SymptomLSTM().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0

    print("\nEpoch  Train-Loss  Val-Loss  Val-Acc")
    print("─" * 45)

    for epoch in range(1, EPOCHS + 1):
        #Train
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        #Validate
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_loss += criterion(logits, yb).item()
                preds = logits.argmax(dim=-1)
                correct += (preds == yb).sum().item()
                total += len(yb)

        val_acc = correct / total
        avg_train = total_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:5d}  {avg_train:.4f}      {avg_val:.4f}    {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)

    print(f"\n✅ Best validation accuracy: {best_val_acc:.3f}")
    print(f"   Saved to: {SAVE_PATH}")

    #Per-class accuracy
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.eval()
    class_correct = [0] * NUM_CLASSES
    class_total   = [0] * NUM_CLASSES

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(dim=-1)
            for p, t in zip(preds, yb):
                class_total[t.item()] += 1
                if p == t:
                    class_correct[t.item()] += 1

    print("\nPer-class accuracy:")
    for i, name in enumerate(CLASS_NAMES):
        n = class_total[i]
        acc = class_correct[i] / n if n > 0 else 0.0
        print(f"  {name:40s}  {acc:.3f}  ({class_correct[i]}/{n})")


if __name__ == "__main__":
    train()
