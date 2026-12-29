"""Entraîne un classifieur intact / endommagé (transfer learning, ResNet18).

Données attendues :
  data/{train,val,test}/{endommage,intact}/*.jpg
"""
import argparse, copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix

CLASSES = ["endommage", "intact"]
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3, 0.3, 0.2),
    transforms.ToTensor(), NORM,
])


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def loader(root, split, tf, batch, shuffle=False):
    ds = datasets.ImageFolder(Path(root) / split, tf)
    if ds.classes != CLASSES:
        raise SystemExit(f"{split}: dossiers attendus {CLASSES}, trouvés {ds.classes}")
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


@torch.no_grad()
def predict(model, dl, device):
    """Retourne les vraies classes et la probabilité 'endommagé'."""
    model.eval()
    y, p = [], []
    for x, t in dl:
        p += model(x.to(device)).softmax(1)[:, 0].cpu().tolist()
        y += t.tolist()
    return y, p


def best_threshold(y, p, target_recall):
    """Plus grand seuil qui atteint le recall visé sur 'endommagé'."""
    positives = sorted((pi for yi, pi in zip(y, p) if yi == 0), reverse=True)
    needed = next(k for k in range(1, len(positives) + 1) if k / len(positives) >= target_recall)
    return positives[needed - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="model.pt")
    a = ap.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = loader(a.data, "train", TRAIN_TF, a.batch, shuffle=True)
    val = loader(a.data, "val", EVAL_TF, a.batch)
    test = loader(a.data, "test", EVAL_TF, a.batch)

    model = build_model(not a.no_pretrained).to(device)
    # Compense un éventuel déséquilibre entre les classes
    counts = torch.bincount(torch.tensor(train.dataset.targets), minlength=2).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_loss, best_state = float("inf"), None
    for epoch in range(a.epochs):
        model.train()
        total = 0.0
        for x, t in train:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), t.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(t)
        y, p = predict(model, val, device)
        probs = torch.tensor(p).clamp(1e-6, 1 - 1e-6)
        val_loss = nn.functional.binary_cross_entropy(probs, (torch.tensor(y) == 0).float()).item()
        print(f"epoch {epoch+1}: train_loss={total/len(train.dataset):.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    threshold = best_threshold(*predict(model, val, device), a.target_recall)
    torch.save({"state": model.state_dict(), "threshold": threshold}, a.out)

    y, p = predict(model, test, device)
    pred = [0 if pi >= threshold else 1 for pi in p]
    print(f"\nSeuil choisi sur la validation : {threshold:.3f}")
    print(classification_report(y, pred, labels=[0, 1], target_names=CLASSES, zero_division=0))
    print("Matrice de confusion (lignes = réel, colonnes = prédit) :", CLASSES)
    print(confusion_matrix(y, pred, labels=[0, 1]))


if __name__ == "__main__":
    main()
