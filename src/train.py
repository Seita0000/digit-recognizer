import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random

from dataset import DigitDataset
from model import SimpleCNN


def fix_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    # CSVファイルの読み込み
    train = pd.read_csv("../data/train.csv")
    test = pd.read_csv("../data/test.csv")

    X = train.drop('label', axis=1).values
    y = train['label'].values

    X = X.reshape(-1, 28, 28).astype(np.float32) / 255.0

    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    train_dataset = DigitDataset(X_train, y_train)
    val_dataset = DigitDataset(X_val, y_val)

    test_dataset = DigitDataset(
        test.values.reshape(-1, 28, 28).astype(np.float32) / 255.0
    )

    return train_dataset, val_dataset, test_dataset


def train():
    fix_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, val_dataset, test_dataset = load_data()

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()

    n_epochs = 10

    for epoch in range(n_epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for x, t in train_loader:
            x, t = x.to(device), t.to(device)

            optimizer.zero_grad()
            y = model(x)
            loss = loss_function(y, t)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pred = y.argmax(1)
            total += t.size(0)
            correct += (pred == t).sum().item()

        train_acc = correct / total

        # validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, t in val_loader:
                x, t = x.to(device), t.to(device)
                y = model(x)
                loss = loss_function(y, t)

                val_loss += loss.item()
                pred = y.argmax(1)
                total += t.size(0)
                correct += (pred == t).sum().item()

        val_acc = correct / total

        print(f"[Epoch {epoch+1}] Train Loss={train_loss/len(train_loader):.4f} "
              f"Acc={train_acc:.4f} | Val Loss={val_loss/len(val_loader):.4f} "
              f"Acc={val_acc:.4f}")

    torch.save(model.state_dict(), "../model.pth")
    print("Model saved as model.pth")


if __name__ == "__main__":
    train()
