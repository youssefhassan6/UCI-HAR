import pandas as pd
import os
import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import torch.nn as nn

def load_data(split, batch_size=64):
    """
    split = "train" أو "test"
    """

    base_path = rf"D:\desktop\UCI-HAR\UCI-HAR Dataset\{split}\Inertial Signals"

    files = [
        f"body_acc_x_{split}.txt",
        f"body_acc_y_{split}.txt",
        f"body_acc_z_{split}.txt",
        f"body_gyro_x_{split}.txt",
        f"body_gyro_y_{split}.txt",
        f"body_gyro_z_{split}.txt",
        f"total_acc_x_{split}.txt",
        f"total_acc_y_{split}.txt",
        f"total_acc_z_{split}.txt",
    ]

    arrays = []

    for file in files:

        full_path = os.path.join(base_path, file)

        df = pd.read_csv(
            full_path,
            sep=r"\s+",
            header=None
        )

        arrays.append(df.to_numpy())

    X = np.stack(arrays, axis=-1)

    label_path = rf"D:\desktop\UCI-HAR\UCI-HAR Dataset\{split}\y_{split}.txt"

    y = pd.read_csv(
        label_path,
        header=None
    ).to_numpy() - 1

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long).squeeze()

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train")
    )

    return loader

train_loader=load_data("train")
test_loader=load_data("test")

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=9,
            hidden_size=64,
            batch_first=True
        )

        self.fc = nn.Linear(
            in_features=64,
            out_features=6
        )

    def forward(self, x):

        _, (h_n, c_n) = self.lstm(x)

        x = h_n.squeeze(0)

        x = self.fc(x)

        return x
    
model = LSTMModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)



epochs = 10

train_losses = []

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch.squeeze())

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(f"Epoch {epoch+1}: Loss = {epoch_loss:.4f}")



model.eval()

correct = 0
total = 0 

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        outputs = model(X_batch)

        _, predicted = torch.max(outputs, 1)

        total += y_batch.size(0)

        correct += (predicted == y_batch.squeeze()).sum().item()

accuracy = 100 * correct / total
print(
    f"Epoch {epoch+1} | Loss: {epoch_loss:.4f} | Accuracy: {accuracy:.2f}%"
)