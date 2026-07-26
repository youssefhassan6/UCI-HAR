from dataset import load_data

import random
import numpy as np
from model import LSTMModel

from trainer import train

from evaluate import evaluate
import matplotlib.pyplot as plt
import torch.nn as nn
import torch

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

train_loader = load_data("train")
test_loader = load_data("test")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMModel().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

train_losses, test_accuracies = train(
    model,
    train_loader,
    test_loader,
    criterion,
    optimizer,
    scheduler,
    epochs=25,
    
)

# هنا يبدأ الجزء بتاع الرسم والتقييم النهائي

# رسم منحنى الـ Loss
plt.figure(figsize=(8,5))
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.grid(True)
plt.show()

# رسم منحنى الـ Accuracy
plt.figure(figsize=(8,5))
plt.plot(test_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Test Accuracy")
plt.grid(True)
plt.show()

# تحميل أفضل موديل
model.load_state_dict(torch.load("best_model.pth"))

# تقييم أفضل موديل وإظهار الـ Report والـ Confusion Matrix
evaluate(
    model,
    test_loader,
    show_report=True
)