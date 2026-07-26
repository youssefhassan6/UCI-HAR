import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,ConfusionMatrixDisplay,
    classification_report
)

def evaluate(model, test_loader, show_report=False):

    model.eval()

    all_preds = []
    all_labels = []

    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            outputs = model(X_batch)

            _, predicted = torch.max(outputs, dim=1)

            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    accuracy = 100 * correct / total

    # هنا بالظبط
    if show_report:
        print(classification_report(all_labels, all_preds, zero_division=0))

        cm = confusion_matrix(all_labels, all_preds)

        labels = [
            "Walking",
            "Walking Upstairs",
            "Walking Downstairs",
            "Sitting",
            "Standing",
            "Laying"
        ]

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels
        )

        fig, ax = plt.subplots(figsize=(8, 6))

        disp.plot(
            cmap="Blues",
            xticks_rotation=45,
            ax=ax
        )

        plt.tight_layout()
        plt.show()

    return accuracy