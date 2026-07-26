from evaluate import evaluate
import torch

def train(model, train_loader, test_loader, criterion, optimizer, scheduler,epochs):

    train_losses = []
    test_accuracies = []
    best_accuracy = 0

    for epoch in range(epochs):

        model.train()

        running_loss = 0

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        accuracy = evaluate(
            model,
            test_loader,
            show_report=False
        )
        scheduler.step(accuracy)
        train_losses.append(epoch_loss)
        test_accuracies.append(accuracy)

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                model.state_dict(),
                "best_model.pth"
            )

            print(f"Best model saved! Accuracy = {accuracy:.2f}%")

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

    return train_losses, test_accuracies