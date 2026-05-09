from pathlib import Path
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import MNIST_CNN
from utils import get_device, get_data_loaders, test_accuracy


def train_baseline(epochs=3, learning_rate=0.001):
    Path("models").mkdir(exist_ok=True)

    device = get_device()
    train_loader, test_loader = get_data_loaders()

    model = MNIST_CNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"Training baseline model on: {device}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        clean_accuracy = test_accuracy(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} | Loss: {running_loss:.4f} | Clean Test Accuracy: {clean_accuracy:.4f}")

    torch.save(model.state_dict(), "models/baseline_mnist_cnn.pth")
    print("Saved baseline model to models/baseline_mnist_cnn.pth")
    return model


if __name__ == "__main__":
    train_baseline()
