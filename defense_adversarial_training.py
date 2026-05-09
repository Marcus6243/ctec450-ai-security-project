from pathlib import Path
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import MNIST_CNN
from utils import get_device, get_data_loaders, test_accuracy, fgsm_attack


def adversarial_train(epochs=3, learning_rate=0.001, epsilon=0.20):
    Path("models").mkdir(exist_ok=True)

    device = get_device()
    train_loader, test_loader = get_data_loaders()

    model = MNIST_CNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"Training defended model with adversarial training on: {device}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # First create adversarial examples
            images.requires_grad = True
            outputs = model(images)
            clean_loss = F.cross_entropy(outputs, labels)

            model.zero_grad()
            clean_loss.backward()
            data_gradient = images.grad.data
            adversarial_images = fgsm_attack(images, epsilon, data_gradient).detach()

            # Train on both clean and adversarial images
            combined_images = torch.cat([images.detach(), adversarial_images], dim=0)
            combined_labels = torch.cat([labels, labels], dim=0)

            optimizer.zero_grad()
            combined_outputs = model(combined_images)
            loss = F.cross_entropy(combined_outputs, combined_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        clean_accuracy = test_accuracy(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} | Loss: {running_loss:.4f} | Clean Test Accuracy: {clean_accuracy:.4f}")

    torch.save(model.state_dict(), "models/defended_mnist_cnn.pth")
    print("Saved defended model to models/defended_mnist_cnn.pth")
    return model


if __name__ == "__main__":
    adversarial_train()
