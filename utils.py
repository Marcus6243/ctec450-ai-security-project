from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data_loaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader


def test_accuracy(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def fgsm_attack(image, epsilon, data_gradient):
    sign_data_gradient = data_gradient.sign()
    perturbed_image = image + epsilon * sign_data_gradient
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


def test_fgsm(model, test_loader, device, epsilon):
    model.eval()
    correct = 0
    total = 0
    examples = []

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        images.requires_grad = True
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)

        model.zero_grad()
        loss.backward()

        data_gradient = images.grad.data
        perturbed_images = fgsm_attack(images, epsilon, data_gradient)

        attacked_outputs = model(perturbed_images)
        predictions = attacked_outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if len(examples) < 5:
            for i in range(min(5 - len(examples), images.size(0))):
                examples.append((
                    images[i].detach().cpu(),
                    perturbed_images[i].detach().cpu(),
                    labels[i].item(),
                    predictions[i].item()
                ))

    accuracy = correct / total
    return accuracy, examples


def save_accuracy_graph(epsilons, accuracies, title, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(epsilons, accuracies, marker="o")
    plt.title(title)
    plt.xlabel("FGSM Epsilon")
    plt.ylabel("Model Accuracy")
    plt.grid(True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_comparison_graph(epsilons, baseline_accuracies, defended_accuracies, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(epsilons, baseline_accuracies, marker="o", label="Baseline Model")
    plt.plot(epsilons, defended_accuracies, marker="s", label="Defended Model")
    plt.title("Baseline vs. Defended Model Under FGSM Attack")
    plt.xlabel("FGSM Epsilon")
    plt.ylabel("Model Accuracy")
    plt.grid(True)
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_adversarial_examples(examples, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    rows = len(examples)
    plt.figure(figsize=(6, rows * 2))

    for index, (original, perturbed, true_label, predicted_label) in enumerate(examples):
        plt.subplot(rows, 2, index * 2 + 1)
        plt.imshow(original.squeeze(), cmap="gray")
        plt.title(f"Original: {true_label}")
        plt.axis("off")

        plt.subplot(rows, 2, index * 2 + 2)
        plt.imshow(perturbed.squeeze(), cmap="gray")
        plt.title(f"FGSM Predicted: {predicted_label}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
