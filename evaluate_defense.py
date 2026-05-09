import torch

from model import MNIST_CNN
from utils import (
    get_device,
    get_data_loaders,
    test_fgsm,
    save_comparison_graph
)


def evaluate_defense():
    device = get_device()
    _, test_loader = get_data_loaders()

    baseline_model = MNIST_CNN().to(device)
    baseline_model.load_state_dict(torch.load("models/baseline_mnist_cnn.pth", map_location=device))

    defended_model = MNIST_CNN().to(device)
    defended_model.load_state_dict(torch.load("models/defended_mnist_cnn.pth", map_location=device))

    epsilons = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    baseline_accuracies = []
    defended_accuracies = []

    print("\nDefense comparison:")
    for epsilon in epsilons:
        baseline_accuracy, _ = test_fgsm(baseline_model, test_loader, device, epsilon)
        defended_accuracy, _ = test_fgsm(defended_model, test_loader, device, epsilon)

        baseline_accuracies.append(baseline_accuracy)
        defended_accuracies.append(defended_accuracy)

        print(
            f"Epsilon: {epsilon:.2f} | "
            f"Baseline Accuracy: {baseline_accuracy:.4f} | "
            f"Defended Accuracy: {defended_accuracy:.4f}"
        )

    save_comparison_graph(
        epsilons,
        baseline_accuracies,
        defended_accuracies,
        "results/fgsm_defense_comparison.png"
    )

    return epsilons, baseline_accuracies, defended_accuracies


if __name__ == "__main__":
    evaluate_defense()
