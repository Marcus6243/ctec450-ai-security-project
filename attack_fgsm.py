import torch

from model import MNIST_CNN
from utils import (
    get_device,
    get_data_loaders,
    test_fgsm,
    save_accuracy_graph,
    save_adversarial_examples
)


def run_fgsm_attack():
    device = get_device()
    _, test_loader = get_data_loaders()

    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load("models/baseline_mnist_cnn.pth", map_location=device))

    epsilons = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    accuracies = []
    saved_examples = None

    print("\nFGSM attack results on baseline model:")
    for epsilon in epsilons:
        accuracy, examples = test_fgsm(model, test_loader, device, epsilon)
        accuracies.append(accuracy)
        print(f"Epsilon: {epsilon:.2f} | Accuracy: {accuracy:.4f}")

        if epsilon == 0.25:
            saved_examples = examples

    save_accuracy_graph(
        epsilons,
        accuracies,
        "Baseline Model Accuracy Under FGSM Attack",
        "results/fgsm_baseline_results.png"
    )

    if saved_examples:
        save_adversarial_examples(
            saved_examples,
            "results/adversarial_examples.png"
        )

    return epsilons, accuracies


if __name__ == "__main__":
    run_fgsm_attack()
