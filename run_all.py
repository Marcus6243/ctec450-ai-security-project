from train_baseline import train_baseline
from attack_fgsm import run_fgsm_attack
from defense_adversarial_training import adversarial_train
from evaluate_defense import evaluate_defense


def main():
    train_baseline()
    run_fgsm_attack()
    adversarial_train()
    evaluate_defense()

    print("\nProject completed.")
    print("Check the models/ folder for saved models.")
    print("Check the results/ folder for graphs and adversarial example images.")


if __name__ == "__main__":
    main()
