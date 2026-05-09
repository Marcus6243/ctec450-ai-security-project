# CTEC 450 AI Security Project

Course: CTEC 450  
Instructor: Professor Carter  
Topic: Attacking and Defending an MNIST Machine Learning Model

## Project Summary
This project trains a machine learning model on the MNIST handwritten digit dataset, attacks the model using the Fast Gradient Sign Method (FGSM), and improves the model using adversarial training.

## Files
- `model.py` - CNN model architecture
- `utils.py` - data loading, accuracy testing, graphing, and FGSM functions
- `train_baseline.py` - trains the normal MNIST classifier
- `attack_fgsm.py` - tests the baseline model against FGSM attacks
- `defense_adversarial_training.py` - retrains the model with adversarial examples
- `evaluate_defense.py` - compares baseline and defended model performance
- `run_all.py` - runs the full project in order
- `paper_template.md` - draft paper structure
- `slides_outline.md` - 10-slide presentation outline

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Run the Full Project

```bash
python3 run_all.py
```

## Expected Outputs
The scripts will create:
- `models/baseline_mnist_cnn.pth`
- `models/defended_mnist_cnn.pth`
- `results/fgsm_baseline_results.png`
- `results/fgsm_defense_comparison.png`
- printed accuracy results in the terminal

## What to Screenshot
1. Terminal showing baseline training accuracy.
2. Terminal showing FGSM attack accuracy drop.
3. `results/fgsm_baseline_results.png`
4. Terminal showing defended model results.
5. `results/fgsm_defense_comparison.png`
6. GitHub repository page after upload.

## Academic Note
Use this as a project starter and make sure you understand the code. Add your own screenshots, results, and explanation before submission.
