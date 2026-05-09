# AI Security Project Presentation Outline

## Slide 1: Title
AI Security Project: Attacking and Defending an MNIST Classifier  
CTEC 450  
Marcus Davis  

## Slide 2: Project Goal
- Train a machine learning model on MNIST
- Attack the model using FGSM
- Defend the model using adversarial training
- Compare performance before and after defense

## Slide 3: Dataset and Model
- Dataset: MNIST handwritten digits
- 10 classes: digits 0 through 9
- Model: Convolutional Neural Network
- Target: around 90% or higher accuracy

## Slide 4: Baseline Training
- Model trained on clean MNIST images
- Insert screenshot of terminal training output
- Mention clean accuracy result

## Slide 5: What Is FGSM?
- FGSM means Fast Gradient Sign Method
- It changes input pixels slightly
- The goal is to increase model error
- Small changes can fool the classifier

## Slide 6: Successful Attack
- Insert adversarial example image
- Show original digit vs attacked digit
- Explain that the image still looks similar to humans

## Slide 7: Accuracy Drop
- Insert `fgsm_baseline_results.png`
- Explain that accuracy drops as epsilon increases
- Stronger attack means larger accuracy decrease

## Slide 8: Defense Method
- Defense used: adversarial training
- Model trained with both clean and attacked images
- Goal: make model less sensitive to adversarial noise

## Slide 9: Improved Results
- Insert `fgsm_defense_comparison.png`
- Compare baseline model and defended model
- Explain how defense improved attack resistance

## Slide 10: Conclusion
- Clean accuracy alone is not enough
- FGSM showed the model was vulnerable
- Adversarial training improved robustness
- AI systems need security testing before real-world use
