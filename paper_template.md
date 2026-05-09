# Attacking and Defending a Machine Learning Model Using FGSM

**Student Name:** Marcus Davis  
**Course:** CTEC 450  
**Instructor:** Professor Carter  
**Due Date:** 05/08  

## Introduction

Machine learning models are increasingly used in cybersecurity, image recognition, fraud detection, and other important technology systems. However, these models can be vulnerable to adversarial attacks. An adversarial attack happens when an attacker makes small changes to input data so that the model makes an incorrect prediction. In this project, I trained a convolutional neural network on the MNIST handwritten digit dataset, attacked the model using the Fast Gradient Sign Method, and then improved the model using adversarial training.

## Description of the Attack

The attack used in this project is the Fast Gradient Sign Method, also known as FGSM. FGSM works by calculating the gradient of the model’s loss with respect to the input image. The gradient shows which direction the pixels should be changed to increase the model’s error. The attack then adds a small amount of noise to the image in that direction. Even though the image may still look almost the same to a human, the model may classify it incorrectly.

The strength of the attack is controlled by a value called epsilon. A small epsilon makes only a slight change to the image, while a larger epsilon makes the attack stronger. In this project, multiple epsilon values were tested to measure how the model’s accuracy changed as the attack became stronger.

## Methodology

The MNIST dataset was used because it is a common benchmark dataset for handwritten digit classification. The model was built using Python and PyTorch. The classifier was a convolutional neural network with two convolution layers, max pooling, dropout, and fully connected layers. The model was first trained normally on clean MNIST images.

After the baseline model was trained, FGSM was applied to the test images. The attack created adversarial images by slightly changing the original images based on the sign of the gradient. The model was then tested on the adversarial images, and the accuracy was recorded for each epsilon value.

For the defense, adversarial training was used. During adversarial training, the model was trained on both clean images and adversarial examples. This helped the model learn to recognize digits even when small attack-based changes were added to the input.

## Results

The baseline model achieved high accuracy on clean MNIST images. However, when FGSM was applied, the model’s accuracy dropped as epsilon increased. This showed that the model was vulnerable to adversarial examples. The accuracy drop demonstrated that small changes to input images can cause a machine learning model to make incorrect predictions.

After adversarial training, the defended model performed better against FGSM attacks. The defended model did not completely eliminate the attack, but it improved resistance compared with the original baseline model. The results show that adversarial training can make a model more robust, although there is still a tradeoff between clean accuracy and attack resistance.

**Insert Figure 1 here:** Baseline model accuracy under FGSM attack.  
**Insert Figure 2 here:** Example original and adversarial MNIST images.  
**Insert Figure 3 here:** Baseline versus defended model comparison.  

## Defense Approach

The defense used in this project was adversarial training. This method improves the model by including adversarial examples during training. Instead of only seeing clean images, the model also learns from attacked images. This forces the classifier to learn more stable patterns and become less sensitive to small pixel changes.

Adversarial training is useful because it directly addresses the type of attack being tested. Since FGSM changes images using gradient information, training the model with FGSM examples helps the model recognize and resist similar attacks in the future.

## Conclusion

This project demonstrated that machine learning models can be attacked even when they perform well on normal data. The baseline CNN model was able to classify clean MNIST images accurately, but its performance dropped when FGSM adversarial examples were introduced. After adversarial training, the model showed improved performance under attack. This project shows why AI security is important. In real-world systems, machine learning models should not only be tested for accuracy but also for how well they resist malicious inputs.
