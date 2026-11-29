# FGSM Attack and Adversarial Training Demo
 
**COSC 472 Network Security, Project 3: Securing AI Systems**
EJ Knights, Lei Tapungot, Salisbury University
 
This program shows how an evasion attack fools a machine-learning classifier, and how much one defense helps. It implements three things from scratch in NumPy:
 
1. **A softmax-regression classifier** for handwritten digits (a linear model).
2. **The Fast Gradient Sign Method (FGSM)**, an evasion attack from Goodfellow, Shlens & Szegedy (2015).
3. **Adversarial training**, a defense based on Madry et al. (2018), simplified to use single-step FGSM.
scikit-learn is used only to load the dataset and split it into training and test sets. The model, the gradients, the attack, and the training loop are all written by hand.
 
## Files
 
| File | Purpose |
|---|---|
| `fgsm_demo.py` | The whole demo: model, attack, defense, evaluation |
| `requirements.txt` | Python packages needed |
| `README.md` | This file |
 
## Requirements
 
- Python 3.8 or newer
- NumPy and scikit-learn
- matplotlib (optional, only needed for `--plot`)
```bash
pip install -r requirements.txt
```
 
## How to run
 
```bash
python fgsm_demo.py            # full demo (about 3 seconds)
python fgsm_demo.py --plot     # also saves two PNG images
python fgsm_demo.py --check    # checks the gradient math numerically
```
 
`--plot` saves `accuracy_vs_epsilon.png` (the accuracy chart) and `adversarial_example.png` (original image, perturbation, and adversarial image side by side) in the current folder.
 
## What the demo prints
 
1. Trains a standard model on clean images.
2. Trains a second model with adversarial training (ε = 0.15).
3. Shows one test image before and after the attack, drawn as text in the terminal, with the model's prediction and confidence for each.
4. Attacks both models on all 540 test images at six attack strengths and prints a table of accuracies.
5. Prints a summary of what the defense cost and what it gained.
### Expected output
 
The results are deterministic: the split uses `random_state=0` and the weights start at zero, so every run gives the same numbers.
 
```
   epsilon |  Standard model |  Adv. trained
  ---------+-----------------+--------------
      0.00 |           94.4% |         93.3%
      0.05 |           85.4% |         86.5%
      0.10 |           67.4% |         72.4%
      0.15 |           43.5% |         53.3%
      0.20 |           19.6% |         33.0%
      0.30 |            0.2% |          2.0%
```
 
The example in step 3 is a handwritten **1** that the standard model classifies correctly. After the attack, the model calls it a **6** with 91.1% confidence, even though no pixel changed by more than 0.15.
 
## Dataset
 
The scikit-learn `digits` dataset: 1,797 grayscale images of handwritten digits, 8 × 8 pixels each (64 features). Pixel values run from 0 to 16; the program divides by 16 so every pixel is between 0 and 1. A 70/30 split gives 1,257 training images and 540 test images.
 
## How the algorithms work
 
### The model: softmax regression
 
For an image **x** (64 pixels), the model computes one score per digit, **z** = **x**W + **b**, and turns the scores into probabilities with softmax. The predicted digit is the one with the highest probability. Training minimizes cross-entropy loss, J = −log p(true label | **x**), using full-batch gradient descent (learning rate 0.5, 300 epochs).
 
### The attack: FGSM
 
```
x_adv = clip( x + ε · sign( ∇x J(θ, x, y) ), 0, 1 )
```
 
1. **Compute the loss** for the image's true label.
2. **Take the gradient of the loss with respect to the input pixels**, not the weights. This tells us which direction each pixel should move to make the model more wrong. For softmax regression it has a closed form: ∇x J = (**p** − onehot(y)) Wᵀ, where **p** is the vector of predicted probabilities (`input_gradient()` in the code).
3. **Step every pixel by exactly ε** in the direction of that gradient's sign, then clip to [0, 1] so the image stays valid (`fgsm()`).
ε sets the attacker's budget: the most any single pixel is allowed to change. This is a **white-box** attack, because the attacker uses the model's own weights to compute the gradient.
 
Goodfellow et al. explain why such a small change works: the change in a score is **w**ᵀη, summed over every pixel. Each pixel moves only a little, but every move pushes the score in the same direction, so the effect adds up. For binary logistic regression, Goodfellow et al. show that FGSM is the exact worst-case attack under the ε limit. Our 10-class model is linear up to the softmax, so FGSM is a near-optimal one-step attack against it, which is why it is so easy to fool.
 
### The defense: adversarial training
 
Madry et al. treat robustness as an optimization problem: train the model to do well on the *worst* input an attacker could create within the ε budget. Our simplified version (`train(..., adv_eps=0.15)`) does this every epoch:
 
1. **Attack:** generate FGSM examples against the *current* weights.
2. **Train:** take one gradient step on the clean images and adversarial images together.
3. **Repeat:** because the attack is regenerated every epoch, it keeps up with the changing model.
Madry et al. use PGD (many small FGSM-like steps) instead of a single FGSM step. PGD is a stronger attack, so it gives a stronger defense, but it is slower.
 
### Verifying the math
 
`--check` compares the closed-form input gradient with a finite-difference estimate, (J(x + h) − J(x − h)) / 2h, on five test images. The two agree to within about 10⁻¹¹, which confirms the FGSM gradient is correct.
 
## Results and limitations
 
- **The attack works:** at ε = 0.15, the standard model's accuracy falls from 94.4% to 43.5%.
- **The defense helps, but only partly:** the adversarially trained model holds 53.3% at ε = 0.15, about 10 points better, and gives up about 1 point of clean accuracy (94.4% to 93.3%).
- **No protection beyond the training strength:** at ε = 0.3 both models are almost always wrong (0.2% and 2.0%).
- **On 8 × 8 images the perturbation is visible.** With only 64 pixels and ε = 0.15, the changed image looks noisier, though it still reads as the original digit. On large images (Goodfellow et al. used 28 × 28 MNIST and ImageNet photos), a much smaller ε spread over many more pixels has the same effect and is hard for a person to see.
- **Single-step training is weaker than PGD training.** A stronger, multi-step attack would likely lower the defended model's accuracy further.
## References
 
1. I. J. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015. arXiv:1412.6572
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018. arXiv:1706.06083
3. A. Vassilev, A. Oprea, A. Fordyce, H. Anderson. *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations.* NIST AI 100-2e2023, 2024.
