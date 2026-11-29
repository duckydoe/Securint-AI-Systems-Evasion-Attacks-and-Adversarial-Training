"""
fgsm_demo.py - Securing AI Systems (COSC 472, Project 3)

Implements, from scratch in NumPy:
  1. A softmax-regression digit classifier (a linear model).
  2. The Fast Gradient Sign Method (FGSM) evasion attack
     (Goodfellow, Shlens & Szegedy, ICLR 2015):
         x_adv = clip( x + eps * sign( grad_x J(theta, x, y) ), 0, 1 )
  3. Adversarial training as a defense (Madry et al., ICLR 2018, simplified
     to single-step FGSM): every epoch, attack the current model and train on
     clean + adversarial inputs.

scikit-learn is used only to load the 8x8 digits dataset and split it.

Usage:
    python fgsm_demo.py              # full demo: example, table, summary
    python fgsm_demo.py --plot       # also save accuracy_vs_epsilon.png and
                                     # adversarial_example.png (needs matplotlib)
    python fgsm_demo.py --check      # verify the input gradient numerically
"""

import argparse

import numbpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
