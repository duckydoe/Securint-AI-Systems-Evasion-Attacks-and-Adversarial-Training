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

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# Settings (These reproduce the Numbers on Slide 10)

SEED = 0            # random_state for the train/test split
TEST_SIZE = 0.30    # 70/30 split -> 1,257 train / 540 test images 
LEARNING_RATE = 0.5 # full-batch gradient descent step size
EPOCHS = 300        # passes over the training set 
TRAIN_EPS = 0.15    # attack strength used during adversarial training
TEST_EPSILONS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
N_CLASSES = 10

# Data

def load_data():
    """Load scikit-learn digits and scale pixels from 0-16 to 0-1."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


# Model: softmax regression p(y | x) = softmax(x W + b)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # subtract max for stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def predict_proba(W, b, X):
    return softmax(X @ W + b)

def accuracy(W, b, X, y):
    return float((np.argmax(X @ W + b, axis=1) == y).mean() * 100)

def cross_entropy(W, b, X, y):
    """Average loss J(theta, x, y) = -log p(y | x)."""
    p = predict_proba(W, b, X)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


# The Attack: FGSM

def input_gradient(W, b, X, y):
    """
    Gradient of the cross-entropy loss with respect to the INPUT x
    (not the weights). For softmax regression it has a closed form:
        dJ/dz = p - onehot(y)    (z = xW + b are the logits)
        dJ/dx = (p - onehot(y)) W^T
    """
    p = predict_proba(W, b, X)
    p[np.arange(len(y)), y] -= 1.0
    return p @ W.T

def fgsm(W, b, X, y, eps):
    """
    Fast Gradient Sign Method.
        1. Compute the loss on the true label.
        2. Take its gradient with respect to the input.
        3. Move every pixel eps in the direction of the gradient's sign.
    Pixels are clipped back to [0, 1] so the image stays valid.
    """
    if eps == 0:
        return X.copy()
    X_adv = X + eps * np.sign(input_gradient(W, b, X, y))
    return np.clip(X_adv, 0.0, 1.0)


# Training (Standard and Adversarial)

def train(X, y, adv_eps=0.0, lr=LEARNING_RATE, epochs=EPOCHS):
    """
    Full-batch gradient descent on cross-entropy loss.
    adv_eps = 0 -> Standard training on clean images.
    adv_eps > 0 -> Adversarial training: at the start of every epoch, 
                   generate FGSM examples against the CURRENT model and 
                   train on clean + adversarial images together.
    """
    n_features = X.shape[1]
    W = np.zeros((n_features, N_CLASSES))
    b = np.zeros(N_CLASSES)
    Y = np.eye(N_CLASSES)[y]

    for _ in range(epochs):
        if adv_eps > 0:
            X_adv = fgsm(W, b, X, y, adv_eps)   # Step 1: Attack
            X_batch = np.vstack([X, X_adv])     # Step 2: Clean + Adversarial
            Y_batch = np.vstack([Y, Y])
        else:
            X_batch, Y_batch = X, Y

        G = (predict_proba(W, b, X_batch) - Y_batch) / len(X_batch)
        W -= lr * (X_batch.T @ G)  # Weight gradient
        b -= lr * G.sum(axis=0)    # Bias gradient
    return W, b


# Evaluation and Display

def evaluate(W, b, X, y, epsilons=TEST_EPSILONS):
    """White-box Attack: FGSM uses the model's own gradients."""
    return [accuracy(W, b, fgsm(W, b, X, y, e), y) for e in epsilons]

SHADES = " .:-=+*#%@"

def ascii_digit(img):
    """Render an 8x8 image (values 0-1) as text for a terminal demo."""
    rows = []
    for r in img.reshape(8, 8):
        rows.append("".join(SHADES[min(int(v * 9.999), 9)] * 2 for v in r))
    return rows

def show_example(W, b, X, y, eps=TRAIN_EPS):
    """
    Among test images the model gets right but FGSM flips, show the one
    where the model is most confident in its new, wrong answer.
    """
    X_adv = fgsm(W, b, X, y, eps)
    clean_pred = np.argmax(X @ W + b, axis=1)
    adv_pred = np.argmax(X_adv @ W + b, axis=1)
    flipped = np.where((clean_pred == y) & (adv_pred != y))[0]
    if len(flipped) == 0:
        print("  (No image was flipped at this epsilon)")
        return
    print(f" {len(flipped)} of {len(y)} test images were correctly classified, "
          f"then flipped by the attack. Most confident mistake:\n")
    adv_conf = predict_proba(W, b, X_adv[flipped]).max(axis=1)
    i = flipped[np.argmax(adv_conf)]
    p_clean = predict_proba(W, b, X[i:i + 1])[0]
    p_adv = predict_proba(W, b, X_adv[i:i + 1])[0]

    left, right = ascii_digit(X[i]), ascii_digit(X_adv[i])
    print(f"  {'Original':<18}   {'Adversarial (eps=' + str(eps) + ')':<18}")
    for a, c in zip(left, right):
        print(f"   {a}   {c}")
    print(f"   True Label: {y[i]}")
    print(f"   Clean Prediction:       {clean_pred[i]}  "
          f"(confidence {p_clean[clean_pred[i]] * 100:.1f}%)")
    print(f"  Adversarial prediction: {adv_pred[i]}  "
          f"(confidence {p_adv[adv_pred[i]] * 100:.1f}%)")
    print(f"  Largest change to any pixel: "
          f"{np.abs(X_adv[i] - X[i]).max():.2f} (on a 0-1 scale)")
    return i, X_adv[i]

def gradient_check(W, b, X, y, n=5, h=1e-5):
    """Compare the closed-form input gradient with finite differences."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for i in rng.choice(len(X), n, replace=False):
        x, t = X[i:i + 1].copy(), y[i:i + 1]
        analytic = input_gradient(W, b, x, t)[0]
        numeric = np.zeros_like(analytic)
        for j in range(x.shape[1]):
            xp, xm = x.copy(), x.copy()
            xp[0, j] += h
            xm[0, j] -= h
            numeric[j] = (cross_entropy(W, b, xp, t)
                          - cross_entropy(W, b, xm, t)) / (2 * h)
        worst = max(worst, np.abs(analytic - numeric).max())
    print(f"Gradient check on {n} images: max |analytic - numeric| = {worst:.2e}")
    print("PASS" if worst < 1e-6 else "FAIL")


def save_plots(std_acc, adv_acc, x_clean, x_adv):
    import matplotlib               # imported here so matplotlib is only
    matplotlib.use("Agg")           # needed when --plot is used
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(TEST_EPSILONS, std_acc, "o-", color="#E07A2E", label="Standard Model")
    ax.plot(TEST_EPSILONS, adv_acc, "o-", color="#1FA89A", label="Adversarially Trained")
    ax.set_xlabel("Attack Strength ε")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("FGSM Attack on Softmax Regression (digits)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("accuracy_vs_epsilon.png", dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6))
    for ax, img, title in zip(
            axes, [x_clean, x_adv - x_clean, x_adv],
            ["Original", "Perturbation", "Adversarial"]):
        cmap = "RdBu" if title == "Perturbation" else "gray_r"
        vmin, vmax = (-0.3, 0.3) if title == "Perturbation" else (0, 1)
        ax.imshow(img.reshape(8, 8), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("adversarial_example.png", dpi=150)
    print("Saved accuracy_vs_epsilon.png and adversarial_example.png")


# Main

def main():
    parser = argparse.ArgumentParser(description="FGSM attack and "
                                     "adversarial training demo")
    parser.add_argument("--plot", action="store_true",
                        help="save the accuracy chart and example image")
    parser.add_argument("--check", action="store_true",
                        help="run a numerical gradient check and exit")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_data()
    print(f"Data: {len(X_train)} training / {len(X_test)} test images, "
          f"{X_train.shape[1]} pixels each\n")

    print("[1] Training standard softmax-regression model...")
    W, b = train(X_train, y_train)

    if args.check:
        gradient_check(W, b, X_test, y_test)
        return

    print(f"[2] Training adversarially (FGSM, eps={TRAIN_EPS}, every epoch)...")
    W_adv, b_adv = train(X_train, y_train, adv_eps=TRAIN_EPS)

    print(f"\n[3] One adversarial example against the standard model:\n")
    example = show_example(W, b, X_test, y_test)

    print("\n[4] White-box FGSM attack on the test set\n")
    std_acc = evaluate(W, b, X_test, y_test)
    adv_acc = evaluate(W_adv, b_adv, X_test, y_test)
    print(f"  {'epsilon':>8} | {'Standard model':>15} | {'Adv. trained':>13}")
    print(f"  {'-' * 8}-+-{'-' * 15}-+-{'-' * 13}")
    for e, s, a in zip(TEST_EPSILONS, std_acc, adv_acc):
        print(f"  {e:>8.2f} | {s:>14.1f}% | {a:>12.1f}%")

    i15 = TEST_EPSILONS.index(TRAIN_EPS)
    print("\n[5] Summary")
    print(f"  Standard model:   {std_acc[0]:.1f}% clean -> "
          f"{std_acc[i15]:.1f}% at eps={TRAIN_EPS}")
    print(f"  Adv. trained:     {adv_acc[0]:.1f}% clean -> "
          f"{adv_acc[i15]:.1f}% at eps={TRAIN_EPS}")
    print(f"  Cost of defense:  {std_acc[0] - adv_acc[0]:.1f} points of "
          f"clean accuracy")
    print(f"  Gain at eps={TRAIN_EPS}: {adv_acc[i15] - std_acc[i15]:.1f} points")
    print(f"  At eps={TEST_EPSILONS[-1]}, both models fail "
          f"({std_acc[-1]:.1f}% vs {adv_acc[-1]:.1f}%).")

    if args.plot and example is not None:
        i, x_adv = example
        save_plots(std_acc, adv_acc, X_test[i], x_adv)


if __name__ == "__main__":
    main()