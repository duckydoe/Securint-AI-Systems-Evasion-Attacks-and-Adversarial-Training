# FGSM attack + adversarial training on a softmax-regression digit classifier (numpy only for the attack)
import numpy as np, json
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16.0                                  # pixels in [0,1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
K = 10

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def train(X, y, epochs=300, lr=0.5):
    W = np.zeros((X.shape[1], K)); b = np.zeros(K); Y = np.eye(K)[y]
    for _ in range(epochs):
        P = softmax(X @ W + b)
        W -= lr * X.T @ (P - Y) / len(X); b -= lr * (P - Y).mean(0)
    return W, b

def acc(W, b, X, y): return (np.argmax(X @ W + b, 1) == y).mean()

def fgsm(W, b, X, y, eps):
    P = softmax(X @ W + b)
    grad = (P - np.eye(K)[y]) @ W.T           # d(loss)/d(input)
    return np.clip(X + eps * np.sign(grad), 0, 1)

W, b = train(Xtr, ytr)
eps_list = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
std = [acc(W, b, fgsm(W, b, Xte, yte, e), yte) for e in eps_list]

# adversarial training (min-max): every epoch, attack the CURRENT model and train on clean + adversarial examples
def train_adv(X, y, eps, epochs=300, lr=0.5):
    W = np.zeros((X.shape[1], K)); b = np.zeros(K); Y = np.eye(K)[y]
    for _ in range(epochs):
        Xadv = fgsm(W, b, X, y, eps)
        XX = np.vstack([X, Xadv]); YY = np.vstack([Y, Y])
        P = softmax(XX @ W + b)
        W -= lr * XX.T @ (P - YY) / len(XX); b -= lr * (P - YY).mean(0)
    return W, b
Wa, ba = train_adv(Xtr, ytr, 0.15)
adv = [acc(Wa, ba, fgsm(Wa, ba, Xte, yte, e), yte) for e in eps_list]
res = {"eps": eps_list, "standard": [round(100*v,1) for v in std], "adv_trained": [round(100*v,1) for v in adv]}
print(json.dumps(res)); json.dump(res, open("results.json","w"))
