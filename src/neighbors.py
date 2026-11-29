"""Measure nearest-neighbor classification error with 15% label corruption."""
import numpy as np
from torchvision.datasets import MNIST


def sample(split, rng):
    images = split.data.numpy()
    labels = split.targets.numpy()
    ids = rng.choice(np.flatnonzero(np.isin(labels, [2, 3, 5, 6])), 200, replace=False)
    return images[ids].reshape(200, -1).astype(np.float32), labels[ids]


def main():
    rng = np.random.default_rng(42)
    train = MNIST('data', train=True, download=True)
    test = MNIST('data', train=False, download=True)
    errors = []
    for _ in range(10):
        x, labels = sample(train, rng)
        xt, truth = sample(test, rng)
        noisy = labels.copy()
        for i in range(30):
            noisy[i] = rng.choice([digit for digit in [2, 3, 5, 6] if digit != labels[i]])
        distances = np.sum(xt**2, axis=1)[:, None] - 2 * xt @ x.T + np.sum(x**2, axis=1)
        nearest = np.argsort(distances, axis=1, kind='stable')[:, :11]
        trial = []
        for k in [1, 3, 5, 7, 9, 11]:
            for targets in [labels, noisy]:
                votes = targets[nearest[:, :k]]
                predictions = [max(row, key=list(row).count) for row in votes]
                trial.append(np.mean(truth != predictions))
        errors.append(trial)
    for k, (clean, noisy) in zip([1, 3, 5, 7, 9, 11], np.mean(errors, axis=0).reshape(-1, 2)):
        print(f'{k:2} | {clean:.2%} | {noisy:.2%}')


if __name__ == '__main__':
    main()
