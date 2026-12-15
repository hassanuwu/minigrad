"""Teach the network to separate two groups of dots shaped like two moons."""

import math
import random

import matplotlib.pyplot as plt

from nn import MLP

DOTS_PER_GROUP = 50
ROUNDS = 200
LEARNING_RATE = 0.5  # how big a step each number takes
EDGES = (-1.5, 2.5, -1.0, 1.5)  # left, right, bottom, top of the picture


def make_moons():
    """Return the dots and, for each dot, its group: 1 or -1."""
    dots, groups = [], []
    for i in range(DOTS_PER_GROUP):
        angle = math.pi * i / (DOTS_PER_GROUP - 1)
        upper = (math.cos(angle), math.sin(angle))
        lower = (1 - math.cos(angle), 0.5 - math.sin(angle))
        for (x, y), group in ((upper, 1), (lower, -1)):
            dots.append((x + random.gauss(0, 0.1), y + random.gauss(0, 0.1)))
            groups.append(group)
    return dots, groups


def train(network, dots, groups):
    for step in range(ROUNDS + 1):
        # 1. Forward: guess every dot and measure how wrong the guesses are
        guesses = [network(dot)[0] for dot in dots]
        error = sum((guess - group) ** 2 for guess, group in zip(guesses, groups)) / len(dots)

        if step % 20 == 0:
            correct = sum((guess.data > 0) == (group > 0) for guess, group in zip(guesses, groups))
            print(f"round {step:3}  error {error.data:.4f}  correct {correct}/{len(dots)}")

        # 2. Backward: clear the old gradients, then find the new ones
        for p in network.parameters():
            p.grad = 0.0
        error.backward()

        # 3. Update: move every number a little against its gradient
        for p in network.parameters():
            p.data -= LEARNING_RATE * p.grad


def save_picture(network, dots, groups):
    """Color each spot by what the network would guess there."""
    left, right, bottom, top = EDGES
    size = 60
    xs = [left + (right - left) * i / (size - 1) for i in range(size)]
    ys = [bottom + (top - bottom) * i / (size - 1) for i in range(size)]
    guesses = [[network((x, y))[0].data for x in xs] for y in ys]

    plt.contourf(xs, ys, guesses, levels=20, cmap="RdBu", vmin=-1, vmax=1)
    plt.scatter(*zip(*dots), c=groups, cmap="RdBu", edgecolors="black")
    plt.savefig("result.png", dpi=120)


if __name__ == "__main__":
    random.seed(1)  # the same random numbers on every run
    dots, groups = make_moons()
    network = MLP([2, 8, 8, 1])
    train(network, dots, groups)
    save_picture(network, dots, groups)
