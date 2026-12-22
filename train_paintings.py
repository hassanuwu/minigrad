"""Train the painting classifier using YOUR OWN my-micrograd engine (engine.py + nn.py).

Run with plain Python after extract_features.py:
    py train_paintings.py

Outputs:
    painting_model.json   -- trained my-micrograd weights, PCA projection, and class centroids
    paintings_result.png  -- training curves + confusion matrix on unseen distorted test images
"""

import json
import random
from pathlib import Path

from nn import MLP

FEATURES_FILE = Path("paintings_features.json")
MODEL_FILE = Path("painting_model.json")
RESULT_PLOT = Path("paintings_result.png")

HIDDEN_SIZE = 12
ROUNDS = 100
LEARNING_RATE = 0.8
WEIGHT_DECAY = 0.002


def softmax(logits):
    """Turn raw class scores (Values) into probabilities that add up to 1."""
    top = max(z.data for z in logits)  # shift avoids huge exp() numbers
    exps = [(z - top).exp() for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def evaluate(network, dataset):
    """Return (average cross-entropy loss, accuracy, confusion matrix rows)."""
    n_classes = len(network.layers[-1].neurons)
    matrix = [[0] * n_classes for _ in range(n_classes)]
    total_loss = 0.0
    correct = 0
    for item in dataset:
        logits = network(item["x"])
        probs = softmax(logits)
        target = item["y"]
        pred = max(range(n_classes), key=lambda i: probs[i].data)
        matrix[target][pred] += 1
        correct += pred == target
        total_loss += -(probs[target] + 1e-9).log().data
    return total_loss / len(dataset), correct / len(dataset), matrix


def save_chart(history, matrix, classes):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    rounds = [h["round"] for h in history]
    ax1.plot(rounds, [h["train_loss"] for h in history], label="Train loss", linewidth=2)
    ax1.plot(rounds, [h["test_loss"] for h in history], label="Unseen test loss", linewidth=2, linestyle="--")
    ax1.set_title("my-micrograd training loss (softmax cross-entropy)")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Loss (lower is better)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax1_acc = ax1.twinx()
    ax1_acc.plot(rounds, [h["test_acc"] * 100 for h in history], color="#2ca02c", alpha=0.7, label="Test accuracy %")
    ax1_acc.set_ylabel("Accuracy %", color="#2ca02c")
    ax1_acc.set_ylim(0, 105)

    im = ax2.imshow(matrix, cmap="Blues")
    short = [c if len(c) <= 18 else c[:16] + "…" for c in classes]
    ax2.set_xticks(range(len(classes)), short, rotation=35, ha="right", fontsize=8)
    ax2.set_yticks(range(len(classes)), short, fontsize=8)
    ax2.set_xlabel("Predicted painting")
    ax2.set_ylabel("Actual painting")
    ax2.set_title("Confusion matrix (unseen distorted test views)")
    for r, row in enumerate(matrix):
        for c, val in enumerate(row):
            color = "white" if val > max(max(rw) for rw in matrix) * 0.5 else "black"
            ax2.text(c, r, str(val), ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(RESULT_PLOT, dpi=130)
    print(f"Saved training chart to {RESULT_PLOT}")


def choose_unknown_threshold(stats):
    """Pick a cosine-similarity cutoff to warn on images that aren't one of our paintings."""
    # Sit safely below the weakest genuine distorted test view (and never below 0.55)
    return round(max(0.55, stats["test_same_min"] - 0.12), 3)


def main():
    data = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
    classes = data["classes"]
    train_set = data["train"]
    test_set = data["test"]
    in_dim = len(train_set[0]["x"])
    n_classes = len(classes)

    sizes = [in_dim, HIDDEN_SIZE, n_classes]
    random.seed(1)
    network = MLP(sizes, last_linear=True)
    params = network.parameters()
    print(
        f"Training my-micrograd MLP{sizes} ({len(params)} weights & biases) "
        f"on {len(train_set)} train views, testing on {len(test_set)} unseen distorted views...\n"
    )

    history = []
    for step in range(ROUNDS + 1):
        # 1. Forward: compute softmax cross-entropy loss across all training examples
        total_loss = 0.0
        correct = 0
        for item in train_set:
            logits = network(item["x"])
            probs = softmax(logits)
            target = item["y"]
            pred = max(range(n_classes), key=lambda i: probs[i].data)
            correct += pred == target
            total_loss = total_loss - (probs[target] + 1e-9).log()

        data_loss = total_loss / len(train_set)
        reg_loss = (WEIGHT_DECAY / len(params)) * sum(p * p for p in params)
        loss = data_loss + reg_loss

        if step % 10 == 0 or step == ROUNDS:
            test_loss, test_acc, matrix = evaluate(network, test_set)
            train_acc = correct / len(train_set)
            history.append(
                {
                    "round": step,
                    "train_loss": data_loss.data,
                    "test_loss": test_loss,
                    "train_acc": train_acc,
                    "test_acc": test_acc,
                }
            )
            print(
                f"round {step:3}  train_loss {data_loss.data:.4f}  train_acc {train_acc * 100:5.1f}%  "
                f"test_loss {test_loss:.4f}  test_acc {test_acc * 100:5.1f}%"
            )

        if step == ROUNDS:
            break

        # 2. Backward: clear old gradients and walk back through your Value graph
        for p in params:
            p.grad = 0.0
        loss.backward()

        # 3. Update: nudge every weight opposite its gradient
        lr = LEARNING_RATE * (0.985**step)  # gentle decay for clean convergence
        for p in params:
            p.data -= lr * p.grad

    threshold = choose_unknown_threshold(data["similarity_stats"])
    model_payload = {
        "model_name": data["model_name"],
        "classes": classes,
        "mlp_sizes": sizes,
        "last_linear": True,
        "parameters": [p.data for p in params],
        "pca": data["pca"],
        "centroids": data["centroids"],
        "unknown_threshold": threshold,
    }
    MODEL_FILE.write_text(json.dumps(model_payload), encoding="utf-8")
    print(f"\nSaved trained my-micrograd model to {MODEL_FILE} (unknown cutoff: {threshold})")
    save_chart(history, matrix, classes)


if __name__ == "__main__":
    main()
