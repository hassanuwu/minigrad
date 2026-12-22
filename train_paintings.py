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
    from matplotlib.colors import LinearSegmentedColormap

    # The playground's colors
    paper, ink, quiet, line, blue, orange = "#f5f5f3", "#1c1c1a", "#62625d", "#d6d6d1", "#2459c4", "#d9661f"
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "text.color": ink, "axes.labelcolor": quiet,
        "xtick.color": quiet, "ytick.color": quiet, "axes.edgecolor": line,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=paper, gridspec_kw={"width_ratios": [1, 1.15]})

    rounds = [h["round"] for h in history]
    ax1.set_facecolor(paper)
    ax1.plot(rounds, [h["train_loss"] for h in history], color=blue, linewidth=2.2, label="Training pictures")
    ax1.plot(rounds, [h["test_loss"] for h in history], color=orange, linewidth=2.2, label="Unseen test pictures")
    ax1.set_title(f"Error while learning  ·  {history[-1]['test_acc'] * 100:.0f}% right on unseen pictures",
                  loc="left", fontsize=14, pad=14)
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Cross-entropy error")
    ax1.legend(frameon=False, labelcolor=quiet)
    ax1.grid(color=line, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.imshow(matrix, cmap=LinearSegmentedColormap.from_list("paper_blue", [paper, blue]))
    ax2.set_xticks(range(len(classes)), classes, rotation=35, ha="right", fontsize=9)
    ax2.set_yticks(range(len(classes)), classes, fontsize=9)
    ax2.set_xlabel("Guessed painting")
    ax2.set_ylabel("Real painting")
    ax2.set_title("What it guessed for each unseen picture", loc="left", fontsize=14, pad=14)
    ax2.tick_params(length=0)
    ax2.spines[:].set_visible(False)
    top = max(max(row) for row in matrix)
    for r, row in enumerate(matrix):
        for c, val in enumerate(row):
            if val:
                ax2.text(c, r, str(val), ha="center", va="center", fontsize=10, color=paper if val > top / 2 else ink)

    fig.tight_layout(w_pad=4)
    fig.savefig(RESULT_PLOT, dpi=150, facecolor=paper)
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
