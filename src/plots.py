"""Plot helpers: loss/accuracy curves and confusion matrices (saved as PNG)."""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

# Colour-blind-checked colours, always used in this order.
# Each line also gets its own dash style, so colour is never the only clue.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])


def _style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_curves(histories, key, path, title, ylabel="Loss"):
    """One line per run. histories: {run name: history dict}, key e.g. "val_loss"."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (name, h) in enumerate(histories.items()):
        y = h[key]
        x = range(1, len(y) + 1)
        ax.plot(x, y, color=COLORS[i % 8], linestyle=STYLES[i % 8], linewidth=2,
                marker="o", markersize=4, label=name)
    _style_axes(ax, title, ylabel)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_train_val(history, path, title):
    """Train vs validation loss (left) and accuracy (right) for one run."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        for i, split in enumerate(["train", "val"]):
            y = history[f"{split}_{metric}"]
            ax.plot(range(1, len(y) + 1), y, color=COLORS[i], linestyle=STYLES[i],
                    linewidth=2, marker="o", markersize=4, label=split)
        _style_axes(ax, f"{title} - {label}", label)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, class_names, path, title):
    """Rows = true class, columns = predicted class. Numbers written in each cell."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap=BLUES)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left", fontsize=12)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            dark = cm[r, c] > cm.max() * 0.55
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if dark else "#1a1a1a")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
