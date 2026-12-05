"""Step 3: compare optimizers on the SmallCNN.

Fair comparison: same model, same initial weights (same seed), same data
order, same number of epochs. Only the optimizer changes.
No augmentation, no L2, no early stopping here, so we see the optimizer alone.

Outputs:
    results/optimizers.json
    results/optimizers_train_loss.png, results/optimizers_val_loss.png,
    results/optimizers_val_acc.png
"""
import argparse
import json

from src import config
from src.data import load_split, make_loaders
from src.models import SmallCNN
from src.plots import plot_curves
from src.train import get_device, make_optimizer, set_seed, train_model

# Learning rates: plain SGD-family share one value; RMSProp uses a smaller
# one because it adapts step size per weight and is unstable at 0.01.
OPTIMIZERS = {
    "SGD":      ("sgd", 0.01),
    "Momentum": ("momentum", 0.01),
    "Nesterov": ("nesterov", 0.01),
    "AdaGrad":  ("adagrad", 0.01),
    "RMSProp":  ("rmsprop", 0.001),
}


def main(epochs):
    split = load_split(config.RESULTS_DIR / "split.csv")
    device = get_device()
    histories, summary = {}, {}
    for label, (name, lr) in OPTIMIZERS.items():
        print(f"\n=== {label} (lr={lr}) ===")
        set_seed(config.SEED)  # same starting weights for every optimizer
        loaders = make_loaders(split, config.IMG_SIZE_SMALL, grayscale=True, augment=False)
        # Move the model to the GPU BEFORE creating the optimizer: AdaGrad creates
        # its state tensors immediately, on the device the weights are on.
        model = SmallCNN(use_bn=True).to(device)
        opt = make_optimizer(name, model.parameters(), lr=lr)
        h = train_model(model, loaders, opt, epochs, patience=None, device=device)
        histories[label] = h
        summary[label] = {
            "lr": lr,
            "final_train_loss": h["train_loss"][-1],
            "final_val_loss": h["val_loss"][-1],
            "best_val_acc": max(h["val_acc"]),
            "best_val_acc_epoch": h["val_acc"].index(max(h["val_acc"])) + 1,
            "train_time_sec": h["train_time_sec"],
        }

    out = config.RESULTS_DIR
    with open(out / "optimizers.json", "w") as f:
        json.dump({"epochs": epochs, "summary": summary, "histories": histories}, f, indent=2)
    plot_curves(histories, "train_loss", out / "optimizers_train_loss.png", "SmallCNN - training loss by optimizer")
    plot_curves(histories, "val_loss", out / "optimizers_val_loss.png", "SmallCNN - validation loss by optimizer")
    plot_curves(histories, "val_acc", out / "optimizers_val_acc.png",
                "SmallCNN - validation accuracy by optimizer", ylabel="Accuracy")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    main(parser.parse_args().epochs)
