"""Step 2: train the three models (MLP, SmallCNN, DenseNet-121).

Usage:
    python -m experiments.run_models --model all
    python -m experiments.run_models --model densenet --epochs 15

Needs results/split.csv from Step 1.
Saves weights/<name>.pt and results/history_<name>.json.
Test-set metrics are computed later (Step 6), not here.
"""
import argparse
import json

import torch

from src import config
from src.data import load_split, make_loaders
from src.models import MLP, SmallCNN, count_parameters, densenet121
from src.train import get_device, make_optimizer, set_seed, train_model

# Settings per model: input size, grayscale?, learning rate, max epochs.
# All use Adam + data augmentation + early stopping (patience 5).
SETTINGS = {
    "mlp":      {"size": config.IMG_SIZE_MLP,        "gray": True,  "lr": 1e-3, "epochs": 30},
    "cnn":      {"size": config.IMG_SIZE_SMALL,      "gray": True,  "lr": 1e-3, "epochs": 30},
    "densenet": {"size": config.IMG_SIZE_PRETRAINED, "gray": False, "lr": 1e-4, "epochs": 15},
}


def build(name, pretrained=True):
    if name == "mlp":
        return MLP()
    if name == "cnn":
        return SmallCNN(use_bn=True)
    return densenet121(pretrained=pretrained)


def run(name, epochs=None, patience=5, pretrained=True):
    s = SETTINGS[name]
    set_seed(config.SEED)
    split = load_split(config.RESULTS_DIR / "split.csv")
    loaders = make_loaders(split, s["size"], grayscale=s["gray"], augment=True)

    device = get_device()
    model = build(name, pretrained).to(device)  # to GPU before creating the optimizer
    optimizer = make_optimizer("adam", model.parameters(), lr=s["lr"])
    print(f"\n=== {name}: {count_parameters(model):,} trainable parameters ===")
    history = train_model(model, loaders, optimizer, epochs or s["epochs"],
                          patience=patience, device=device)
    history["params"] = count_parameters(model)

    config.WEIGHTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), config.WEIGHTS_DIR / f"{name}.pt")
    with open(config.RESULTS_DIR / f"history_{name}.json", "w") as f:
        json.dump(history, f, indent=2)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", "mlp", "cnn", "densenet"])
    parser.add_argument("--epochs", type=int, default=None, help="override max epochs")
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    names = ["mlp", "cnn", "densenet"] if args.model == "all" else [args.model]
    for n in names:
        run(n, args.epochs, args.patience)
