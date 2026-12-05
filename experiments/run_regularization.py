"""Step 4: effect of regularisation on the SmallCNN.

We start from a plain baseline and switch on ONE technique at a time,
then all of them together:

    baseline        : no BatchNorm, no L2, no augmentation, no early stopping
    + L2            : weight_decay = 1e-4
    + early stopping: stop after 5 epochs without val-loss improvement
    + augmentation  : random flips / small rotations / shifts / brightness
    + batch norm    : BatchNorm after every conv layer
    all             : all four together

Signs of overfitting: train accuracy much higher than validation accuracy,
validation loss going up while train loss keeps going down.

Test accuracy is reported for information only. No choice is made with it.
Outputs: results/regularization.json, results/regularization_*.png
"""
import argparse
import json

from src import config
from src.data import load_split, make_loaders
from src.evaluate import compute_metrics, predict_loader
from src.models import SmallCNN
from src.plots import plot_curves
from src.train import get_device, make_optimizer, set_seed, train_model

#            name               BN     L2     early  augment
RUNS = [("baseline",         False, 0.0,  None, False),
        ("+ L2",             False, 1e-4, None, False),
        ("+ early stopping", False, 0.0,  5,    False),
        ("+ augmentation",   False, 0.0,  None, True),
        ("+ batch norm",     True,  0.0,  None, False),
        ("all",              True,  1e-4, 5,    True)]


def main(epochs):
    split = load_split(config.RESULTS_DIR / "split.csv")
    device = get_device()
    histories, summary = {}, {}
    for name, bn, l2, patience, augment in RUNS:
        print(f"\n=== {name} ===")
        set_seed(config.SEED)
        loaders = make_loaders(split, config.IMG_SIZE_SMALL, grayscale=True, augment=augment)
        model = SmallCNN(use_bn=bn).to(device)  # to GPU before creating the optimizer
        opt = make_optimizer("adam", model.parameters(), lr=1e-3, weight_decay=l2)
        h = train_model(model, loaders, opt, epochs, patience=patience, device=device)
        y_true, y_pred, _ = predict_loader(model, loaders["test"], device)
        histories[name] = h
        summary[name] = {
            "batch_norm": bn, "l2": l2, "early_stopping_patience": patience, "augmentation": augment,
            "epochs_run": h["epochs_run"],
            "final_train_acc": h["train_acc"][-1],
            "final_val_acc": h["val_acc"][-1],
            "train_val_gap": h["train_acc"][-1] - h["val_acc"][-1],  # big gap = overfitting
            "min_val_loss": min(h["val_loss"]),
            "test_acc_of_kept_model": compute_metrics(y_true, y_pred)["accuracy"],
        }

    out = config.RESULTS_DIR
    with open(out / "regularization.json", "w") as f:
        json.dump({"epochs": epochs, "summary": summary, "histories": histories}, f, indent=2)
    plot_curves(histories, "val_loss", out / "regularization_val_loss.png", "SmallCNN - validation loss")
    plot_curves(histories, "train_loss", out / "regularization_train_loss.png", "SmallCNN - training loss")
    plot_curves(histories, "val_acc", out / "regularization_val_acc.png",
                "SmallCNN - validation accuracy", ylabel="Accuracy")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    main(parser.parse_args().epochs)
