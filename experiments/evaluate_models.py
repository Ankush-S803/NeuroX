"""Step 6: final test of the three trained models on the Testing folder.

Needs weights/<model>.pt from Step 2.
Outputs per model: results/metrics_<model>.json, results/confusion_<model>.png,
results/curves_<model>.png; and results/model_comparison.csv for all models.
"""
import json

import pandas as pd
import torch

from experiments.run_models import SETTINGS, build
from src import config
from src.data import load_split, make_loaders
from src.evaluate import compute_metrics, predict_loader
from src.plots import plot_confusion, plot_train_val
from src.train import get_device

NAMES = {"mlp": "MLP (sigmoid)", "cnn": "SmallCNN", "densenet": "DenseNet-121"}


def main():
    device = get_device()
    split = load_split(config.RESULTS_DIR / "split.csv")
    rows = []
    for name, title in NAMES.items():
        path = config.WEIGHTS_DIR / f"{name}.pt"
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        s = SETTINGS[name]
        model = build(name, pretrained=False)  # architecture only; weights loaded below
        model.load_state_dict(torch.load(path, map_location=device))
        loader = make_loaders(split, s["size"], grayscale=s["gray"])["test"]
        y_true, y_pred, _ = predict_loader(model, loader, device)
        m = compute_metrics(y_true, y_pred)

        with open(config.RESULTS_DIR / f"metrics_{name}.json", "w") as f:
            json.dump(m, f, indent=2)
        plot_confusion(m["confusion_matrix"], config.CLASSES,
                       config.RESULTS_DIR / f"confusion_{name}.png", f"{title} - test confusion matrix")
        hist_path = config.RESULTS_DIR / f"history_{name}.json"
        if hist_path.exists():
            plot_train_val(json.load(open(hist_path)), config.RESULTS_DIR / f"curves_{name}.png", title)
        rows.append({"model": title, "accuracy": m["accuracy"], "precision_macro": m["precision_macro"],
                     "recall_macro": m["recall_macro"], "f1_macro": m["f1_macro"], "test_images": m["n_images"]})
        print(f"{title}: acc {m['accuracy']:.4f}  F1 {m['f1_macro']:.4f}")

    df = pd.DataFrame(rows).round(4)
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
