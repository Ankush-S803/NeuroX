"""Step 5: denoising autoencoder as a non-MRI image filter.

1. Train the DAE on training MRIs (noisy input -> clean target).
2. Compute reconstruction error on VALIDATION MRIs.
   Threshold = 95th percentile, i.e. ~95% of real MRIs should pass.
3. Test the gate on images it never saw:
   - test-set MRIs                -> should be ACCEPTED
   - non-MRI images (out-of-distribution, "OOD"):
       cifar10    : small natural photos (planes, cats, cars...)
       flowers102 : larger natural photos of flowers
       noise      : uniform random-pixel images
                                  -> should be REJECTED
Outputs:
    weights/autoencoder.pt
    results/autoencoder.json  (threshold, acceptance/rejection rates, ROC-AUC)
    results/autoencoder_*.png (loss curve, error histogram, example reconstructions)
"""
import argparse
import copy
import json

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.autoencoder import DenoisingAutoencoder, add_noise, reconstruction_errors
from src.data import get_transforms, load_split, make_loaders
from src.plots import COLORS, plot_curves
from src.train import get_device, set_seed


def train_dae(model, loaders, epochs, device, lr=1e-3):
    """Minimise MSE(model(noisy x), clean x). Keeps the epoch with lowest val loss."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}
    best, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        for split in ["train", "val"]:
            model.train(split == "train")
            total, n = 0.0, 0
            for x, _ in loaders[split]:
                x = x.to(device)
                with torch.set_grad_enabled(split == "train"):
                    loss = loss_fn(model(add_noise(x)), x)
                    if split == "train":
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                total += loss.item() * len(x)
                n += len(x)
            history[f"{split}_loss"].append(total / n)
        print(f"epoch {epoch:3d} | train {history['train_loss'][-1]:.5f} | val {history['val_loss'][-1]:.5f}")
        if history["val_loss"][-1] < best:
            best, best_state = history["val_loss"][-1], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


class RandomPixels(Dataset):
    """Images of uniform random pixels (0-255), 256x256, fixed seed."""

    def __init__(self, n, transform):
        self.images = np.random.default_rng(config.SEED).integers(0, 256, (n, 256, 256), dtype=np.uint8)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), 0


def ood_loader(name, n):
    """Non-MRI images, converted exactly like MRIs (grayscale 128x128)."""
    tf = transforms.Compose([transforms.Grayscale(), get_transforms(config.IMG_SIZE_SMALL, grayscale=True)])
    root = config.ROOT / "data" / "ood"
    if name == "cifar10":
        ds = datasets.CIFAR10(root, train=False, download=True, transform=tf)
    elif name == "flowers102":
        ds = datasets.Flowers102(root, split="test", download=True, transform=tf)
    elif name == "noise":
        ds = RandomPixels(n, tf)
    else:
        raise ValueError(name)
    idx = np.random.default_rng(config.SEED).permutation(len(ds))[:n]  # fixed random subset
    return DataLoader(Subset(ds, idx.tolist()), batch_size=config.BATCH_SIZE)


def plot_histogram(errors, threshold, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    all_err = np.concatenate(list(errors.values()))
    bins = np.logspace(np.log10(all_err.min() + 1e-8), np.log10(all_err.max()), 50)
    for i, (name, e) in enumerate(errors.items()):
        ax.hist(e, bins=bins, alpha=0.55, color=COLORS[i], label=name, edgecolor="white", linewidth=0.5)
    ax.axvline(threshold, color="#1a1a1a", linestyle="--", linewidth=1.5)
    ax.text(threshold, ax.get_ylim()[1] * 0.95, " threshold", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Reconstruction error (MSE, log scale)")
    ax.set_ylabel("Number of images")
    ax.set_title("Autoencoder gate: MRI vs non-MRI reconstruction error", loc="left")
    ax.legend(frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_examples(model, loaders, path, device):
    """Rows: input / noisy input / reconstruction, for 2 images of each set."""
    model.eval()
    cols = []
    for name, loader in loaders.items():
        x = next(iter(loader))[0][:2].to(device)
        noisy = add_noise(x)
        cols += [(name, x[i], noisy[i], model(x[i:i + 1])[0]) for i in range(len(x))]
    fig, axes = plt.subplots(3, len(cols), figsize=(1.8 * len(cols), 5.6))
    for c, (name, x, noisy, rec) in enumerate(cols):
        for r, (img, label) in enumerate([(x, "input"), (noisy, "noisy"), (rec, "reconstruction")]):
            ax = axes[r, c]
            ax.imshow(img[0].cpu() * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label)
        axes[0, c].set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(epochs, percentile, ood_names, n_ood):
    set_seed(config.SEED)
    device = get_device()
    split = load_split(config.RESULTS_DIR / "split.csv")
    loaders = make_loaders(split, config.IMG_SIZE_SMALL, grayscale=True, augment=False)

    # 1) train
    model = DenoisingAutoencoder()
    history = train_dae(model, loaders, epochs, device)
    config.WEIGHTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), config.WEIGHTS_DIR / "autoencoder.pt")

    # 2) threshold from validation MRIs only
    val_err = reconstruction_errors(model, loaders["val"], device)
    threshold = float(np.percentile(val_err, percentile))

    # 3) test the gate
    test_err = reconstruction_errors(model, loaders["test"], device)
    results = {"threshold": threshold, "percentile": percentile, "epochs": epochs,
               "val_mri_accept_rate": float((val_err <= threshold).mean()),
               "test_mri_accept_rate": float((test_err <= threshold).mean()),
               "test_mri_n": int(len(test_err)), "ood": {}}
    errors = {"MRI (test)": test_err}
    ood_loaders = {}
    for name in ood_names:
        ood_loaders[name] = ood_loader(name, n_ood)
        e = reconstruction_errors(model, ood_loaders[name], device)
        errors[name] = e
        # ROC-AUC: how well the error separates MRI (0) from this non-MRI set (1)
        y = np.r_[np.zeros(len(test_err)), np.ones(len(e))]
        results["ood"][name] = {"n": int(len(e)),
                                "reject_rate": float((e > threshold).mean()),
                                "roc_auc": float(roc_auc_score(y, np.r_[test_err, e])),
                                "median_error": float(np.median(e))}
    results["median_error_mri_test"] = float(np.median(test_err))
    results["history"] = history

    out = config.RESULTS_DIR
    with open(out / "autoencoder.json", "w") as f:
        json.dump(results, f, indent=2)
    curves = {"train": {"loss": history["train_loss"]}, "val": {"loss": history["val_loss"]}}
    plot_curves(curves, "loss", out / "autoencoder_loss.png", "Denoising autoencoder - MSE loss", "MSE")
    plot_histogram(errors, threshold, out / "autoencoder_error_hist.png")
    plot_examples(model, {"MRI": loaders["test"], **ood_loaders}, out / "autoencoder_examples.png", device)
    print(json.dumps({k: v for k, v in results.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--ood", default="cifar10,flowers102,noise")
    parser.add_argument("--n_ood", type=int, default=1000)
    a = parser.parse_args()
    main(a.epochs, a.percentile, a.ood.split(","), a.n_ood)
