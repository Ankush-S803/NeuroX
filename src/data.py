"""Data loading: list images, split 80/20, build PyTorch DataLoaders.

Rule: the Testing folder is used ONLY for the final test.
Validation data comes from the Training folder.
"""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config


def list_images(folder):
    """Return a list of {"path", "label"} for every image in folder/<class>/."""
    items = []
    for label, cls in enumerate(config.CLASSES):
        for p in sorted((Path(folder) / cls).iterdir()):
            if p.suffix.lower() in config.IMAGE_EXTENSIONS:
                items.append({"path": str(p), "label": label})
    return items


def split_train_val(items, val_fraction=config.VAL_FRACTION, seed=config.SEED):
    """Stratified split: each class keeps the same share in train and val."""
    from sklearn.model_selection import train_test_split  # imported here: the web app never needs it
    labels = [i["label"] for i in items]
    train, val = train_test_split(items, test_size=val_fraction,
                                  stratify=labels, random_state=seed)
    return train, val


def save_split(train, val, test, csv_path):
    """Save which file went where, so every experiment uses the same split."""
    import pandas as pd
    rows = ([(i["path"], i["label"], "train") for i in train] +
            [(i["path"], i["label"], "val") for i in val] +
            [(i["path"], i["label"], "test") for i in test])
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def load_split(csv_path):
    """Read the split CSV back -> dict of lists of (path, label)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    return {s: list(zip(d["path"], d["label"])) for s, d in df.groupby("split")}


# ---------------------------------------------------------------- transforms
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_transforms(size, grayscale, augment=False):
    """Resize -> (optional augmentation) -> tensor -> normalise.

    grayscale=True  : 1 channel, used by MLP / small CNN / autoencoder
    grayscale=False : 3 channels with ImageNet stats, used by DenseNet
    augment=True    : random flips/rotations, only for training data
    """
    steps = [transforms.Resize((size, size))]
    if augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps.append(transforms.ToTensor())  # pixels -> [0, 1]
    if grayscale:
        steps.append(transforms.Normalize([0.5], [0.5]))  # -> roughly [-1, 1]
    else:
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


class MRIDataset(Dataset):
    """Reads an image from disk, converts it, applies the transform."""

    def __init__(self, samples, transform, grayscale):
        self.samples = samples          # list of (path, label)
        self.transform = transform
        self.mode = "L" if grayscale else "RGB"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert(self.mode)
        return self.transform(img), torch.tensor(label)


def make_loaders(split, size, grayscale, augment=False,
                 batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS):
    """Build train / val / test DataLoaders. Augmentation only on train."""
    loaders = {}
    for name in ["train", "val", "test"]:
        tf = get_transforms(size, grayscale, augment=(augment and name == "train"))
        ds = MRIDataset(split[name], tf, grayscale)
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                                   num_workers=num_workers)
    return loaders
