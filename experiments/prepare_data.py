"""Step 1: check duplicates, split Training 80/20, save the split.

Usage:
    python -m experiments.prepare_data --data_dir /path/to/brain-tumor-mri-dataset
The data_dir must contain the folders "Training" and "Testing".

Outputs:
    results/split.csv        which file is train / val / test
    results/data_report.json duplicate counts and class counts
"""
import argparse
import json
from collections import Counter

from src import config
from src.data import list_images, save_split, split_train_val
from src.dedup import remove_duplicates


def class_counts(items):
    c = Counter(i["label"] for i in items)
    return {cls: c.get(k, 0) for k, cls in enumerate(config.CLASSES)}


def main(data_dir):
    train_all = list_images(f"{data_dir}/Training")
    test = list_images(f"{data_dir}/Testing")
    print(f"Found {len(train_all)} Training images and {len(test)} Testing images")

    # 1) Remove duplicates from Training (Testing stays untouched)
    train_clean, report = remove_duplicates(train_all, test)

    # 2) Split the cleaned Training set 80/20 (stratified by class)
    train, val = split_train_val(train_clean)

    # 3) Save
    config.RESULTS_DIR.mkdir(exist_ok=True)
    save_split(train, val, test, config.RESULTS_DIR / "split.csv")
    report["counts"] = {"train": class_counts(train), "val": class_counts(val),
                        "test": class_counts(test)}
    with open(config.RESULTS_DIR / "data_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Final sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    main(parser.parse_args().data_dir)
