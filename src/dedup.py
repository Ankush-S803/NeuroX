"""Duplicate image check.

Two kinds of duplicates:
1. Exact duplicates: the file bytes are identical -> same MD5 hash.
2. Near duplicates: same picture saved again (resized / re-compressed).
   We catch these with a "difference hash" (dHash): shrink the image to 9x8
   grayscale, then record whether each pixel is brighter than its right
   neighbour. That gives 64 bits that stay the same under small changes.

Why it matters: if the same scan is in train AND test, the test score is
too optimistic (data leakage).
"""
import hashlib
from collections import defaultdict

import numpy as np
from PIL import Image


def md5_of_file(path):
    """MD5 of the raw file bytes (exact-duplicate check)."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def dhash(path, hash_size=8):
    """64-bit difference hash, returned as a hex string."""
    img = Image.open(path).convert("L").resize((hash_size + 1, hash_size))
    pixels = np.asarray(img, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]          # compare neighbours
    return np.packbits(bits.flatten()).tobytes().hex()


def find_duplicate_groups(items, key):
    """Group items that share the same hash.

    items: list of dicts that already hold a hash under `key` ("md5" or "dhash")
    Returns only groups with 2 or more items.
    """
    groups = defaultdict(list)
    for item in items:
        groups[item[key]].append(item)
    return [g for g in groups.values() if len(g) > 1]


def remove_duplicates(train_items, test_items):
    """Clean the Training list. The Testing list is never changed.

    Rules:
    - Inside Training: keep the first copy of each group, drop the rest.
    - Training image that also appears in Testing: drop it from Training,
      so no test image is ever seen during training.
    - Duplicates inside Testing are only counted and reported.

    Returns (clean_train_items, report_dict).
    """
    # Compute both hashes once per image
    for item in train_items + test_items:
        item["md5"] = md5_of_file(item["path"])
        item["dhash"] = dhash(item["path"])

    report = {}
    for name in ["md5", "dhash"]:
        train_groups = find_duplicate_groups(train_items, name)
        test_groups = find_duplicate_groups(test_items, name)
        # Same image appearing in two different classes is a labelling problem
        conflicts = [g for g in train_groups if len({i["label"] for i in g}) > 1]
        report[name] = {
            "train_duplicate_groups": len(train_groups),
            "train_extra_copies": sum(len(g) - 1 for g in train_groups),
            "test_duplicate_groups": len(test_groups),
            "test_extra_copies": sum(len(g) - 1 for g in test_groups),
            "train_groups_with_label_conflict": len(conflicts),
        }

    # A training image is dropped if its MD5 or dHash was seen before
    # (inside Training) or exists anywhere in Testing.
    test_md5 = {i["md5"] for i in test_items}
    test_dhash = {i["dhash"] for i in test_items}
    seen_md5, seen_dhash = set(), set()
    clean, dropped_within, dropped_leak = [], 0, 0
    for item in train_items:
        if item["md5"] in test_md5 or item["dhash"] in test_dhash:
            dropped_leak += 1
        elif item["md5"] in seen_md5 or item["dhash"] in seen_dhash:
            dropped_within += 1
        else:
            clean.append(item)
        seen_md5.add(item["md5"])
        seen_dhash.add(item["dhash"])

    report["train_before"] = len(train_items)
    report["train_dropped_duplicate_within_train"] = dropped_within
    report["train_dropped_also_in_test"] = dropped_leak
    report["train_after"] = len(clean)
    report["test_size"] = len(test_items)
    return clean, report

