"""Evaluation: predictions on a DataLoader and the standard metrics.

Accuracy  = correct / total
Precision = of the images predicted as class C, how many really are C
Recall    = of the real class-C images, how many we found
F1        = harmonic mean of precision and recall
"Macro" average = plain mean over the 4 classes (each class counts equally).
"""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src import config


@torch.no_grad()
def predict_loader(model, loader, device):
    """Return true labels, predicted labels and class probabilities."""
    model.eval().to(device)
    y_true, y_prob = [], []
    for x, y in loader:
        probs = torch.softmax(model(x.to(device)), dim=1)
        y_prob.append(probs.cpu().numpy())
        y_true.append(y.numpy())
    y_true, y_prob = np.concatenate(y_true), np.concatenate(y_prob)
    return y_true, y_prob.argmax(1), y_prob


def compute_metrics(y_true, y_pred):
    labels = list(range(config.NUM_CLASSES))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                  average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=labels,
                                           target_names=config.CLASSES,
                                           output_dict=True, zero_division=0),
        "n_images": int(len(y_true)),
    }
