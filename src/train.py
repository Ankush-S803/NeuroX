"""One training loop used by every experiment.

Supports:
- any optimizer from make_optimizer (SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam)
- L2 regularisation through weight_decay
- early stopping on validation loss
- a history dict (loss/accuracy per epoch) for plotting
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed):
    """Make runs repeatable (same weights init, same shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_optimizer(name, params, lr, weight_decay=0.0):
    """weight_decay > 0 adds L2 regularisation (penalty on large weights).

    Create the optimizer only AFTER model.to(device): some optimizers
    (AdaGrad) create their state tensors right away on the weights' device.
    """
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates.

    Returns (average loss, accuracy).
    """
    training = optimizer is not None
    model.train(training)  # train mode: BatchNorm uses batch stats; eval mode: running stats
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()   # clear old gradients
                loss.backward()         # backpropagation: compute gradients
                optimizer.step()        # update weights
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def train_model(model, loaders, optimizer, epochs, patience=None, device=None, verbose=True):
    """Train for up to `epochs` epochs.

    patience=None : no early stopping, the final weights are kept.
    patience=k    : stop when validation loss has not improved for k epochs,
                    then restore the weights from the best epoch.
    """
    device = device or get_device()
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], loss_fn, device)
        for key, val in zip(history, [tr_loss, va_loss, tr_acc, va_acc]):
            history[key].append(val)
        if verbose:
            print(f"epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
                  f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_loss < best_loss:  # new best model on validation data
            best_loss, best_epoch, bad_epochs = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)  # go back to the best epoch

    history["epochs_run"] = len(history["train_loss"])
    history["best_epoch"] = best_epoch
    history["train_time_sec"] = round(time.time() - start, 1)
    return history
