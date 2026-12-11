from copy import deepcopy
from math import isfinite

import pandas as pd
import torch
from matplotlib.figure import Figure
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset


def compute_loss(model, features, subtype, cnv_group):
    subtype_logits, aux_logits = model(features)
    subtype_loss = cross_entropy(subtype_logits, subtype)
    if model.variant == "A":
        return {"loss": subtype_loss, "subtype_loss": subtype_loss}

    # Subtypes 0..4 and groups 0..1 give joint class IDs 0..9.
    aux_target = cnv_group if model.variant == "B" else 2 * subtype + cnv_group
    aux_loss = cross_entropy(aux_logits, aux_target)
    return {"loss": subtype_loss + 0.5 * aux_loss, "subtype_loss": subtype_loss, "aux_loss": aux_loss}


def make_dataset(cohort):
    return TensorDataset(
        torch.tensor(cohort["features"], dtype=torch.float32),
        torch.tensor(cohort["subtype"], dtype=torch.long),
        torch.tensor(cohort["cnv_group"], dtype=torch.long),
    )


def fusion_loss(model, features, subtype):
    return {"loss": cross_entropy(model(features), subtype)}


def run_epoch(model, loader, optimizer=None, loss_fn=compute_loss):
    training = optimizer is not None
    model.train(training)
    totals = {}
    with torch.set_grad_enabled(training):
        for batch in loader:
            losses = loss_fn(model, *batch)
            if training:
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
            for name, loss in losses.items():
                totals[name] = totals.get(name, 0.0) + len(batch[0]) * loss.item()
    return {name: total / len(loader.dataset) for name, total in totals.items()}


def train_model(model, train, valid, seed):
    return train_datasets(model, make_dataset(train), make_dataset(valid), seed, compute_loss)


def train_datasets(model, train, valid, seed, loss_fn):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=32, shuffle=True, generator=generator)
    valid_loader = DataLoader(valid, batch_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")
    history = []

    for epoch in range(1, 201):
        row = {"epoch": epoch}
        for name, value in run_epoch(model, train_loader, optimizer, loss_fn).items():
            row[f"train_{name}"] = value
        for name, value in run_epoch(model, valid_loader, loss_fn=loss_fn).items():
            row[f"valid_{name}"] = value
        history.append(row)

        if not isfinite(row["valid_loss"]):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}")
        if row["valid_loss"] < best_loss:
            best_loss = row["valid_loss"]
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 20:
            break

    model.load_state_dict(best_weights)
    model.eval().requires_grad_(False)
    return model, pd.DataFrame(history), best_epoch


def save_curve(history, best_epoch, name, path):
    figure = Figure(figsize=(6, 4), layout="constrained")
    ax = figure.subplots()
    ax.plot(history["epoch"], history["train_loss"], label="Train")
    ax.plot(history["epoch"], history["valid_loss"], label="Validation")
    ax.axvline(
        best_epoch, linestyle="--", color="gray", label=f"Best epoch ({best_epoch})"
    )
    ax.set(title=name, xlabel="Epoch", ylabel="Total loss")
    ax.legend()
    figure.savefig(path, dpi=150)
