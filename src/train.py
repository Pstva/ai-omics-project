from copy import deepcopy
from math import isfinite

import pandas as pd
import torch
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


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    with torch.set_grad_enabled(training):
        for features, subtype, cnv_group in loader:
            losses = compute_loss(model, features, subtype, cnv_group)
            if training:
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
            for name, loss in losses.items():
                totals[name] = totals.get(name, 0.0) + len(features) * loss.item()
    return {name: total / len(loader.dataset) for name, total in totals.items()}


def train_model(model, train, valid, seed):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(make_dataset(train), batch_size=32, shuffle=True, generator=generator)
    valid_loader = DataLoader(make_dataset(valid), batch_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")
    history = []

    for epoch in range(1, 201):
        row = {"epoch": epoch}
        for name, value in run_epoch(model, train_loader, optimizer).items():
            row[f"train_{name}"] = value
        for name, value in run_epoch(model, valid_loader).items():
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
