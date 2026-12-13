"""Score the frozen classifiers from parts b and c on validation or test patients."""

import csv

import joblib
import pandas as pd
import torch

from models import EncoderClassifier, FusionClassifier
from prepare_data import (
    COHORTS,
    DATA_DIR,
    PREPROCESSING_PATH,
    RESULTS_DIR,
    SPLIT_DIR,
)
from scenario_metrics import metrics


def load_model(model_class, path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = model_class(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().requires_grad_(False)


def load_assay(folder, assay, pipeline, original_ids):
    table = pd.read_csv(folder / f"{assay}.csv", index_col=0)
    labels = pd.read_csv(folder / "label.csv", index_col=0)["Label"]
    # label.csv identifies patients by position in the original assay header.
    labels.index = original_ids.take(labels.index)
    if not table.index.is_unique or not labels.index.equals(table.index):
        raise ValueError(f"Label alignment failed for {folder}/{assay}.csv")
    features = torch.tensor(pipeline.transform(table), dtype=torch.float32)
    return features, labels


def validation_partners(pairs, partner, methyl_labels, partner_labels):
    """Return one saved partner ID per methylation patient, in methylation row order."""
    matches = pairs.loc[pairs["partner"] == partner].set_index("methyl_id")
    if not matches.index.is_unique or len(matches) != len(methyl_labels):
        raise ValueError(f"Expected one validation pair per methylation patient for {partner}")
    matches = matches.loc[methyl_labels.index]
    partner_ids = pd.Index(matches["partner_id"])
    if (partner_ids == methyl_labels.index).any():
        raise ValueError("Synthetic pairs must contain different patients")
    if not (matches["subtype"].to_numpy() == methyl_labels.to_numpy()).all():
        raise ValueError("Saved pairs disagree with methylation labels")
    if not (partner_labels.loc[partner_ids].to_numpy() == methyl_labels.to_numpy()).all():
        raise ValueError(f"Subtype mismatch in synthetic {partner} pairs")
    return partner_ids


@torch.no_grad()
def score_classifiers(seed, split, results_dir=RESULTS_DIR, embedding_dim=8):
    """Return six fusion scores and, on validation, three methylation-only Brier scores."""
    run = f"seed_{seed}/dim_{embedding_dim}"
    encoders = results_dir / "encoders_b" / run
    fusion = results_dir / "fusion_c" / run
    pipelines = joblib.load(PREPROCESSING_PATH)
    folder = SPLIT_DIR / split
    with (DATA_DIR / "original/BRCA_miRNA.csv").open(newline="") as file:
        original_ids = pd.Index(next(csv.reader(file))[1:])

    features, labels = {}, {}
    for cohort, assay in COHORTS:
        assay_folder = folder / cohort if split == "valid" else folder
        features[assay], labels[assay] = load_assay(assay_folder, assay, pipelines[assay], original_ids)

    # Align both partners to the methylation rows before scoring any variant.
    methyl_labels = labels["methyl"]
    if split == "valid":
        pairs = pd.read_csv(fusion / "pairs.csv").query("split == 'valid'")
    partner_vectors = {}
    for partner in ("mirna", "mrna"):
        model = load_model(EncoderClassifier, encoders / f"{partner}_B/best.pt")
        vectors = model.encoder(features[partner])
        if split == "valid":
            ids = validation_partners(pairs, partner, methyl_labels, labels[partner])
            vectors = vectors[labels[partner].index.get_indexer(ids)]
        elif not labels[partner].index.equals(methyl_labels.index):
            raise ValueError(f"Test pairs must match the same patient for {partner}")
        partner_vectors[partner] = vectors

    scores, control = [], {}
    for variant in "ABC":
        model = load_model(EncoderClassifier, encoders / f"methyl_{variant}/best.pt")
        methyl_vectors = model.encoder(features["methyl"])
        if split == "valid":
            control[variant] = metrics(methyl_labels, model.subtype_head(methyl_vectors))["brier"]
        for partner, vectors in partner_vectors.items():
            classifier = load_model(FusionClassifier, fusion / f"methyl_{variant}_{partner}/best.pt")
            logits = classifier(torch.cat([methyl_vectors, vectors], dim=1))
            scores.append({
                "variant": variant, "partner": partner, "n_pairs": len(logits),
                **metrics(methyl_labels, logits),
            })
    return pd.DataFrame(scores), pd.Series(control, dtype=float, name="methyl_only_brier")
