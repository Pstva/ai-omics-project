import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import TensorDataset

from models import EncoderClassifier, FusionClassifier
from pairs import make_pairs, pair_stats, patient_table
from prepare_data import (
    DATA_SEED,
    PREPROCESSING_PATH,
    RESULTS_DIR,
    parse_seed,
    prepare_encoder_data,
    SPLIT_DIR,
)
from train import fusion_loss, save_curve, train_datasets


@torch.no_grad()
def encode_cohorts(checkpoint_path, assay, data):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = EncoderClassifier(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    encoder = model.encoder.eval().requires_grad_(False)
    embeddings = {}
    for split, cohorts in data.items():
        cohort = cohorts[assay]
        vectors = encoder(torch.from_numpy(cohort["features"]))
        embeddings[split] = pd.DataFrame(vectors.numpy(), index=cohort["ids"])
    return embeddings


def paired_dataset(pairs, methyl_vectors, partner_vectors):
    methyl = methyl_vectors.loc[pairs["methyl_id"]].to_numpy()
    partner = partner_vectors.loc[pairs["partner_id"]].to_numpy()
    features = np.concatenate([methyl, partner], axis=1)
    labels = torch.tensor(pairs["subtype"].to_numpy(), dtype=torch.long)
    return TensorDataset(torch.from_numpy(features), labels)


def main(seed=0):
    embedding_dim = 8
    run = f"seed_{seed}/dim_{embedding_dim}"
    encoders = RESULTS_DIR / "encoders_b" / run
    output = RESULTS_DIR / "fusion_c" / run
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    pipelines = joblib.load(PREPROCESSING_PATH)
    with threadpool_limits(limits=1):
        data, _ = prepare_encoder_data(SPLIT_DIR, DATA_SEED, pipelines)

    train_fusion(data, seed, encoders, output)


def train_fusion(data, seed, encoders, output, save_curves=True):
    # Hold pair sampling fixed across all model training seeds and variants.
    rng = np.random.default_rng(DATA_SEED)
    partners = ("mirna", "mrna")
    pairs = {}
    for split, cohorts in data.items():
        methyl = patient_table(cohorts["methyl"])
        for partner in partners:
            sampled = make_pairs(methyl, patient_table(cohorts[partner]), rng)
            pairs[split, partner] = sampled.assign(split=split, partner=partner)
    all_pairs = pd.concat(pairs.values(), ignore_index=True)
    all_pairs.to_csv(output / "pairs.csv", index=False)
    stats = pair_stats(all_pairs)
    stats.to_csv(output / "pair_stats.csv", index=False)
    print(stats.to_string(index=False))

    partner_vectors = {
        partner: encode_cohorts(encoders / f"{partner}_B/best.pt", partner, data)
        for partner in partners
    }
    summary = []
    for variant in ("A", "B", "C"):
        methyl_vectors = encode_cohorts(
            encoders / f"methyl_{variant}/best.pt", "methyl", data
        )
        for partner in partners:
            datasets = {
                split: paired_dataset(
                    pairs[split, partner],
                    methyl_vectors[split],
                    partner_vectors[partner][split],
                )
                for split in data
            }
            torch.manual_seed(seed)
            config = {"embedding_dim": methyl_vectors["train"].shape[1], "hidden_dim": 32}
            model = FusionClassifier(**config)
            model, history, best_epoch = train_datasets(
                model, datasets["train"], datasets["valid"], seed, fusion_loss
            )

            name = f"methyl_{variant}_{partner}"
            folder = output / name
            folder.mkdir(exist_ok=True)
            torch.save(
                {"config": config, "state_dict": model.state_dict()}, folder / "best.pt"
            )
            if save_curves:
                save_curve(history, best_epoch, name, folder / "loss.png")
            best_loss = history["valid_loss"].min()
            summary.append(
                {
                    "methyl_variant": variant,
                    "partner": partner,
                    "best_epoch": best_epoch,
                    "epochs_run": len(history),
                    "best_valid_loss": best_loss,
                }
            )
            print(
                f"{name}: best validation loss {best_loss:.4f} at epoch {best_epoch}/{len(history)}"
            )
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)


if __name__ == "__main__":
    main(parse_seed())
