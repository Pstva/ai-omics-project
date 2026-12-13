import joblib
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from models import EncoderClassifier
from prepare_data import (
    DATA_SEED,
    PREPROCESSING_PATH,
    RESULTS_DIR,
    parse_seed,
    prepare_encoder_data,
    SPLIT_DIR,
)
from train import save_curve, train_model

EXPERIMENTS = [
    ("methyl", "A"),
    ("methyl", "B"),
    ("methyl", "C"),
    ("mirna", "B"),
    ("mrna", "B"),
]


def main(seed=0):
    embedding_dim = 8
    output = RESULTS_DIR / "encoders_b" / f"seed_{seed}" / f"dim_{embedding_dim}"
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        # Seed 0 fits the shared data transforms before the training-seed repeats.
        if seed == DATA_SEED:
            data, pipelines = prepare_encoder_data(SPLIT_DIR, DATA_SEED)
            joblib.dump(pipelines, PREPROCESSING_PATH)
        else:
            pipelines = joblib.load(PREPROCESSING_PATH)
            data, _ = prepare_encoder_data(SPLIT_DIR, DATA_SEED, pipelines)

    train_encoders(data, seed, output, embedding_dim=embedding_dim)


def train_encoders(data, seed, output, experiments=EXPERIMENTS, save_curves=True, embedding_dim=8):
    summary = []
    for assay, variant in experiments:
        name = f"{assay}_{variant}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        train = data["train"][assay]
        valid = data["valid"][assay]
        config = dict(
            input_dim=train["features"].shape[1],
            variant=variant,
            hidden_dim=64,
            embedding_dim=embedding_dim,
        )
        torch.manual_seed(seed)
        model = EncoderClassifier(**config)
        model, history, best_epoch = train_model(model, train, valid, seed)

        torch.save(
            {"config": config, "state_dict": model.state_dict()}, folder / "best.pt"
        )
        if save_curves:
            save_curve(history, best_epoch, name, folder / "loss.png")
        best_loss = history["valid_loss"].min()
        summary.append(
            {
                "assay": assay,
                "variant": variant,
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
