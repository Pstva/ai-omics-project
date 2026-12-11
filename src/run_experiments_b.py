import joblib
import pandas as pd
import torch
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from models import EncoderClassifier
from prepare_data import DATA_DIR, prepare_encoder_data
from train import train_model

EXPERIMENTS = [
    ("methyl", "A"),
    ("methyl", "B"),
    ("methyl", "C"),
    ("mirna", "B"),
    ("mrna", "B"),
]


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


def main():
    seed = 0
    embedding_dim = 8
    hidden_dim = 64
    output = (
        DATA_DIR.parent
        / "results"
        / "encoders_b"
        / f"seed_{seed}"
        / f"dim_{embedding_dim}"
    )
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data, pipelines = prepare_encoder_data(DATA_DIR / "preprocessed", seed)
    joblib.dump(pipelines, output / "preprocessing.joblib")

    summary = []
    for assay, variant in EXPERIMENTS:
        name = f"{assay}_{variant}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        train = data["train"][assay]
        valid = data["valid"][assay]
        config = dict(
            input_dim=train["features"].shape[1],
            variant=variant,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
        )
        torch.manual_seed(seed)
        model = EncoderClassifier(**config)
        model, history, best_epoch = train_model(model, train, valid, seed)

        torch.save(
            {"config": config, "state_dict": model.state_dict()}, folder / "best.pt"
        )
        # history.to_csv(folder / "history.csv", index=False)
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
    main()
