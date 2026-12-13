"""Compare true-CNV representations of size 4, 8 and 16 on the fixed patient split."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import torch
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from evaluate_classifiers import score_classifiers
from prepare_data import DATA_SEED, PREPROCESSING_PATH, RESULTS_DIR, SPLIT_DIR, prepare_encoder_data
from run_experiments_b import train_encoders
from run_experiments_c import train_fusion
from run_experiments_d import SEEDS, select
from scenario_metrics import SCENARIOS, weighted_scores


OUTPUT = RESULTS_DIR / "size_f"
SCORE_FOLDERS = {4: OUTPUT / "dim_4", 8: RESULTS_DIR / "selection_d", 16: OUTPUT / "dim_16"}


def train_size(data, dim, work):
    for seed in SEEDS:
        print(f"Training with representation size {dim}, seed {seed}", flush=True)
        run = Path(f"seed_{seed}") / f"dim_{dim}"
        encoders = work / "encoders_b" / run
        fusion = work / "fusion_c" / run
        encoders.mkdir(parents=True)
        fusion.mkdir(parents=True)
        train_encoders(data, seed, encoders, embedding_dim=dim, save_curves=False)
        train_fusion(data, seed, encoders, fusion, save_curves=False)


def compare_sizes():
    rows = []
    for dim, folder in SCORE_FOLDERS.items():
        choices = pd.read_csv(folder / "selections.csv").set_index("seed")
        scores = pd.read_csv(folder / "test_by_partner.csv")
        for seed in SEEDS:
            brier = weighted_scores(scores.loc[scores["seed"] == seed])
            control = choices.loc[seed, "methyl_only"]
            for scenario in SCENARIOS:
                selected = choices.loc[seed, scenario]
                rows.append({
                    "size": dim, "seed": seed, "scenario": scenario,
                    **{f"brier_{variant}": brier.loc[variant, scenario] for variant in "ABC"},
                    "selected": selected, "methyl_only_choice": control,
                    "selected_test_brier": brier.loc[selected, scenario],
                    "control_test_brier": brier.loc[control, scenario],
                    "gain": brier.loc[control, scenario] - brier.loc[selected, scenario],
                })
    return pd.DataFrame(rows)


def plot_sizes():
    scores = pd.concat([
        pd.read_csv(folder / "test_by_partner.csv").assign(size=dim)
        for dim, folder in SCORE_FOLDERS.items()
    ])
    by_seed = scores.pivot(index=["partner", "variant", "size"], columns="seed", values="brier")
    mean_brier = by_seed.loc[:, list(SEEDS)].mean(axis="columns")
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    colors = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
    for ax, partner in zip(axes, ["miRNA", "mRNA"]):
        for variant, color in colors.items():
            means = mean_brier.loc[(partner.lower(), variant)].loc[list(SCORE_FOLDERS)]
            ax.plot(means.index, means, "o-", color=color, label=f"Objective {variant}")
        ax.set_title(f"Methylation + {partner}")
        ax.set_xticks(list(SCORE_FOLDERS))
        ax.set_xlabel("Representation size per assay")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean test Brier (lower is better)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(OUTPUT / "performance_by_size.png", dpi=160)


def main():
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), TemporaryDirectory() as work_dir:
        work = Path(work_dir)
        data, _ = prepare_encoder_data(SPLIT_DIR, DATA_SEED, joblib.load(PREPROCESSING_PATH))
        for dim in (4, 16):
            folder = OUTPUT / f"dim_{dim}"
            folder.mkdir(parents=True, exist_ok=True)
            train_size(data, dim, work)
            select(folder, work, embedding_dim=dim)

        # Both sets of validation choices are on disk before scoring real test pairs.
        for dim in (4, 16):
            scores = []
            for seed in SEEDS:
                by_partner, _ = score_classifiers(seed, "test", work, embedding_dim=dim)
                scores.append(by_partner.assign(seed=seed))
            pd.concat(scores).to_csv(OUTPUT / f"dim_{dim}" / "test_by_partner.csv", index=False)

    comparison = compare_sizes()
    comparison.to_csv(OUTPUT / "comparison.csv", index=False)
    plot_sizes()


if __name__ == "__main__":
    main()
