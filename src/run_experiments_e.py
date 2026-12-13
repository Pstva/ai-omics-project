"""Repeat the eight-dimensional experiment with CNV groups shuffled within subtype."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from prepare_data import DATA_SEED, PREPROCESSING_PATH, RESULTS_DIR, SPLIT_DIR, prepare_encoder_data
from run_experiments_b import EXPERIMENTS, train_encoders
from run_experiments_c import train_fusion
from run_experiments_d import SEEDS, select, test
from scenario_metrics import SCENARIOS


def shuffle_cnv_groups(data, seed):
    """Permute group labels in place, keeping patients, features and subtypes in order."""
    rng = np.random.default_rng(seed)
    for split in ("train", "valid"):
        for cohort in data[split].values():
            groups = cohort["cnv_group"]
            for subtype in np.unique(cohort["subtype"]):
                mask = cohort["subtype"] == subtype
                groups[mask] = rng.permutation(groups[mask])


def compare_conditions(true_dir, shuffled_dir):
    # Each condition uses its own validation selection and the same test patients.
    index = ["seed", "selection_scenario"]
    true = pd.read_csv(true_dir / "scenario_matrix.csv", index_col=index)
    shuffled = pd.read_csv(shuffled_dir / "scenario_matrix.csv", index_col=index)
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            original = true.loc[(seed, scenario)]
            control = shuffled.loc[(seed, scenario)]
            rows.append({
                "seed": seed, "selection_scenario": scenario,
                "true_encoder": original["selected"], "true_test_brier": original[scenario],
                "shuffled_encoder": control["selected"], "shuffled_test_brier": control[scenario],
                "shuffled_minus_true": control[scenario] - original[scenario],
            })
    return pd.DataFrame(rows)


def main():
    output = RESULTS_DIR / "cnv_e"
    shuffled = output / "shuffled"
    shuffled.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), TemporaryDirectory() as work_dir:
        work = Path(work_dir)
        pipelines = joblib.load(PREPROCESSING_PATH)
        data, _ = prepare_encoder_data(SPLIT_DIR, DATA_SEED, pipelines)
        shuffle_cnv_groups(data, DATA_SEED)

        affected = [(assay, variant) for assay, variant in EXPERIMENTS if variant != "A"]
        for seed in SEEDS:
            print(f"Training with shuffled CNV groups, seed {seed}")
            run = Path(f"seed_{seed}") / "dim_8"
            encoders = work / "encoders_b" / run
            fusion = work / "fusion_c" / run
            (encoders / "methyl_A").mkdir(parents=True)
            fusion.mkdir(parents=True)
            # A uses only subtype labels, so its original checkpoint is still valid.
            copyfile(RESULTS_DIR / "encoders_b" / run / "methyl_A/best.pt",
                     encoders / "methyl_A/best.pt")
            train_encoders(data, seed, encoders, affected, save_curves=False)
            train_fusion(data, seed, encoders, fusion, save_curves=False)

        select(shuffled, work)
        test(shuffled, work)

    comparison = compare_conditions(RESULTS_DIR / "selection_d", shuffled)
    comparison.to_csv(output / "comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
