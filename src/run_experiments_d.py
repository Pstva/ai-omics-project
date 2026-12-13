"""Select on synthetic validation pairs and score the real test pairs."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from evaluate_classifiers import score_classifiers
from prepare_data import RESULTS_DIR
from scenario_metrics import SCENARIOS, advantages, plot_scenario_gains, save_report, weighted_scores


OUTPUT = RESULTS_DIR / "selection_d"
SEEDS = (0, 1, 2)


def select(output, results_dir=RESULTS_DIR, embedding_dim=8):
    validation, selections = [], []
    for seed in SEEDS:
        by_partner, methyl_only = score_classifiers(seed, "valid", results_dir, embedding_dim)
        brier = weighted_scores(by_partner)
        selected = {**brier.idxmin().to_dict(), "methyl_only": methyl_only.idxmin()}

        # Record the expected differences before any test scores are calculated.
        row = {"seed": seed, **selected}
        for diff in advantages(brier, selected).itertuples():
            row[f"{diff.scenario}_vs_{diff.comparison}"] = diff.advantage
        selections.append(row)

        partners = by_partner.pivot(index="variant", columns="partner", values="brier")
        validation.append(partners.join(brier).join(methyl_only).reset_index().assign(seed=seed))

    pd.concat(validation).to_csv(output / "validation_brier.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selections.csv", index=False)


def test(output, results_dir=RESULTS_DIR):
    selections = pd.read_csv(output / "selections.csv").set_index("seed")
    partner_scores, weighted, matrix, differences = [], [], [], []
    for seed in SEEDS:
        selected = selections.loc[seed]
        by_partner, _ = score_classifiers(seed, "test", results_dir)
        brier = weighted_scores(by_partner)
        partner_scores.append(by_partner.assign(seed=seed))
        weighted.append(brier.reset_index().assign(seed=seed))

        for scenario in SCENARIOS:
            variant = selected[scenario]
            matrix.append({"seed": seed, "selection_scenario": scenario, "selected": variant,
                           **brier.loc[variant]})
        for diff in advantages(brier, selected).itertuples():
            differences.append({
                "seed": seed, "scenario": diff.scenario, "comparison": diff.comparison,
                "selected": diff.selected, "reference": diff.reference,
                "predicted": selected[f"{diff.scenario}_vs_{diff.comparison}"],
                "observed": diff.advantage,
            })

    pd.concat(partner_scores).to_csv(output / "test_by_partner.csv", index=False)
    pd.concat(weighted).to_csv(output / "test_weighted_brier.csv", index=False)
    pd.DataFrame(matrix).to_csv(output / "scenario_matrix.csv", index=False)
    differences = pd.DataFrame(differences)
    save_report(differences, output)
    plot_scenario_gains(differences, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["select", "test", "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.phase in ("select", "all"):
            select(args.output_dir)
        if args.phase in ("test", "all"):
            if not (args.output_dir / "selections.csv").is_file():
                parser.error("Run --phase select before --phase test")
            test(args.output_dir)
