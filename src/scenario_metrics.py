import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import f1_score


# Each pair gives the weights for miRNA and mRNA, in that order.
SCENARIOS = {"miRNA80": [0.8, 0.2], "mRNA80": [0.2, 0.8]}


def metrics(labels, logits):
    probabilities = logits.double().softmax(dim=1).numpy()
    classes = np.arange(probabilities.shape[1])
    target = np.asarray(labels)[:, None] == classes
    return {
        "brier": np.square(probabilities - target).sum(axis=1).mean(),
        "macro_f1": f1_score(labels, probabilities.argmax(axis=1), labels=classes,
                             average="macro", zero_division=0),
    }


def weighted_scores(scores, scenarios=SCENARIOS):
    """One row per methylation variant, one weighted Brier score per scenario."""
    partners = scores.pivot(index="variant", columns="partner", values="brier")
    weighted = pd.DataFrame(index=partners.index)
    for scenario, (mirna_weight, mrna_weight) in scenarios.items():
        weighted[scenario] = mirna_weight * partners["mirna"] + mrna_weight * partners["mrna"]
    return weighted


def advantages(scores, selections):
    """Positive values favour the representation selected for the evaluation scenario."""
    rows = []
    for scenario, other in [("miRNA80", "mRNA80"), ("mRNA80", "miRNA80")]:
        selected = selections[scenario]
        for comparison, reference in [("other_scenario", selections[other]),
                                      ("methyl_only", selections["methyl_only"])]:
            rows.append({
                "scenario": scenario, "selected": selected, "comparison": comparison,
                "reference": reference,
                "advantage": scores.loc[reference, scenario] - scores.loc[selected, scenario],
            })
    return pd.DataFrame(rows)


def save_report(differences, output):
    long = differences.melt(
        id_vars=["scenario", "comparison", "seed"], value_vars=["predicted", "observed"],
        var_name="estimate", value_name="brier_gain",
    )
    table = long.pivot(index=["scenario", "comparison", "estimate"], columns="seed", values="brier_gain")
    summary = table.add_prefix("seed_")
    summary["mean"] = table.mean(axis=1)
    summary["sd"] = table.std(axis=1)
    summary.to_csv(output / "paired_differences.csv")


def plot_scenario_gains(differences, output):
    control = differences.loc[differences["comparison"] == "methyl_only"]
    figure = Figure(figsize=(10, 4.6), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, (scenario, weights) in zip(axes, SCENARIOS.items()):
        rows = control.loc[control["scenario"] == scenario].sort_values("seed")
        x = np.arange(len(rows))
        for column, offset, color, label in [
            ("predicted", -0.20, "#91b6d2", "Predicted on validation (synthetic pairs)"),
            ("observed", 0.20, "#17625c", "Observed on test (real pairs)"),
        ]:
            bars = ax.bar(x + offset, rows[column], width=0.37, color=color, label=label)
            ax.bar_label(bars, fmt="%.4f", fontsize=9, padding=3)
        ax.set_title(f"{weights[0]:.0%} miRNA + {weights[1]:.0%} mRNA")
        ax.set_xticks(x, rows["seed"])
        ax.set_xlabel("Training seed")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6e9")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(x=0.16, y=0.18)
    axes[0].set_ylabel("Weighted Brier gain (control − scenario choice)")
    figure.suptitle("Predicted and observed Brier gain by scenario")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(output / "fixed_split_brier_gain.png", dpi=160)
