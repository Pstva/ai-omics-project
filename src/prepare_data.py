import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ASSAYS = {
    "cnv": "BRCA_CNV.csv",
    "methyl": "BRCA_Methy.csv",
    "mirna": "BRCA_miRNA.csv",
    "mrna": "BRCA_mRNA.csv",
}
COHORTS = [("Methylation", "methyl"), ("miRNA", "mirna"), ("mRNA", "mrna")]


def load_data(folder):
    tables = {}
    patient_ids = None
    for assay, filename in ASSAYS.items():
        path = folder / filename
        # Check the raw header because pandas renames duplicate columns.
        with path.open(newline="") as file:
            ids = pd.Index(next(csv.reader(file))[1:])
        if ids.empty or not ids.is_unique or any(not name.strip() for name in ids):
            raise ValueError(f"{filename}: missing or duplicate patient IDs")
        if patient_ids is None:
            patient_ids = ids
        elif not ids.equals(patient_ids):
            raise ValueError(f"{filename}: patient IDs or their order differ from CNV")

        table = pd.read_csv(path, index_col=0).T
        tables[assay] = table
        print(f"{assay}: {len(table)} patients, {table.shape[1]} features, "
              f"{table.isna().sum().sum()} missing values")
        print(pd.DataFrame({"feature mean": table.mean(), "feature std": table.std()}).describe())

    labels = pd.read_csv(folder / "BRCA_label_num.csv")["Label"]
    if len(labels) != len(patient_ids) or labels.isna().any():
        raise ValueError("Expected one non-missing subtype label per patient")
    labels.index = patient_ids
    print(f"All four assays have the same patient order. Aligned {len(labels)} labels by position.")
    print(labels.value_counts().sort_index())
    return tables, labels


def save_tables(folder, tables, indices):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.iloc[indices].to_csv(folder / f"{name}.csv")


def split_and_save(tables, labels, output, seed=0):
    indices = np.arange(len(labels))
    n_eval = round(0.2 * len(indices))
    train, remaining = train_test_split(
        indices, test_size=2 * n_eval, stratify=labels, random_state=seed
    )
    valid, test = train_test_split(
        remaining, test_size=n_eval, stratify=labels.iloc[remaining], random_state=seed
    )
    print("Patients per subtype:")
    print(pd.DataFrame({
        split: labels.iloc[idx].value_counts()
        for split, idx in [("train", train), ("validation", valid), ("test", test)]
    }).sort_index())
    print(f"Total patients: train={len(train)}, validation={len(valid)}, test={len(test)}")

    # Keep the original zero-based patient index in label.csv, as in the notebook.
    all_tables = {**tables, "label": labels.reset_index(drop=True)}
    save_tables(output / "test", all_tables, test)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    assignments = []
    for split, folder, idx in [("train", "train", train), ("validation", "valid", valid)]:
        save_tables(output / folder / "full", all_tables, idx)
        folds = splitter.split(idx, labels.iloc[idx])
        for cohort, (_, positions) in enumerate(folds, start=1):
            name, assay = COHORTS[cohort - 1]
            patients = idx[positions]
            cohort_tables = {key: all_tables[key] for key in (assay, "cnv", "label")}
            save_tables(output / folder / name, cohort_tables, patients)
            assignments.append(pd.DataFrame({
                "patient_idx": patients, "split": split, "cohort": cohort, "assay": name,
            }))

    cohorts = pd.concat(assignments, ignore_index=True)
    cohorts.to_csv(output / f"cohort_assignments_seed_{seed}.csv", index=False)
    print(pd.crosstab(cohorts["split"], cohorts["assay"]))


if __name__ == "__main__":
    tables, labels = load_data(DATA_DIR / "original")
    split_and_save(tables, labels, DATA_DIR / "preprocessed")
