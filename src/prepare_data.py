import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_SEED = 0
SPLIT_DIR = DATA_DIR / "preprocessed"
RESULTS_DIR = DATA_DIR.parent / "results"
PREPROCESSING_PATH = RESULTS_DIR / "encoders_b" / f"seed_{DATA_SEED}" / "dim_8" / "preprocessing.joblib"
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


def split_and_save(tables, labels, output, seed=DATA_SEED):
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


def pca_pipeline(n_components, seed):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        PCA(n_components=n_components, random_state=seed),
    )


def prepare_encoder_data(folder, seed, pipelines=None):
    """Prepare train/valid cohorts. Supply fitted pipelines to reuse part b's transforms."""
    assignments = pd.read_csv(folder / f"cohort_assignments_seed_{seed}.csv")
    data = {"train": {}, "valid": {}}
    cnv = {"train": [], "valid": []}
    fit_pipelines = pipelines is None
    if fit_pipelines:
        pipelines = {}

    for cohort, assay in COHORTS:
        features = {}
        for split, split_label in [("train", "train"), ("valid", "validation")]:
            cohort_dir = folder / split / cohort
            features[split] = pd.read_csv(cohort_dir / f"{assay}.csv", index_col=0)
            copy_numbers = pd.read_csv(cohort_dir / "cnv.csv", index_col=0)
            labels = pd.read_csv(cohort_dir / "label.csv", index_col=0)["Label"]

            # Assay and CNV rows carry patient IDs. Label rows carry the original positions.
            expected = assignments.loc[
                (assignments["split"] == split_label) & (assignments["assay"] == cohort),
                "patient_idx",
            ]
            if (not labels.index.equals(pd.Index(expected))
                    or not features[split].index.equals(copy_numbers.index)
                    or len(labels) != len(copy_numbers)):
                raise ValueError(f"Patient order mismatch in {cohort_dir}")
            cnv[split].append(copy_numbers)
            data[split][assay] = {
                "ids": copy_numbers.index,
                "patient_idx": labels.index.to_numpy(),
                "subtype": labels.to_numpy(),
            }

        if fit_pipelines:
            n_components = min(50, *features["train"].shape)
            pipelines[assay] = pca_pipeline(n_components, seed).fit(features["train"])
        for split in data:
            data[split][assay]["features"] = pipelines[assay].transform(features[split]).astype("float32")

    train_cnv = pd.concat(cnv["train"], verify_integrity=True)
    if fit_pipelines:
        cnv_pipeline = pca_pipeline(10, seed)
        cnv_pipeline.steps.append(("kmeans", KMeans(n_clusters=2, n_init=10, random_state=seed)))
        pipelines["cnv"] = cnv_pipeline.fit(train_cnv)
    for split in data:
        matrix = train_cnv if split == "train" else pd.concat(cnv[split], verify_integrity=True)
        groups = pd.Series(pipelines["cnv"].predict(matrix), index=matrix.index)
        for cohort_data in data[split].values():
            cohort_data["cnv_group"] = groups.loc[cohort_data["ids"]].to_numpy(dtype="int64")
    return data, pipelines


def parse_seed(help_text="Training seed for network initialisation and batch order"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help=help_text)
    return parser.parse_args().seed


if __name__ == "__main__":
    argparse.ArgumentParser(description="Prepare the fixed patient split (seed 0)").parse_args()
    tables, labels = load_data(DATA_DIR / "original")
    split_and_save(tables, labels, SPLIT_DIR)
