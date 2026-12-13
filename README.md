# Learning Compact Omics Representations for Unseen Assay Combinations

Final project for the course "AI in Omics" (Skoltech, 2026).

The goal of the project: Using the GS-BRCA dataset, we tested whether the best training objective for a DNA methylation encoder depends on whether it is paired with miRNA or mRNA for breast cancer subtype prediction.

## Environment setup

Run (with Python 3.11.16):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name ai_omics_fp --display-name "Python (ai_omics_fp)"
```

## Download the Data

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/AIBIC/MLOmics
mv MLOmics/Main_Dataset .
bash download_data.sh

rm -rf MLOmics
rm -rf Main_Dataset
```
the datasets are downloaded to the [data](data/) folder.

## Data Preprocessing

```bash
python src/prepare_data.py
```

The script checks patient order across all four assays and reports missing-value and class counts. 
It writes the stratified 60/20/20 split to `data/preprocessed/` and records cohort membership in `cohort_assignments_seed_0.csv`. 

For training and validation, use the `Methylation/`, `miRNA/` and `mRNA/` cohort directories. 

## Run all experiments

```bash
python src/run_experiments_b.py

(
    set -e
    for seed in 1 2; do
        python src/run_experiments_b.py --seed "$seed"
        python src/run_experiments_c.py --seed "$seed"
    done
)

python src/run_experiments_d.py --phase select
python src/run_experiments_d.py --phase test

python src/run_experiments_e.py
python src/run_experiments_f.py
```

## Results

Final report: [REPORT.md](REPORT.md)

Final presentation: [presentation/final_presentation/PRESENTATION.md](presentation/final_presentation/PRESENTATION.md)
