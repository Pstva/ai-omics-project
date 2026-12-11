# Learning Compact Omics Representations for Unseen Assay Combinations

Final project for the course "AI in Omics" (Skoltech, 2026)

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
git clone https://huggingface.co/datasets/AIBIC/MLOmics
mv MLOmics/Main_Dataset .
bash download_data.sh

rm -rf MLOmics
rm -rf Main_Dataset
```


the datasets will be downloaded to the [data](data/) folder.

## Data Preprocessing

```bash
python src/prepare_data.py
```

The script checks patient order across all four assays, prints missing-value and class counts. 
It writes the stratified 60/20/20 split to `data/preprocessed/` and records cohort membership in `cohort_assignments_seed_0.csv`. 

For training and validation, use the `Methylation/`, `miRNA/` and `mRNA/` cohort directories. 
