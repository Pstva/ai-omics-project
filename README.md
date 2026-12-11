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
the datasets are downloaded to the [data](data/) folder.

## Data Preprocessing

```bash
python src/prepare_data.py
```

The script checks patient order across all four assays and reports missing-value and class counts. 
It writes the stratified 60/20/20 split to `data/preprocessed/` and records cohort membership in `cohort_assignments_seed_0.csv`. 

For training and validation, use the `Methylation/`, `miRNA/` and `mRNA/` cohort directories. 

## Train the encoders (part b)

```bash
python src/run_experiments_b.py
```

For methylation, miRNA and mRNA, the script fits median imputation, scaling and PCA ( 50 components) on each assay's training cohort.
It applies the fitted pipelines to validation.

To define CNV groups, the script pools CNV measurements from all 403 training patients across the three cohorts. It applies median imputation, standardisation and PCA (10 components), then fits K-means with two clusters. The fitted pipeline assigns each validation patient to a CNV group.

The script thenn trains 5 encoders:

| Encoder | Training targets | Loss | Best epoch | Epochs run | Best validation loss |
|---|---|---|---:|---:|---:|
| Methylation A | Subtype | CE(subtype) | 87 | 107 | 0.8784 |
| Methylation B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 87 | 107 | 0.9016 |
| Methylation C | Subtype and joint subtype–CNV class | CE(subtype) + 0.5 × CE(joint) | 165 | 185 | 1.2427 |
| miRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 112 | 132 | 0.7329 |
| mRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 181 | 200 | 0.7182 |

(CE denotes cross-entropy loss.)

Encoder architecture: PCA features → Linear(d, 64) → ReLU → Linear(64, 8) → Tanh.

All five encoders were trained with seed 0 using Adam (learning rate 0.001), a batch size of 32 and a maximum of 200 epochs. We used early stopping with a patience of 20 epochs and retained the checkpoint with the lowest validation loss. 

Training artefacts (loss curves) are saved to the folder [results/encoders_b/](results/encoders_b/).

