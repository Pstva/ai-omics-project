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

## Train the encoders (part b)

```bash
python src/run_experiments_b.py
```

For methylation, miRNA and mRNA, the script fits median imputation, scaling and PCA ( 50 components) on each assay's training cohort.
It applies the fitted pipelines to validation.

To define CNV groups, the script pools CNV measurements from all 403 training patients across the three cohorts. It applies median imputation, standardisation and PCA (10 components), then fits K-means with two clusters. The fitted pipeline assigns each validation patient to a CNV group.

The script then trains 5 encoders:

| Encoder | Training targets | Loss | Best epoch | Epochs run | Best validation loss |
|---|---|---|---:|---:|---:|
| Methylation A | Subtype | CE(subtype) | 87 | 107 | 0.8784 |
| Methylation B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 87 | 107 | 0.9016 |
| Methylation C | Subtype and joint subtype–CNV class | CE(subtype) + 0.5 × CE(joint) | 165 | 185 | 1.2427 |
| miRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 112 | 132 | 0.7329 |
| mRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 181 | 200 | 0.7182 |

[results/encoders_b/seed_0/dim_8/summary.csv](results/encoders_b/seed_0/dim_8/summary.csv)

(CE denotes cross-entropy loss.)

Encoder architecture: PCA features → Linear(d, 64) → ReLU → Linear(64, 8) → Tanh.

All five encoders were trained with seed 0 using Adam (learning rate 0.001), a batch size of 32 and a maximum of 200 epochs. We used early stopping with a patience of 20 epochs and retained the checkpoint with the lowest validation loss. 

Training artefacts (loss curves) are saved to the folder [results/encoders_b/](results/encoders_b/).


## Create synthetic pairs and train fusion classifiers (part c)

```bash
python src/run_experiments_c.py
```

For each patient in the methylation cohort, the script samples one miRNA partner and one mRNA partner from different patients in the same split. It first matches by subtype and CNV group. If no partner matches both, it samples a partner with the same subtype. Training and validation pairs are sampled separately.

Methylation variants A, B and C use the same pairs and the same frozen partner encoders. Partners can appear in more than one pair. 

| Split | Partner assay | Pairs | Unique methylation patients | Unique partners | Subtype-only matches |
|---|---|---:|---:|---:|---:|
| Train | miRNA | 135 | 135 | 90 | 0 (0%) |
| Train | mRNA | 135 | 135 | 85 | 1 (0.74%) |
| Validation | miRNA | 45 | 45 | 28 | 0 (0%) |
| Validation | mRNA | 45 | 45 | 29 | 1 (2.22%) |

[results/fusion_c/seed_0/dim_8/pair_stats.csv](results/fusion_c/seed_0/dim_8/pair_stats.csv)

Then the script trains six fusion classifiers.

Classifier architecture: `Linear(16, 32) → ReLU → Linear(32, 5)`
+ input: concat(MethylationEncoder(patient_i), SecondEncoder(patient_j)) (16-dim)
+ output: subtype
+ encoders are frozen

Training uses subtype cross-entropy, Adam (learning rate 0.001), a batch size of 32 and up to 200 epochs. Early stopping uses a patience of 20 epochs and retains the checkpoint with the lowest loss on synthetic validation pairs.

| Methylation variant | Partner assay | Training Target | Loss | Best epoch | Epochs run | Best validation loss |
|---|---|---:|---:|---:|---:|---:|
| A | miRNA | Subtype | CE(subtype) | 53 | 73 | 0.6969 |
| A | mRNA | Subtype | CE(subtype) | 91 | 111 | 0.5753 |
| B | miRNA | Subtype | CE(subtype) | 66 | 86 | 0.6490 |
| B | mRNA | Subtype | CE(subtype) | 91 | 111 | 0.5231 |
| C | miRNA | Subtype | CE(subtype) | 56 | 76 | 0.6658 |
| C | mRNA | Subtype | CE(subtype) | 91 | 111 | 0.4457 |

[results/fusion_c/seed_0/dim_8/summary.csv](results/fusion_c/seed_0/dim_8/summary.csv)

Training artefacts are saved to the folder [results/fusion_c/](results/fusion_c/).
The run also saves the [sampled patient pairs](results/fusion_c/seed_0/dim_8/pairs.csv), [matching statistics](results/fusion_c/seed_0/dim_8/pair_stats.csv) and [training summary](results/fusion_c/seed_0/dim_8/summary.csv).

## Select and evaluate methylation representations (part d)

Now, we have 3 different encoders for Methylation, 2 partner encoders - miRNA and mRNA encoders.
And we have 6 classifiers trained on synthetic pairs.

Our goal is to choose the methylation encoder for using in classifications on the validation set. And then to validate our choice on the test set.

Our main metric is Brier score, also we use F1-score.
We select a methylation encoder for each scenario using validation scores, then evaluate the selected encoder on held-out test patients.


```bash
(
    set -e
    for seed in 1 2; do
        python src/run_experiments_b.py --seed "$seed"
        python src/run_experiments_c.py --seed "$seed"
    done
)

python src/run_experiments_d.py --phase select
python src/run_experiments_d.py --phase test
```


### Methylation encoder selection on validation (seed=0)

For each methylation encoder, we measured the Brier score on synthetic validation pairs with each partner.
We then combined the two partner scores using the scenario weights. 
The lowest weighted Brier score in each scenario column determines which encoder is selected.

| Methylation encoder | Brier with miRNA | Brier with mRNA | 80% miRNA + 20% mRNA | 20% miRNA + 80% mRNA | Methylation-only Brier (control) |
|---|---:|---:|---:|---:|---:|
| A | **0.3153** | 0.2717 | 0.3066 | 0.2804 | 0.4182 |
| B | 0.3213 | 0.2582 | 0.3087 | 0.2708 | **0.3981** |
| C | 0.3254 | **0.2237** | **0.3051** | **0.2441** | 0.4035 |

[results/selection_d/validation_brier.csv](results/selection_d/validation_brier.csv)

Both scenarios selected C. The methylation-only control used each encoder’s own subtype prediction head and selected B.

### Classifier performance on the test set (training seed 0)

Now we will look at the performance of all encoders and classifiers on the test set with real patient pairs.
We selected Methylation encoder C on validation set.
The same encoder shows the best classification results with both partner encoders.

| Methylation encoder | Partner encoder | Brier ↓ | Macro-F1 ↑ |
|---|---|---:|---:|
| A | miRNA | 0.3722 | 0.5571 |
| A | mRNA | 0.2934 | 0.7124 |
| B | miRNA | 0.3763 | 0.5263 |
| B | mRNA | 0.2761 | 0.7178 |
| C | miRNA | **0.3471** | **0.6103** |
| C | mRNA | **0.2690** | **0.7521** |

[results/selection_d/test_by_partner.csv](results/selection_d/test_by_partner.csv)


### Weighted test Brier score for each methylation encoder (training seed 0)

| Methylation Encoder | 80% miRNA + 20% mRNA | 20% miRNA + 80% mRNA |
|---|---:|---:|
| A | 0.3565 | 0.3092 |
| B | 0.3563 | 0.2961 |
| C | 0.3315 | 0.2846 |

[results/selection_d/test_weighted_brier.csv](results/selection_d/test_weighted_brier.csv)


### Scenario matrix on the test set (training seed 0)

| Encoder selected on validation | Test: 80% miRNA + 20% mRNA | Test: 20% miRNA + 80% mRNA |
|---|---:|---:|
| 80% miRNA + 20% mRNA → C | 0.3315 | 0.2846 |
| 20% miRNA + 80% mRNA → C | 0.3315 | 0.2846 |

[results/selection_d/scenario_matrix.csv](results/selection_d/scenario_matrix.csv)


As Both scenarios selected C, the rows values are identical.


### Paired differences across seeds 0, 1 and 2

Now we will look at how random seed can influence our choice.
We use the same data split for each run (cohort assignments, fitted preprocessing, CNV groups and sampled synthetic pairs were fixed).

So, we only vary seeds for model initialisation and training batch order in parts b and c.

| Training seed | 80% miRNA + 20% mRNA | 20% miRNA + 80% mRNA | Methylation-only control |
|---:|:---:|:---:|:---:|
| 0 | C | C | B |
| 1 | A | A | B |
| 2 | C | C | C |

[results/selection_d/selections.csv](results/selection_d/selections.csv)


Results appear to be quite sensitive to the training seed. Each seed shows its own combination of the selected encoder for our miRNA-mRNA scenarios and Methylation-only control.

Within each seed, we **compared the scenario-selected encoder with the methylation-only selection** on the same patients on the test set.

Paired difference = Brier(methylation-only selection) − Brier(the scenario selection).

| Training seed | Scenario-selected encoder | Methylation-only choice | Paired difference for miRNA | Paired difference for mRNA |
| ---: | :---: | :---: | ---: | ---: |
| 0 | C | B | +0.0292 | +0.0070 |
| 1 | A | B | +0.0127 | +0.0182 |
| 2 | C | C | 0.0000 | 0.0000 |
| **Mean ± SD** |  |  | +0.0140 ± 0.0147 | +0.0084 ± 0.0092 |

[results/selection_d/selections.csv](results/selection_d/selections.csv) · [results/selection_d/test_by_partner.csv](results/selection_d/test_by_partner.csv)

So, scenario-selected encoders show the lowest Brier score on test set if compared to methylation-only choice for seeds 0 and 1. Both methods selected C for seed 2. However, the results vary a lot between seeds.

And the last question in this part - what Brier gain did we expect from selecting encoder by scenario and what did we observe on test set?

![Predicted and observed weighted Brier gains by scenario across training seeds](results/selection_d/fixed_split_brier_gain.png)

[results/selection_d/paired_differences.csv](results/selection_d/paired_differences.csv)

For `80% miRNA + 20% mRNA scenario`, the predicted gain on validation was much smaller than observed (for seeds 0 and 1). But for the `20% miRNA + 80% mRNA scenario`, we see the opposite results - predicted gain is bigger, than observed. Nevertheless, all predicted and observed gains have the same signs. No gain is predicted or observed in seed 2, as the same encoder was selected by scenario and by methylation only.

### Conclusion

In every run, both scenarios chose the same encoder - C, A and C for seeds 0, 1 and 2, respectively. Changing the scenario weights from 80% miRNA to 80% mRNA had no effect on encoder selection in these runs.

Main variablility in the results came from the changing training seed. We have observed changes in the encoder selection both in the methylation-only and scenario-based settings. The methylation-only control selected B, B, and C for seeds 0, 1, and 2, respectively. It therefore agreed with scenario-based selection only for seed 2.

## Does CNV add information beyond subtype? (part e)


```bash
python src/run_experiments_e.py
```

In our previous experiments, CNV data was used as a "bridge" between patient cohorts.
We cannot use this data in test set, as our test classifiers only use methylation and miRNA/mRNA measurements.
But all our "train patients" have CNV measurements. However, we did not use the CNV measurements directly, but used only the groups labels obtained after clustering CNV dataset. We clustered the CNV measurements and used the resulting group labels as auxiliary targets for encoders B and C and to match synthetic pairs in training and validation. 

Now we want to check whether the CNV data actually add information beyond subtypes.
For checking it, we add shuffled controls. 

So, we shuffled the CNV-group labels once within each subtype and cohort, separately in train and validation. 
Then we rerun the pipeline with different seeds, reusing this permutation on all seeds.


### Test Brier score with true and shuffled CNV groups

Each row compares the encoders selected on validation for the same scenario.

| Scenario | Training seed | True CNV encoder | True CNV weighted Brier | Shuffled CNV encoder | Shuffled CNV weighted Brier | Shuffled − true |
|---|---:|:---:|---:|:---:|---:|---:|
| 80% miRNA + 20% mRNA | 0 | C | 0.3315 | A | 0.3559 | +0.0245 |
| 80% miRNA + 20% mRNA | 1 | A | 0.3287 | C | 0.3249 | −0.0038 |
| 80% miRNA + 20% mRNA | 2 | C | 0.3497 | C | 0.3430 | −0.0067 |
| 20% miRNA + 80% mRNA | 0 | C | 0.2846 | B | 0.3053 | +0.0207 |
| 20% miRNA + 80% mRNA | 1 | A | 0.3006 | A | 0.3208 | +0.0202 |
| 20% miRNA + 80% mRNA | 2 | C | 0.3385 | C | 0.3356 | −0.0029 |

[results/cnv_e/comparison.csv](results/cnv_e/comparison.csv)


### Conclusion

The original CNV groups gave a lower weighted test Brier score in one of three runs under the 80% miRNA scenario and in two of three runs under the 80% mRNA scenario. The direction of the difference changed across training seeds in both scenarios. These results provide limited evidence that preserving patient-specific CNV groups improves classification beyond subtype matching. Subtype matching may explain part of the observed performance, although we tested only one shuffle.

## Does representation size change the conclusions? (part f)

```bash
python src/run_experiments_f.py
```

Previously, we trained encoders with output dimensionality 8, now we will use other variants.

We try 4 and 16 features per assay. The fusion classifiers takes 2 encoders' outputs concatenated as input, so the classifier architecture also will change:
from `Linear(16, 32) → ReLU → Linear(32, 5)` to `Linear(8, 32) → ReLU → Linear(32, 5)` and `Linear(32, 32) → ReLU → Linear(32, 5)`.

All other settings are fixed.

### How did the training objectives compare?

![Mean test Brier across training seeds for objectives A, B and C at sizes 4, 8 and 16, shown separately for miRNA and mRNA](results/size_f/performance_by_size.png)

Each point is the mean test Brier across training seeds 0, 1 and 2 on the same test patients. For both partners, B had the lowest mean at sizes 4 and 16, and C had the lowest mean at size 8.

[Partner scores for size 4](results/size_f/dim_4/test_by_partner.csv) · [Size 8](results/selection_d/test_by_partner.csv) · [Size 16](results/size_f/dim_16/test_by_partner.csv)

### Did the partner affect encoder selection?

Previously, for representation size 8, we concluded that both scenarios choose the same encoder and changing the scenario weights from 80% miRNA to 80% mRNA had no effect on encoder selection. 

Scenario-based selected encoders showed lower or equal test Brier score if compare to Methylation-only selection.

We also noted that changing training seed gave most variabilility and influences the encoder selection both in the methylation-only and scenario-based settings.

Now we will look at whether these conclusions remain for other representation sizes.

| Size per assay | Scenario | Scenario-based Validation choices (seeds 0, 1, 2) | Methylation-only choices (seeds 0, 1, 2) | Test Brier gain (seed 0) | Test Brier gain (seed 1) | Test Brier gain (seed 2) |
|---:|---|:---:|:---:|---:|---:|---:|
| 4 | 80% miRNA + 20% mRNA | A, A, B | A, A, C | 0.0000 | 0.0000 | +0.0002 |
| 4 | 20% miRNA + 80% mRNA | A, A, B | A, A, C | 0.0000 | 0.0000 | +0.0032 |
| 8 | 80% miRNA + 20% mRNA | C, A, C | B, B, C | +0.0248 | +0.0138 | 0.0000 |
| 8 | 20% miRNA + 80% mRNA | C, A, C | B, B, C | +0.0115 | +0.0171 | 0.0000 |
| 16 | 80% miRNA + 20% mRNA | C, A, A | C, B, C | 0.0000 | +0.0131 | −0.0110 |
| 16 | 20% miRNA + 80% mRNA | C, A, C | C, B, C | 0.0000 | +0.0158 | 0.0000 |

[results/size_f/comparison.csv](results/size_f/comparison.csv)

(Gain is the weighted test Brier of the methylation-only choice minus that of the scenario choice. )

**Conclusions**:

1. With true CNV groups, changing the scenario weights changed the selected encoder in only one of nine size–seed combinations. At size 16 and seed 2, the miRNA-heavy scenario selected A and the mRNA-heavy scenario selected C. In all other settings, changing the scenario did not change the choice of the encoder.
2. Compared with methylation-only selection, scenario-based selection gave a lower weighted test Brier in 8 of the 18 size–scenario–seed combinations, the same score in 9, and a higher score in 1. 
3. Again, we see that validation choices differ between seeds both for scenario-based and methylation-only selection.
There is no setting, where one choice were made in all 3 seeds.
