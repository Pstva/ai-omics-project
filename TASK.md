Different patients may have different molecular measurements available. For example, one group may have DNA methylation and CNV, while another has miRNA and CNV.

We want to predict tumour subtype using either:

- methylation + miRNA;
- methylation + mRNA.

During training, these assay pairs will be hidden. CNV, which measures DNA copy-number changes, will be the shared measurement across patient groups.

A small neural network will turn each assay into eight numbers. These numbers form a compact representation of the patient. The network that produces them is called an encoder.

> The question is: does the best way to train a methylation encoder depend on whether its future partner is miRNA or mRNA?

## Data and software

Use GS-BRCA from MLOmics (<https://huggingface.co/datasets/AIBIC/MLOmics>). Download these files from `Main_Dataset/Classification_datasets/GS-BRCA/Original/`:

- `BRCA_Methy.csv`
- `BRCA_mRNA.csv`
- `BRCA_miRNA.csv`
- `BRCA_CNV.csv`
- `BRCA_label_num.csv`

Use Original. The Top release contains ANOVA-selected features. Original is also a preprocessed release, so describe the authors’ preprocessing using the dataset documentation.

Use Python, NumPy, pandas, scikit-learn, PyTorch and Matplotlib. Use the small networks specified below. Large pretrained models and a full implementation of ViewSet-PC are not required.

## a) Prepare the data and separate the patients

1. Check patient identifiers, missing values, class counts and label alignment.
2. Transpose the assay tables so that rows represent patients and columns represent features.
3. The label file has a Label column but no patient identifiers. Verify that all assay files use the same patient order. Attach labels to this order before sorting or filtering patients.
4. Create stratified 60/20/20% train/validation/test splits.
5. Within train and separately within validation, assign every patient to exactly one of three approximately equal cohorts:

| Cohort | Information you may use |
| --- | --- |
| 1 | Methylation, CNV and subtype |
| 2 | miRNA, CNV and subtype |
| 3 | mRNA, CNV and subtype |

Hide all other assays before preprocessing. No real methylation–miRNA or methylation–mRNA pairs may be available in train or validation.

Keep complete test records for final evaluation.

Fit median imputation, standardisation and PCA using permitted training observations only. Each assay uses its available training cohort; CNV is available across all three cohorts. Apply the fitted transformations to validation and test.

Reduce methylation, miRNA and mRNA to 50 PCA components, or fewer if the training sample count requires it.

**Show:** sample and class counts, label-alignment checks and saved patient assignments.

## b) Train three methylation encoders

Use the same architecture for all three variants:

```text
PCA features → Linear(d, 64) → ReLU → Linear(64, 8) → Tanh
```

Here, d is the number of retained PCA components.

Create an auxiliary CNV target:

```text
CNV → standardisation → PCA(10) → KMeans(n_clusters=2)
```

Fit this pipeline on available training CNV measurements only. Assign validation patients using the fitted pipeline. These groups are computational clusters, not established biological subtypes.

Add linear prediction heads and compare:

| Variant | Training targets | Loss |
| --- | --- | --- |
| A | Subtype only | CE(subtype) |
| B | Subtype and CNV group, using separate heads | CE(subtype) + 0.5 × CE(CNV) |
| C | Subtype and the combined “subtype × CNV group” category, using separate heads | CE(subtype) + 0.5 × CE(joint) |

CE means cross-entropy. Five subtypes and two CNV groups give 10 joint categories.

Each encoder receives only its own assay as input. Subtype and CNV group are training targets.

Use the same settings throughout:

- Adam with learning rate 0.001;
- batch size 32;
- at most 200 epochs;
- early stopping after 20 epochs without improvement in the corresponding validation loss.

Train separate miRNA and mRNA encoders using the same architecture and objective B. Freeze them and reuse the same partner encoders when comparing methylation variants A–C.

**Show:** the three methylation variants, two partner encoders, training settings and training results.

## c) Train fusion classifiers using synthetic pairs

Real training pairs are unavailable. Create pairs using different patients:

- Methylation from patient i + miRNA from patient j
- Methylation from patient i + mRNA from patient k

Match patients by subtype and CNV group. If no partner exists in that group, match by subtype alone and report how often this happens.

Build training pairs from train and validation pairs from validation. Fix the number of pairs and sampled patient indices. Reuse the same pairs across A–C.

For each methylation variant, train one classifier per partner: six classifiers in total.

```text
Two frozen eight-number representations
→ concatenate into 16 numbers
→ Linear(16, 32)
→ ReLU
→ Linear(32, number of subtypes)
```

Keep all encoders frozen. Train only the fusion classifier, using the settings from b) and subtype cross-entropy.

**Show:** the six classifiers, pair counts, unique patient counts and the frequency of subtype-only matching. Generated pairs do not count as additional independent patients.

## d) Select a representation for each scenario and test the selection

Consider:

| Scenario | Methylation + miRNA | Methylation + mRNA |
| --- | --- | --- |
| 1 | 80% of requests | 20% of requests |
| 2 | 20% of requests | 80% of requests |

For each variant, calculate Brier scores on synthetic validation pairs and combine them:

- Scenario 1: 0.8 × Brier_miRNA + 0.2 × Brier_mRNA
- Scenario 2: 0.2 × Brier_miRNA + 0.8 × Brier_mRNA

Select the variant with the lowest weighted score for each scenario.

Also select a variant using methylation-only subtype prediction on validation. This is the control for testing whether considering the future partner helps representation selection.

Before inspecting test results, save the selected variants and predicted performance differences. Freeze all models and settings.

Evaluate every variant on real assay pairs from the same held-out patient. Model inputs must contain only methylation and the relevant partner assay. Do not use CNV. Use subtype labels only to calculate evaluation metrics.

Report:

- Brier score and macro-F1 separately for each partner;
- weighted Brier score for both scenarios;
- a 2×2 table: rows are the two scenario-selected representations, columns are the two evaluation scenarios;
- predicted validation differences versus observed test differences.

Define multiclass Brier score as:

$$
\mathrm{Brier}=\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}(p_{ic}-y_{ic})^2.
$$

Sum squared errors across classes, then average across patients. Lower is better.

Repeat the protocol with seeds 0, 1 and 2. Calculate paired differences within each seed and report their variability across seeds.

If both scenarios select the same representation, report that result.

## e) Check whether CNV adds information beyond subtype

Repeat the eight-dimensional comparison after shuffling CNV-group assignments:

- within each subtype;
- within each cohort;
- separately in train and validation.

This preserves CNV-group counts within subtypes while disrupting their correspondence to individual patients.

Rebuild affected training targets and synthetic pairs, and retrain the affected models. Keep the same splits, settings and seeds.

**Show:** true-CNV versus shuffled-CNV results. Discuss whether the evidence supports useful patient-level CNV correspondence or whether subtype matching could explain the benefit. Consider variability when drawing conclusions.

## f) Check whether representation size changes the conclusions

Repeat the true-CNV experiment with 4 and 16 numbers, alongside the main eight-number setting.

Change every assay encoder consistently. The fusion classifier will then receive 8, 16 or 32 numbers, respectively. Keep all other settings fixed.

**Show:** performance curves for sizes 4, 8 and 16. Explain whether conclusions about training objectives and partner-aware selection remain consistent.

The shuffled-CNV experiment is required only at size 8. This gives four experimental conditions for each of three seeds.

## Deliverables:

a repository with environment specifications, download and run commands, patient splits, parameters and seeds; result tables; the scenario comparison matrix; predicted-versus-observed difference plots; representation-size curves; and a 3–5-page report.

Discuss synthetic-pair assumptions, small cohort sizes, upstream dataset preprocessing and the expression-based origin of PAM50 labels when interpreting results involving mRNA. Success means a reproducible test of the hypothesis with explained outcomes. Improved performance or a change in the selected representation is not required."


__________
Submit a repository with environment specifications, download/run commands, patient splits, parameters and seeds. 
Include result tables, the 2×2 scenario matrix, predicted-versus-observed difference plots, representation-size curves and a 3–5-page report.

Discuss synthetic-pair assumptions, small cohorts, upstream preprocessing and the gene-expression origin of PAM50 labels when interpreting mRNA results. (Parker et al., 2009, https://pmc.ncbi.nlm.nih.gov/articles/PMC2667820/).

The cumulative grading limits are:
- a–c: up to 65%;
- a–d: up to 70%;
- a–e: up to 75%;
- a–f, including final analysis: up to 100%.

Full credit requires a reproducible investigation with explained results. Improved performance or a change in the selected representation is not required.
