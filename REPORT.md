# Learning Compact Omics Representations for Unseen Assay Combinations

Using the GS-BRCA dataset, we tested whether the best training objective for a DNA methylation encoder depends on whether it is paired with miRNA or mRNA for breast cancer subtype prediction.

The following will describe the project steps and the results obtained.


## 1. Data Preprocessing

### MLOmics Dataset

We used the Original release of GS-BRCA from MLOmics ([Yang et al., 2025](https://doi.org/10.1038/s41597-025-05235-x)), which contains four molecular assays for 671 breast cancer patients. 
MLOmics brings together 8,314 samples across 32 cancer types from The Cancer Genome Atlas (TCGA). A common pipeline processes the assays, checks data quality and aligns measurements by patient and cancer type.

As for transcriptomics data preprocessing, the authors converted gene expression estimates to FPKM (Fragments Per Kilobase of transcript per Million mapped fragments) where applicable, filtered out non-human miRNAs and features with missing or frequently zero expression, and log-transformed the measurements. For CNV, they identified recurrent somatic copy-number changes and mapped the affected regions to genes. As for methylation data, they mapped measurements to genes, applied median centering, and, for genes with multiple promoters, selected the promoter with the lowest methylation in normal tissue ([Yang et al., 2025](https://doi.org/10.1038/s41597-025-05235-x)).

### Data Validation

All four assay tables contained the same 671 unique patient IDs in the same order, with no missing measurements. The subtype file contained one label per patient and no IDs. We attached the labels to the verified patient order before splitting the data and transposed each assay table so that rows represented patients.


### Data splitting
We stratified the 60/20/20 split by subtype using seed 0 and kept this split fixed across experiments. The table shows patient counts by subtype code.

| Split | 0 | 1 | 2 | 3 | 4 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Training | 212 | 25 | 79 | 19 | 68 | 403 |
| Validation | 70 | 8 | 27 | 6 | 23 | 134 |
| Test | 71 | 9 | 26 | 6 | 22 | 134 |
| **Total** | **353** | **42** | **132** | **31** | **113** | **671** |

Within training and validation, we stratified by subtype again and assigned each patient to one assay cohort. The methylation, miRNA and mRNA cohorts contained 135, 134 and 134 training patients and 45, 45 and 44 validation patients, respectively. Each cohort had access only to its assigned assay, copy number variation (CNV) and subtype label.
<!-- [Patient assignments](data/preprocessed/cohort_assignments_seed_0.csv) -->


### Data Processing

For methylation, miRNA and mRNA, we fitted median imputation, feature standardisation and principal component analysis (PCA) separately on each assay’s training cohort. We retained 50 components per assay and applied the fitted transformations to validation and test patients.

 For CNV, we used all 403 training patients to fit the imputer, standardisation, PCA with 10 components and k-means with two clusters. We assigned validation patients to the fitted clusters. These groups served as auxiliary training targets and as a criterion for matching patients across cohorts.


## 2. Training the encoders

Then, 5 encoders were trained.
Encoder architecture: PCA features → Linear(d, 64) → ReLU → Linear(64, 8) → Tanh.


| Encoder | Training targets | Loss | Best epoch | Epochs run | Best validation loss |
|---|---|---|---:|---:|---:|
| Methylation A | Subtype | CE(subtype) | 87 | 107 | 0.8784 |
| Methylation B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 87 | 107 | 0.9016 |
| Methylation C | Subtype and joint subtype–CNV class | CE(subtype) + 0.5 × CE(joint) | 165 | 185 | 1.2427 |
| miRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 112 | 132 | 0.7329 |
| mRNA B | Subtype and CNV group | CE(subtype) + 0.5 × CE(CNV) | 181 | 200 | 0.7182 |

<!-- [results/encoders_b/seed_0/dim_8/summary.csv](results/encoders_b/seed_0/dim_8/summary.csv) -->

CE denotes cross-entropy loss.


All five encoders were trained with seed 0 using Adam (learning rate 0.001), a batch size of 32 and a maximum of 200 epochs. We used early stopping with a patience of 20 epochs and retained the checkpoint with the lowest validation loss. 

<!-- Here are the loss curves for all 5 encoders:

| | | |
|---|---|---|
| **Methylation A**<br>![Methylation A training and validation loss](results/encoders_b/seed_0/dim_8/methyl_A/loss.png) | **Methylation B**<br>![Methylation B training and validation loss](results/encoders_b/seed_0/dim_8/methyl_B/loss.png) | **Methylation C**<br>![Methylation C training and validation loss](results/encoders_b/seed_0/dim_8/methyl_C/loss.png) |
| **miRNA B**<br>![miRNA B training and validation loss](results/encoders_b/seed_0/dim_8/mirna_B/loss.png) | **mRNA B**<br>![mRNA B training and validation loss](results/encoders_b/seed_0/dim_8/mrna_B/loss.png) |  | -->



## 3. Creating synthetic pairs and training fusion classifiers

For each patient in the methylation cohort, we sampled one miRNA partner and one mRNA partner from different patients in the same split. It first matches by subtype and CNV group. If no partner matches both, it samples a partner with the same subtype. Training and validation pairs are sampled separately.

Methylation variants A, B and C use the same pairs and the same frozen partner encoders. Partners can appear in more than one pair. 

| Split | Partner assay | Pairs | Unique methylation patients | Unique partners | Subtype-only matches |
|---|---|---:|---:|---:|---:|
| Train | miRNA | 135 | 135 | 90 | 0 (0%) |
| Train | mRNA | 135 | 135 | 85 | 1 (0.74%) |
| Validation | miRNA | 45 | 45 | 28 | 0 (0%) |
| Validation | mRNA | 45 | 45 | 29 | 1 (2.22%) |

<!-- [results/fusion_c/seed_0/dim_8/pair_stats.csv](results/fusion_c/seed_0/dim_8/pair_stats.csv) -->

Then we trained six fusion classifiers.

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

<!-- [results/fusion_c/seed_0/dim_8/summary.csv](results/fusion_c/seed_0/dim_8/summary.csv) -->


<!-- Here are the loss curves for all 6 classifiers:

| Partner | Methylation A | Methylation B | Methylation C |
|---|---|---|---|
| **miRNA** | ![A + miRNA](results/fusion_c/seed_0/dim_8/methyl_A_mirna/loss.png) | ![B + miRNA](results/fusion_c/seed_0/dim_8/methyl_B_mirna/loss.png) | ![C + miRNA](results/fusion_c/seed_0/dim_8/methyl_C_mirna/loss.png) |
| **mRNA** | ![A + mRNA](results/fusion_c/seed_0/dim_8/methyl_A_mrna/loss.png) | ![B + mRNA](results/fusion_c/seed_0/dim_8/methyl_B_mrna/loss.png) | ![C + mRNA](results/fusion_c/seed_0/dim_8/methyl_C_mrna/loss.png) | -->



### Limitations of synthetic pairs matching and data size

Synthetic pairing assumes that patients with the same subtype and CNV cluster can serve as partners for one another. Matching preserves these shared characteristics, but measurements from two different patients cannot capture how methylation and RNA expression vary together within an individual. 
The encoder with the lowest Brier score on synthetic validation pairs may therefore rank differently on real test pairs.

The small cohorts also limit the stability of model selection. Each set of 45 validation pairs included only 28 distinct miRNA partners or 29 distinct mRNA partners because some patients were sampled more than once. Subtype 3 had just two patients in the methylation validation cohort and six in the test set. With so few test patients, a single prediction can noticeably change the F1 score for this subtype, which receives the same weight as every other subtype in macro-F1.



## 4. Selecting and evaluating methylation representations

Now, we have 3 different encoders for Methylation, 2 partner encoders - miRNA and mRNA encoders.
And we have 6 classifiers trained on synthetic pairs.

Our goal is to choose the methylation encoder for using in classifications on the validation set. And then to validate our choice on the test set.
Our main metric is Brier score, also we use F1-score.

We select a methylation encoder for each scenario using validation scores, then evaluate the selected encoder on held-out test patients.

### Evaluation

We scored each classifier using the multiclass Brier score. For each patient, we compared the predicted probability of each subtype with its true value (1 for the correct subtype and 0 for the others).

$$
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{5}(p_{ic}-y_{ic})^2
\qquad \text{(lower is better).}
$$

Here, \(N\) is the number of patients, \(p_{ic}\) is the predicted probability of subtype \(c\) for patient \(i\), and \(y_{ic}\) is 1 if patient \(i\) has subtype \(c\) and 0 otherwise.

On synthetic validation pairs, we calculated separate Brier scores for methylation + miRNA and methylation + mRNA. 
We also considered different evaluation scenarios: 80% mRNA + 20% miRNA and 20% mRNA + 80% miRNA.
For each scenario, weighted Brier score was calculated as: weight_mRNA * Brier(methylation + mRNA) + weight_miRNA * Brier(methylation + miRNA)

On the test set, we reported Brier score and macro-F1 separately for each partner, along with the weighted Brier score for each scenario. Macro-F1 gives each of the five subtypes equal weight.



### Methylation encoder selection on validation (seed=0)

For each methylation encoder, we measured the Brier score on synthetic validation pairs with each partner.
We then combined the two partner scores using the scenario weights. 
The lowest weighted Brier score in each scenario column determines which encoder is selected.

| Methylation encoder | Brier with miRNA | Brier with mRNA | 80% miRNA + 20% mRNA | 20% miRNA + 80% mRNA | Methylation-only Brier (control) |
|---|---:|---:|---:|---:|---:|
| A | **0.3153** | 0.2717 | 0.3066 | 0.2804 | 0.4182 |
| B | 0.3213 | 0.2582 | 0.3087 | 0.2708 | **0.3981** |
| C | 0.3254 | **0.2237** | **0.3051** | **0.2441** | 0.4035 |

<!-- [results/selection_d/validation_brier.csv](results/selection_d/validation_brier.csv) -->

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

<!-- [results/selection_d/test_by_partner.csv](results/selection_d/test_by_partner.csv) -->

We also observe that, for all encoders, pairing them with mRNA results in better classification performance than pairing them with miRNA.

An important caveat concerns the definition of the tumor subtypes we predict. The subtypes used in this dataset are defined by [PAM50 (Prediction Analysis of Microarray 50)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2667820/?utm_source=chatgpt.com) (Parker et al., 2009). These subtype labels are derived from the expression profiles of 50 genes. For each subtype, a centroid was constructed in the 50-dimensional gene expression space. To determine the subtype of a new tumor, Spearman's correlation is computed between its normalized gene expression profile and each centroid. The subtype with the highest correlation is assigned to the tumor.

Therefore, mRNA-based models may have an inherent advantage in subtype classification compared to models relying on other omics modalities. However, the primary goal of our study is to investigate whether the optimal training method for a methylation encoder depends on which partner encoder it is paired with, rather than to compare the predictive performance of different omics modalities. We therefore acknowledge this limitation and take it into account when interpreting our results.


### Weighted test Brier score for each methylation encoder (training seed 0)

| Methylation Encoder | 80% miRNA + 20% mRNA | 20% miRNA + 80% mRNA |
|---|---:|---:|
| A | 0.3565 | 0.3092 |
| B | 0.3563 | 0.2961 |
| C | 0.3315 | 0.2846 |

<!-- [results/selection_d/test_weighted_brier.csv](results/selection_d/test_weighted_brier.csv) -->


### Scenario matrix on the test set (training seed 0)

| Encoder selected on validation | Test: 80% miRNA + 20% mRNA | Test: 20% miRNA + 80% mRNA |
|---|---:|---:|
| 80% miRNA + 20% mRNA → C | 0.3315 | 0.2846 |
| 20% miRNA + 80% mRNA → C | 0.3315 | 0.2846 |

<!-- [results/selection_d/scenario_matrix.csv](results/selection_d/scenario_matrix.csv) -->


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

<!-- [results/selection_d/selections.csv](results/selection_d/selections.csv) -->


Results appear to be quite sensitive to the training seed. Each seed shows its own combination of the selected encoder for our miRNA-mRNA scenarios and Methylation-only control.

Within each seed, we **compared the scenario-selected encoder with the methylation-only selection** on the same patients on the test set.

Paired difference = Brier(methylation-only selection) − Brier(the scenario selection).

| Training seed | Scenario-selected encoder | Methylation-only choice | Paired difference for miRNA | Paired difference for mRNA |
| ---: | :---: | :---: | ---: | ---: |
| 0 | C | B | +0.0292 | +0.0070 |
| 1 | A | B | +0.0127 | +0.0182 |
| 2 | C | C | 0.0000 | 0.0000 |
| **Mean ± SD** |  |  | +0.0140 ± 0.0147 | +0.0084 ± 0.0092 |

<!-- [results/selection_d/selections.csv](results/selection_d/selections.csv) · [results/selection_d/test_by_partner.csv](results/selection_d/test_by_partner.csv) -->

So, scenario-selected encoders show lower Brier score  than the methylation-only choice on test set for seeds 0 and 1. Both methods selected C for seed 2. However, the results vary a lot between seeds.

And the last question in this part - what Brier gain did we expect from selecting encoder by scenario and what did we observe on test set?

![Predicted and observed weighted Brier gains by scenario across training seeds](results/selection_d/fixed_split_brier_gain.png)

<!-- [results/selection_d/paired_differences.csv](results/selection_d/paired_differences.csv) -->

For `80% miRNA + 20% mRNA scenario`, the predicted gain on validation was much smaller than observed (for seeds 0 and 1). But for the `20% miRNA + 80% mRNA scenario`, we see the opposite results - predicted gain is bigger, than observed. Nevertheless, all predicted and observed gains have the same signs. No gain is predicted or observed in seed 2, as the same encoder was selected by scenario and by methylation only.

### Conclusion

In every run, both scenarios chose the same encoder - C, A and C for seeds 0, 1 and 2, respectively. Changing the scenario weights from 80% miRNA to 80% mRNA had no effect on encoder selection in these runs.

Changing only the training seed changed which encoder was selected. We have observed changes in the encoder selection both in the methylation-only and scenario-based settings. The methylation-only control selected B, B, and C for seeds 0, 1, and 2, respectively. It therefore agreed with scenario-based selection only for seed 2.

## 5. Does CNV add information beyond subtype? (part e)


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

<!-- [results/cnv_e/comparison.csv](results/cnv_e/comparison.csv) -->


### Conclusion

The original CNV groups gave a lower weighted test Brier score in one of three runs under the 80% miRNA scenario and in two of three runs under the 80% mRNA scenario. The direction of the difference changed across training seeds in both scenarios. These results provide limited evidence that preserving patient-specific CNV groups improves classification beyond subtype matching. Subtype matching may explain part of the observed performance, although we tested only one shuffle.

## 6. Does representation size change the conclusions? (part f)

Previously, we trained encoders with output dimensionality 8, now we will use other variants.

We try 4 and 16 features per assay. The fusion classifiers takes 2 encoders' outputs concatenated as input, so the classifier architecture also will change:
from `Linear(16, 32) → ReLU → Linear(32, 5)` to `Linear(8, 32) → ReLU → Linear(32, 5)` and `Linear(32, 32) → ReLU → Linear(32, 5)`.

All other settings are fixed.

### How did the training objectives compare?

![Mean test Brier across training seeds for objectives A, B and C at sizes 4, 8 and 16, shown separately for miRNA and mRNA](results/size_f/performance_by_size.png)

Each point is the mean test Brier across training seeds 0, 1 and 2 on the same test patients. For both partners, B had the lowest mean at sizes 4 and 16, and C had the lowest mean at size 8.

<!-- [Partner scores for size 4](results/size_f/dim_4/test_by_partner.csv) · [Size 8](results/selection_d/test_by_partner.csv) · [Size 16](results/size_f/dim_16/test_by_partner.csv) -->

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

<!-- [results/size_f/comparison.csv](results/size_f/comparison.csv) -->

(Gain is the weighted test Brier of the methylation-only choice minus that of the scenario choice. )

**Conclusions**:

1. With true CNV groups, changing the scenario weights changed the selected encoder in only one of nine size–seed combinations. At size 16 and seed 2, the miRNA-heavy scenario selected A and the mRNA-heavy scenario selected C. In all other settings, changing the scenario did not change the choice of the encoder.
2. Compared with methylation-only selection, scenario-based selection gave a lower weighted test Brier in 8 of the 18 size–scenario–seed combinations, the same score in 9, and a higher score in 1. 
3. Again, we see that validation choices differ between seeds both for scenario-based and methylation-only selection.
There is no setting, where one choice were made in all 3 seeds.

## 7. Conclusions

1. **Does the choice of methylation encoder depend on its expected partner?** 

We found little evidence for choosing a different training objective when the expected validation scenario shifted from 80% miRNA to 80% mRNA. 

With the original CNV groups, both scenarios selected the same encoder in eight of nine combinations of representation size and training seed. At size 8, both selected C, A and C for seeds 0, 1 and 2, respectively.

2. **Does considering the partner improve on selection using methylation alone?** 

The results here are controversial. Across all three representation sizes, scenario-based selection improved on the methylation-only choice in eight of 18 comparisons, tied it in nine and performed worse in one. 

So, it seems that using classifiers trained on both the methylation encoder and its partner is better for selecting the encoder in most cases.
 

3. **Do differences predicted on synthetic pairs carry over to real patients?**

Only partly. At size 8, validation underestimated the gain over the control in the miRNA-heavy scenario and overestimated it in the mRNA-heavy scenario for both seeds where the choices differed. 

With the original CNV groups, the two scenarios chose different encoders only once: in the experiment with 16 features per assay and training seed 2, validation selected encoder A for the scenario with 80% miRNA and 20% mRNA, and encoder C for the scenario with 20% miRNA and 80% mRNA. On real test patients, C had a lower Brier score than A under both sets of weights, so the expected advantage of A in the 80% miRNA scenario did not hold up.


4. **Does patient-specific CNV add information beyond subtype?** 

The results are controversial. Preserving the original CNV groups improved weighted test Brier in one of three seeds with 80% miRNA and two of three with 80% mRNA. 

The direction of the difference changed across training seeds in both scenarios. These results provide limited evidence that preserving patient-specific CNV groups improves classification beyond subtype matching.

5. **Does representation size change which objective performs best?** 

Yes. For both partners, encoder B, which learnt to predict subtype and CNV group separately, had the lowest mean test Brier at sizes 4 and 16. 

C, which learnt the joint subtype–CNV category, had the lowest mean at size 8. This describes the test ranking averaged across training seeds.

However, the objective selected on validation varied between seeds at every size.

6. For me, the main finding was that changing only the training seed could change the results. Within each CNV condition, we used the same patients and the same synthetic pairs for all three training seeds. Even so, the model we chose depended on the seed. In some runs, keeping each patient’s original CNV group helped. In others, shuffling the groups gave a better result.

We tested only three seeds on one patient split. With these data, it is too early to say which training objective works best with miRNA or mRNA, or whether CNV adds useful information beyond subtype.

