---
marp: true
theme: default
size: 16:9
paginate: true
style: |
  section { font-family: "Source Sans 3", sans-serif; color: #233344; font-size: 27px; }
  h1, h2, strong { color: #165c62; }
  section.title { background: #153f45; }
  section.title h1 { color: white; }
  section.figure-slide img { display: block; margin-inline: auto; }
  section.project-overview, section.compact { padding-block: 36px; }
  section.project-overview p { font-size: 24px; line-height: 1.25; margin-block: 0 10px; }
  section.compact { font-size: 25px; }
  section.fusion { font-size: 24px; line-height: 1.25; padding: 32px 40px; }
  section.compact :is(th, td) { padding: 5px 12px; }
  section.related-work p { font-size: 24px; line-height: 1.3; }
  section.main-results {
    display: grid;
    grid-template-columns: 3fr 2fr;
    gap: 14px 32px;
    align-content: center;
  }
  section.main-results > * { margin: 0; }
  section.main-results > :is(h2, p, ul) { grid-column: 1 / -1; }
  section.main-results h3 { grid-row: 3; font-size: 25px; }
  section.main-results table { grid-row: 4; display: table; width: 100%; font-size: 23px; }
  section.main-results :is(th, td) { padding: 6px 10px; }
  section.main-results p:last-child { font-size: 22px; }
  section.seed-results th { white-space: nowrap; }
---

<!-- _class: title -->
<!-- _paginate: false -->

# Learning Compact Omics Representations for Unseen Assay Combinations

---

<!-- _class: figure-slide project-overview -->

## Project Overview

**Downstream task**: Breast cancer subtype classification using multi-omics data.

**Motivation**: Different patient groups may have different types of omics measurements available. For example, one group may have DNA methylation data, while another may have mRNA expression data. Some combinations of modalities may not be available during training but may become available at test time.

**Project objective:** Explore different approaches to learning compact omics representations for subsequent subtype classification. In this project, we focus on DNA methylation representations.

**Research question:** Does the optimal training approach for a DNA  methylation encoder depend on which other omics encoder it will be paired with?


<!-- In practice, different patient cohorts may have different types of omics measurements available. For example, one cohort may have DNA methylation data, while another may have mRNA expression data.

However, for new patients, both types of measurements may be available, and we may want to use them together for tumour subtype classification.

In this project, we investigate how to train compact omics representations in such a setting.
 -->

![w:1120 Pairing the methylation encoder with miRNA or mRNA for subtype classification](encoder_selection.png)

<!-- Let's start with the general task of breast cancer subtype classification.

Different types of omics data can be available for patients and used to solve this task.

In this project, we experiment with different approaches to learning compact representations of omics data that can later be used for subtype classification.

The general setup is illustrated in this figure. We have several encoders, each responsible for a particular omics modality. The representations produced by these encoders can then be combined and used for classification.

The main research question is whether the best way to train an omics encoder depends on which other encoder it will be paired with during downstream classification. -->

---

<!-- _class: compact -->

## Dataset: GS-BRCA dataset

Breast Cancer dataset from the [MLOmics (Original Release)](https://huggingface.co/datasets/AIBIC/MLOmics).
<!-- MLOmics brings together **8,314 samples across 32 cancer types** from The Cancer Genome Atlas (TCGA) -->

- 671 patients
- 5 tumor subtypes
- Four molecular assays available for every patient

| Measurement | #features | description |
| --- | --- | --- |
| DNA methylation | 19049 | DNA methylation levels in gene promoter regions |
| mRNA expression | 18206 | Gene expression levels |
| miRNA expression | 345 | Expression levels of small non-coding RNAs that regulate gene expression |
| Copy number variation | 19533|  A variation in the number of gene copies in the genome |

---


<!-- _class: compact -->

## Experimental Setup

We simulate a scenario in which we have **different measurements available for patients in training and testing data**.

Each training and validation patient will belong to one of three cohorts:

| Cohort | Available data        | Target         |
| ------ | --------------------- | -------------- |
| 1      | DNA methylation + CNV | Tumour subtype |
| 2      | miRNA + CNV           | Tumour subtype |
| 3      | mRNA + CNV            | Tumour subtype |

At test time, we aim to predict tumour subtype using **only DNA methylation and miRNA/mRNA**

CNV modality serves as a shared source of information across cohorts and is not used as an input at test time.

---

<!-- _class: compact -->

## Training Encoders

DNA methylation, miRNA, and mRNA data are each reduced to 50 principal components. A separate MLP for each modality maps these components to an 8-dimensional representation.

We train three methylation encoders with the same architecture but different objectives.

| Encoder | Training targets |
|---|---|
| A | Tumor subtype |
| B | Tumor subtype + CNV group |
| C | Tumor subtype + joint subtype–CNV class |

CNV groups are obtained using k-means clustering ($k=2$).

Both partner encoders (miRNA and mRNA) are trained using objective B.

**Total: five independently trained encoders.**

---

## Evaluation Metrics for downstream task

Multiclass Brier score measures the squared difference between predicted probabilities and one-hot subtype labels, lower is better:

$$Brier=\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{5}(p_{ic}-y_{ic})^2$$

<!-- 2. Macro-F1 

Gives each subtype equal weight. -->


---

## Encoder Selection

We consider two scenarios describing the expected frequency of partner modalities at deployment.

| Scenario | miRNA | mRNA |
|---|---:|---:|
| miRNA-heavy | 80% | 20% |
| mRNA-heavy | 20% | 80% |

For each scenario, we select the methylation encoder with the lowest weighted Brier score on synthetic validation pairs:

$$B_{scenario}=w_{miRNA}B_{miRNA}+w_{mRNA}B_{mRNA}$$

**Methylation-only control**: select the encoder whose subtype head has the lowest validation Brier score.

---

<!-- _class: fusion -->

## Training Fusion Classifiers

![bg right:44% contain](fusion_classifier.png)

- **Training and validation:** Within each split, pair patients from different cohorts by subtype and CNV group. If no match exists, use subtype alone.
- **Training:** Freeze the encoders and train the fusion classifiers on these synthetic pairs.
- **Validation:** For each miRNA/mRNA scenario, choose the methylation encoder with the lowest weighted Brier score on synthetic pairs.
- **Methylation-only control:** Choose the encoder with the lowest validation Brier score when predicting subtype from methylation alone.

**3 methylation encoders × 2 partner encoders = 6 fusion classifiers.**


---

<!-- _class: main-results -->

## Main Results

*Representation size = 8; training seed = 0.*

### Validation: Brier score ↓

| Encoder | miRNA-heavy | mRNA-heavy | Methylation-only |
|---|---:|---:|---:|
| A | 0.3066 | 0.2804 | 0.4182 |
| B | 0.3087 | 0.2708 | **0.3981** |
| C | **0.3051** | **0.2441** | 0.4035 |

### Test (real pairs): Brier score ↓

| Encoder | With miRNA | With mRNA |
|---|---:|---:|
| A | 0.3722 | 0.2934 |
| B | 0.3763 | 0.2761 |
| C | **0.3471** | **0.2690** |

Both scenarios selected C, while Methylation-only selection preferred B. Encoder C performed best with both partners on test data.

*Note:* PAM50 labels are derived from gene expression profiles, which may give mRNA-based models an inherent advantage.

---

<!-- _class: main-results seed-results -->

## Are the Results Stable Across Training Seeds?

We repeat the experiment with three training seeds, keeping the data split, preprocessing, cohorts and synthetic pairs fixed.

### Selected encoder

| Seed | miRNA-heavy | mRNA-heavy | Methylation-only |
|---|---|---|---|
| 0 | C | C | B |
| 1 | A | A | B |
| 2 | C | C | C |

### Test Brier gain vs. Methylation-only

| Seed | miRNA-heavy | mRNA-heavy |
|---|---:|---:|
| 0 | +0.0248 | +0.0115 |
| 1 | +0.0138 | +0.0171 |
| 2 | 0.0000 | 0.0000 |

- Both scenarios selected C for seeds 0 and 2 and A for seed 1.
- Partner-aware selection lowered test Brier scores in four cases and tied in two.
<!-- - Synthetic validation predicted the direction of the gain, but not its size. -->

---

<!-- _class: compact -->

## Does Representation Size Change Our Conclusions?

We repeat the experiments with 4, 8 and 16 representation sizes.

| Representation size | miRNA-heavy | mRNA-heavy | Methylation-only |
|---|---|---|---|
| 4  | A, A, B | A, A, B | A, A, C |
| 8  | C, A, C | C, A, C | B, B, C |
| 16 | C, A, **A** | C, A, **C** | C, B, C |

*Encoders selected on validation data for training seeds 0, 1 and 2, respectively.*

- Changing the expected partner distribution affected encoder selection in only 1 of 9 size–seed combinations.
- Compared with methylation-only selection, partner-aware selection achieved lower test Brier scores in 8 of 18 comparisons, equal scores in 9, and a higher score in 1.
- Encoder selection remained sensitive to the training seed across all representation sizes.

---

## Conclusions & Limitations

### Conclusions

- We found little evidence that different expected partner distributions require different methylation training objectives.
- Evaluating encoders together with their future partners may improve encoder selection compared with Methylation-only evaluation.
<!-- - The relative performance of training objectives depended on representation size. -->
- Encoder selection was sensitive to the training seed.

### Limitations

- Small dataset and validation cohorts.
- Synthetic pairs do not preserve patient-specific cross-omics relationships.


---

## References

- Yang et al. (2025). [MLOmics dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12125382/).
- Parker et al. (2009). Supervised risk predictor of breast cancer based on intrinsic subtypes (PAM50).
- [Project repository](https://github.com/Pstva/ai-omics-project).

---

## Appendix - Method

1. Training Encoders
2. Creating synthetic training and validation pairs
3. Training fusion classifiers
4. Selecting encoder on synthetic validation pairs
5. Obtain results on the real test pairs and compare the results

---

<!-- _class: compact -->

## Appendix - Does CNV Add Information Beyond Subtype?

**Experiment:** shuffle CNV group labels within each subtype and cohort, separately for training and validation, and repeat the pipeline using the same permutation across three seeds.

**Weighted test Brier:** shuffled CNV − original CNV. Positive values indicate a benefit from preserving original CNV groups.

| Seed | miRNA-heavy | mRNA-heavy |
|---|---:|---:|
| 0 | +0.0245 | +0.0207 |
| 1 | −0.0038 | +0.0202 |
| 2 | −0.0067 | −0.0029 |

**Result:** original CNV groups performed better in 3 of 6 comparisons.

There is limited evidence that patient-specific CNV groups add useful information beyond subtype matching.


---


<!-- _class: related-work -->

## Appendix - Related Work

**[MOGONET](https://pmc.ncbi.nlm.nih.gov/articles/PMC8187432/) (Wang et al., 2021) — Multi-omics classification**


MOGONET addresses a similar biological task, including breast cancer subtype classification using DNA methylation, mRNA and miRNA modalities.

**[Bridge CorrNet](https://aclanthology.org/N16-1021/) (Rajendran et al., 2016) — Learning through a shared modality**

Bridge CorrNet considers a setting where different modalities are not directly paired during training but can be linked through a shared modality. In our project, CNV plays this role.

**[FactorCL](https://arxiv.org/abs/2306.05268) (Liang et al., 2023) — Shared and modality-specific information**

Shows that different modalities can contain complementary information useful for downstream tasks.

This motivates us to investigate whether different training objectives for a DNA methylation encoder are preferable depending on its partner modality.


---


<!-- _class: compact -->

## Appendix - Does Representation Size Matter?

We repeat the experiments with 4, 8 and 16 features per assay. The relative performance of training objectives changes with representation size.

| Representation size | Best mean test objective with miRNA | Best mean test objective with mRNA |
|---|---|---|
| 4 | B | B |
| 8 | C | C |
| 16 | B | B |

**Across all representation sizes and training seeds:**

- Changing the expected partner distribution changed encoder selection in only **1 of 9** size–seed combinations.
- Compared with Methylation-only selection, partner-aware selection was **better in 8, equal in 9, and worse in 1** of 18 comparisons.

---

## Appendix — Full Test Results

*Representation size = 8; seed = 0.*

| Methylation encoder | Partner | Brier ↓ | Macro-F1 ↑ |
|---|---|---:|---:|
| A | miRNA | 0.3722 | 0.5571 |
| B | miRNA | 0.3763 | 0.5263 |
| C | miRNA | **0.3471** | **0.6103** |
| A | mRNA | 0.2934 | 0.7124 |
| B | mRNA | 0.2761 | 0.7178 |
| C | mRNA | **0.2690** | **0.7521** |

---

## Appendix — Training Objectives and Architectures

| Objective | Loss |
|---|---|
| A | CE(subtype) |
| B | CE(subtype) + 0.5 × CE(CNV group) |
| C | CE(subtype) + 0.5 × CE(joint subtype–CNV class) |

- Encoder: Linear(50, 64) → ReLU → Linear(64, 8) → Tanh.
- Fusion classifier: Linear(16, 32) → ReLU → Linear(32, 5).
- Adam, learning rate 0.001, batch size 32, maximum 200 epochs.
- Early stopping: patience 20, based on validation loss.


