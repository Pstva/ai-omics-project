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
---

<!-- _class: title -->
<!-- _paginate: false -->

# Learning Compact Omics Representations for Unseen Assay Combinations

---

## Project Motivation

We aim to predict tumour subtypes based on patients' multi-omics data, including:

- DNA methylation;
- Copy number variation (CNV);
- mRNA expression;
- miRNA expression.

However, different patients may have different molecular measurements available. For example, one group of patients may have DNA methylation and CNV data, while another may have miRNA and CNV data.

---

## Experimental Setup

We simulate a scenario in which we have **different measurements available for patients in training and testing data**.

Each training and validation patient will belong to one of three cohorts:

| Cohort | Available data        | Target         |
| ------ | --------------------- | -------------- |
| 1      | DNA methylation + CNV | Tumour subtype |
| 2      | miRNA + CNV           | Tumour subtype |
| 3      | mRNA + CNV            | Tumour subtype |

At inference time, we aim to **predict tumour subtype** using only:

- DNA methylation + miRNA;
- DNA methylation + mRNA.

---
## Research Question

**Main research question:**

Does the optimal training pipeline for a DNA methylation encoder depend on which modality its representation will be combined with at inference time — miRNA or mRNA?



---

## Dataset: GS-BRCA breast cancer data

Classification dataset from the [MLOmics dataset](https://huggingface.co/datasets/AIBIC/MLOmics).

+ 671 patients, 5 classes (tumor subtypes)

| Measurement | #features | description |
| --- | --- | --- |
| DNA methylation | 19049 | DNA methylation levels in gene promoter regions |
| mRNA expression | 18206 | Gene expression levels measured through mRNA abundance |
| miRNA expression | 345 | Expression levels of microRNAs involved in post-transcriptional gene regulation |
| Copy number variation | 19533|  A variation in the number of gene copies in the genome |

---



## Dataset: Target Feature Distribution

![alt text](image.png)


---

<!-- _class: figure-slide -->
<!-- _footer: "[Yang et al., *Scientific Data* 12, 913 (2025)](https://www.nature.com/articles/s41597-025-05235-x)" -->

## About MLOmics

MLOmics brings together **8,314 samples across 32 cancer types** from The Cancer Genome Atlas (TCGA). A common pipeline processes the assays, checks data quality and aligns measurements by patient and cancer type.

![w:800 MLOmics data collection and processing workflow](image-1.png)

---

<!-- _class: figure-slide -->
<!-- _footer: "[Yang et al., *Scientific Data* 12, 913 (2025)](https://www.nature.com/articles/s41597-025-05235-x)" -->

## MLOmics Data Collection and Preprocessing

**Transcriptomics (mRNA and miRNA) data**

1. **Determining experimental platform** from the metadata.

2. **Converting gene-level estimates into FPKM** (Fragments Per Kilobase of transcript per Million mapped fragments) values. 

3. **Non-Human miRNA filtering**. For “miRNA-Seq” data, identify and remove non-human miRNA expressions using species annotations.

4. **Noise eliminating**. Remove features with zero expression in more than 10% of samples or those with undefined value (N/A). 

5. **Transformation**. Apply logarithmic transformation.

---

<!-- _class: figure-slide -->
<!-- _footer: "[Yang et al., *Scientific Data* 12, 913 (2025)](https://www.nature.com/articles/s41597-025-05235-x)" -->

## MLOmics Data Collection and Preprocessing

**Genomic (Copy Number Variation) Data**

1. **Filter Somatic Mutations.** Retain only somatic variants and filter out germline mutations.
   - *Germline mutations* — potentially heritable genetic alterations, typically present in nearly all cells of the offspring.
   - *Somatic mutations* — genetic alterations acquired by non-reproductive cells during an individual's lifetime.

2. **Identify Recurrent Alterations.** Identify genomic regions with statistically significant recurrent copy-number alterations across patients.

3. **Annotate Genomic Regions.** Annotate recurrently altered genomic regions (map genomic coordinates to genes).

---

<!-- _class: figure-slide -->
<!-- _footer: "[Yang et al., *Scientific Data* 12, 913 (2025)](https://www.nature.com/articles/s41597-025-05235-x)" -->

## MLOmics Data Collection and Preprocessing

**Epigenomic (Methylation) data**

1. **Identify Methylation Regions**. Use dataset metadata (definitions of methylation regions and coverage criteria) to map methylation measurements to genes.

2. **Normalize Methylation Data**. 
Perform median-centering normalization to adjust for systematic biases and technical variations across samples.

3. **Select Promoters with Minimum Methylation**. 
For genes with multiple promoters, select the promoter with the lowest methylation levels in normal tissues.


---

<!-- _class: figure-slide -->

## Project Pipeline

![w:1040 Project pipeline for training and evaluating assay combinations](project_pipeline.png)

---

## Preprocessing

Assign **60% of patients to training, 20% to validation and 20% to test**, stratifying by subtype. Within training and validation separately, assign each patient to one of three roughly equal cohorts.

| Cohort | Available assay | Shared information |
| --- | --- | --- |
| 1 | DNA methylation | CNV and subtype |
| 2 | miRNA | CNV and subtype |
| 3 | mRNA | CNV and subtype |

**Project preprocessing.** Fit median imputation, standardisation and PCA on permitted training data, then apply them to validation and test.

**Checked**: no NAs, same patients in all modality datasets.
