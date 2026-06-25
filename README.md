# Multidimensional Student Profiling for Understanding Educational Trajectories and Intervention Impact

## Master's thesis code repository

This repository contains the code developed for the Master's thesis:

> **Multidimensional Student Profiling for Understanding Educational Trajectories and Intervention Impact: The Pentabilities Example**

- **Author:** Lluc Segura Lladó
- **Degree:** MSc in Fundamental Principles of Data Science
- **Institution:** Universitat de Barcelona, Facultat de Matemàtiques i Informàtica
- **Supervisors:** Caterina Calsamiglia (Pentabilities) and Eloi Puertas (Universitat de Barcelona)
- **Submission date:** June 25, 2026

## Project overview

The thesis studies the Pentabilities programme, a classroom-based intervention designed to support the socioemotional development of secondary-school students in vulnerable educational contexts.

The analysis uses data collected during the programme's implementation in the 2022-2023 academic year across 40 high-complexity secondary schools in Catalunya. The study includes 2,068 students and combines sociodemographic information, psychometric and socioemotional measures, academic records, and attendance data.

The empirical analysis focuses on three educational outcomes:

- Final grade point average (GPA).
- Total end-of-year absenteeism.
- Change in students' perception of their teacher.

The main objectives are to:

1. Compare end-of-year outcomes between treatment and control students.
2. Assess whether baseline socioemotional information improves the prediction of educational outcomes beyond standard sociodemographic variables.
3. Identify meaningful student profiles using unsupervised clustering and examine how educational outcomes differ across these profiles.

## Repository structure

```text
.
|-- README.md
|-- environment.yml
|-- final_code/
|   |-- 01_std_data_preparation.ipynb
|   |-- 02_std_feature_selection.ipynb
|   |-- 03_std_overall_treatment_effects.ipynb
|   |-- 04_std_predictive_analysis.ipynb
|   |-- 05_std_clustering_analysis.ipynb
|   `-- outils.py
|-- data/
|   |-- raw/
|   |-- reference/
|   `-- processed/
`-- outputs/
    `-- figures/
        |-- clustering/
        |-- overall_treatment_effects/
        `-- predictions/
```

`outils.py` contains the shared data-analysis and visualization functions used by the notebooks.

## Analysis workflow

The notebooks should be read and executed in numerical order.

### 1. Data preparation

`01_std_data_preparation.ipynb`

- Loads the original student-level dataset.
- Removes constant variables and standardizes data types and missing values.
- Organizes the feature metadata.
- Creates the cleaned dataset and variable mapping used in the subsequent analysis.

### 2. Feature selection

`02_std_feature_selection.ipynb`

- Examines missingness and correlations.
- Selects interpretable baseline sociodemographic and socioemotional variables.
- Defines the outcome and metadata datasets.
- Produces the processed feature sets used by the predictive and clustering analyses.

### 3. Overall treatment-control comparisons

`03_std_overall_treatment_effects.ipynb`

- Describes the outcome distributions for treatment and control students.
- Compares group means using Welch's t-test.
- Compares rank distributions using the Mann-Whitney U test.
- Reports Cohen's d as a standardized measure of effect size.

### 4. Predictive analysis

`04_std_predictive_analysis.ipynb`

- Compares sociodemographic, socioemotional, and mixed predictor configurations.
- Uses Random Forest classifiers to model low GPA, high absenteeism, and improved teacher perception.
- Uses classroom-grouped train-test splits to reduce information leakage.
- Reports predictive performance, confusion matrices, and SHAP-based feature importance.

This section evaluates predictive associations rather than causal effects.

### 5. Student profiling and clustering

`05_std_clustering_analysis.ipynb`

- Applies K-means clustering to sociodemographic, socioemotional, and mixed baseline feature sets.
- Uses elbow and silhouette diagnostics to support the choice of the number of clusters.
- Uses UMAP to visualize the resulting student profiles.
- Describes each cluster using its baseline characteristics.
- Compares treatment and control outcomes within clusters using Welch's t-tests and Mann-Whitney U tests.

The clustering results are exploratory and should be interpreted as descriptive evidence of student heterogeneity.

## Environment setup

The Python environment is defined in `environment.yml`. With Conda or Miniconda installed, create it from the repository root:

```bash
conda env create -f environment.yml
conda activate tfm-analysis
jupyter lab final_code
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

The notebooks use paths relative to `final_code`, so they should be opened from the repository structure shown above.

## Execution order

For a complete reproduction, execute:

```text
01_std_data_preparation.ipynb
02_std_feature_selection.ipynb
03_std_overall_treatment_effects.ipynb
04_std_predictive_analysis.ipynb
05_std_clustering_analysis.ipynb
```

The first two notebooks generate the processed datasets required by the remaining analyses. Processed files may also be supplied directly to authorized reviewers.

## Data availability

The student data used in this thesis are confidential and cannot be published in this repository. Consequently, the `data/` directory is excluded from version control.

Authorized reproduction requires the following source files:

```text
data/raw/analysis_students_final.dta
data/reference/analysis_students_features_description.xlsx
```

Notebook 01 generates:

```text
data/processed/std_cleaned_data.parquet
data/processed/std_feature_mapping.csv
```

Notebook 02 generates:

```text
data/processed/std_baseline_final_selection.parquet
data/processed/std_skills_final_selection.parquet
data/processed/std_target_final_selection.parquet
data/processed/std_metadata_labels.parquet
```

These files must not be committed or redistributed without permission.

## Generated outputs

Figures are saved under `outputs/figures/`:

- `overall_treatment_effects/`: treatment-control outcome distributions.
- `predictions/`: confusion matrices and SHAP visualizations.
- `clustering/`: elbow diagnostics, UMAP projections, cluster profiles, and cluster outcome comparisons.

Generated figures are excluded from version control because they can be reproduced by executing the notebooks.

## Reproducibility notes

- Random seeds are fixed for randomized modeling and clustering procedures where applicable.
- Outcome variables are not imputed.
- Baseline variables are used as predictors to avoid post-treatment leakage.
- Predictive models use classroom-grouped splits.
- Minor numerical differences may occur with different operating systems or package versions.
