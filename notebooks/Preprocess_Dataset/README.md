# Dataset Workspace

This directory is used as the working space for **dataset preparation and merging**.

Dataset files are not stored directly in this repository.

## Get the Current Datasets

The dataset snapshot used by the current detector is stored on **NAS_VAT**:

```text
/3.Android_VN/[HCMUT-Internship-2026] SPR Project/Dataset/Detector
```

Copy the required dataset archives into this directory before running the preprocessing notebooks.

The workspace should initially look similar to:

```text
Preprocess_Dataset/
├── Household_Dataset.zip
├── Carton_Dataset.zip
├── Plastic_Dataset.zip
├── SKU110K_Dataset.zip
└── Adhoc_Dataset.zip
```

Stage 1 already supports extracting the ZIP archives, so manual extraction is generally not required.

## Adding New Datasets

For additional training data, **YOLO-format datasets are recommended**.

Datasets exported from platforms such as **Roboflow** are recommended when available, as they commonly provide a compatible YOLO dataset structure.

A typical source dataset looks like:

```text
train/
├── images/
└── labels/

valid/ or val/
├── images/
└── labels/

test/
├── images/
└── labels/
```

For consistency with the existing pipeline, rename new dataset archives using:

```text
<DatasetName>_Dataset.zip
```

For example:

```text
NewProduct_Dataset.zip
```

Place the archive directly inside this directory and follow **Stage 1 — Dataset Preprocessing** from the main project README.

> **Note:** Some datasets may already contain valid YOLO annotations and the required dataset splits. In that case, not every Stage 1 preprocessing step is required.

For the complete dataset preparation, merging, training, evaluation, and deployment workflow, refer to the repository's main **`README.md`**.