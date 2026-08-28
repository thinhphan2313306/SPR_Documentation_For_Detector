# SPR Detector Training Pipeline

This repository contains the end-to-end training pipeline for the SPR product detector, covering:

- dataset collection and preparation;
- multi-dataset training using the **Simple-Mixed** strategy;
- YOLO26 Nano training and evaluation;
- PyTorch model generation;
- ExecuTorch export for mobile/on-device deployment.

The pipeline is organized into four notebook stages:

1. **Stage 1 — Dataset Preprocessing**
2. **Stage 2 — Simple-Mixed Dataset Preparation**
3. **Stage 3 — YOLO26 Nano Training & Evaluation**
4. **Stage 4 — ExecuTorch Export**

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Quick Start & Project Resources](#2-quick-start--project-resources)
3. [Project Structure](#3-project-structure)
4. [Environment Setup](#4-environment-setup)
5. [Dataset Standard](#5-dataset-standard)
6. [Stage 1 — Preprocess Dataset](#6-stage-1--preprocess-dataset)
7. [Stage 2 — Simple-Mixed Dataset Preparation](#7-stage-2--simple-mixed-dataset-preparation)
8. [Stage 3 — Train YOLO26 Nano](#8-stage-3--train-yolo26-nano)
9. [Model Evaluation](#9-model-evaluation)
10. [Stage 4 — Export to ExecuTorch](#10-stage-4--export-to-executorch)
11. [Deployment Information](#11-deployment-information)
12. [Adding a New Dataset](#12-adding-a-new-dataset)

---

# 1. Pipeline Overview

The detector training pipeline follows a **Simple-Mixed dataset training strategy**.

Instead of training separate models for each source dataset, multiple prepared datasets are combined into a single training pool before model training.

In the current implementation, source datasets are merged directly without additional dataset-level sampling, weighting, or rebalancing.

This approach follows the general Simple-Mixed concept described in:

> **Development of Hybrid Artificial Intelligence Training on Real and Synthetic Data: Benchmark on Two Mixed Training Strategies**  
> [Wachter et al. — arXiv:2506.24093](https://arxiv.org/abs/2506.24093)

The SPR pipeline applies the Simple-Mixed concept to multiple product-detection datasets. It does not attempt to reproduce the exact experimental setup of the referenced study.

```mermaid
flowchart LR
    A["Household"] --> P1["Stage 1<br/>Preprocess"]
    B["Carton"] --> P2["Stage 1<br/>Preprocess"]
    C["Plastic"] --> P3["Stage 1<br/>Preprocess"]

    D["SKU110K<br/>Already Prepared"] --> SD["Standard Structure"]
    E["Adhoc<br/>Already Prepared"] --> SE["Standard Structure"]

    P1 --> M["Stage 2<br/>Simple-Mixed"]
    P2 --> M
    P3 --> M
    SD --> M
    SE --> M

    M --> MD["merged_dataset"]
    MD --> T["Stage 3<br/>YOLO26 Nano Training"]
    T --> PT["best.pt"]

    PT --> X["Stage 4<br/>ExecuTorch Export"]
    X --> PTE["detector.pte<br/>XNNPACK"]
```

| Stage | Responsibility |
| --- | --- |
| Stage 1 | Prepare and standardize individual source datasets |
| Stage 2 | Combine prepared datasets using the Simple-Mixed strategy |
| Stage 3 | Train and evaluate YOLO26 Nano |
| Stage 4 | Export the selected model to ExecuTorch |

---

# 2. Quick Start & Project Resources

## 2.1 Dataset Resources

The dataset snapshot used by the current detector is stored on **NAS_VAT**.

[NAS_VAT — Synology NAS](https://10-84-30-126.nas-vat-vn.direct.quickconnect.to:5001/)

Internal path:

```text
/3.Android_VN/[HCMUT-Internship-2026] SPR Project/Dataset/Detector
```

All five datasets required by the current training configuration have been uploaded.

| Dataset | Direct NAS Share |
| --- | --- |
| `SKU110K_Dataset.zip` | [Download](https://gofile.me/82u04/HYsCgPZyA) |
| `Plastic_Dataset.zip` | [Download](https://gofile.me/82u04/pvnDi6wFA) |
| `Household_Dataset.zip` | [Download](https://gofile.me/82u04/T4O0WI0LF) |
| `Carton_Dataset.zip` | [Download](https://gofile.me/82u04/EnPuuWVeS) |
| `Adhoc_Dataset.zip` | [Download](https://gofile.me/82u04/7YCnUqFzK) |

Copy the required archives into:

```text
notebooks/Preprocess_Dataset/
```

The initial workspace should look similar to:

```text
Preprocess_Dataset/
├── Household_Dataset.zip
├── Carton_Dataset.zip
├── Plastic_Dataset.zip
├── SKU110K_Dataset.zip
└── Adhoc_Dataset.zip
```

Manual extraction is generally unnecessary because Stage 1 already provides an extraction step.

---

## 2.2 Final Model Artifacts

The current finalized detector artifacts are also stored on NAS_VAT.

| Artifact | Size | Quantization | Purpose |
| --- | ---: | --- | --- |
| `Model_Detection_SM_416_TotalDataset_And_Lab.pt` | **5.1 MB** | None | Final YOLO26 Nano PyTorch model |
| `Model_Detection_SM_416_TotalDataset_And_Lab.pte` | **9.3 MB** | None | ExecuTorch deployment model |

- [`Model_Detection_SM_416_TotalDataset_And_Lab.pt` — Download from NAS_VAT](https://gofile.me/82u04/XWxLRoiqx)
- [`Model_Detection_SM_416_TotalDataset_And_Lab.pte` — Download from NAS_VAT](https://gofile.me/82u04/eThrOsOLJ)

The current `.pte` model is exported using the **XNNPACK backend** without an explicit quantization step.

---

## 2.3 Quick Reproduction

To reproduce the current training pipeline:

1. Download the five dataset archives into `Preprocess_Dataset/`.
2. Run the complete Stage 1 preprocessing pipeline for:
   - `Household_Dataset`
   - `Carton_Dataset`
   - `Plastic_Dataset`
3. For `SKU110K_Dataset` and `Adhoc_Dataset`, the existing annotations are already prepared. The extraction step can still be used, while annotation preprocessing can be skipped.
4. Ensure each Stage 2 dataset path directly exposes:
   ```text
   images/{train,val,test}
   labels/{train,val,test}
   ```
5. Run **Stage 2** to generate `merged_dataset/`.
6. Run **Stage 3** to generate `data.yaml`, train YOLO26 Nano, evaluate the model, and obtain `best.pt`.
7. Run **Stage 4** to export the selected model to ExecuTorch `.pte`.

---

# 3. Project Structure

```text
notebooks/
├── [Stage 1] preprocess_dataset.ipynb
├── [Stage 2] prepare_dataset.ipynb
├── [Stage 3] train_detector.ipynb
├── [Stage 4] export_detector_executorch.ipynb
│
├── Preprocess_Dataset/
│   ├── README.md
│   ├── Adhoc_Dataset/
│   ├── Carton_Dataset/
│   ├── Household_Dataset/
│   ├── Plastic_Dataset/
│   ├── SKU110K_Dataset/
│   └── merged_dataset/
│
└── runs/

requirements.txt
README.md
```

`Preprocess_Dataset/` is the working area for source archives, extracted datasets, preprocessing results, annotation previews, and the final mixed dataset.

Large datasets and finalized model artifacts are stored on NAS_VAT rather than directly in Git.

---

# 4. Environment Setup

## 4.1 Python Environment

The current pipeline uses:

```text
Python 3.13
```

Install the recorded dependencies with:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` records the package environment used by the current training and ExecuTorch export pipeline.

---

## 4.2 Reference Training Environment

The current training pipeline has been tested with the following configuration:

| Component | Configuration |
| --- | --- |
| Python | 3.13 |
| GPU | NVIDIA GeForce RTX 5070 |
| GPU VRAM | ~12 GB |
| Model | YOLO26 Nano |
| Input Resolution | 416 × 416 |
| Batch Size | 12 |
| Training Epochs | 100 |
| Observed GPU Memory | ~2.39 GB |
| **Full Training Time** | **~2.4 hours (≈ 2 h 24 min)** |

With the current dataset and training configuration, A complete **100-epoch** training run completed in **2.401 hours**
(approximately **2 h 24 min**) on the RTX 5070.

The observed GPU memory usage is approximately **2.39 GB** with
`imgsz=416` and `batch=12`.

These values are reference measurements from the current training environment.
Training time and memory usage may vary depending on the hardware, dataset,
and training configuration.

---

# 5. Dataset Standard

## 5.1 Required Structure

Stage 2 expects each dataset to expose a common structure:

```text
<DatasetName>_Dataset/
└── convert/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    │
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

The directory configured in Stage 2 must directly contain:

```text
images/
labels/
```

with:

```text
train/
val/
test/
```

inside each.

`convert/` acts as a common structural interface between source datasets and Stage 2.

It does **not** necessarily mean that the original dataset content has been modified.

---

## 5.2 Current Dataset Status

| Dataset | Source | Stage 1 Annotation Processing | `convert/` |
| --- | --- | :---: | --- |
| `Household_Dataset` | Roboflow | Yes | Generated by Stage 1 |
| `Carton_Dataset` | Roboflow | Yes | Generated by Stage 1 |
| `Plastic_Dataset` | Roboflow | Yes | Generated by Stage 1 |
| `SKU110K_Dataset` | Kaggle | Not required | Organized for consistency |
| `Adhoc_Dataset` | Practical / manually annotated | Not required | Organized for consistency |

`SKU110K_Dataset` and `Adhoc_Dataset` already contain prepared annotations and dataset splits.

Their annotation preprocessing steps should therefore be skipped unless those annotations specifically need to be regenerated.

---

## 5.3 SKU110K and Adhoc

An already prepared dataset may originally contain:

```text
Adhoc_Dataset/
├── images/
└── labels/
```

For consistency with the other datasets, the recommended organization is:

```text
Adhoc_Dataset/
└── convert/
    ├── images/
    └── labels/
```

The same applies to SKU110K.

Adding `convert/` does not relabel or modify the dataset. It only provides a consistent Stage 2 path:

```python
CURRENT_DIR / "SKU110K_Dataset/convert"
CURRENT_DIR / "Adhoc_Dataset/convert"
```

If the original structure is retained instead:

```text
Adhoc_Dataset/
├── images/
└── labels/
```

Stage 2 can use:

```python
CURRENT_DIR / "Adhoc_Dataset"
```

The actual requirement is simple:

> Every path in `DATASETS_TO_MERGE` must directly expose `images/` and `labels/`.

---

## 5.4 YOLO Annotation Format

Each image has a corresponding `.txt` annotation file with the same filename stem.

```text
images/train/shelf_001.jpg
labels/train/shelf_001.txt
```

Each object is represented by one line:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Example:

```text
0 0.512500 0.430000 0.250000 0.320000
```

| Value | Meaning |
| --- | --- |
| `class_id` | Object class index |
| `x_center` | Horizontal center of the bounding box |
| `y_center` | Vertical center of the bounding box |
| `width` | Bounding-box width |
| `height` | Bounding-box height |

The current detector is single-class:

```text
class 0 = product
```

Bounding-box coordinates are normalized relative to the image dimensions and are therefore typically between `0` and `1`.

```text
(0,0) ───────────────────────────── (1,0)
  │
  │             ┌─────────────┐
  │             │             │
  │             │      ●      │
  │             │   Product   │
  │             │             │
  │             └─────────────┘
  │
(0,1) ───────────────────────────── (1,1)

                ● = center
```

For a `1000 × 800` image:

```text
0 0.50 0.50 0.20 0.25
```

corresponds approximately to:

```text
Center X = 500 px
Center Y = 400 px

Box Width  = 200 px
Box Height = 200 px
```

If an image contains multiple products, the label file contains multiple lines:

```text
0 0.215000 0.420000 0.120000 0.300000
0 0.512500 0.430000 0.250000 0.320000
0 0.810000 0.510000 0.150000 0.280000
```

Each line represents one product instance.

---

# 6. Stage 1 — Preprocess Dataset

Open:

```text
[Stage 1] preprocess_dataset.ipynb
```

Stage 1 prepares an individual source dataset before it participates in Simple-Mixed training.

```text
Source ZIP
    │
    ▼
Extract
    │
    ▼
Normalize Existing Annotations
    │
    ▼
Recover Missing Labels if Necessary
    │
    ▼
Preview / Validate
    │
    ▼
Standardize Structure
    │
    ▼
convert/
```

Not every dataset requires every preprocessing operation.

---

## 6.1 Recommended Source Format

For new datasets, **YOLO-format datasets are recommended**.

Datasets exported from platforms such as **Roboflow** are convenient because they commonly provide structures similar to:

```text
train/
├── images/
└── labels/

valid/
├── images/
└── labels/

test/
├── images/
└── labels/
```

Some datasets use `val` instead of `valid`.

Configure Stage 1 accordingly:

```python
SPLITS_SOURCE = ["train", "valid", "test"]
```

or:

```python
SPLITS_SOURCE = ["train", "val", "test"]
```

---

## 6.2 Naming Convention

For consistency:

```text
<DatasetName>_Dataset.zip
```

Example:

```text
Carton_Dataset.zip
```

Configure:

```python
DATASET_TOPIC_NAME = "Carton"
```

Stage 1 then resolves the corresponding ZIP and extracted dataset directory.

---

## 6.3 Extraction

Stage 1:

1. locates the selected ZIP archive;
2. removes the previous extracted directory when necessary;
3. extracts the source dataset;
4. prepares it for subsequent processing.

Manual extraction is therefore generally unnecessary.

For SKU110K and Adhoc, the extraction step can still be used while later annotation-processing steps are skipped.

---

## 6.4 Annotation Normalization

The current detector uses one class:

```text
class 0 = product
```

For datasets requiring preprocessing, Stage 1:

- preserves valid YOLO bounding boxes;
- normalizes annotations into class `0`;
- converts polygon annotations into bounding boxes when necessary.

This allows datasets with slightly different annotation conventions to participate in the same detector training pipeline.

---

## 6.5 Primary Annotation Sources

There is **no primary auto-annotation model** in the normal pipeline.

The primary training annotations come from the source datasets themselves:

| Dataset Type | Primary Annotation Source |
| --- | --- |
| Roboflow datasets | Existing annotations provided with the collected dataset |
| SKU110K | Original dataset annotations |
| Adhoc | Manually annotated using AnyLabeling |

These annotations are treated as the primary training labels.

SAM 2 is not used to replace this annotation process.

---

## 6.6 SAM 2 Annotation Recovery

SAM 2 is used only as a **fallback annotation-recovery mechanism**.

Its purpose is to detect cases where an image contains visible products but its corresponding annotation file is missing or empty.

```mermaid
flowchart TD
    I["Input Image"] --> L{"Existing Label?"}

    L -->|"Valid"| K["Keep / Normalize<br/>Source Annotation"]
    L -->|"Missing / Empty"| S["SAM 2<br/>Recovery"]

    S --> B["Candidate<br/>Bounding Boxes"]
    B --> V["Preview / Validate"]

    K --> D["Prepared Dataset"]
    V --> D
```

In other words:

```text
Existing Dataset Annotation
          =
Primary Training Label

SAM 2
          =
Missing-Label Recovery Support
```

SAM 2-generated boxes should be treated as recovered candidate annotations and visually inspected when possible rather than automatically assuming they are equivalent to manually verified labels.

---

## 6.7 Preview Validation

Stage 1 generates preview images under:

```text
Preprocess_Dataset/preview_<DatasetName>_Dataset/
```

Inspect the previews for:

- incorrect bounding boxes;
- missed products;
- incorrect polygon conversion;
- poor SAM 2 recovery;
- oversized boxes;
- boxes covering unrelated objects.

Preview validation is especially important for labels recovered by SAM 2.

---

# 7. Stage 2 — Simple-Mixed Dataset Preparation

Open:

```text
[Stage 2] prepare_dataset.ipynb
```

Stage 2 implements the project's **Simple-Mixed training strategy** by combining the prepared source datasets into a single training pool.

```mermaid
flowchart LR
    H["Household"] --> M["Simple-Mixed"]
    C["Carton"] --> M
    P["Plastic"] --> M
    S["SKU110K"] --> M
    A["Adhoc / Practical"] --> M

    M --> D["merged_dataset"]
```

The datasets are merged directly.

No additional dataset-level sampling, weighting, or rebalancing is currently applied.

Recommended configuration:

```python
DATASETS_TO_MERGE = [
    CURRENT_DIR / "Household_Dataset/convert",
    CURRENT_DIR / "Carton_Dataset/convert",
    CURRENT_DIR / "Plastic_Dataset/convert",
    CURRENT_DIR / "SKU110K_Dataset/convert",
    CURRENT_DIR / "Adhoc_Dataset/convert",
]
```

Datasets may be added or removed from this list for future experiments.

---

## 7.1 Output

Stage 2 generates:

```text
Preprocess_Dataset/merged_dataset/
```

with:

```text
merged_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Hard links are used where possible to avoid unnecessary duplication of large dataset files.

---

# 8. Stage 3 — Train YOLO26 Nano

Open:

```text
[Stage 3] train_detector.ipynb
```

The default merged dataset location is:

```python
base_dataset_path = "./Preprocess_Dataset/merged_dataset"
```

---

## 8.1 YOLO Dataset Configuration

Stage 3 automatically generates `data.yaml`:

```yaml
path: <absolute-path-to-merged_dataset>

train: images/train
val: images/val
test: images/test

nc: 1

names:
  0: product
```

A manually maintained `data.yaml` is therefore not required for the normal workflow.

The dataset path can still be changed in Stage 3 when a different dataset location is required.

---

## 8.2 Model Architecture

The detector is initialized using:

```python
YOLO("yolo26n.pt")
```

The current architecture is **YOLO26 Nano**.

Final fused model information:

```text
Layers:      122
Parameters:  2,375,031
Compute:     5.2 GFLOPs
```

The Nano architecture is used to maintain a practical balance between detection quality and deployment cost.

---

## 8.3 Training Configuration

The current hyperparameters were selected after multiple experiments and serve as the recommended baseline.

| Parameter | Value | Purpose |
| --- | ---: | --- |
| `epochs` | `100` | Maximum training epochs |
| `patience` | `20` | Early stopping |
| `imgsz` | `416` | Training resolution |
| `batch` | `12` | Batch size |
| `optimizer` | `auto` | Optimizer selection |
| `cos_lr` | `True` | Cosine LR schedule |
| `degrees` | `5` | Rotation augmentation |
| `translate` | `0.05` | Translation augmentation |
| `scale` | `0.2` | Scale augmentation |
| `shear` | `2` | Shear augmentation |
| `perspective` | `0.0005` | Perspective augmentation |
| `fliplr` | `0.5` | Horizontal flip |
| `flipud` | `0` | Vertical flip disabled |
| `mosaic` | `0.7` | Mosaic augmentation |
| `close_mosaic` | `30` | Disable Mosaic near training end |
| `mixup` | `0.05` | Limited MixUp |
| `pretrained` | `True` | Use pretrained weights |
| `save_period` | `10` | Periodic checkpoints |

These values can be adjusted for further experiments.

---

## 8.4 Training Output

YOLO stores experiments under:

```text
runs/<project_name>/
```

The main artifact is:

```text
runs/<project_name>/weights/best.pt
```

`best.pt` represents the checkpoint selected according to validation performance rather than simply the final epoch.

---

# 9. Model Evaluation

The README intentionally keeps metric definitions brief and focuses on how they are used to compare the project's actual detector experiments.

For detailed definitions of IoU, Precision, Recall, mAP, confusion matrices, and other YOLO evaluation metrics, refer to:

> [Ultralytics — YOLO Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

---

## 9.1 Metrics Used and Why

The detector is evaluated using **Precision, Recall, mAP@50, and mAP@50-95**
because no single metric is sufficient to describe detection quality.

For the SPR pipeline, **Recall is especially important** because every product
missed by the detector is also unavailable to the downstream recognition stage.
However, Recall alone is not sufficient: increasing the number of detections can
also increase false positives. **Precision is therefore used together with Recall**
to measure whether the detector finds more products without producing too many
incorrect detections.

**mAP@50** provides an overall detection-quality reference at a relatively
permissive IoU threshold, while **mAP@50-95** evaluates the detector across
progressively stricter localization requirements. For this reason, mAP@50-95 is
particularly useful when comparing whether a newer model not only detects an
object, but also localizes its bounding box more accurately.

Together, these metrics answer three practical questions:

| Metric | Question for this project |
| --- | --- |
| Precision | When the detector predicts a product, how often is it correct? |
| Recall | How many actual products are successfully found? |
| mAP@50 | How strong is the detector under a standard IoU threshold? |
| mAP@50-95 | Does detection remain reliable when localization requirements become stricter? |

---

## 9.2 Controlled Practical Benchmark

To compare training strategies fairly, all three models below were evaluated using the same practical Adhoc benchmark:

```text
Evaluation Images:    320
Object Instances:     963
Input Resolution:     416 × 416
```

Using the same evaluation set ensures that the comparison reflects differences between the trained models rather than changes in evaluation data.

---

## 9.3 Previous vs Current Model

| Model / Training Strategy | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| Previous Model — Baseline | 0.608 | 0.370 | 0.401 | 0.203 |
| Intermediate — Simple-Mixed | 0.531 | 0.404 | 0.408 | 0.266 |
| **Current Model — Simple-Mixed + Practical Data** | **0.932** | **0.896** | **0.952** | **0.705** |

### Previous Baseline → Simple-Mixed

```text
Precision    0.608 → 0.531   ↓
Recall       0.370 → 0.404   ↑
mAP@50       0.401 → 0.408   ↑
mAP@50-95    0.203 → 0.266   ↑
```

Simple-Mixed alone produced a modest improvement in Recall and localization performance while Precision decreased.

This suggests that increasing dataset diversity through mixing alone was useful, but was not sufficient to produce a large improvement under the practical evaluation conditions.

### Previous Baseline → Current Model

```text
Precision    0.608 → 0.932   ↑
Recall       0.370 → 0.896   ↑
mAP@50       0.401 → 0.952   ↑
mAP@50-95    0.203 → 0.705   ↑
```

The largest improvement appeared after **practical-domain data** was incorporated into the mixed training set.

Compared with the previous baseline model, the current model improves:

| Metric | Previous | Current | Absolute Change |
| --- | ---: | ---: | ---: |
| Precision | 0.608 | **0.932** | **+0.324** |
| Recall | 0.370 | **0.896** | **+0.526** |
| mAP@50 | 0.401 | **0.952** | **+0.551** |
| mAP@50-95 | 0.203 | **0.705** | **+0.502** |

The Recall improvement is especially important for the SPR pipeline:

```text
Previous Recall
0.370
  │
  ▼
Current Recall
0.896
```

A higher Recall means substantially fewer products are missed before the recognition stage.

The improvement in `mAP@50-95` from:

```text
0.203 → 0.705
```

also indicates substantially stronger localization performance across stricter IoU thresholds.

The experiments therefore suggest that the strongest detector was obtained through:

```text
Dataset Diversity
        +
Practical Domain Coverage
        ↓
Current Detector
```

rather than dataset volume alone.

---

## 9.4 Final Training Validation

The selected model also achieved the following results on the merged training pipeline's validation set:

```text
Validation Images:      1,046
Validation Instances:   96,336

Precision:              0.879
Recall:                 0.795
mAP@50:                 0.845
mAP@50-95:              0.503
```

These metrics should not be directly compared numerically with the Adhoc benchmark as measurements from the same dataset.

They serve different purposes:

```text
Merged Validation Set
        │
        └── Overall training / validation performance

Adhoc Practical Benchmark
        │
        └── Controlled comparison between training strategies
```

---

# 10. Stage 4 — Export to ExecuTorch

Open:

```text
[Stage 4] export_detector_executorch.ipynb
```

The selected Stage 3 checkpoint:

```text
best.pt
```

is converted into an ExecuTorch deployment model.

```mermaid
flowchart LR
    PT["YOLO26 Nano<br/>best.pt"] --> EX["ExecuTorch Export"]
    EX --> XNN["XNNPACK<br/>CPU Backend"]
    XNN --> PTE["detector.pte"]
```

Current deployment configuration:

```text
Framework:       ExecuTorch
Backend:         XNNPACK
Quantization:    None
Artifact:        detector.pte
```

Stage 4 exports the selected `best.pt` checkpoint as `detector.pte`.
For distribution and archival on NAS_VAT, the finalized `.pt` and `.pte`
artifacts are renamed using the project-specific naming convention shown
in [Section 2.2](#22-final-model-artifacts).

For additional information about the deployment framework and CPU backend, refer to the [ExecuTorch documentation](https://docs.pytorch.org/executorch/) and [XNNPACK backend documentation](https://docs.pytorch.org/executorch/stable/backends-xnnpack.html).

After export, the notebook performs a numerical consistency check between
the original PyTorch model and the exported ExecuTorch model using the same
input.

The outputs are compared using metrics such as maximum and mean absolute
difference. The expected difference should be approximately zero, confirming
that the export process does not introduce significant numerical changes to
the model output.

This check validates **export consistency only**; model detection quality is
evaluated separately in [Section 9](#9-model-evaluation).

---

# 11. Deployment Information

## 11.1 Artifact Information

The current finalized model artifacts are:

| Property | PyTorch Model | ExecuTorch Model |
| --- | --- | --- |
| Format | `.pt` | `.pte` |
| Size | **5.1 MB** | **9.3 MB** |
| Architecture | YOLO26 Nano | Exported YOLO26 Nano |
| Parameters | 2,375,031 | Same trained model |
| Quantization | None | **None** |
| Deployment Backend | — | **XNNPACK** |
| Target | Training / evaluation | Mobile/on-device CPU |

The `.pte` artifact is currently larger than the `.pt` checkpoint.

No explicit FP16 or INT8 quantization step is currently applied during export.

Using XNNPACK as the execution backend does **not** itself imply that the model has been quantized.

---

## 11.2 Performance Notes

During YOLO validation on the RTX 5070 environment, the framework reported approximately:

```text
~0.2–0.3 ms inference / image
```

This is a **desktop GPU validation measurement** and should not be interpreted as mobile deployment latency.

Actual ExecuTorch/XNNPACK latency and runtime memory should be measured directly on the target mobile device.

Because those target-device measurements have not yet been formally benchmarked, no mobile latency or runtime-memory numbers are reported here.

---

# 12. Adding a New Dataset

To extend the detector with another dataset:

1. Collect or export an object-detection dataset in YOLO format.
2. Roboflow YOLO exports are recommended when available.
3. Rename the archive:
   ```text
   <DatasetName>_Dataset.zip
   ```
4. Place it under:
   ```text
   Preprocess_Dataset/
   ```
5. Configure:
   ```python
   DATASET_TOPIC_NAME = "<DatasetName>"
   ```
6. Run Stage 1 extraction.
7. Determine whether the existing annotations already satisfy the required YOLO format.
8. Run annotation normalization and missing-label recovery only when required.
9. Inspect the generated previews.
10. Ensure the final dataset path directly contains:
    ```text
    images/{train,val,test}
    labels/{train,val,test}
    ```
11. Add the dataset to:
    ```python
    DATASETS_TO_MERGE
    ```
12. Re-run Stage 2.
13. Train a new Stage 3 experiment.
14. Evaluate the experiment against the same practical benchmark.
15. Export the selected model through Stage 4 if it improves the required detection/deployment trade-off.

---

# Pipeline Summary

```text
          Source Datasets
                │
                ▼
      Stage 1 — Preprocessing
                │
                ▼
       Standard YOLO Format
                │
                ▼
       Stage 2 — Simple-Mixed
                │
                ▼
          merged_dataset
                │
                ▼
       Stage 3 — YOLO26 Nano
                │
                ▼
        Practical Evaluation
                │
                ▼
             best.pt
                │
                ▼
       Stage 4 — ExecuTorch
                │
                ▼
        XNNPACK / .pte
                │
                ▼
         Mobile Deployment
```

The pipeline keeps dataset preparation, mixed-dataset training, evaluation, and deployment export as separate reproducible stages while allowing new datasets and training experiments to be introduced without changing the overall workflow.