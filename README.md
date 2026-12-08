# Semantic Error Analysis of Lightweight Object Detection Models

Comparison of YOLOv5s and YOLOv8n on Pascal VOC 2007, with a detailed analysis of detection errors rather than a simple mAP comparison.

**Author:** Selma Lalou

---

## Project overview

The goal is not only to say "which model is better", but to understand **how and why** both models make mistakes. The pipeline distinguishes several types of errors (false positive with no match, localization false positive, class confusion, false negative) instead of grouping everything into a single global score, and a sample of errors was examined manually to identify likely causes (occlusion, small object, complex background...).

The project includes:
- a complete inference, matching and metrics pipeline for YOLOv5s and YOLOv8n;
- a manual categorization of a sample of errors;
- a Streamlit interface to visualize detections, errors and model comparisons;
- an exploration of YOLO-World (open-vocabulary detector) on a sample of confusion errors, as an opening towards vision-language approaches.

## Dataset

Pascal VOC 2007, restricted to six classes: `person`, `bicycle`, `car`, `bus`, `cat`, `dog`.

Two separate image sets, never mixed:
- **dev** (20 images, from the *trainval* split): used only to build and debug the pipeline.
- **test** (500 images, from the official *test* split, with a stratified selection): used for the final evaluation.

## Experimental protocol

Both models are evaluated under strictly identical conditions:

| Parameter | Value |
|---|---|
| Input resolution | 640×640 |
| Confidence threshold | 0.25 |
| Internal NMS IoU | Ultralytics default (~0.45) |
| Matching IoU | 0.50 |
| Fine-tuning | none (COCO pre-trained models) |

Matching follows a one-to-one rule (each ground-truth object is matched to at most one prediction, with predictions sorted by decreasing confidence) and classifies each event as TP, FP_NO_MATCH, FP_LOCALIZATION, CONFUSION or FN.

Full details in [`reports/protocole_experimental.md`](reports/protocole_experimental.md) (in French).

## Results (test set, 500 images)

| Model | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|---|
| YOLOv5s | 73.16 % | 84.03 % | 78.22 % | 76.77 % | 54.72 % |
| YOLOv8n | 80.05 % | 82.45 % | 81.23 % | 75.82 % | 56.38 % |

YOLOv8n produces fewer false detections (better Precision) but misses slightly more real objects than YOLOv5s (slightly lower Recall). Per-class details and the analysis of error causes are in the report.

## Project structure

```
src/
  inference/       YOLOv5s / YOLOv8n inference
  evaluation/      matching, metrics and mAP computation
  analysis/        per-class analysis, error sampling and
                   categorization
  visualization/   error visualization generation
  dataset/         preparation and validation of dev/test splits
  exploration/     YOLO-World exploration

app/               Streamlit interface
data/              Pascal VOC dataset (not versioned)
splits/            dev (20 images) / test (500 images) split files
results/           pipeline outputs (CSV, figures)
outputs/           generated error visualizations (images)
reports/           experimental protocol and progress notes
external/          cloned YOLOv5 repository (required by torch.hub), not developed here
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Model weights (`yolov5s.pt`, `yolov8n.pt`, `yolov8s-worldv2.pt`) are downloaded automatically on first run through `ultralytics` / `torch.hub`.

The Pascal VOC 2007 dataset (train/val + test) must be placed in `data/VOC2007/` (not included in the repository, too large).

## Usage

The pipeline runs step by step, for each model and each split:

```bash
# Prepare the image sets (only once)
python src\dataset\create_trainval_dev.py
python src\dataset\select_test_subset.py

# Inference
python src\inference\run_yolov5.py --split dev
python src\inference\run_yolov5.py --split test
python src\inference\run_yolov8.py --split dev
python src\inference\run_yolov8.py --split test

# Matching + metrics (for each model and each split)
python src\evaluation\match_predictions.py --model yolov5 --split test
python src\evaluation\calculate_metrics.py --model yolov5 --split test
python src\evaluation\calculate_map.py --model yolov5 --split test
```

(replace `yolov5`/`test` with the desired model and split)

For the graphical interface:

```bash
streamlit run app/streamlit_app.py
```

Three tabs: live detection on an uploaded image, detailed error visualization (Ground Truth vs predictions), and a quantitative comparison between the two models.

## YOLO-World exploration

An open-vocabulary detector (YOLO-World) was tested on a sample of seven images corresponding to confusion errors found with YOLOv5s/YOLOv8n, to observe whether a model combining vision and text corrects this type of error. Results and discussion are in the report (in French), section *Ouverture sur des perspectives futures*.

```bash
python src\exploration\explore_yolo_world.py
```

## Repository

GitHub repository: https://github.com/Selma7369/TER-YOLO
