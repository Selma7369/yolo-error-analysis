from pathlib import Path
import csv
import xml.etree.ElementTree as ET

import numpy as np

import argparse

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Calcul du mAP YOLOv5 / YOLOv8"
)

parser.add_argument(
    "--model",
    required=True,
    choices=["yolov5", "yolov8"],
    help="Modèle à évaluer"
)

parser.add_argument(
    "--split",
    required=True,
    choices=["dev", "test"],
    help="Sous-ensemble à évaluer"
)

args = parser.parse_args()

MODEL_NAME = args.model
SPLIT_NAME = args.split

if SPLIT_NAME == "dev":
    DATASET_ROOT = (
        PROJECT_ROOT
        / "data"
        / "VOC2007"
        / "trainval"
    )
else:
    DATASET_ROOT = (
        PROJECT_ROOT
        / "data"
        / "VOC2007"
        / "test"
    )
    
# ============================================================
# CONFIGURATION DU SPLIT
# ============================================================

if SPLIT_NAME == "dev":

    SPLIT_FILE = Path(
        "splits/trainval_dev_20.txt"
    )

    MAP_FILENAME = "map_dev.csv"

else:

    SPLIT_FILE = Path(
        "splits/test_subset_500.txt"
    )

    MAP_FILENAME = "map_test.csv"


PREDICTIONS_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT_NAME}/predictions/predictions.csv"
)

MAP_FILE = Path(
    f"results/{MODEL_NAME}/{SPLIT_NAME}/evaluation/{MAP_FILENAME}"
)

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}


# IoU utilisés pour mAP@0.5:0.95
IOU_THRESHOLDS = np.arange(
    0.50,
    0.96,
    0.05
)


# ============================================================
# GROUND TRUTH
# ============================================================

def load_ground_truth(image_id):

    xml_path = (
        DATASET_ROOT
        / "Annotations"
        / f"{image_id}.xml"
    )

    if not xml_path.exists():

        raise FileNotFoundError(
            f"Annotation introuvable : "
            f"{xml_path}"
        )

    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):

        name_element = obj.find("name")
        bbox_element = obj.find("bndbox")

        if (
            name_element is None
            or bbox_element is None
        ):
            continue

        class_name = (
            name_element.text.strip()
        )

        if class_name not in STUDIED_CLASSES:
            continue

        objects.append(
            {
                "class_name": class_name,
                "xmin": float(
                    bbox_element.find(
                        "xmin"
                    ).text
                ),
                "ymin": float(
                    bbox_element.find(
                        "ymin"
                    ).text
                ),
                "xmax": float(
                    bbox_element.find(
                        "xmax"
                    ).text
                ),
                "ymax": float(
                    bbox_element.find(
                        "ymax"
                    ).text
                ),
            }
        )

    return objects


# ============================================================
# PRÉDICTIONS
# ============================================================

def load_predictions(image_ids):

    predictions_by_image = {
        image_id: []
        for image_id in image_ids
    }

    with open(
        PREDICTIONS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            image_id = row["image_id"]

            if image_id not in predictions_by_image:
                continue

            class_name = row["class_name"]

            if class_name not in STUDIED_CLASSES:
                continue

            predictions_by_image[
                image_id
            ].append(
                {
                    "class_name": class_name,
                    "confidence": float(
                        row["confidence"]
                    ),
                    "xmin": float(row["xmin"]),
                    "ymin": float(row["ymin"]),
                    "xmax": float(row["xmax"]),
                    "ymax": float(row["ymax"]),
                }
            )

    return predictions_by_image


# ============================================================
# IoU
# ============================================================

def calculate_iou(box_a, box_b):

    x1 = max(
        box_a["xmin"],
        box_b["xmin"]
    )

    y1 = max(
        box_a["ymin"],
        box_b["ymin"]
    )

    x2 = min(
        box_a["xmax"],
        box_b["xmax"]
    )

    y2 = min(
        box_a["ymax"],
        box_b["ymax"]
    )

    intersection_width = max(
        0.0,
        x2 - x1
    )

    intersection_height = max(
        0.0,
        y2 - y1
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(
            0.0,
            box_a["xmax"] - box_a["xmin"]
        )
        *
        max(
            0.0,
            box_a["ymax"] - box_a["ymin"]
        )
    )

    area_b = (
        max(
            0.0,
            box_b["xmax"] - box_b["xmin"]
        )
        *
        max(
            0.0,
            box_b["ymax"] - box_b["ymin"]
        )
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# AP POUR UNE CLASSE ET UN SEUIL IoU
# ============================================================

def calculate_ap(
    ground_truths,
    predictions,
    class_name,
    iou_threshold
):

    # --------------------------------------------------------
    # GT par image
    # --------------------------------------------------------

    gt_by_image = {}

    total_gt = 0

    for image_id, objects in ground_truths.items():

        gt_objects = [
            obj
            for obj in objects
            if obj["class_name"] == class_name
        ]

        gt_by_image[image_id] = gt_objects

        total_gt += len(gt_objects)

    # Aucun GT pour cette classe => AP non défini pour cette classe.
    if total_gt == 0:
        return None

    # --------------------------------------------------------
    # Toutes les prédictions de cette classe
    # --------------------------------------------------------

    all_predictions = []

    for image_id, image_predictions in (
        predictions.items()
    ):

        for prediction in image_predictions:

            if (
                prediction["class_name"]
                != class_name
            ):
                continue

            all_predictions.append(
                {
                    "image_id": image_id,
                    "prediction": prediction,
                }
            )

    # --------------------------------------------------------
    # Tri par confiance décroissante
    # --------------------------------------------------------

    all_predictions.sort(
        key=lambda item:
        item["prediction"]["confidence"],
        reverse=True
    )

    tp = np.zeros(
        len(all_predictions)
    )

    fp = np.zeros(
        len(all_predictions)
    )

    # --------------------------------------------------------
    # GT déjà utilisés
    # --------------------------------------------------------

    matched_gt = {
        image_id: set()
        for image_id in gt_by_image
    }

    # --------------------------------------------------------
    # Matching des prédictions
    # --------------------------------------------------------

    for index, item in enumerate(
        all_predictions
    ):

        image_id = item["image_id"]
        prediction = item["prediction"]

        gt_objects = gt_by_image.get(
            image_id,
            []
        )

        best_gt_index = None
        best_iou = 0.0

        for gt_index, gt in enumerate(
            gt_objects
        ):

            if gt_index in matched_gt[image_id]:
                continue

            iou = calculate_iou(
                prediction,
                gt
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):

            tp[index] = 1

            matched_gt[
                image_id
            ].add(
                best_gt_index
            )

        else:

            fp[index] = 1

    # --------------------------------------------------------
    # Cumul TP / FP
    # --------------------------------------------------------

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recall = (
        cumulative_tp
        / total_gt
    )

    precision = (
        cumulative_tp
        / (
            cumulative_tp
            + cumulative_fp
            + 1e-16
        )
    )

    # --------------------------------------------------------
    # Courbe précision-rappel enveloppée
    # --------------------------------------------------------

    recall_points = np.concatenate(
        (
            [0.0],
            recall,
            [1.0]
        )
    )

    precision_points = np.concatenate(
        (
            [0.0],
            precision,
            [0.0]
        )
    )

    # Enveloppe de précision
    for index in range(
        len(precision_points) - 2,
        -1,
        -1
    ):

        precision_points[index] = max(
            precision_points[index],
            precision_points[index + 1]
        )

    # --------------------------------------------------------
    # AP à 101 points
    # Convention COCO : pour chaque seuil de rappel, prendre la précision maximale obtenue pour un rappel >= seuil.
    # --------------------------------------------------------

    recall_samples = np.linspace(
        0.0,
        1.0,
        101
    )

    precision_samples = []

    for recall_threshold in recall_samples:

        valid_precisions = precision_points[
            recall_points >= recall_threshold
        ]

        if len(valid_precisions) > 0:

            precision_samples.append(
                np.max(valid_precisions)
            )

        else:

            precision_samples.append(0.0)

    # Moyenne des 101 précisions
    ap = np.mean(
        precision_samples
    )

    return float(ap)

# ============================================================
# CALCUL GLOBAL DU mAP
# ============================================================

def calculate_map(
    ground_truths,
    predictions
):

    results = {}

    for class_name in sorted(
        STUDIED_CLASSES
    ):

        ap_values = []

        for iou_threshold in (
            IOU_THRESHOLDS
        ):

            ap = calculate_ap(
                ground_truths,
                predictions,
                class_name,
                iou_threshold
            )

            if ap is not None:
                ap_values.append(ap)

        if not ap_values:

            results[class_name] = {
                "AP50": None,
                "AP50_95": None,
            }

            continue

        results[class_name] = {
            "AP50": ap_values[0],
            "AP50_95": float(
                np.mean(ap_values)
            ),
        }

    # --------------------------------------------------------
    # mAP global
    # --------------------------------------------------------

    valid_ap50 = [
        value["AP50"]
        for value in results.values()
        if value["AP50"] is not None
    ]

    valid_map = [
        value["AP50_95"]
        for value in results.values()
        if value["AP50_95"] is not None
    ]

    map50 = (
        float(np.mean(valid_ap50))
        if valid_ap50
        else 0.0
    )

    map50_95 = (
        float(np.mean(valid_map))
        if valid_map
        else 0.0
    )

    return (
        results,
        map50,
        map50_95
    )


# ============================================================
# SAUVEGARDE
# ============================================================

def save_results(
    results,
    map50,
    map50_95
):

    MAP_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "class_name",
        "AP50",
        "AP50_95",
    ]

    with open(
        MAP_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for class_name in sorted(
            results
        ):

            writer.writerow(
                {
                    "class_name": class_name,
                    "AP50": results[
                        class_name
                    ]["AP50"],
                    "AP50_95": results[
                        class_name
                    ]["AP50_95"],
                }
            )

        writer.writerow(
            {
                "class_name": "mAP",
                "AP50": map50,
                "AP50_95": map50_95,
            }
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        f"CALCUL DU mAP {MODEL_NAME} — {SPLIT_NAME.upper()}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Charger les 20 images
    # --------------------------------------------------------

    if not SPLIT_FILE.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : "
            f"{SPLIT_FILE}"
        )

    with open(
        SPLIT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        image_ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    print(
        f"\nImages évaluées : "
        f"{len(image_ids)}"
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    ground_truths = {}

    for image_id in image_ids:

        ground_truths[
            image_id
        ] = load_ground_truth(
            image_id
        )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions = load_predictions(
        image_ids
    )

    total_predictions = sum(
        len(values)
        for values in predictions.values()
    )

    total_gt = sum(
        len(values)
        for values in ground_truths.values()
    )

    print(
        f"GT étudiés        : "
        f"{total_gt}"
    )

    print(
        f"Prédictions       : "
        f"{total_predictions}"
    )

    # --------------------------------------------------------
    # Calcul
    # --------------------------------------------------------

    results, map50, map50_95 = (
        calculate_map(
            ground_truths,
            predictions
        )
    )

    # --------------------------------------------------------
    # Affichage par classe
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("RÉSULTATS PAR CLASSE")
    print("-" * 70)

    for class_name in sorted(
        results
    ):

        ap50 = results[
            class_name
        ]["AP50"]

        ap50_95 = results[
            class_name
        ]["AP50_95"]

        if ap50 is None:

            print(
                f"{class_name:<12} "
                f": aucun GT"
            )

        else:

            print(
                f"{class_name:<12} "
                f": "
                f"AP@0.50 = "
                f"{ap50:.4f} | "
                f"AP@0.50:0.95 = "
                f"{ap50_95:.4f}"
            )

    # --------------------------------------------------------
    # Résultats globaux
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RÉSULTATS GLOBAUX")
    print("=" * 70)

    print(
        f"\nmAP@0.50       : "
        f"{map50:.4f} "
        f"({map50 * 100:.2f} %)"
    )

    print(
        f"mAP@0.50:0.95  : "
        f"{map50_95:.4f} "
        f"({map50_95 * 100:.2f} %)"
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    save_results(
        results,
        map50,
        map50_95
    )

    print(
        "\nRésultats sauvegardés dans :"
    )

    print(
        f"  {MAP_FILE}"
    )

    print(
        "\nCalcul du mAP terminé."
    )


if __name__ == "__main__":
    main()