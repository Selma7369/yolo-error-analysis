from pathlib import Path
import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = None

# ------------------------------------------------------------
# Modèle sélectionné en ligne de commande
# ------------------------------------------------------------

MODEL_NAME = None

# ------------------------------------------------------------
# Les chemins seront construits dans main() à partir de --model.
# ------------------------------------------------------------

PREDICTIONS_FILE = None

# ------------------------------------------------------------
# Fichier COMPLET du matching
# ------------------------------------------------------------

MATCHING_RESULTS_FILE = None

# ------------------------------------------------------------
# Fichier destiné à l'analyse des erreurs / visualisation
# ------------------------------------------------------------

ERRORS_FILE = None

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}

MATCHING_IOU_THRESHOLD = 0.50


# ============================================================
# LECTURE DES GROUND TRUTH
# ============================================================

def load_ground_truth(image_id):

    global DATASET_ROOT
    
    xml_path = (
        DATASET_ROOT
        / "Annotations"
        / f"{image_id}.xml"
    )

    if not xml_path.exists():
        raise FileNotFoundError(
            f"Annotation introuvable : {xml_path}"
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

        class_name = name_element.text.strip()

        if class_name not in STUDIED_CLASSES:
            continue

        xmin = float(
            bbox_element.find("xmin").text
        )

        ymin = float(
            bbox_element.find("ymin").text
        )

        xmax = float(
            bbox_element.find("xmax").text
        )

        ymax = float(
            bbox_element.find("ymax").text
        )

        objects.append(
            {
                "class_name": class_name,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )

    return objects


# ============================================================
# LECTURE DES PRÉDICTIONS
# ============================================================

def load_predictions():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {PREDICTIONS_FILE}"
        )

    predictions_by_image = {}

    with open(
        PREDICTIONS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            class_name = row["class_name"]

            if class_name not in STUDIED_CLASSES:
                continue

            image_id = row["image_id"]

            prediction = {
                "class_name": class_name,
                "confidence": float(
                    row["confidence"]
                ),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            }

            predictions_by_image.setdefault(
                image_id,
                []
            ).append(prediction)

    return predictions_by_image


# ============================================================
# CALCUL IoU
# ============================================================

def calculate_iou(box_a, box_b):

    ax1 = box_a["xmin"]
    ay1 = box_a["ymin"]
    ax2 = box_a["xmax"]
    ay2 = box_a["ymax"]

    bx1 = box_b["xmin"]
    by1 = box_b["ymin"]
    bx2 = box_b["xmax"]
    by2 = box_b["ymax"]

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(
        0.0,
        intersection_x2 - intersection_x1
    )

    intersection_height = max(
        0.0,
        intersection_y2 - intersection_y1
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )

    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union_area = (
        area_a
        + area_b
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


# ============================================================
# RECHERCHE DU MEILLEUR GT POUR UNE PRÉDICTION
# ============================================================

def find_best_ground_truth(
    prediction,
    ground_truths,
    available_gt_indices
):

    best_gt_index = None
    best_iou = 0.0

    for gt_index in available_gt_indices:

        ground_truth = ground_truths[gt_index]

        iou = calculate_iou(
            prediction,
            ground_truth
        )

        if iou > best_iou:

            best_iou = iou
            best_gt_index = gt_index

    return best_gt_index, best_iou


# ============================================================
# MATCHING D'UNE IMAGE
# ============================================================

def match_image(
    image_id,
    ground_truths,
    predictions
):

    events = []

    # --------------------------------------------------------
    # GT disponibles
    # --------------------------------------------------------

    available_gt_indices = set(
        range(len(ground_truths))
    )

    # --------------------------------------------------------
    # Trier les prédictions par confiance décroissante
    # --------------------------------------------------------

    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index:
        predictions[index]["confidence"],
        reverse=True
    )

    matched_prediction_indices = set()

    # ========================================================
    # PREMIÈRE PHASE
    # IoU >= 0.5
    # ========================================================

    for prediction_index in prediction_order:

        prediction = predictions[
            prediction_index
        ]

        if not available_gt_indices:
            break

        best_gt_index, best_iou = (
            find_best_ground_truth(
                prediction,
                ground_truths,
                available_gt_indices
            )
        )

        if (
            best_gt_index is None
            or best_iou < MATCHING_IOU_THRESHOLD
        ):
            continue

        ground_truth = ground_truths[
            best_gt_index
        ]

        matched_prediction_indices.add(
            prediction_index
        )

        available_gt_indices.remove(
            best_gt_index
        )

        # ----------------------------------------------------
        # Même classe = TP
        # ----------------------------------------------------

        if (
            prediction["class_name"]
            == ground_truth["class_name"]
        ):

           events.append(
                {
                    "image_id": image_id,
                    "type_erreur": "TP",
                    "classe_reelle":
                        ground_truth["class_name"],
                    "classe_predite":
                        prediction["class_name"],
                    "confiance":
                        prediction["confidence"],
                    "IoU": best_iou,

                    # Bounding box Ground Truth
                    "gt_xmin": ground_truth["xmin"],
                    "gt_ymin": ground_truth["ymin"],
                    "gt_xmax": ground_truth["xmax"],
                    "gt_ymax": ground_truth["ymax"],

                    # Bounding box Prediction
                    "pred_xmin": prediction["xmin"],
                    "pred_ymin": prediction["ymin"],
                    "pred_xmax": prediction["xmax"],
                    "pred_ymax": prediction["ymax"],
                }
            )

        # ----------------------------------------------------
        # Classe différente = CONFUSION
        # ----------------------------------------------------

        else:

            events.append(
                {
                    "image_id": image_id,
                    "type_erreur": "CONFUSION",
                    "classe_reelle":
                        ground_truth["class_name"],
                    "classe_predite":
                        prediction["class_name"],
                    "confiance":
                        prediction["confidence"],
                    "IoU": best_iou,

                    # Bounding box Ground Truth
                    "gt_xmin": ground_truth["xmin"],
                    "gt_ymin": ground_truth["ymin"],
                    "gt_xmax": ground_truth["xmax"],
                    "gt_ymax": ground_truth["ymax"],

                    # Bounding box Prediction
                    "pred_xmin": prediction["xmin"],
                    "pred_ymin": prediction["ymin"],
                    "pred_xmax": prediction["xmax"],
                    "pred_ymax": prediction["ymax"],
                }
            )

    # ========================================================
    # DEUXIÈME PHASE
    # Prédictions non matchées
    # ========================================================

    for prediction_index in prediction_order:

        if prediction_index in matched_prediction_indices:
            continue

        prediction = predictions[
            prediction_index
        ]

        # ----------------------------------------------------
        # Chercher le GT spatialement le plus proche,
        # même s'il est déjà utilisé.
        # ----------------------------------------------------

        all_gt_indices = range(
            len(ground_truths)
        )

        best_gt_index, best_iou = (
            find_best_ground_truth(
                prediction,
                ground_truths,
                all_gt_indices
            )
        )

        # ----------------------------------------------------
        # Aucun GT
        # ----------------------------------------------------

        if best_gt_index is None:

            events.append(
                {
                    "image_id": image_id,
                    "type_erreur": "FP_NO_MATCH",
                    "classe_reelle": "",
                    "classe_predite":
                        prediction["class_name"],
                    "confiance":
                        prediction["confidence"],
                    "IoU": 0.0,

                    # Aucun Ground Truth disponible
                    "gt_xmin": "",
                    "gt_ymin": "",
                    "gt_xmax": "",
                    "gt_ymax": "",

                    # Bounding box Prediction
                    "pred_xmin": prediction["xmin"],
                    "pred_ymin": prediction["ymin"],
                    "pred_xmax": prediction["xmax"],
                    "pred_ymax": prediction["ymax"],
                }
            )

            continue

        best_gt = ground_truths[
            best_gt_index
        ]

        # ----------------------------------------------------
        # Même classe mais IoU insuffisant
        # ----------------------------------------------------

        if (
            prediction["class_name"]
            == best_gt["class_name"]
            and best_iou < MATCHING_IOU_THRESHOLD
        ):

            events.append(
                {
                    "image_id": image_id,
                    "type_erreur":
                        "FP_LOCALIZATION",
                    "classe_reelle":
                        best_gt["class_name"],
                    "classe_predite":
                        prediction["class_name"],
                    "confiance":
                        prediction["confidence"],
                    "IoU": best_iou,

                    # Bounding box Ground Truth
                    "gt_xmin": best_gt["xmin"],
                    "gt_ymin": best_gt["ymin"],
                    "gt_xmax": best_gt["xmax"],
                    "gt_ymax": best_gt["ymax"],

                    # Bounding box Prediction
                    "pred_xmin": prediction["xmin"],
                    "pred_ymin": prediction["ymin"],
                    "pred_xmax": prediction["xmax"],
                    "pred_ymax": prediction["ymax"],
                }
            )

        # ----------------------------------------------------
        # Classe différente et IoU insuffisant
        # ----------------------------------------------------

        else:

            events.append(
                {
                    "image_id": image_id,
                    "type_erreur": "FP_NO_MATCH",
                    "classe_reelle":
                        best_gt["class_name"],
                    "classe_predite":
                        prediction["class_name"],
                    "confiance":
                        prediction["confidence"],
                    "IoU": best_iou,

                    # Bounding box Ground Truth le plus proche spatialement
                    "gt_xmin": best_gt["xmin"],
                    "gt_ymin": best_gt["ymin"],
                    "gt_xmax": best_gt["xmax"],
                    "gt_ymax": best_gt["ymax"],

                    # Bounding box Prediction
                    "pred_xmin": prediction["xmin"],
                    "pred_ymin": prediction["ymin"],
                    "pred_xmax": prediction["xmax"],
                    "pred_ymax": prediction["ymax"],
                }
            )

    # ========================================================
    # TROISIÈME PHASE
    # GT encore disponibles = FN
    # ========================================================

    for gt_index in available_gt_indices:

        ground_truth = ground_truths[
            gt_index
        ]

        events.append(
            {
                "image_id": image_id,
                "type_erreur": "FN",
                "classe_reelle":
                    ground_truth["class_name"],
                "classe_predite": "",
                "confiance": 0.0,
                "IoU": 0.0,

                # Bounding box du Ground Truth manqué
                "gt_xmin": ground_truth["xmin"],
                "gt_ymin": ground_truth["ymin"],
                "gt_xmax": ground_truth["xmax"],
                "gt_ymax": ground_truth["ymax"],

                # Aucune prédiction associée
                "pred_xmin": "",
                "pred_ymin": "",
                "pred_xmax": "",
                "pred_ymax": "",
            }
        )

    return events


# ============================================================
# SAUVEGARDE CSV
# ============================================================

def save_csv(
    output_file,
    events
):

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "image_id",
        "type_erreur",
        "classe_reelle",
        "classe_predite",
        "confiance",
        "IoU",

        "gt_xmin",
        "gt_ymin",
        "gt_xmax",
        "gt_ymax",

        "pred_xmin",
        "pred_ymin",
        "pred_xmax",
        "pred_ymax",
    ]

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for event in events:
            writer.writerow(event)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    global MODEL_NAME
    global DATASET_ROOT
    global PREDICTIONS_FILE
    global MATCHING_RESULTS_FILE
    global ERRORS_FILE

    parser = argparse.ArgumentParser(
        description=(
            "Matching des prédictions YOLOv5/YOLOv8 "
            "avec la vérité terrain"
        )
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

    # --------------------------------------------------------
    # Configuration du split
    # --------------------------------------------------------

    if SPLIT_NAME == "dev":

        split_file = Path(
            "splits/trainval_dev_20.txt"
        )

        DATASET_ROOT = Path(
            "data/VOC2007/trainval"
        )

    else:

        split_file = Path(
            "splits/test_subset_500.txt"
        )

        DATASET_ROOT = Path(
            "data/VOC2007/test"
        )

    # --------------------------------------------------------
    # Chemins des résultats
    # --------------------------------------------------------

    PREDICTIONS_FILE = Path(
        f"results/{MODEL_NAME}/{SPLIT_NAME}/"
        "predictions/predictions.csv"
    )

    MATCHING_RESULTS_FILE = Path(
        f"results/{MODEL_NAME}/{SPLIT_NAME}/"
        "evaluation/matching_results.csv"
    )

    ERRORS_FILE = Path(
        f"results/{MODEL_NAME}/{SPLIT_NAME}/"
        "errors.csv"
    )

    print("=" * 70)
    print(
        f"MATCHING {MODEL_NAME} — "
        f"{SPLIT_NAME.upper()} ↔ GROUND TRUTH"
    )
    print("=" * 70)

    print(
        f"\nSeuil IoU de matching : "
        f"{MATCHING_IOU_THRESHOLD}"
    )

    print(
        f"\nSplit : {SPLIT_NAME}"
    )

    print(
        "\nClasses étudiées :"
    )

    for class_name in sorted(
        STUDIED_CLASSES
    ):

        print(
            f"  - {class_name}"
        )

    print(
        f"\nFichier de split : {split_file}"
    )

    print(
        f"Fichier des prédictions : "
        f"{PREDICTIONS_FILE}"
    )

    print(
        f"Fichier des prédictions : "
        f"{PREDICTIONS_FILE}"
    )
    
    # ========================================================
    # CHARGEMENT DES PRÉDICTIONS
    # ========================================================

    predictions_by_image = (
        load_predictions()
    )


    if not split_file.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {split_file}"
        )

    with open(
        split_file,
        "r",
        encoding="utf-8"
    ) as file:

        image_ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    # ========================================================
    # MATCHING DES 20 IMAGES
    # ========================================================

    all_events = []

    for index, image_id in enumerate(
        image_ids,
        start=1
    ):

        ground_truths = load_ground_truth(
            image_id
        )

        predictions = predictions_by_image.get(
            image_id,
            []
        )

        image_events = match_image(
            image_id,
            ground_truths,
            predictions
        )

        all_events.extend(
            image_events
        )

        print(
            f"[{index:02d}/{len(image_ids):02d}] "
            f"{image_id} : "
            f"{len(ground_truths)} GT étudiés, "
            f"{len(predictions)} prédictions étudiées"
        )

    # ========================================================
    # FICHIER COMPLET
    # ========================================================

    save_csv(
        MATCHING_RESULTS_FILE,
        all_events
    )

    # ========================================================
    # IDENTIFIER LES IMAGES AVEC AU MOINS UNE ERREUR
    # ========================================================

    error_image_ids = {
        event["image_id"]
        for event in all_events
        if event["type_erreur"] != "TP"
    }

    # ========================================================
    # CONSERVER TOUS LES ÉVÉNEMENTS
    # DES IMAGES PROBLÉMATIQUES
    #
    # Donc les TP de ces images restent présents.
    # ========================================================

    error_events = [
        event
        for event in all_events
        if event["image_id"] in error_image_ids
    ]

    # ========================================================
    # FICHIER DESTINÉ À LA VISUALISATION
    # ========================================================

    save_csv(
        ERRORS_FILE,
        error_events
    )

    # ========================================================
    # STATISTIQUES GLOBALES
    # ========================================================

    counter = Counter(
        event["type_erreur"]
        for event in all_events
    )

    print("\n" + "=" * 70)
    print("RÉSULTAT DU MATCHING")
    print("=" * 70)

    for event_type in [
        "TP",
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FN",
    ]:

        print(
            f"{event_type:<20} : "
            f"{counter[event_type]}"
        )

    print(
        f"\nTotal des événements : "
        f"{len(all_events)}"
    )

    # ========================================================
    # STATISTIQUES ERRORS.CSV
    # ========================================================

    error_counter = Counter(
        event["type_erreur"]
        for event in error_events
    )

    print(
        f"\nImages contenant au moins "
        f"une erreur : "
        f"{len(error_image_ids)}"
    )

    print(
        f"Événements conservés dans errors.csv : "
        f"{len(error_events)}"
    )

    print(
        "\nRépartition dans errors.csv :"
    )

    for event_type in [
        "TP",
        "FP_NO_MATCH",
        "FP_LOCALIZATION",
        "CONFUSION",
        "FN",
    ]:

        print(
            f"{event_type:<20} : "
            f"{error_counter[event_type]}"
        )

    # ========================================================
    # FICHIERS
    # ========================================================

    print(
        "\nRésultats complets sauvegardés dans :"
    )

    print(
        f"  {MATCHING_RESULTS_FILE}"
    )

    print(
        "\nRésultats des images contenant "
        "au moins une erreur sauvegardés dans :"
    )

    print(
        f"  {ERRORS_FILE}"
    )

    print(
        "\nMatching terminé."
    )


if __name__ == "__main__":
    main()