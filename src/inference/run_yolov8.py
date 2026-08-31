from pathlib import Path
import argparse
import csv

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(".")

MODEL_PATH = (
    PROJECT_ROOT
    / "yolov8n.pt"
)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45

STUDIED_CLASSES = {
    "person",
    "bicycle",
    "car",
    "bus",
    "cat",
    "dog",
}


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Inférence YOLOv8n sur DEV ou TEST"
    )

    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Sous-ensemble à évaluer"
    )

    return parser.parse_args()


# ============================================================
# CONFIGURATION DU SPLIT
# ============================================================

def get_split_configuration(split):

    if split == "dev":

        split_file = (
            PROJECT_ROOT
            / "splits"
            / "trainval_dev_20.txt"
        )

    else:

        split_file = (
            PROJECT_ROOT
            / "splits"
            / "test_subset_500.txt"
        )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "yolov8"
        / split
        / "predictions"
    )

    return split_file, output_dir


# ============================================================
# CHARGEMENT DES IDS
# ============================================================

def load_ids(split_file):

    if not split_file.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {split_file}"
        )

    with open(
        split_file,
        "r",
        encoding="utf-8"
    ) as file:

        ids = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return ids


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    args = parse_arguments()

    split = args.split

    split_file, output_dir = (
        get_split_configuration(split)
    )

    if split == "dev":

        dataset_root = (
            PROJECT_ROOT
            / "data"
            / "VOC2007"
            / "trainval"
        )

    else:

        dataset_root = (
            PROJECT_ROOT
            / "data"
            / "VOC2007"
            / "test"
    )

    print("=" * 70)
    print(
        f"INFÉRENCE YOLOv8n — {split.upper()}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Vérifications
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Poids YOLOv8 introuvables : {MODEL_PATH}"
        )

    ids = load_ids(split_file)

    print(
        f"\nSplit : {split}"
    )

    print(
        f"Fichier de split : {split_file}"
    )

    print(
        f"Nombre d'images : {len(ids)}"
    )

    print(
        f"Poids : {MODEL_PATH}"
    )

    print(
        f"Image size : {IMAGE_SIZE}"
    )

    print(
        f"Confidence : {CONFIDENCE_THRESHOLD}"
    )

    print(
        f"IoU NMS : {NMS_IOU_THRESHOLD}"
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

    # --------------------------------------------------------
    # Charger YOLOv8
    # --------------------------------------------------------

    print("\nChargement de YOLOv8n...")

    model = YOLO(
        str(MODEL_PATH)
    )

    # --------------------------------------------------------
    # Préparation du dossier de sortie
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        output_dir
        / "predictions.csv"
    )

    # --------------------------------------------------------
    # Fichier CSV
    # --------------------------------------------------------

    fieldnames = [
        "image_id",
        "class_id",
        "class_name",
        "confidence",
        "xmin",
        "ymin",
        "xmax",
        "ymax"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # ----------------------------------------------------
        # Inférence
        # ----------------------------------------------------

        total_detections = 0

        for index, image_id in enumerate(
            ids,
            start=1
        ):

            image_path = (
                dataset_root
                / "JPEGImages"
                / f"{image_id}.jpg"
            )

            if not image_path.exists():

                raise FileNotFoundError(
                    f"Image introuvable : {image_path}"
                )

            print(
                f"[{index:03d}/{len(ids):03d}] "
                f"{image_id}"
            )

            # -----------------------------------------------
            # Inférence
            # -----------------------------------------------

            results = model.predict(
                source=str(image_path),
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                iou=NMS_IOU_THRESHOLD,
                verbose=False
            )

            result = results[0]

            # -----------------------------------------------
            # Sauvegarde
            # -----------------------------------------------

            image_detection_count = 0

            if result.boxes is not None:

                boxes = result.boxes

                for box_index in range(
                    len(boxes)
                ):

                    class_id = int(
                        boxes.cls[
                            box_index
                        ].item()
                    )

                    class_name = model.names[
                        class_id
                    ]

                    if class_name not in STUDIED_CLASSES:
                        continue

                    confidence = float(
                        boxes.conf[
                            box_index
                        ].item()
                    )

                    xmin, ymin, xmax, ymax = (
                        boxes.xyxy[
                            box_index
                        ].tolist()
                    )

                    writer.writerow(
                        {
                            "image_id": image_id,
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": confidence,
                            "xmin": float(xmin),
                            "ymin": float(ymin),
                            "xmax": float(xmax),
                            "ymax": float(ymax)
                        }
                    )

                    image_detection_count += 1
                    total_detections += 1

            print(
                f"       → "
                f"{image_detection_count} détection(s)"
            )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RÉSULTAT")
    print("=" * 70)

    print(
        f"\nSplit : {split}"
    )

    print(
        f"Images traitées : {len(ids)}"
    )

    print(
        f"Détections totales : "
        f"{total_detections}"
    )

    print(
        "\nPrédictions sauvegardées dans :"
    )

    print(
        f"  {csv_path}"
    )

    print(
        "\nInférence YOLOv8n terminée."
    )


if __name__ == "__main__":
    main()